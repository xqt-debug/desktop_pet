from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Event, Thread
from time import monotonic
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from numpy.typing import NDArray
    from windows_capture import Frame, InternalCaptureControl


@dataclass(frozen=True)
class Window:
    hwnd: int
    pid: int
    thread_id: int
    title: str

    def as_dict(self) -> dict[str, int | str]:
        return {"hwnd": hex(self.hwnd), "pid": self.pid, "title": self.title}


@dataclass(frozen=True)
class CapturedFrame:
    session_id: int
    frame_id: int
    captured_at: datetime
    received_at_s: float
    bgra: NDArray


def _require_windows() -> None:
    if sys.platform != "win32":
        raise RuntimeError("Screen capture is available on Windows only.")


def get_window(hwnd: int) -> Window | None:
    _require_windows()
    import pywintypes
    import win32con
    import win32gui
    import win32process

    try:
        if not win32gui.IsWindow(hwnd):
            return None
        if win32gui.GetWindowLong(hwnd, win32con.GWL_STYLE) & win32con.WS_CHILD:
            return None
        thread_id, pid = win32process.GetWindowThreadProcessId(hwnd)
        if not thread_id or not pid:
            return None
        return Window(hwnd, pid, thread_id, win32gui.GetWindowText(hwnd))
    except pywintypes.error:
        # Windows can be destroyed while their metadata is being read.
        return None


def list_windows() -> list[Window]:
    _require_windows()
    import win32gui

    windows: list[Window] = []

    def visit(hwnd: int, _: object) -> bool:
        if win32gui.IsWindowVisible(hwnd):
            window = get_window(hwnd)
            if window is not None and window.title.strip():
                windows.append(window)
        return True

    win32gui.EnumWindows(visit, None)
    return windows


def current_target(original: Window) -> Window | None:
    current = get_window(original.hwnd)
    if current and (current.pid, current.thread_id) == (original.pid, original.thread_id):
        return current
    return None


def is_minimized(hwnd: int) -> bool:
    import win32gui

    return bool(win32gui.IsIconic(hwnd))


def _primary_monitor_index() -> int:
    import win32api
    import win32con

    # windows-capture uses the one-based EnumDisplayMonitors order, not the DISPLAY number.
    for index, (monitor, _, _) in enumerate(win32api.EnumDisplayMonitors(), start=1):
        if win32api.GetMonitorInfo(monitor)["Flags"] & win32con.MONITORINFOF_PRIMARY:
            return index
    raise RuntimeError("No primary display is available for capture.")


class _NativeCaptureSession:
    def __init__(
        self, target: Window | None, session_id: int, offer: Callable[[CapturedFrame], None],
        *, max_fps: float = 10.0,
    ) -> None:
        _require_windows()
        from windows_capture import WindowsCapture

        if target is None:
            self._capture = WindowsCapture(monitor_index=_primary_monitor_index(), cursor_capture=False)
        else:
            if current_target(target) is None:
                raise RuntimeError("The selected window has closed. Select a window again.")
            options = {"secondary_window": False} if sys.getwindowsversion().build >= 26100 else {}
            self._capture = WindowsCapture(window_hwnd=target.hwnd, cursor_capture=False, **options)
        self._closed = Event()
        frame_id = 0
        next_frame_at_s = 0.0

        @self._capture.event
        def on_frame_arrived(frame: Frame, _: InternalCaptureControl) -> None:
            nonlocal frame_id, next_frame_at_s
            received_at_s = monotonic()
            if received_at_s < next_frame_at_s or self._closed.is_set():
                return
            if target is not None and is_minimized(target.hwnd):
                return
            next_frame_at_s = received_at_s + 1 / max_fps
            frame_id += 1
            captured_at = datetime.now(timezone.utc)
            offer(
                CapturedFrame(
                    session_id, frame_id, captured_at, received_at_s, frame.frame_buffer.copy()
                )
            )

        @self._capture.event
        def on_closed() -> None:
            self._closed.set()

        self._control = self._capture.start_free_threaded()

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    def check_running(self) -> None:
        if self._control.is_finished():
            self._control.wait()
            if not self.closed:
                raise RuntimeError("Screen capture ended unexpectedly.")

    def stop(self) -> None:
        self._closed.set()
        if self._control.is_finished():
            self._control.wait()
        else:
            self._control.stop()


class CaptureSession:
    """Keep the Windows Graphics Capture runtime isolated from model inference."""

    def __init__(
        self, target: Window | None, session_id: int, offer: Callable[[CapturedFrame], None],
        *, max_fps: float = 10.0,
    ) -> None:
        _require_windows()
        args = [
            sys.executable, "-m", "desktop_pet.vision.capture_worker", str(session_id), str(max_fps),
        ]
        if target is not None:
            args.extend((str(target.hwnd), str(target.pid), str(target.thread_id)))
        self._closed = Event()
        self._ready = Event()
        self._stopping = Event()
        self._error: str | None = None
        # The worker copies pixels only. Importing NumPy should not start a BLAS thread pool.
        self._process = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self._reader = Thread(
            target=self._read_output, args=(offer,), name="screen-capture-ipc", daemon=True,
        )
        try:
            self._reader.start()
            if not self._ready.wait(timeout=30):
                raise RuntimeError("The screen capture worker did not start within 30 seconds.")
            self.check_running()
        except BaseException:
            self.stop()
            raise

    @property
    def closed(self) -> bool:
        return self._closed.is_set()

    def check_running(self) -> None:
        if self._error is not None:
            raise RuntimeError(self._error)

    def stop(self) -> None:
        if self._stopping.is_set():
            return
        self._stopping.set()
        self._closed.set()
        if self._process.stdin is not None:
            self._process.stdin.close()
        try:
            self._process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        if self._reader.ident is not None:
            self._reader.join()
        if self._process.stdout is not None:
            self._process.stdout.close()

    def _read_output(self, offer: Callable[[CapturedFrame], None]) -> None:
        try:
            import numpy as np

            stream = self._process.stdout
            assert stream is not None
            while line := stream.readline():
                header = json.loads(line)
                kind = header["kind"]
                if kind == "ready":
                    self._ready.set()
                elif kind == "frame":
                    width, height = header["size"]
                    frame_bytes = stream.read(width * height * 4)
                    if len(frame_bytes) != width * height * 4:
                        raise RuntimeError("The screen capture worker sent an incomplete frame.")
                    if not self._stopping.is_set():
                        offer(CapturedFrame(
                            header["session_id"], header["frame_id"],
                            datetime.fromisoformat(header["captured_at"]), header["received_at_s"],
                            np.frombuffer(frame_bytes, dtype=np.uint8).reshape(height, width, 4),
                        ))
                elif kind == "closed":
                    self._closed.set()
                    break
                elif kind == "error":
                    self._error = header["message"]
                    break
                else:
                    raise RuntimeError("The screen capture worker sent an invalid message.")
            if not (self.closed or self._error or self._stopping.is_set()):
                code = self._process.wait(timeout=2)
                self._error = f"Screen capture worker exited unexpectedly (0x{code & 0xFFFFFFFF:08X})."
        except Exception as error:
            if not self._stopping.is_set():
                self._error = str(error)
        finally:
            self._ready.set()
