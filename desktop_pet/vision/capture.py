from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Event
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


class CaptureSession:
    def __init__(
        self, target: Window | None, session_id: int, offer: Callable[[CapturedFrame], None]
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

        @self._capture.event
        def on_frame_arrived(frame: Frame, _: InternalCaptureControl) -> None:
            nonlocal frame_id
            received_at_s = monotonic()
            captured_at = datetime.now(timezone.utc)
            if self._closed.is_set() or (target is not None and is_minimized(target.hwnd)):
                return
            frame_id += 1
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
