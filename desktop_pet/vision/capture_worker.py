from __future__ import annotations

import json
import os
import sys
from threading import Condition, Thread
from typing import BinaryIO

from .capture import CapturedFrame, Window, _NativeCaptureSession


def _send_header(stream: BinaryIO, kind: str, **fields: object) -> None:
    stream.write(json.dumps({"kind": kind, **fields}).encode("utf-8") + b"\n")


def _run(target: Window | None, session_id: int, max_fps: float) -> None:
    changed = Condition()
    latest: CapturedFrame | None = None
    stopping = False

    def wait_for_parent() -> None:
        nonlocal stopping
        os.read(sys.stdin.fileno(), 1)
        with changed:
            stopping = True
            changed.notify()

    def offer(frame: CapturedFrame) -> None:
        nonlocal latest
        with changed:
            latest = frame
            changed.notify()

    capture = _NativeCaptureSession(target, session_id, offer, max_fps=max_fps)
    stream = sys.stdout.buffer
    try:
        Thread(target=wait_for_parent, name="capture-parent-monitor", daemon=True).start()
        _send_header(stream, "ready")
        stream.flush()
        while True:
            frame = None
            with changed:
                changed.wait_for(lambda: stopping or latest is not None, timeout=0.1)
                if stopping:
                    break
                frame, latest = latest, None
            capture.check_running()
            if capture.closed:
                break
            if frame is None:
                continue
            height, width, _ = frame.bgra.shape
            _send_header(
                stream, "frame",
                session_id=frame.session_id, frame_id=frame.frame_id,
                captured_at=frame.captured_at.isoformat(), received_at_s=frame.received_at_s,
                size=(width, height),
            )
            stream.write(memoryview(frame.bgra).cast("B"))
            stream.flush()
    finally:
        capture.stop()
    _send_header(stream, "closed")
    stream.flush()


def main() -> int:
    session_id, max_fps, *window_args = sys.argv[1:]
    target = Window(*map(int, window_args), title="") if window_args else None
    try:
        _run(target, int(session_id), float(max_fps))
    except BrokenPipeError:
        return 0
    except Exception as error:
        try:
            _send_header(sys.stdout.buffer, "error", message=str(error))
            sys.stdout.buffer.flush()
        except BrokenPipeError:
            pass
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
