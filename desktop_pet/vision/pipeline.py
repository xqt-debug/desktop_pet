from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from math import isfinite
from threading import Condition, Thread
from time import monotonic, sleep
from types import TracebackType
from typing import NoReturn

from .capture import CaptureSession, CapturedFrame, Window, current_target, is_minimized
from .config import as_bool, setting
from .metrics import LatencyHistogram, ResourceSampler
from .vision import InferenceResult, VisionModel, VisionObservation


@dataclass(frozen=True)
class WatchSettings:
    max_inferences_fps: float = field(
        default_factory=lambda: setting("DESKTOP_PET_MAX_INFERENCES_FPS", 2.0, float)
    )
    change_threshold: float = field(
        default_factory=lambda: setting("DESKTOP_PET_CHANGE_THRESHOLD", 1.0, float)
    )
    max_frame_age_s: float = field(
        default_factory=lambda: setting("DESKTOP_PET_MAX_FRAME_AGE_S", 2.0, float)
    )
    duration_s: float | None = None
    detect_changes: bool = field(
        default_factory=lambda: setting("DESKTOP_PET_DETECT_CHANGES", True, as_bool)
    )

    def __post_init__(self) -> None:
        if not 0.1 <= self.max_inferences_fps <= 60:
            raise ValueError("max_inferences_fps (DESKTOP_PET_MAX_INFERENCES_FPS) must be between 0.1 and 60.")
        if not isfinite(self.change_threshold) or self.change_threshold < 0:
            raise ValueError("change_threshold (DESKTOP_PET_CHANGE_THRESHOLD) must be finite and nonnegative.")
        if not isfinite(self.max_frame_age_s) or self.max_frame_age_s <= 0:
            raise ValueError("max_frame_age_s (DESKTOP_PET_MAX_FRAME_AGE_S) must be finite and positive.")


@dataclass(frozen=True)
class WindowObservation:
    session_id: int
    frame_id: int
    captured_at: str
    window: Window | None
    observation: VisionObservation
    latency_ms: dict[str, float]

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "session_id": self.session_id,
            "frame_id": self.frame_id,
            "captured_at": self.captured_at,
            "window": self.window.as_dict() if self.window is not None else None,
            **asdict(self.observation),
            "latency_ms": self.latency_ms.copy(),
        }


@dataclass(frozen=True)
class FrameResult:
    session_id: int
    frame_id: int
    captured_at: str
    received_at_s: float
    queue_ms: float
    result: InferenceResult


class WatchPipeline:
    def __init__(self, model: VisionModel, settings: WatchSettings) -> None:
        self.model = model
        self.settings = settings
        self._changed = Condition()
        self._session_id = 0
        self._active = False
        self._stopping = False
        self._frame: CapturedFrame | None = None
        self._result: FrameResult | None = None
        self._counts: Counter[str] = Counter()
        self._ages = LatencyHistogram()
        self._last_frame_at_s = 0.0
        self._error: str | None = None
        self._worker = Thread(target=self._infer, name="vision-inference")

    def start(self) -> None:
        self._worker.start()

    def open_session(self) -> int:
        with self._changed:
            self._session_id += 1
            self._active = True
            self._last_frame_at_s = monotonic()
            return self._session_id

    def close_session(self) -> None:
        with self._changed:
            self._active = False
            self._frame = None
            self._result = None
            self._changed.notify_all()

    def finish(self) -> None:
        with self._changed:
            self._stopping = True
            self._changed.notify_all()
        self._worker.join()

    def offer(self, frame: CapturedFrame) -> None:
        with self._changed:
            if not self._active or frame.session_id != self._session_id:
                return
            self._counts["captured_frames"] += 1
            self._counts["frames_overwritten"] += self._frame is not None
            self._last_frame_at_s = frame.received_at_s
            self._frame = frame
            self._changed.notify()

    def poll(self, target: Window | None) -> WindowObservation | None:
        with self._changed:
            error = self._error
            result = self._result
            self._result = None
            if error is not None:
                raise RuntimeError(error)
            if not self._active or result is None or result.session_id != self._session_id:
                return None
            age_s = monotonic() - result.received_at_s
            self._ages.add(age_s * 1000)
            if age_s > self.settings.max_frame_age_s:
                self._counts["expired_results"] += 1
                return None
            observation = result.result.observation
            assert observation is not None
            self._counts[f"published_{observation.status}"] += 1
        return WindowObservation(
            result.session_id,
            result.frame_id,
            result.captured_at,
            target,
            observation,
            {
                "queue": round(result.queue_ms, 1),
                "preprocess": round(result.result.preprocess_ms, 1),
                "inference": round(result.result.inference_ms, 1),
                "end_to_end": round(age_s * 1000, 1),
            },
        )

    def no_frames_for(self, seconds: float) -> bool:
        with self._changed:
            return monotonic() - self._last_frame_at_s >= seconds

    def summary(self, elapsed_s: float) -> dict[str, object]:
        with self._changed:
            return {
                "elapsed_s": round(elapsed_s, 3),
                "capture_fps": round(self._counts["captured_frames"] / elapsed_s, 2),
                "semantic_fps": round(self._counts["published_ok"] / elapsed_s, 2),
                "end_to_end_latency": self._ages.summary(),
                "counts": dict(self._counts),
            }

    def _take_frame(self, not_before_s: float, session_id: int) -> CapturedFrame | None:
        with self._changed:
            while not self._stopping:
                if self._frame is None:
                    self._changed.wait()
                    continue
                wait_s = not_before_s - monotonic()
                if self._frame.session_id == session_id and wait_s > 0:
                    self._changed.wait(timeout=wait_s)
                    continue
                frame, self._frame = self._frame, None
                return frame
            return None

    def _count(self, name: str) -> None:
        with self._changed:
            self._counts[name] += 1

    def _infer(self) -> None:
        from PIL import Image, ImageChops

        session_id = 0
        consecutive_errors = 0
        not_before_s = 0.0
        baseline = None
        while True:
            # Release full-size buffers before blocking for the next frame.
            frame = image = rgb = None
            frame = self._take_frame(not_before_s, session_id)
            if frame is None:
                return
            if frame.session_id != session_id:
                session_id = frame.session_id
                consecutive_errors = 0
                baseline = None
            began_s = monotonic()
            if began_s - frame.received_at_s > self.settings.max_frame_age_s:
                self._count("expired_frames")
                continue
            try:
                height, width, _ = frame.bgra.shape
                image = Image.frombuffer(
                    "RGBA", (width, height), frame.bgra, "raw", "BGRA", 0, 1
                )
                thumbnail = None
                if self.settings.detect_changes:
                    thumbnail = image.convert("L").resize((64, 36), Image.Resampling.BILINEAR)
                    if baseline is not None:
                        difference = ImageChops.difference(baseline, thumbnail)
                        histogram = difference.histogram()
                        mean = sum(value * count for value, count in enumerate(histogram)) / (64 * 36)
                        if mean <= self.settings.change_threshold:
                            self._count("unchanged_frames")
                            continue
                rgb = image.convert("RGB")
                prepared_s = monotonic()
                with self._changed:
                    if not self._active or frame.session_id != self._session_id:
                        continue
                    if prepared_s - frame.received_at_s > self.settings.max_frame_age_s:
                        self._counts["expired_frames"] += 1
                        continue
                    self._counts["inference_attempts"] += 1
                not_before_s = prepared_s + 1 / self.settings.max_inferences_fps
                output = self.model.infer(rgb)
            except Exception as error:
                self._count("inference_errors")
                consecutive_errors += 1
                if consecutive_errors >= 3:
                    with self._changed:
                        if self._active and frame.session_id == self._session_id:
                            self._error = f"Three consecutive inference failures ({type(error).__name__})."
                            return
                continue
            consecutive_errors = 0
            output = InferenceResult(
                output.observation, output.preprocess_ms + (prepared_s - began_s) * 1000,
                output.inference_ms, output.generated_tokens, output.image_tiles,
            )
            if output.observation is None:
                self._count("empty_outputs")
                continue
            if output.observation.status == "partial":
                self._count("invalid_outputs")
            completed_s = monotonic()
            with self._changed:
                if not self._active or frame.session_id != self._session_id:
                    continue
                age_s = completed_s - frame.received_at_s
                if age_s > self.settings.max_frame_age_s:
                    self._ages.add(age_s * 1000)
                    self._counts["expired_results"] += 1
                    continue
                if output.observation.status == "ok":
                    baseline = thumbnail
                if self._result is not None:
                    self._ages.add((completed_s - self._result.received_at_s) * 1000)
                    self._counts["results_overwritten"] += 1
                self._result = FrameResult(
                    frame.session_id, frame.frame_id, frame.captured_at.isoformat(),
                    frame.received_at_s, (began_s - frame.received_at_s) * 1000, output,
                )


class WindowClosedError(RuntimeError):
    """The selected window is gone and must be selected again."""


class WindowObserver:
    """Observe a window or the primary display. Use control methods from the same thread."""

    def __init__(
        self,
        target: Window | None = None,
        model: VisionModel | None = None,
        settings: WatchSettings | None = None,
    ) -> None:
        if model is None:
            raise TypeError("WindowObserver requires a model.")
        self._target = target
        self._pipeline = WatchPipeline(model, settings if settings is not None else WatchSettings())
        self._capture: CaptureSession | None = None
        self._started_s: float | None = None
        self._closed_s: float | None = None
        self._paused = False
        self._minimized = False

    def start(self) -> WindowObserver:
        if self._closed_s is not None:
            raise RuntimeError("The observer is closed. Create a new observer.")
        if self._started_s is None:
            self._pipeline.start()
            self._started_s = monotonic()
            try:
                self._refresh_capture()
            except BaseException:
                self.close()
                raise
        return self

    def __enter__(self) -> WindowObserver:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def pause(self) -> None:
        self._require_started()
        self._paused = True
        self._stop_capture()

    def resume(self) -> None:
        self._require_started()
        self._paused = False
        self._refresh_capture()

    def read(self, timeout_s: float = 0.0) -> WindowObservation | None:
        """Return the next fresh observation, or None when paused or timed out."""
        self._require_started()
        if not isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("timeout_s must be finite and nonnegative.")
        deadline_s = monotonic() + timeout_s
        while True:
            target = self._refresh_capture()
            if self._paused:
                return None
            if self._capture is not None:
                result = self._pipeline.poll(target)
                if result is not None:
                    return result
            remaining_s = deadline_s - monotonic()
            if remaining_s <= 0:
                return None
            sleep(min(0.03, remaining_s))

    def stats(self) -> dict[str, object]:
        if self._started_s is None:
            raise RuntimeError("Start the observer before reading statistics.")
        end_s = self._closed_s if self._closed_s is not None else monotonic()
        return self._pipeline.summary(max(end_s - self._started_s, 0.001))

    def close(self) -> None:
        if self._closed_s is not None:
            return
        self._closed_s = monotonic()
        if self._started_s is not None:
            try:
                self._stop_capture()
            finally:
                self._pipeline.finish()

    def _require_started(self) -> None:
        if self._started_s is None or self._closed_s is not None:
            raise RuntimeError("Use the observer inside a with statement or call start() first.")

    def _stop_capture(self) -> None:
        self._pipeline.close_session()
        if self._capture is not None:
            capture, self._capture = self._capture, None
            capture.stop()

    def _refresh_capture(self) -> Window | None:
        target = None
        if self._target is not None:
            target = current_target(self._target)
            if target is None:
                self._window_closed()
            self._minimized = is_minimized(target.hwnd)
        if self._paused or self._minimized:
            if self._capture is not None:
                self._stop_capture()
            return target

        if self._capture is None:
            try:
                session_id = self._pipeline.open_session()
                self._capture = CaptureSession(target, session_id, self._pipeline.offer)
            except BaseException:
                self._pipeline.close_session()
                raise
        self._capture.check_running()
        if self._capture.closed:
            if target is None:
                self._stop_capture()
                raise RuntimeError("The primary display capture closed. Start a new observer.")
            self._window_closed()
        return target

    def _window_closed(self) -> NoReturn:
        self._stop_capture()
        raise WindowClosedError("The selected window closed. Select a window again.")


def watch(target: Window | None, model: VisionModel, settings: WatchSettings) -> None:
    import msvcrt

    observer = WindowObserver(target, model, settings)
    source = "the primary display" if target is None else "the selected window"
    resources = ResourceSampler(gpu=model.settings.device == "cuda", gpu_uuid=model.gpu_uuid())
    minimized = waiting_for_frames = False
    try:
        with observer:
            print(f"Observing {source}. Press P to pause or resume, Ctrl+C to exit.", file=sys.stderr)
            started_s = next_sample_s = monotonic()
            while True:
                now_s = monotonic()
                if settings.duration_s is not None and now_s - started_s >= settings.duration_s:
                    break
                if sys.stdin.isatty() and msvcrt.kbhit() and msvcrt.getwch().lower() == "p":
                    if observer._paused:
                        observer.resume()
                        print("Capture resuming.", file=sys.stderr)
                    else:
                        observer.pause()
                        print("Capture paused.", file=sys.stderr)
                result = observer.read()
                if result is not None:
                    print(json.dumps(result.as_dict()), flush=True)
                if observer._minimized != minimized:
                    minimized = observer._minimized
                    state = "minimized" if minimized else "restored"
                    print(f"Window {state}.", file=sys.stderr)
                if observer._capture is None:
                    waiting_for_frames = False
                else:
                    no_frames = observer._pipeline.no_frames_for(3.0)
                    if no_frames != waiting_for_frames:
                        status = (
                            f"No new frames from {source}." if no_frames else "Capture frames resumed."
                        )
                        print(status, file=sys.stderr)
                        waiting_for_frames = no_frames
                if now_s >= next_sample_s:
                    resources.sample()
                    next_sample_s = now_s + 0.5
                sleep(0.03)
    except WindowClosedError:
        print("The selected window closed. Run windows list to select another.", file=sys.stderr)
    finally:
        try:
            if observer._started_s is not None:
                resources.sample()
                report = {
                    "model_revision": model.revision,
                    "vision_settings": asdict(model.settings),
                    "compute_dtype": model.compute_dtype,
                    "watch_settings": asdict(settings),
                    **observer.stats(),
                    "resources": {**resources.summary(), **model.cuda_peaks()},
                }
                print(json.dumps(report), file=sys.stderr)
        finally:
            resources.close()
