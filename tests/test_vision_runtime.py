import sys
import unittest
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock, patch

from desktop_pet import VisionSettings, WatchSettings, WindowClosedError, WindowObserver
from desktop_pet.vision.capture import CaptureSession, CapturedFrame, Window, _NativeCaptureSession
from desktop_pet.vision.cli import main
from desktop_pet.vision.models import MODEL_FILES, MODEL_REVISION, install_model, installed_model, model_home
from desktop_pet.vision.pipeline import WatchPipeline
from desktop_pet.vision.vision import InferenceResult, VisionObservation, parse_observation


class OnePixelBgra(bytearray):
    shape = (1, 1, 4)


def frame(session_id: int, frame_id: int, age_s: float = 0) -> CapturedFrame:
    return CapturedFrame(
        session_id, frame_id, datetime.now(timezone.utc), monotonic() - age_s,
        OnePixelBgra([5, 10, 15, 255]),
    )


class VisionRuntimeTests(unittest.TestCase):
    def test_dotenv_settings_respect_process_and_explicit_overrides(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cache = (root / "model cache").as_posix()
            (root / ".env").write_text(
                f'DESKTOP_PET_MODEL_HOME="{cache}"\n'
                "DESKTOP_PET_DEVICE=cpu\n"
                "DESKTOP_PET_FOCUS=image\n"
                "DESKTOP_PET_LONG_EDGE_PX=768\n"
                "DESKTOP_PET_MAX_FRAME_AGE_S=30\n"
                "DESKTOP_PET_DETECT_CHANGES=false\n"
                "DESKTOP_PET_OCR_MAX_FPS=0.25\n",
                encoding="utf-8-sig",
            )
            with (
                patch("desktop_pet.vision.config.Path.cwd", return_value=root),
                patch.dict("os.environ", {"DESKTOP_PET_LONG_EDGE_PX": "640"}, clear=True),
                patch("desktop_pet.vision.cli.VisionModel") as model,
                patch("desktop_pet.vision.cli.watch") as watch,
            ):
                self.assertEqual(model_home(), root / "model cache")
                self.assertEqual(VisionSettings().device, "cpu")
                self.assertEqual(VisionSettings().focus, "image")
                self.assertEqual(VisionSettings().long_edge_px, 640)
                self.assertEqual(VisionSettings(long_edge_px=896).long_edge_px, 896)
                self.assertFalse(WatchSettings().detect_changes)
                self.assertEqual(
                    main([
                        "vision", "watch", "--long-edge", "960", "--focus", "screen",
                        "--change-detection", "--ocr",
                    ]),
                    0,
                )
                self.assertEqual(model.call_args.args[0].long_edge_px, 960)
                self.assertEqual(model.call_args.args[0].focus, "screen")
                self.assertTrue(watch.call_args.args[2].detect_changes)
                self.assertEqual(watch.call_args.args[2].max_frame_age_s, 30)
                self.assertTrue(watch.call_args.args[2].ocr_enabled)
                self.assertEqual(watch.call_args.args[2].ocr_max_fps, 0.25)

    def test_uses_first_complete_caption_and_infers_scene(self) -> None:
        observation = parse_observation(
            "The chat interface contains a Python code example. It also includes a",
            truncated=True,
        )
        self.assertEqual(
            observation,
            VisionObservation(
                "ok", "other", "The chat interface contains a Python code example.", (), None
            ),
        )
        self.assertEqual(parse_observation("A code editor displays app.py.").scene, "coding")

    def test_discards_repetitive_or_cut_off_model_output(self) -> None:
        for caption in ('"coder_1_1_1_1_1_1_', '"path" "path" "path" "path"', "An editor with a"):
            with self.subTest(caption=caption):
                observation = parse_observation(caption, truncated=True)
                self.assertEqual(observation.status, "partial")
                self.assertEqual(observation.description, "")
                self.assertEqual(observation.scene, "unknown")
        self.assertIsNone(parse_observation(" "))

    def test_ignores_old_session_and_overwrites_backlog(self) -> None:
        inference_started = Event()
        inference_finished = Event()

        def infer(image):
            self.assertEqual(image.getpixel((0, 0)), (15, 10, 5))
            inference_started.set()
            if not inference_finished.wait(timeout=2):
                raise RuntimeError("Timed out waiting for the test to resume inference")
            return InferenceResult(VisionObservation("ok", "web", "A page", (), None), 1, 1, 5, 1)

        pipeline = WatchPipeline(
            SimpleNamespace(infer=infer), WatchSettings(max_inferences_fps=20, detect_changes=False)
        )
        pipeline.start()
        try:
            old_session = pipeline.open_session()
            pipeline.offer(frame(old_session, 1))
            self.assertTrue(inference_started.wait(timeout=2))
            pipeline.close_session()
            new_session = pipeline.open_session()
            pipeline.offer(frame(new_session, 2))
            pipeline.offer(frame(new_session, 3))
            pipeline.offer(frame(old_session, 4))
            inference_finished.set()

            target = Window(1, 2, 3, "Example")
            result = None
            deadline_s = monotonic() + 2
            while result is None and monotonic() < deadline_s:
                result = pipeline.poll(target)
                sleep(0.01)

            self.assertIsNotNone(result)
            self.assertEqual((result.session_id, result.frame_id), (new_session, 3))
            self.assertEqual(result.as_dict()["scene"], "web")
            pipeline.offer(frame(new_session, 5, age_s=5))
            deadline_s = monotonic() + 2
            counts = pipeline.summary(1)["counts"]
            while counts.get("expired_frames", 0) == 0 and monotonic() < deadline_s:
                sleep(0.01)
                counts = pipeline.summary(1)["counts"]

            self.assertIsNone(pipeline.poll(target))
            self.assertEqual(counts["frames_overwritten"], 1)
            self.assertEqual(counts["expired_frames"], 1)
        finally:
            inference_finished.set()
            pipeline.close_session()
            pipeline.finish()

    def test_public_observer_pause_resume_and_window_close(self) -> None:
        target = Window(1, 2, 3, "Example")
        model = SimpleNamespace(infer=lambda _: InferenceResult(
            VisionObservation("ok", "web", "A page", (), None), 1, 1, 5, 1
        ))
        handles = []

        def capture(window, session_id, offer, *, max_fps):
            self.assertEqual(window, target)
            handle = Mock(closed=False)
            handles.append(handle)
            offer(frame(session_id, 1))
            return handle

        observer = WindowObserver(target, model)
        with (
            patch("desktop_pet.vision.pipeline.CaptureSession", side_effect=capture),
            patch("desktop_pet.vision.pipeline.current_target", return_value=target) as find_target,
            patch("desktop_pet.vision.pipeline.is_minimized", return_value=False),
            observer,
        ):
            first = observer.read(timeout_s=2)
            self.assertIsNotNone(first)
            observer.pause()
            self.assertIsNone(observer.read(timeout_s=2))
            handles[0].stop.assert_called_once()
            observer.resume()
            second = observer.read(timeout_s=2)
            self.assertIsNotNone(second)
            self.assertGreater(second.session_id, first.session_id)
            find_target.return_value = None
            with self.assertRaises(WindowClosedError):
                observer.read()
        handles[1].stop.assert_called_once()
        self.assertEqual(observer.stats()["counts"]["published_ok"], 2)

    def test_observer_without_target_captures_primary_display(self) -> None:
        model = SimpleNamespace(infer=lambda _: InferenceResult(
            VisionObservation("ok", "other", "A desktop", (), None), 1, 1, 5, 1
        ))
        monitors = Mock()
        monitors.EnumDisplayMonitors.return_value = [(101, None, None), (202, None, None)]
        monitors.GetMonitorInfo.side_effect = lambda handle: {"Flags": int(handle == 202)}
        backend = Mock()
        control = Mock()
        control.is_finished.return_value = False
        callbacks = {}

        def register(callback):
            callbacks[callback.__name__] = callback

        def start():
            buffer = Mock()
            buffer.copy.return_value = OnePixelBgra([5, 10, 15, 255])
            callbacks["on_frame_arrived"](SimpleNamespace(frame_buffer=buffer), None)
            return control

        backend.event.side_effect = register
        backend.start_free_threaded.side_effect = start
        windows_capture = Mock(return_value=backend)
        with (
            patch.dict(sys.modules, {
                "win32api": monitors,
                "win32con": SimpleNamespace(MONITORINFOF_PRIMARY=1),
                "windows_capture": SimpleNamespace(WindowsCapture=windows_capture),
            }),
            patch("desktop_pet.vision.capture._require_windows"),
            patch("desktop_pet.vision.pipeline.CaptureSession", _NativeCaptureSession),
            patch("desktop_pet.vision.pipeline.current_target") as check_window,
            WindowObserver(model=model) as observer,
        ):
            result = observer.read(timeout_s=2)
            self.assertIsNotNone(result)
            self.assertIsNone(result.window)
            self.assertIsNone(result.as_dict()["window"])

        windows_capture.assert_called_once_with(monitor_index=2, cursor_capture=False)
        check_window.assert_not_called()
        control.stop.assert_called_once()

    def test_native_worker_crash_is_reported_as_python_error(self) -> None:
        process = Mock(stdin=BytesIO(), stdout=BytesIO())
        process.wait.return_value = -1073741819
        with (
            patch("desktop_pet.vision.capture._require_windows"),
            patch("desktop_pet.vision.capture.subprocess.CREATE_NO_WINDOW", 0, create=True),
            patch("desktop_pet.vision.capture.subprocess.Popen", return_value=process),
        ):
            with self.assertRaisesRegex(RuntimeError, r"0xC0000005"):
                CaptureSession(None, 1, Mock())
        self.assertTrue(process.stdin.closed)
        self.assertTrue(process.stdout.closed)

    def test_interrupted_install_keeps_the_previous_local_record(self) -> None:
        with TemporaryDirectory() as directory:
            snapshot = Path(directory) / "hub" / "snapshots" / MODEL_REVISION
            snapshot.mkdir(parents=True)
            for name in MODEL_FILES:
                (snapshot / name).write_bytes(b"fixture")
            download = Mock(return_value=str(snapshot))

            with patch.dict("os.environ", {"DESKTOP_PET_MODEL_HOME": directory}), patch.dict(
                sys.modules, {"huggingface_hub": SimpleNamespace(snapshot_download=download)}
            ):
                self.assertEqual(install_model(), snapshot.resolve())
                self.assertEqual(download.call_args.kwargs["revision"], MODEL_REVISION)
                download.side_effect = OSError("Temporary connection failure")
                with self.assertRaises(OSError):
                    install_model()
                self.assertEqual(installed_model(), (snapshot.resolve(), MODEL_REVISION))

    def test_read_pairs_same_frame_and_discards_paused_result(self) -> None:
        vision_finished = Event()
        ocr_started = Event()
        allow_ocr_to_finish = Event()

        def infer(image):
            number = image.getpixel((0, 0))[0]
            vision_finished.set()
            return InferenceResult(
                VisionObservation("ok", "other", f"Frame {number}", (), None), 1, 1, 5, 1
            )

        def capture(_, session_id, offer, *, max_fps):
            captured = frame(session_id, session_id)
            captured.bgra[2] = session_id
            offer(captured)
            return Mock(closed=False)

        def recognize(bgra):
            ocr_started.set()
            if not allow_ocr_to_finish.wait(timeout=4):
                raise RuntimeError("The test did not release OCR.")
            return f"Text on frame {bgra[2]}"

        observer = WindowObserver(
            model=SimpleNamespace(infer=infer), settings=WatchSettings(ocr_enabled=True)
        )
        with (
            patch("desktop_pet.vision.pipeline.CaptureSession", side_effect=capture),
            patch("desktop_pet.vision.pipeline.ScreenOcr", return_value=SimpleNamespace(recognize=recognize)),
            observer,
        ):
            try:
                self.assertTrue(ocr_started.wait(timeout=2))
                self.assertTrue(vision_finished.wait(timeout=2))
                self.assertIsNone(observer.read())
                self.assertIsNone(observer.read_ocr())
                observer.pause()
                observer.resume()
                allow_ocr_to_finish.set()
                ocr = observer.read_ocr(timeout_s=2)
                self.assertIsNotNone(ocr)
                self.assertEqual((ocr.session_id, ocr.frame_id), (2, 2))
                self.assertEqual(ocr.as_dict()["kind"], "ocr")
                self.assertEqual(ocr.text, "Text on frame 2")
                result = observer.read(timeout_s=2)
                self.assertIsNotNone(result)
                self.assertEqual(result.observation.description, "Frame 2")
                self.assertEqual((result.session_id, result.frame_id), (2, 2))
                self.assertEqual((result.ocr.session_id, result.ocr.frame_id), (2, 2))
                self.assertEqual(result.captured_at, result.ocr.captured_at)
                self.assertEqual(result.as_dict()["ocr"]["text"], "Text on frame 2")
            finally:
                allow_ocr_to_finish.set()

    def test_windows_symlink_failure_retries_with_same_cache_and_one_worker(self) -> None:
        with TemporaryDirectory() as directory:
            snapshot = Path(directory) / "hub" / "snapshots" / MODEL_REVISION
            snapshot.mkdir(parents=True)
            for name in MODEL_FILES:
                (snapshot / name).write_bytes(b"fixture")
            failure = OSError("Symbolic link privilege is not held")
            failure.winerror = 1314
            download = Mock(side_effect=[failure, str(snapshot)])

            with patch.dict("os.environ", {"DESKTOP_PET_MODEL_HOME": directory}), patch.dict(
                sys.modules, {"huggingface_hub": SimpleNamespace(snapshot_download=download)}
            ):
                self.assertEqual(install_model(), snapshot.resolve())
                self.assertEqual(installed_model(), (snapshot.resolve(), MODEL_REVISION))

            first, retry = download.call_args_list
            self.assertEqual(retry.args, first.args)
            self.assertEqual(retry.kwargs, {**first.kwargs, "max_workers": 1})


if __name__ == "__main__":
    unittest.main()
