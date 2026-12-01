import argparse
import json
import platform
import sys
from dataclasses import asdict, fields
from importlib.metadata import PackageNotFoundError, version
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import TypeVar

from .capture import get_window, list_windows
from .metrics import LatencyHistogram, ResourceSampler
from .models import MODEL_REVISION, install_model, installed_model
from .pipeline import WatchSettings, watch
from .vision import VisionModel, VisionSettings


_Settings = TypeVar("_Settings", VisionSettings, WatchSettings)


def _hwnd(value: str) -> int:
    try:
        handle = int(value, 16 if value.lower().startswith("0x") else 10)
        if 0 < handle <= sys.maxsize:
            return handle
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Expected a positive decimal or 0x-prefixed window handle.")


def _integer_at_least_one(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected an integer of at least 1.")
    return number


def _nonnegative(value: str) -> float:
    number = float(value)
    if not isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("Expected a finite nonnegative number.")
    return number


def _positive(value: str) -> float:
    number = _nonnegative(value)
    if number == 0:
        raise argparse.ArgumentTypeError("Expected a number greater than zero.")
    return number


def _inference_rate(value: str) -> float:
    rate = _positive(value)
    if not 0.1 <= rate <= 60:
        raise argparse.ArgumentTypeError("Expected an inference rate between 0.1 and 60 FPS.")
    return rate


def _vision_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=["cuda", "cpu"], default=argparse.SUPPRESS)
    parser.add_argument("--dtype", choices=["bf16", "fp16"], default=argparse.SUPPRESS)
    parser.add_argument(
        "--long-edge", dest="long_edge_px", type=_integer_at_least_one, default=argparse.SUPPRESS
    )
    parser.add_argument("--max-new-tokens", type=_integer_at_least_one, default=argparse.SUPPRESS)
    parser.add_argument(
        "--focus", choices=["screen", "image"], default=argparse.SUPPRESS,
        help="Describe the interface or the main picture in it.",
    )


def _settings_from_args(settings_type: type[_Settings], args: argparse.Namespace) -> _Settings:
    options = vars(args)
    overrides = {item.name: options[item.name] for item in fields(settings_type) if item.name in options}
    return settings_type(**overrides)


def _doctor(_: argparse.Namespace) -> int:
    report: dict[str, object] = {
        "windows": platform.platform(),
        "python": platform.python_version(),
        "pinned_model_revision": MODEL_REVISION,
    }
    for package in ("torch", "torchvision", "transformers", "windows-capture", "pywin32"):
        try:
            report[package] = version(package)
        except PackageNotFoundError:
            report[package] = None
    try:
        import torch

        report["torch_cuda_build"] = torch.version.cuda
        report["cuda_available"] = torch.cuda.is_available()
        if report["cuda_available"]:
            report["cuda_device"] = torch.cuda.get_device_name(0)
    except (ImportError, OSError, RuntimeError) as error:
        report["cuda_available"] = False
        report["cuda_error"] = str(error)
    try:
        snapshot, revision = installed_model()
        report["local_model"] = {"path": str(snapshot), "revision": revision}
    except RuntimeError as error:
        report["local_model"] = None
        report["model_error"] = str(error)
    print(json.dumps(report, indent=2))
    return 0


def _install(_: argparse.Namespace) -> int:
    path = install_model()
    print(f"Installed {MODEL_REVISION} at {path}")
    return 0


def _windows_list(_: argparse.Namespace) -> int:
    for window in list_windows():
        print(json.dumps(window.as_dict()))
    return 0


def _watch(args: argparse.Namespace) -> int:
    target = None
    if args.hwnd is not None:
        target = get_window(args.hwnd)
        if target is None:
            raise RuntimeError("The selected top-level window is unavailable. Run windows list.")
    settings = _settings_from_args(WatchSettings, args)
    print("Loading the local vision model.", file=sys.stderr)
    watch(target, VisionModel(_settings_from_args(VisionSettings, args)), settings)
    return 0


def _bench(args: argparse.Namespace) -> int:
    from PIL import Image

    with Image.open(args.image) as original:
        image = original.convert("RGB")
    model = VisionModel(_settings_from_args(VisionSettings, args))
    resources = ResourceSampler(gpu=model.settings.device == "cuda", gpu_uuid=model.gpu_uuid())
    preprocess = LatencyHistogram()
    inference = LatencyHistogram()
    total = LatencyHistogram()
    completed = 0
    image_tiles = 0
    generated_tokens = 0
    try:
        resources.sample()
        for _ in range(args.warmup):
            model.infer(image)
        for _ in range(args.runs):
            began_s = monotonic()
            result = model.infer(image)
            total.add((monotonic() - began_s) * 1000)
            preprocess.add(result.preprocess_ms)
            inference.add(result.inference_ms)
            completed += result.observation is not None and result.observation.status == "ok"
            image_tiles = result.image_tiles
            generated_tokens += result.generated_tokens
            resources.sample()
        print(json.dumps({
            "model_revision": model.revision,
            "settings": asdict(model.settings),
            "compute_dtype": model.compute_dtype,
            "input_size_px": image.size,
            "runs": args.runs,
            "structured_results": completed,
            "image_tiles": image_tiles,
            "mean_generated_tokens": round(generated_tokens / args.runs, 1),
            "preprocess_latency": preprocess.summary(),
            "inference_latency": inference.summary(),
            "total_latency": total.summary(),
            "resources": {**resources.summary(), **model.cuda_peaks()},
        }, indent=2))
    finally:
        resources.close()
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="desktop_pet", description="Desktop Pet v0.1 vision prototype")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Inspect dependencies and local model status").set_defaults(handler=_doctor)

    models = commands.add_parser("models", help="Manage local vision model weights")
    model_commands = models.add_subparsers(dest="model_command", required=True)
    model_commands.add_parser("install", help="Download and register the pinned model").set_defaults(handler=_install)

    windows = commands.add_parser("windows", help="Select a Windows capture target")
    window_commands = windows.add_subparsers(dest="window_command", required=True)
    window_commands.add_parser("list", help="List visible top-level windows").set_defaults(handler=_windows_list)

    vision = commands.add_parser("vision", help="Run local visual inference")
    vision_commands = vision.add_subparsers(dest="vision_command", required=True)
    watch_parser = vision_commands.add_parser("watch", help="Observe a window or the primary display")
    _vision_options(watch_parser)
    watch_parser.add_argument("--hwnd", type=_hwnd, help="Window handle. Defaults to the primary display.")
    watch_parser.add_argument("--duration", dest="duration_s", metavar="SECONDS", type=_positive)
    watch_parser.add_argument(
        "--max-fps", dest="max_inferences_fps", type=_inference_rate, default=argparse.SUPPRESS
    )
    watch_parser.add_argument("--change-threshold", type=_nonnegative, default=argparse.SUPPRESS)
    watch_parser.add_argument(
        "--max-frame-age",
        dest="max_frame_age_s",
        metavar="SECONDS",
        type=_positive,
        default=argparse.SUPPRESS,
    )
    watch_parser.add_argument(
        "--change-detection",
        dest="detect_changes",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
    )
    watch_parser.add_argument(
        "--ocr", dest="ocr_enabled", action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS, help="Run local text recognition alongside vision.",
    )
    watch_parser.add_argument(
        "--ocr-max-fps", type=_inference_rate, default=argparse.SUPPRESS,
        help="Limit OCR scans per second.",
    )
    watch_parser.add_argument(
        "--ocr-max-frame-age", dest="ocr_max_frame_age_s", metavar="SECONDS",
        type=_positive, default=argparse.SUPPRESS,
    )
    watch_parser.set_defaults(handler=_watch)

    bench_parser = vision_commands.add_parser("bench", help="Measure local single-image inference")
    _vision_options(bench_parser)
    bench_parser.add_argument("--image", required=True, type=Path)
    bench_parser.add_argument("--runs", type=_integer_at_least_one, default=10)
    bench_parser.add_argument("--warmup", type=_integer_at_least_one, default=2)
    bench_parser.set_defaults(handler=_bench)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.handler(args)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
