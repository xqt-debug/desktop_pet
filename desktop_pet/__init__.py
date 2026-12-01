"""Public Python API for the Desktop Pet vision prototype."""

from desktop_pet.vision.capture import Window, get_window, list_windows
from desktop_pet.vision.models import install_model, installed_model
from desktop_pet.vision.ocr import OcrError, OcrObservation
from desktop_pet.vision.pipeline import WatchSettings, WindowClosedError, WindowObservation, WindowObserver
from desktop_pet.vision.vision import InferenceResult, VisionModel, VisionObservation, VisionSettings

__all__ = [
    "InferenceResult",
    "OcrError",
    "OcrObservation",
    "VisionModel",
    "VisionObservation",
    "VisionSettings",
    "WatchSettings",
    "Window",
    "WindowClosedError",
    "WindowObservation",
    "WindowObserver",
    "get_window",
    "install_model",
    "installed_model",
    "list_windows",
]
