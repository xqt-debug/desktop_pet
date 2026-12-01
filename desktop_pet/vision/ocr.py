from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .capture import Window

if TYPE_CHECKING:
    from numpy.typing import NDArray


class OcrError(RuntimeError):
    """The OCR worker could not produce results."""


@dataclass(frozen=True)
class OcrObservation:
    session_id: int
    frame_id: int
    captured_at: str
    window: Window | None
    text: str
    latency_ms: dict[str, float]

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "kind": "ocr",
            "session_id": self.session_id,
            "frame_id": self.frame_id,
            "captured_at": self.captured_at,
            "window": self.window.as_dict() if self.window is not None else None,
            "text": self.text,
            "latency_ms": self.latency_ms.copy(),
        }


class ScreenOcr:
    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR

        # Keep detector input close to native pixels through 1080p and bound larger frames.
        self._engine = RapidOCR(
            max_side_len=2048,
            det_limit_type="max",
            det_limit_side_len=2048,
            intra_op_num_threads=1,
            inter_op_num_threads=1,
        )

    def recognize(self, bgra: NDArray) -> str:
        bgr = bgra[:, :, :3].copy()
        lines, _ = self._engine(bgr, use_cls=False)
        if lines is None:
            return ""
        return "\n".join(text for _, text, _ in lines)
