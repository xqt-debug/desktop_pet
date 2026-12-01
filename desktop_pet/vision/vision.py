from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import groupby
from time import monotonic
from typing import TYPE_CHECKING, Literal, cast

from .config import setting
from .models import installed_model

if TYPE_CHECKING:
    from PIL import Image


PROMPTS = {
    "screen": "What is shown in this screenshot? Describe the visible interface in one short sentence.",
    "image": (
        "What is depicted in the main picture in this screenshot? "
        "Describe its main subject and setting in one short sentence."
    ),
}
SENTENCE_END = re.compile(r"""[.!?]["'”’]?(?=\s|$)""")
SCENE_CUES = (
    (
        "other",
        re.compile(r"\b(chat interface|chat window|chat app|chat application|chatbot|chatgpt|messaging app)\b"),
    ),
    ("coding", re.compile(r"\b(code editor|source code editor|ide|programming editor)\b")),
    ("terminal", re.compile(r"\b(terminal|command prompt|command line|powershell|shell prompt)\b")),
    ("web", re.compile(r"\b(web browser|browser window|web ?page|website)\b")),
    ("video", re.compile(r"\b(video player|video playback|playing a video)\b")),
    ("game", re.compile(r"\b(video game|game screen|gameplay|game interface)\b")),
)


@dataclass(frozen=True)
class VisionSettings:
    device: Literal["cuda", "cpu"] = field(default_factory=lambda: cast(
        Literal["cuda", "cpu"], setting("DESKTOP_PET_DEVICE", "cuda", str)
    ))
    dtype: Literal["bf16", "fp16"] = field(default_factory=lambda: cast(
        Literal["bf16", "fp16"], setting("DESKTOP_PET_DTYPE", "bf16", str)
    ))
    long_edge_px: int = field(default_factory=lambda: setting("DESKTOP_PET_LONG_EDGE_PX", 512, int))
    max_new_tokens: int = field(default_factory=lambda: setting("DESKTOP_PET_MAX_NEW_TOKENS", 40, int))
    focus: Literal["screen", "image"] = field(default_factory=lambda: cast(
        Literal["screen", "image"], setting("DESKTOP_PET_FOCUS", "screen", str)
    ))

    def __post_init__(self) -> None:
        if self.device not in ("cuda", "cpu"):
            raise ValueError("device (DESKTOP_PET_DEVICE) must be cuda or cpu.")
        if self.dtype not in ("bf16", "fp16"):
            raise ValueError("dtype (DESKTOP_PET_DTYPE) must be bf16 or fp16.")
        if self.long_edge_px < 1:
            raise ValueError("long_edge_px (DESKTOP_PET_LONG_EDGE_PX) must be at least 1.")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens (DESKTOP_PET_MAX_NEW_TOKENS) must be at least 1.")
        if self.focus not in PROMPTS:
            raise ValueError("focus (DESKTOP_PET_FOCUS) must be screen or image.")


@dataclass(frozen=True)
class VisionObservation:
    status: Literal["ok", "partial"]
    scene: str
    description: str
    observations: tuple[str, ...]
    uncertainty: str | None


@dataclass(frozen=True)
class InferenceResult:
    observation: VisionObservation | None
    preprocess_ms: float
    inference_ms: float
    generated_tokens: int
    image_tiles: int


def parse_observation(text: str, *, truncated: bool = False) -> VisionObservation | None:
    caption = " ".join(text.split())
    if not caption:
        return None
    sentence_end = SENTENCE_END.search(caption)
    if sentence_end is not None:
        caption = caption[:sentence_end.end()]

    words = re.findall(r"[a-z0-9]+", caption.casefold())
    repeated = any(sum(1 for _ in run) >= 4 for _, run in groupby(words))
    if (
        len(set(words)) < 3
        or repeated
        or len(caption) > 240
        or (truncated and sentence_end is None)
    ):
        return VisionObservation(
            "partial", "unknown", "", (), "Model output did not provide a usable description."
        )

    caption_lower = caption.casefold()
    scene = next(
        (scene for scene, pattern in SCENE_CUES if pattern.search(caption_lower)), "unknown"
    )
    uncertainty = "The description does not identify a scene." if scene == "unknown" else None
    return VisionObservation("ok", scene, caption, (), uncertainty)


class VisionModel:
    def __init__(self, settings: VisionSettings) -> None:
        snapshot, self.revision = installed_model()
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self._torch = torch
        self.settings = settings
        if settings.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and CUDA PyTorch build.")
            if settings.dtype == "bf16" and not torch.cuda.is_bf16_supported(
                including_emulation=False
            ):
                raise RuntimeError("CUDA BF16 is unavailable on this device. Try --dtype fp16.")
            self._dtype = torch.bfloat16 if settings.dtype == "bf16" else torch.float16
        else:
            self._dtype = torch.float32

        self._processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
        self._model = AutoModelForImageTextToText.from_pretrained(
            snapshot,
            local_files_only=True,
            use_safetensors=True,
            dtype=self._dtype,
            attn_implementation="sdpa",
        ).to(settings.device).eval()
        self._prompt = self._processor.apply_chat_template(
            [{
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": PROMPTS[settings.focus]}],
            }],
            add_generation_prompt=True,
            tokenize=False,
        )

    def infer(self, image: Image.Image) -> InferenceResult:
        started = monotonic()
        with self._torch.inference_mode():
            inputs = self._processor(
                text=self._prompt,
                images=[image],
                images_kwargs={"size": {"longest_edge": self.settings.long_edge_px}},
                return_tensors="pt",
            )
            image_tiles = inputs["pixel_values"].shape[1]
            inputs = inputs.to(device=self.settings.device, dtype=self._dtype)
            prepared = monotonic()
            tokens = self._model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.settings.max_new_tokens,
                repetition_penalty=1.10,
                no_repeat_ngram_size=4,
            )[0, inputs["input_ids"].shape[-1]:].cpu()
            inferred = monotonic()
            text = self._processor.decode(tokens, skip_special_tokens=True)
        return InferenceResult(
            parse_observation(text, truncated=len(tokens) >= self.settings.max_new_tokens),
            (prepared - started) * 1000, (inferred - prepared) * 1000,
            len(tokens), image_tiles,
        )

    def cuda_peaks(self) -> dict[str, int]:
        if self.settings.device == "cpu":
            return {}
        return {
            "torch_allocated_peak_bytes": self._torch.cuda.max_memory_allocated(),
            "torch_reserved_peak_bytes": self._torch.cuda.max_memory_reserved(),
        }

    @property
    def compute_dtype(self) -> str:
        return "float32" if self.settings.device == "cpu" else self.settings.dtype

    def gpu_uuid(self) -> str | None:
        if self.settings.device == "cpu":
            return None
        properties = self._torch.cuda.get_device_properties(0)
        uuid = str(getattr(properties, "uuid", ""))
        return uuid if uuid.startswith("GPU-") else None
