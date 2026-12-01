import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import setting_value

MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
MODEL_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
MODEL_FILES = (
    "added_tokens.json",
    "chat_template.json",
    "config.json",
    "generation_config.json",
    "merges.txt",
    "model.safetensors",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def model_home() -> Path:
    directory = setting_value("DESKTOP_PET_MODEL_HOME")
    if directory:
        return Path(directory).expanduser().resolve()
    local_app_data = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    return local_app_data / "DesktopPet" / "models"


def _check_files(snapshot: Path, files: tuple[str, ...]) -> None:
    missing = [
        name
        for name in files
        if not (snapshot / name).is_file() or (snapshot / name).stat().st_size == 0
    ]
    if missing:
        names = ", ".join(missing)
        raise RuntimeError(f"Local model files are incomplete ({names}). Run models install.")


def install_model() -> Path:
    from huggingface_hub import snapshot_download

    home = model_home()
    home.mkdir(parents=True, exist_ok=True)
    download_options = {
        "revision": MODEL_REVISION,
        "allow_patterns": list(MODEL_FILES),
        "cache_dir": home / "hub",
        "token": False,
    }
    try:
        downloaded_path = snapshot_download(MODEL_ID, **download_options)
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
        # Concurrent Hub workers can try a symlink before the Windows capability probe finishes.
        downloaded_path = snapshot_download(MODEL_ID, max_workers=1, **download_options)
    snapshot = Path(downloaded_path).resolve()
    relative_path = snapshot.relative_to(home)
    if snapshot.name != MODEL_REVISION:
        raise RuntimeError("The downloaded snapshot does not match the pinned revision.")
    _check_files(snapshot, MODEL_FILES)
    record = {
        "repo_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "backend": "transformers",
        "snapshot": relative_path.as_posix(),
        "files": MODEL_FILES,
    }

    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=home, prefix="install-", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(record, temporary, indent=2)
            temporary.write("\n")
        temporary_path.replace(home / "installed.json")
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return snapshot


def installed_model() -> tuple[Path, str]:
    home = model_home().resolve()
    try:
        record = json.loads((home / "installed.json").read_text(encoding="utf-8"))
        revision = record["revision"]
        snapshot = (home / record["snapshot"]).resolve()
        files = tuple(record["files"])
        if (
            record["repo_id"] != MODEL_ID
            or record["backend"] != "transformers"
            or not snapshot.is_relative_to(home / "hub")
            or snapshot.name != revision
            or len(revision) != 40
            or any(character not in "0123456789abcdef" for character in revision)
            or not files
            or "model.safetensors" not in files
            or any(not isinstance(name, str) or Path(name).name != name for name in files)
        ):
            raise ValueError("Invalid local model record")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RuntimeError("No usable local model record. Run models install.") from error
    _check_files(snapshot, files)
    return snapshot, revision
