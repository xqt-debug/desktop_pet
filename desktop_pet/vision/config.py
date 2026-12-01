import os
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from dotenv import dotenv_values


_T = TypeVar("_T")


def setting_value(name: str) -> str | None:
    if name in os.environ:
        return os.environ[name]
    return dotenv_values(Path.cwd() / ".env", encoding="utf-8-sig", interpolate=False).get(name)


def setting(name: str, default: _T, parse: Callable[[str], _T]) -> _T:
    raw = setting_value(name)
    if raw is None:
        return default
    try:
        return parse(raw)
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error


def as_bool(value: str) -> bool:
    normalized = value.casefold()
    if normalized in ("true", "1", "yes", "on"):
        return True
    if normalized in ("false", "0", "no", "off"):
        return False
    raise ValueError("Expected true or false.")
