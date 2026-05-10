from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Iterable


class MissingDependencyError(RuntimeError):
    def __init__(self, package: str, install_hint: str) -> None:
        super().__init__(f"Missing dependency '{package}'. Install with: {install_hint}")
        self.package = package
        self.install_hint = install_hint


def require_module(module_name: str, install_hint: str) -> None:
    if importlib.util.find_spec(module_name) is None:
        raise MissingDependencyError(module_name, install_hint)


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def validate_quantize(value: str | None) -> str | None:
    if value in (None, "none"):
        return None
    if value not in {"fp16", "int8"}:
        raise ValueError("quantize must be one of: none, fp16, int8")
    return value


def summarize_missing(modules: Iterable[tuple[str, str]]) -> list[str]:
    missing: list[str] = []
    for module_name, hint in modules:
        if importlib.util.find_spec(module_name) is None:
            missing.append(f"{module_name}: {hint}")
    return missing
