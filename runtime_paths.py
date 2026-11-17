"""Resolve configured model paths using an explicit, verified service cwd."""
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
import hashlib
import json


def resolve_runtime_path(value: str | None, *, default: Path, service_cwd: Path) -> Path:
    cwd = Path(service_cwd)
    if not cwd.is_absolute() or not cwd.is_dir():
        raise ValueError("service_cwd must be an existing absolute directory")
    if value is None:
        path = Path(default)
        if not path.is_absolute():
            raise ValueError("Default runtime path must be absolute")
    else:
        if not value.strip():
            raise ValueError("Configured runtime path cannot be empty")
        path = Path(value)
        if not path.is_absolute():
            path = cwd / path
    return path.resolve()


@dataclass(frozen=True)
class ModelRuntimePaths:
    service_cwd: Path
    task_root: Path
    output_root: Path

    def fingerprint(self) -> str:
        payload = {"schema": "model-runtime-paths-1", "service_cwd": str(self.service_cwd),
                   "task_root": str(self.task_root), "output_root": str(self.output_root)}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    @classmethod
    def from_environment(cls, environ: Mapping[str, str], *, service_cwd: Path, service_dir: Path):
        directory = Path(service_dir)
        if not directory.is_absolute() or not directory.is_dir():
            raise ValueError("service_dir must be an existing absolute directory")
        return cls(
            Path(service_cwd).resolve(),
            resolve_runtime_path(environ.get("MODEL_TASK_DATA_DIR"), default=directory / "data/model_runs", service_cwd=service_cwd),
            resolve_runtime_path(environ.get("ICING_OUTPUT_DIR"), default=directory / "outputs/runs", service_cwd=service_cwd),
        )
