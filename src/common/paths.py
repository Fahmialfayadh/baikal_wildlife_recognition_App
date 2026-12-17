"""Resolve configured relative paths against the shared data root."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.common.config import Config


@dataclass(frozen=True)
class ResolvedPaths:
    data_dir: Path
    manifest: Path
    stage1: Path
    out_dir: Path
    scratch: Path


def resolve_paths(cfg: Config) -> ResolvedPaths:
    data_dir = Path(cfg.paths.data_dir).expanduser()
    out_subdir = f"{cfg.paths.out_subdir}_{cfg.config_hash}"
    return ResolvedPaths(
        data_dir=data_dir,
        manifest=_resolve(data_dir, cfg.paths.manifest),
        stage1=_resolve(data_dir, cfg.paths.stage1),
        out_dir=_resolve(data_dir, out_subdir),
        scratch=Path(cfg.paths.scratch).expanduser(),
    )


def ensure_scratch(paths: ResolvedPaths) -> Path:
    paths.scratch.mkdir(parents=True, exist_ok=True)
    return paths.scratch


def ensure_out_dir(paths: ResolvedPaths) -> Path:
    paths.out_dir.mkdir(parents=True, exist_ok=True)
    return paths.out_dir


def _resolve(base: Path, value: str) -> Path:
    candidate = Path(value).expanduser()
    return candidate if candidate.is_absolute() else base / candidate
