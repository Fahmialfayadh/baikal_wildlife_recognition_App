"""Configuration loading, validation, and hashing for preprocessing.

The configuration hash is derived only from fields that change materialized
pixels or their metadata. Runtime knobs (scratch dir, upload behaviour) are
excluded so two teammates can share the same artifacts with different local
setups.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_DATA_DIR = "/content/drive/MyDrive/Dataset_Datmin/baikal_rare_species"
_ENV_PATTERN = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)\}")
_VALID_RESIZE_MODES = {"letterbox", "stretch"}


class ConfigError(ValueError):
    """Raised when the configuration is missing or malformed."""


@dataclass(frozen=True)
class PathsConfig:
    data_dir: str
    manifest: str
    stage1: str
    out_subdir: str
    scratch: str


@dataclass(frozen=True)
class ResizeModeConfig:
    path_a: str
    path_b: str


@dataclass(frozen=True)
class GeometryConfig:
    route_conf_floor: float
    path_a_margin: float
    path_b_bottom_strip: float
    output_size: int
    resize_mode: ResizeModeConfig
    pad_value: int


@dataclass(frozen=True)
class FeaturesConfig:
    sharpness_size: int
    ir_saturation_threshold: float


@dataclass(frozen=True)
class EncodingConfig:
    format: str
    quality: int


@dataclass(frozen=True)
class ShardConfig:
    images_per_shard: int
    hash: str


@dataclass(frozen=True)
class RuntimeConfig:
    upload: bool
    upload_every_shards: int


@dataclass(frozen=True)
class Config:
    seed: int
    paths: PathsConfig
    classes: tuple[str, ...]
    geometry: GeometryConfig
    features: FeaturesConfig
    encoding: EncodingConfig
    shards: ShardConfig
    runtime: RuntimeConfig
    config_hash: str
    raw: dict[str, Any]


def load_config(path: str | Path) -> Config:
    """Load a YAML config, resolve ``${VAR}`` placeholders, and validate it."""
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - defensive
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"Config root must be a mapping: {config_path}")

    raw = _substitute_env(raw)
    paths = _build_paths(_section(raw, "paths"))
    classes = _build_classes(raw)
    geometry = _build_geometry(_section(raw, "geometry"))
    features = _build_features(_section(raw, "features"))
    encoding = _build_encoding(_section(raw, "encoding"))
    shards = _build_shards(_section(raw, "shards"))
    runtime = _build_runtime(_section(raw, "runtime"))
    seed = _as_int(raw, "seed", "root", minimum=0)

    config_hash = _compute_hash(
        seed=seed,
        classes=classes,
        manifest=paths.manifest,
        geometry=geometry,
        features=features,
        encoding=encoding,
        shards=shards,
    )

    return Config(
        seed=seed,
        paths=paths,
        classes=classes,
        geometry=geometry,
        features=features,
        encoding=encoding,
        shards=shards,
        runtime=runtime,
        config_hash=config_hash,
        raw=raw,
    )


def config_snapshot(cfg: Config) -> dict[str, Any]:
    """Return a JSON/YAML-serializable snapshot persisted with the artifacts."""
    return {
        "config_hash": cfg.config_hash,
        "seed": cfg.seed,
        "paths": asdict(cfg.paths),
        "classes": list(cfg.classes),
        "geometry": asdict(cfg.geometry),
        "features": asdict(cfg.features),
        "encoding": asdict(cfg.encoding),
        "shards": asdict(cfg.shards),
        "runtime": asdict(cfg.runtime),
    }


def _substitute_env(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _substitute_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_substitute_env(item) for item in value]
    if not isinstance(value, str):
        return value

    def _replace(match: re.Match[str]) -> str:
        variable = match.group(1)
        resolved = os.environ.get(variable)
        if resolved:
            return resolved
        if variable == "BAIKAL_DATA_DIR":
            return DEFAULT_DATA_DIR
        raise ConfigError(f"Environment variable {variable} is not set")

    return _ENV_PATTERN.sub(_replace, value)


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name)
    if not isinstance(value, dict):
        raise ConfigError(f"Missing or invalid section: {name}")
    return value


def _build_paths(section: dict[str, Any]) -> PathsConfig:
    return PathsConfig(
        data_dir=_as_str(section, "data_dir", "paths"),
        manifest=_as_str(section, "manifest", "paths"),
        stage1=_as_str(section, "stage1", "paths"),
        out_subdir=_as_str(section, "out_subdir", "paths"),
        scratch=_as_str(section, "scratch", "paths"),
    )


def _build_classes(raw: dict[str, Any]) -> tuple[str, ...]:
    value = raw.get("classes")
    if not isinstance(value, list) or not value:
        raise ConfigError("classes must be a non-empty list")
    classes = tuple(str(item) for item in value)
    if len(set(classes)) != len(classes):
        raise ConfigError("classes must not contain duplicates")
    return classes


def _build_geometry(section: dict[str, Any]) -> GeometryConfig:
    resize = section.get("resize_mode")
    if not isinstance(resize, dict):
        raise ConfigError("geometry.resize_mode must be a mapping")
    resize_modes = ResizeModeConfig(
        path_a=_as_str(resize, "path_a", "geometry.resize_mode"),
        path_b=_as_str(resize, "path_b", "geometry.resize_mode"),
    )
    for name, mode in asdict(resize_modes).items():
        if mode not in _VALID_RESIZE_MODES:
            raise ConfigError(
                f"geometry.resize_mode.{name} must be one of {sorted(_VALID_RESIZE_MODES)}"
            )

    geometry = GeometryConfig(
        route_conf_floor=_as_float(section, "route_conf_floor", "geometry", minimum=0.0, maximum=1.0),
        path_a_margin=_as_float(section, "path_a_margin", "geometry", minimum=0.0),
        path_b_bottom_strip=_as_float(
            section, "path_b_bottom_strip", "geometry", minimum=0.0, maximum=0.9
        ),
        output_size=_as_int(section, "output_size", "geometry", minimum=16),
        resize_mode=resize_modes,
        pad_value=_as_int(section, "pad_value", "geometry", minimum=0, maximum=255),
    )
    if geometry.output_size % 2 != 0:
        raise ConfigError("geometry.output_size must be even")
    return geometry


def _build_features(section: dict[str, Any]) -> FeaturesConfig:
    return FeaturesConfig(
        sharpness_size=_as_int(section, "sharpness_size", "features", minimum=32),
        ir_saturation_threshold=_as_float(
            section, "ir_saturation_threshold", "features", minimum=0.0
        ),
    )


def _build_encoding(section: dict[str, Any]) -> EncodingConfig:
    encoding = EncodingConfig(
        format=_as_str(section, "format", "encoding").lower(),
        quality=_as_int(section, "quality", "encoding", minimum=1, maximum=100),
    )
    if encoding.format not in {"jpeg", "webp"}:
        raise ConfigError("encoding.format must be 'jpeg' or 'webp'")
    return encoding


def _build_shards(section: dict[str, Any]) -> ShardConfig:
    shards = ShardConfig(
        images_per_shard=_as_int(section, "images_per_shard", "shards", minimum=1),
        hash=_as_str(section, "hash", "shards").lower(),
    )
    if shards.hash not in {"crc32"}:
        raise ConfigError("shards.hash must be 'crc32'")
    return shards


def _build_runtime(section: dict[str, Any]) -> RuntimeConfig:
    upload = section.get("upload")
    if not isinstance(upload, bool):
        raise ConfigError("runtime.upload must be a boolean")
    return RuntimeConfig(
        upload=upload,
        upload_every_shards=_as_int(section, "upload_every_shards", "runtime", minimum=1),
    )


def _compute_hash(
    *,
    seed: int,
    classes: tuple[str, ...],
    manifest: str,
    geometry: GeometryConfig,
    features: FeaturesConfig,
    encoding: EncodingConfig,
    shards: ShardConfig,
) -> str:
    payload = {
        "seed": seed,
        "classes": list(classes),
        "manifest": manifest,
        "geometry": asdict(geometry),
        "features": asdict(features),
        "encoding": asdict(encoding),
        "shards": asdict(shards),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]


def _as_str(section: dict[str, Any], key: str, section_name: str) -> str:
    if key not in section or not isinstance(section[key], str) or not section[key]:
        raise ConfigError(f"{section_name}.{key} must be a non-empty string")
    return section[key]


def _as_int(
    section: dict[str, Any],
    key: str,
    section_name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{section_name}.{key} must be an integer")
    _check_range(value, key, section_name, minimum, maximum)
    return value


def _as_float(
    section: dict[str, Any],
    key: str,
    section_name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{section_name}.{key} must be a number")
    value = float(value)
    _check_range(value, key, section_name, minimum, maximum)
    return value


def _check_range(
    value: float,
    key: str,
    section_name: str,
    minimum: float | None,
    maximum: float | None,
) -> None:
    if minimum is not None and value < minimum:
        raise ConfigError(f"{section_name}.{key} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{section_name}.{key} must be <= {maximum}")
