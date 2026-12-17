"""Schema contracts between Stage 0, materialization, and training."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from src.data.geometry import as_list

VALID_SPLITS = {"train", "val", "test"}
VALID_ROUTES = {"Path_A", "Path_B"}

MANIFEST_REQUIRED_COLUMNS = (
    "image_name",
    "class",
    "split",
    "keep",
    "prune_keep",
    "burst_group_id",
    "camera_cluster_id",
    "width",
    "height",
    "detector_source",
    "max_animal_conf",
    "route_tau_015",
    "animal_confs",
    "animal_xyxy",
    "tar_file",
    "tar_member_path",
)

INDEX_REQUIRED_COLUMNS = (
    "image_name",
    "class",
    "class_idx",
    "split",
    "route",
    "shard",
    "key",
    "det_conf_raw",
    "det_conf_effective",
    "is_path_a",
    "bbox_area_ratio",
    "bbox_aspect_ratio",
    "bbox_edge_margin",
    "is_ir_grayscale",
    "mean_luminance",
    "laplacian_sharpness",
    "local_contrast",
    "feature_valid",
    "burst_group_id",
    "camera_cluster_id",
    "config_hash",
)


class SchemaError(ValueError):
    """Raised when a dataframe violates the pipeline contract."""


@dataclass(frozen=True)
class ManifestReport:
    rows: int
    kept: int
    per_split: dict[str, int]
    per_class: dict[str, int]


def validate_manifest(df: pd.DataFrame, classes: tuple[str, ...] | list[str]) -> ManifestReport:
    """Validate the Stage 0 manifest before any pixel is read."""
    missing = [column for column in MANIFEST_REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise SchemaError(f"manifest is missing columns: {missing}")

    rows = len(df)
    if rows == 0:
        return ManifestReport(rows=0, kept=0, per_split={}, per_class={})

    _require_no_null(
        df,
        [
            "image_name",
            "split",
            "class",
            "keep",
            "prune_keep",
            "route_tau_015",
            "tar_file",
            "tar_member_path",
        ],
    )

    duplicated = df.loc[df["image_name"].duplicated(), "image_name"].unique().tolist()
    if duplicated:
        raise SchemaError(f"duplicate image_name values (first 5): {duplicated[:5]}")

    duplicated_members = df.loc[
        df["tar_member_path"].duplicated(), "tar_member_path"
    ].unique().tolist()
    if duplicated_members:
        raise SchemaError(
            f"duplicate tar_member_path values (first 5): {duplicated_members[:5]}"
        )

    unknown_splits = sorted(set(df["split"].unique()) - VALID_SPLITS)
    if unknown_splits:
        raise SchemaError(f"invalid split values: {unknown_splits}")

    known_classes = set(classes)
    unknown_classes = sorted(set(df["class"].unique()) - known_classes)
    if unknown_classes:
        raise SchemaError(f"classes not in config: {unknown_classes}")

    keep = df["keep"].astype(bool)
    prune_keep = df["prune_keep"].astype(bool)
    expected_keep = (df["split"] != "train") | prune_keep
    mismatched = df.loc[keep != expected_keep, "image_name"].head(5).tolist()
    if mismatched:
        raise SchemaError(
            "keep must equal (split != 'train') | prune_keep; "
            f"mismatched rows (first 5): {mismatched}"
        )

    eval_dropped = df.loc[(df["split"] != "train") & ~keep, "image_name"].head(5).tolist()
    if eval_dropped:
        raise SchemaError(f"val/test rows must never be dropped: {eval_dropped}")

    null_cluster = df.loc[keep & df["camera_cluster_id"].isna(), "image_name"].head(5).tolist()
    if null_cluster:
        raise SchemaError(f"missing camera_cluster_id for kept rows: {null_cluster}")

    unknown_routes = sorted(set(df["route_tau_015"].unique()) - VALID_ROUTES)
    if unknown_routes:
        raise SchemaError(f"invalid route_tau_015 values: {unknown_routes}")

    confs = pd.to_numeric(df["max_animal_conf"], errors="coerce")
    if confs.isna().any() or ((confs < 0.0) | (confs > 1.0)).any():
        raise SchemaError("max_animal_conf must be finite and within [0, 1]")

    dims = df[["width", "height"]].apply(pd.to_numeric, errors="coerce")
    if dims.isna().any().any() or (dims <= 0).any().any():
        raise SchemaError("width/height must be positive numbers")

    _validate_json_boxes(df)

    return ManifestReport(
        rows=rows,
        kept=int(keep.sum()),
        per_split={str(key): int(value) for key, value in df["split"].value_counts().items()},
        per_class={str(key): int(value) for key, value in df["class"].value_counts().items()},
    )


def validate_index(df: pd.DataFrame, classes: tuple[str, ...] | list[str]) -> None:
    """Validate the materialization index before training starts."""
    missing = [column for column in INDEX_REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise SchemaError(f"index is missing columns: {missing}")
    if df.empty:
        raise SchemaError("index is empty")

    _require_no_null(
        df,
        [
            "image_name",
            "class",
            "class_idx",
            "split",
            "route",
            "shard",
            "key",
            "config_hash",
            "feature_valid",
        ],
    )

    duplicated = df.loc[df["image_name"].duplicated(), "image_name"].unique().tolist()
    if duplicated:
        raise SchemaError(f"duplicate image_name in index (first 5): {duplicated[:5]}")

    unknown_splits = sorted(set(df["split"].unique()) - VALID_SPLITS)
    if unknown_splits:
        raise SchemaError(f"invalid split values in index: {unknown_splits}")

    unknown_routes = sorted(set(df["route"].unique()) - VALID_ROUTES)
    if unknown_routes:
        raise SchemaError(f"invalid route values in index: {unknown_routes}")

    class_map = {name: index for index, name in enumerate(classes)}
    expected_idx = df["class"].map(class_map)
    if expected_idx.isna().any():
        raise SchemaError("index contains classes not in config")
    if (expected_idx.astype(int) != df["class_idx"].astype(int)).any():
        raise SchemaError("class_idx does not match the configured class order")

    numeric_columns = [
        "det_conf_raw",
        "det_conf_effective",
        "bbox_area_ratio",
        "bbox_aspect_ratio",
        "bbox_edge_margin",
        "mean_luminance",
        "laplacian_sharpness",
        "local_contrast",
    ]
    values = df[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any():
        raise SchemaError("index features must not contain NaN")
    if not ((values >= 0.0).all().all()):
        raise SchemaError("index features must be non-negative")


def _validate_json_boxes(df: pd.DataFrame) -> None:
    for row in df.itertuples(index=False):
        image_name = getattr(row, "image_name")
        confs = as_list(getattr(row, "animal_confs"))
        boxes = as_list(getattr(row, "animal_xyxy"))

        if len(confs) != len(boxes):
            raise SchemaError(
                f"{image_name}: animal_confs/animal_xyxy length mismatch "
                f"({len(confs)} vs {len(boxes)})"
            )

        conf_values = [
            _as_finite_float(conf, image_name, "animal_confs") for conf in confs
        ]
        for value in conf_values:
            if not 0.0 <= value <= 1.0:
                raise SchemaError(f"{image_name}: confidence out of range: {value}")

        if any(
            conf_values[index] < conf_values[index + 1]
            for index in range(len(conf_values) - 1)
        ):
            raise SchemaError(
                f"{image_name}: animal_confs must be sorted descending so confs[0] is the max"
            )

        for box in boxes:
            coords = list(box)
            if len(coords) != 4:
                raise SchemaError(f"{image_name}: box must have 4 coordinates")
            for coord in coords:
                value = _as_finite_float(coord, image_name, "animal_xyxy")
                if not 0.0 <= value <= 1.0:
                    raise SchemaError(f"{image_name}: box coordinate out of range: {value}")


def _require_no_null(df: pd.DataFrame, columns: list[str]) -> None:
    for column in columns:
        if df[column].isna().any():
            sample = df.loc[df[column].isna(), "image_name"].head(5).tolist()
            raise SchemaError(f"null values in {column}: {sample}")


def _as_finite_float(value: object, image_name: str, column: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"{image_name}: non-numeric {column} value: {value!r}") from exc
    if not math.isfinite(number):
        raise SchemaError(f"{image_name}: non-finite {column} value: {value!r}")
    return number
