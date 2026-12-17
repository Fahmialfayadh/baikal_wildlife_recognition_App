"""Data loading, shard staging, and PyTorch datasets for Stage 2."""

from __future__ import annotations

import logging
import os
import tarfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

try:
    import pandas as pd
except ImportError:  # pragma: no cover - optional in lightweight local test env
    pd = None  # type: ignore[assignment]

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # pragma: no cover - optional in lightweight local test env
    torch = None  # type: ignore[assignment]
    DataLoader = object  # type: ignore[assignment,misc]
    Dataset = object  # type: ignore[assignment,misc]

from src.common.schema import validate_index

LOGGER = logging.getLogger(__name__)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

TABULAR_FEATURE_COLUMNS: tuple[str, ...] = (
    "is_path_a",
    "det_conf_raw",
    "det_conf_effective",
    "bbox_area_ratio",
    "bbox_aspect_ratio",
    "bbox_edge_margin",
    "is_ir_grayscale",
    "mean_luminance",
    "laplacian_sharpness",
    "local_contrast",
)


def load_and_validate_index(
    artifacts_dir: str | Path,
    classes: Sequence[str],
) -> Any:
    """Load ``index.parquet``, validate schema & leakage, and return a DataFrame."""
    if pd is None:
        raise ImportError("pandas is required for load_and_validate_index")

    artifacts = Path(artifacts_dir)
    index_path = artifacts / "index.parquet"
    if not index_path.is_file():
        raise FileNotFoundError(f"Preprocessed index not found: {index_path}")

    df = pd.read_parquet(index_path)
    validate_index(df, list(classes))

    invalid_features = int((~df["feature_valid"].astype(bool)).sum())
    if invalid_features:
        LOGGER.warning("Found %d rows with feature_valid=False", invalid_features)

    burst_splits = df.groupby("burst_group_id")["split"].nunique()
    leaking_bursts = int((burst_splits > 1).sum())
    if leaking_bursts:
        raise ValueError(f"Burst leakage detected in index.parquet: {leaking_bursts} bursts")

    train_clusters = set(df.loc[df["split"] == "train", "camera_cluster_id"])
    val_clusters = set(df.loc[df["split"] == "val", "camera_cluster_id"])
    overlap = len(train_clusters & val_clusters)
    if overlap:
        raise ValueError(f"Train/Val camera_cluster_id overlap detected: {overlap} clusters")

    return df


def stage_shards_to_local(
    artifacts_dir: str | Path,
    index_df: Any,
    cache_dir: str | Path,
    *,
    splits: Sequence[str] | None = None,
) -> Path:
    """Extract WebDataset ``.tar`` shards to local SSD with atomic resume markers."""
    artifacts = Path(artifacts_dir)
    cache = Path(cache_dir)
    done_dir = cache / "_done"
    done_dir.mkdir(parents=True, exist_ok=True)

    target_df = index_df if splits is None else index_df.loc[index_df["split"].isin(list(splits))]
    shard_pairs = (
        target_df[["split", "shard"]]
        .drop_duplicates()
        .sort_values(["split", "shard"])
        .to_records(index=False)
    )

    extracted_total = 0
    skipped_shards = 0
    for split, shard_rel in shard_pairs:
        split_str = str(split)
        shard_str = str(shard_rel)
        marker_name = shard_str.replace("/", "-") + ".done"
        marker_path = done_dir / marker_name
        if marker_path.is_file():
            skipped_shards += 1
            continue

        shard_path = artifacts / shard_str
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing WebDataset shard: {shard_path}")

        split_dir = cache / split_str
        split_dir.mkdir(parents=True, exist_ok=True)

        count = 0
        with tarfile.open(shard_path, mode="r|") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if not name.endswith(".jpg"):
                    continue
                payload = archive.extractfile(member)
                if payload is None:
                    continue
                data = payload.read()
                dest = split_dir / name
                tmp = split_dir / f"{name}.tmp"
                tmp.write_bytes(data)
                os.replace(tmp, dest)
                count += 1

        tmp_marker = marker_path.with_suffix(".done.tmp")
        tmp_marker.write_text(f"{count}\n", encoding="utf-8")
        os.replace(tmp_marker, marker_path)
        extracted_total += count
        LOGGER.info("Staged %s (%d images)", shard_str, count)

    LOGGER.info(
        "Shard staging complete: extracted=%d images, skipped_shards=%d",
        extracted_total,
        skipped_shards,
    )
    return cache


class Stage2ImageDataset(Dataset):
    """PyTorch Dataset reading cached ``384x384`` images with Path A/B sensor augmentations."""

    def __init__(
        self,
        df: Any,
        cache_dir: str | Path,
        *,
        img_size: int = 384,
        is_train: bool = False,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for Stage2ImageDataset")
        self.cache_dir = Path(cache_dir)
        self.img_size = int(img_size)
        self.is_train = bool(is_train)

        self.splits = df["split"].astype(str).tolist()
        self.keys = df["key"].astype(str).tolist()
        self.labels = df["class_idx"].astype(int).tolist()
        self.is_path_a = df["is_path_a"].astype(bool).tolist()
        self.is_ir = df["is_ir_grayscale"].astype(bool).tolist()

        self.mean = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)

        self._augs: dict[tuple[bool, str], Any] = {}
        if self.is_train:
            from src.stage2.augmentation import build_train_augmentation

            for use_rgb in (True, False):
                for branch in ("a", "b"):
                    self._augs[(use_rgb, branch)] = build_train_augmentation(
                        use_rgb_isonoise=use_rgb,
                        path=branch,
                        seed=None,
                    )

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, idx: int) -> tuple[Any, int, int]:
        img_path = self.cache_dir / self.splits[idx] / f"{self.keys[idx]}.jpg"
        with Image.open(img_path) as handle:
            rgb = handle.convert("RGB")

        arr = np.asarray(rgb, dtype=np.uint8)
        if self.is_train:
            use_rgb = not self.is_ir[idx]
            branch = "a" if self.is_path_a[idx] else "b"
            arr = self._augs[(use_rgb, branch)](image=arr)["image"]

        if arr.shape[0] != self.img_size or arr.shape[1] != self.img_size:
            resized = Image.fromarray(arr).resize(
                (self.img_size, self.img_size), resample=Image.BILINEAR
            )
            arr = np.asarray(resized, dtype=np.uint8)

        chw = arr.astype(np.float32).transpose(2, 0, 1) / 255.0
        chw = (chw - self.mean) / self.std
        tensor = torch.from_numpy(np.ascontiguousarray(chw))
        return tensor, int(self.labels[idx]), int(idx)


def build_dataloaders(
    index_df: Any,
    cache_dir: str | Path,
    *,
    img_size: int = 384,
    batch_size: int = 16,
    eval_batch_size: int | None = None,
    num_workers: int = 2,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    pin_memory: bool = True,
) -> tuple[dict[str, DataLoader], dict[str, Any]]:
    """Build ``train``, ``val``, and ``test`` DataLoaders and aligned split DataFrames."""
    if torch is None:
        raise ImportError("PyTorch is required for build_dataloaders")

    eval_bs = int(eval_batch_size or max(batch_size, 32))
    loaders: dict[str, DataLoader] = {}
    split_dfs: dict[str, Any] = {}

    for split in ("train", "val", "test"):
        sub = index_df.loc[index_df["split"] == split].reset_index(drop=True)
        split_dfs[split] = sub
        is_train = split == "train"
        ds = Stage2ImageDataset(
            sub,
            cache_dir=cache_dir,
            img_size=img_size,
            is_train=is_train,
            mean=mean,
            std=std,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=int(batch_size) if is_train else eval_bs,
            shuffle=is_train,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )

    return loaders, split_dfs


def build_predictions_dataframe(
    split_df: Any,
    logits: np.ndarray,
    probs: np.ndarray,
    classes: Sequence[str],
) -> Any:
    """Assemble standardized prediction DataFrame for Stage 2 evaluation and downstream analysis."""
    if pd is None:
        raise ImportError("pandas is required for build_predictions_dataframe")

    n_rows = len(split_df)
    n_classes = len(classes)
    logits_arr = np.asarray(logits, dtype=np.float64)
    probs_arr = np.asarray(probs, dtype=np.float64)
    if logits_arr.shape != (n_rows, n_classes):
        raise ValueError(f"logits shape {logits_arr.shape} != {(n_rows, n_classes)}")
    if probs_arr.shape != (n_rows, n_classes):
        raise ValueError(f"probs shape {probs_arr.shape} != {(n_rows, n_classes)}")

    keep_cols = [
        "image_name",
        "class",
        "class_idx",
        "split",
        "route",
        "burst_group_id",
        "camera_cluster_id",
        *TABULAR_FEATURE_COLUMNS,
    ]
    out = split_df[keep_cols].copy().reset_index(drop=True)
    pred_idx = np.argmax(probs_arr, axis=1).astype(np.int64)
    out["pred_idx"] = pred_idx
    out["pred_class"] = [str(classes[i]) for i in pred_idx]
    out["max_prob"] = probs_arr.max(axis=1)

    for c_idx in range(n_classes):
        out[f"logit_{c_idx}"] = logits_arr[:, c_idx]
    for c_idx in range(n_classes):
        out[f"prob_{c_idx}"] = probs_arr[:, c_idx]
    return out
