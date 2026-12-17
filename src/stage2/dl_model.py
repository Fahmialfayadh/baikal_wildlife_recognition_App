"""Unified Dual-Path DL classifier training, checkpointing, and frozen embedding extraction."""

from __future__ import annotations

import csv
import inspect
import logging
import os
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:
    import pandas as pd
except ImportError:  # pragma: no cover - optional in lightweight local test env
    pd = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional in lightweight local test env
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

try:
    import timm
except ImportError:  # pragma: no cover - optional in lightweight local test env
    timm = None  # type: ignore[assignment]

from src.stage2.data import build_dataloaders, build_predictions_dataframe
from src.stage2.evaluate import compute_classification_metrics, save_evaluation_bundle
from src.stage2.losses import LogitAdjustmentLoss, compute_class_priors

LOGGER = logging.getLogger(__name__)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _create_timm_backbone(
    backbone_name: str,
    *,
    pretrained: bool,
    img_size: int,
    grad_checkpointing: bool = False,
) -> Any:
    if timm is None:
        raise ImportError("timm is required to create DL backbones")

    kwargs: dict[str, Any] = {"pretrained": pretrained, "num_classes": 0}
    lower = backbone_name.lower()
    if any(token in lower for token in ("vit", "dino", "swin", "eva")):
        kwargs["img_size"] = int(img_size)
        kwargs["dynamic_img_size"] = True

    try:
        model = timm.create_model(backbone_name, **kwargs)
    except TypeError:
        kwargs.pop("dynamic_img_size", None)
        try:
            model = timm.create_model(backbone_name, **kwargs)
        except TypeError:
            kwargs.pop("img_size", None)
            model = timm.create_model(backbone_name, **kwargs)

    if grad_checkpointing and hasattr(model, "set_grad_checkpointing"):
        model.set_grad_checkpointing(True)
    return model


def _resolve_backbone_norm(backbone: Any) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    if timm is None:
        return (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    data_cfg = timm.data.resolve_model_data_config(backbone)
    mean = tuple(float(x) for x in data_cfg["mean"])
    std = tuple(float(x) for x in data_cfg["std"])
    return mean, std  # type: ignore[return-value]


def _atomic_torch_save(payload: Any, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, destination)


if nn is not None:

    class UnifiedDualPathClassifier(nn.Module):
        """Unified 8-class Dual-Path wildlife classifier sharing backbone + head across Path A/B."""

        def __init__(
            self,
            backbone_name: str,
            num_classes: int = 8,
            *,
            pretrained: bool = True,
            img_size: int = 384,
            dropout: float = 0.2,
            grad_checkpointing: bool = False,
        ) -> None:
            super().__init__()
            self.backbone_name = str(backbone_name)
            self.backbone = _create_timm_backbone(
                backbone_name,
                pretrained=pretrained,
                img_size=img_size,
                grad_checkpointing=grad_checkpointing,
            )
            feat_dim = int(self.backbone.num_features)
            self.head = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Dropout(float(dropout)),
                nn.Linear(feat_dim, int(num_classes)),
            )

        def set_backbone_trainable(self, trainable: bool) -> None:
            for param in self.backbone.parameters():
                param.requires_grad = bool(trainable)

        def extract_features(self, x: torch.Tensor) -> torch.Tensor:
            return self.backbone(x)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feats = self.extract_features(x)
            return self.head(feats)

else:

    class UnifiedDualPathClassifier:  # pragma: no cover - fallback when torch is absent
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise ImportError("PyTorch and timm are required for UnifiedDualPathClassifier.")


def _predict_loader(
    model: Any,
    loader: Any,
    device: str,
    use_amp: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits_chunks: list[np.ndarray] = []
    probs_chunks: list[np.ndarray] = []
    labels_chunks: list[np.ndarray] = []

    amp_enabled = use_amp and device.startswith("cuda")
    with torch.no_grad():
        for images, targets, _ in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(images)
                probs = F.softmax(logits.float(), dim=-1)
            logits_chunks.append(logits.float().cpu().numpy())
            probs_chunks.append(probs.cpu().numpy())
            labels_chunks.append(targets.numpy())

    return (
        np.concatenate(logits_chunks, axis=0),
        np.concatenate(probs_chunks, axis=0),
        np.concatenate(labels_chunks, axis=0),
    )


def extract_frozen_embeddings(
    backbone_name: str,
    img_size: int,
    index_df: Any,
    cache_dir: str | Path,
    out_npz_path: str | Path,
    *,
    batch_size: int = 32,
    num_workers: int = 2,
    device: str | None = None,
) -> dict[str, np.ndarray]:
    """Extract and cache frozen backbone embeddings for train/val/test splits."""
    if torch is None or timm is None:
        raise ImportError("PyTorch and timm are required for extract_frozen_embeddings")

    out_path = Path(out_npz_path)
    if out_path.is_file():
        cached = dict(np.load(out_path, allow_pickle=False))
        expected_ok = (
            str(cached.get("backbone_name", "")) == str(backbone_name)
            and int(cached.get("img_size", -1)) == int(img_size)
        )
        if expected_ok:
            splits_match = True
            for split in ("train", "val", "test"):
                sub_names = index_df.loc[index_df["split"] == split, "image_name"].astype(str).to_numpy()
                cached_names = cached.get(f"{split}_image_name")
                if cached_names is None or not np.array_equal(sub_names, cached_names):
                    splits_match = False
                    break
            if splits_match:
                LOGGER.info("Loaded cached frozen embeddings from %s", out_path)
                return cached

    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    backbone = _create_timm_backbone(
        backbone_name, pretrained=True, img_size=img_size, grad_checkpointing=False
    )
    mean, std = _resolve_backbone_norm(backbone)
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad_(False)
    backbone.to(resolved_device)

    loaders, split_dfs = build_dataloaders(
        index_df,
        cache_dir=cache_dir,
        img_size=img_size,
        batch_size=batch_size,
        eval_batch_size=batch_size,
        num_workers=num_workers,
        mean=mean,
        std=std,
        pin_memory=resolved_device.startswith("cuda"),
    )
    # Use deterministic non-augmented train loader for frozen embeddings.
    from src.stage2.data import Stage2ImageDataset
    from torch.utils.data import DataLoader

    train_eval_ds = Stage2ImageDataset(
        split_dfs["train"],
        cache_dir=cache_dir,
        img_size=img_size,
        is_train=False,
        mean=mean,
        std=std,
    )
    loaders["train"] = DataLoader(
        train_eval_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=resolved_device.startswith("cuda"),
        drop_last=False,
    )

    amp_enabled = resolved_device.startswith("cuda")
    payload: dict[str, Any] = {
        "backbone_name": np.array(str(backbone_name)),
        "img_size": np.array(int(img_size)),
    }

    with torch.no_grad():
        for split in ("train", "val", "test"):
            emb_chunks: list[np.ndarray] = []
            for images, _, _ in loaders[split]:
                images = images.to(resolved_device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=amp_enabled):
                    feats = backbone(images)
                emb_chunks.append(feats.float().cpu().numpy())
            payload[f"{split}_emb"] = np.concatenate(emb_chunks, axis=0).astype(np.float32)
            payload[f"{split}_image_name"] = (
                split_dfs[split]["image_name"].astype(str).to_numpy()
            )
            payload[f"{split}_label"] = (
                split_dfs[split]["class_idx"].astype(np.int64).to_numpy()
            )
            LOGGER.info(
                "Extracted %s frozen embeddings: shape=%s",
                split,
                payload[f"{split}_emb"].shape,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(tmp_path, **payload)
    os.replace(tmp_path, out_path)
    return payload


def train_unified_dl_model(
    *,
    model_key: str,
    backbone_name: str,
    index_df: Any,
    cache_dir: str | Path,
    output_dir: str | Path,
    classes: Sequence[str],
    img_size: int = 384,
    epochs: int = 12,
    freeze_backbone_epochs: int = 1,
    batch_size: int = 16,
    grad_accum_steps: int = 2,
    backbone_lr: float = 5e-5,
    head_lr: float = 5e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.2,
    tau: float = 0.75,
    patience: int = 4,
    grad_checkpointing: bool = False,
    num_workers: int = 2,
    seed: int = 42,
    resume: bool = True,
    device: str | None = None,
) -> dict[str, Any]:
    """Train, checkpoint, evaluate, and export Val/Test logits for a Unified Dual-Path model."""
    if torch is None or timm is None or pd is None:
        raise ImportError("PyTorch, timm, and pandas are required for train_unified_dl_model")

    _seed_everything(seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = resolved_device.startswith("cuda")

    model = UnifiedDualPathClassifier(
        backbone_name=backbone_name,
        num_classes=len(classes),
        pretrained=True,
        img_size=img_size,
        dropout=dropout,
        grad_checkpointing=grad_checkpointing,
    ).to(resolved_device)

    mean, std = _resolve_backbone_norm(model.backbone)
    loaders, split_dfs = build_dataloaders(
        index_df,
        cache_dir=cache_dir,
        img_size=img_size,
        batch_size=batch_size,
        eval_batch_size=max(batch_size * 2, 32),
        num_workers=num_workers,
        mean=mean,
        std=std,
        pin_memory=use_amp,
    )

    train_labels = split_dfs["train"]["class_idx"].astype(np.int64).to_numpy()
    priors = compute_class_priors(train_labels, len(classes))
    criterion = LogitAdjustmentLoss(priors=priors, tau=tau).to(resolved_device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": float(backbone_lr)},
            {"params": model.head.parameters(), "lr": float(head_lr)},
        ],
        weight_decay=float(weight_decay),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, int(epochs)), eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    last_ckpt_path = out_dir / "last_checkpoint.pt"
    best_ckpt_path = out_dir / "best_model.pt"
    history_path = out_dir / "history.csv"

    start_epoch = 0
    best_val_f1 = -1.0
    best_epoch = -1
    no_improve = 0
    history: list[dict[str, Any]] = []

    if resume and last_ckpt_path.is_file():
        ckpt = torch.load(last_ckpt_path, map_location=resolved_device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if use_amp and "scaler_state" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt["best_val_f1"])
        best_epoch = int(ckpt["best_epoch"])
        no_improve = int(ckpt["no_improve"])
        history = list(ckpt.get("history", []))
        LOGGER.info(
            "[%s] Resumed from epoch %d (best val Macro-F1=%.4f @ epoch %d)",
            model_key,
            start_epoch,
            best_val_f1,
            best_epoch,
        )

    for epoch in range(start_epoch, int(epochs)):
        backbone_trainable = epoch >= int(freeze_backbone_epochs)
        model.set_backbone_trainable(backbone_trainable)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_train_batches = len(loaders["train"])

        for step, (images, targets, _) in enumerate(loaders["train"]):
            images = images.to(resolved_device, non_blocking=True)
            targets = targets.to(resolved_device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets) / float(max(1, grad_accum_steps))

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * float(max(1, grad_accum_steps))

            is_step = ((step + 1) % max(1, grad_accum_steps) == 0) or (step + 1 == n_train_batches)
            if is_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        train_loss = running_loss / max(1, n_train_batches)

        val_logits, val_probs, val_y = _predict_loader(
            model, loaders["val"], resolved_device, use_amp
        )
        val_pred = np.argmax(val_probs, axis=1)
        val_metrics = compute_classification_metrics(val_y, val_pred, classes, probs=val_probs)
        val_f1 = float(val_metrics["macro_f1"])
        val_nll = float(val_metrics.get("nll", 0.0))

        row = {
            "epoch": epoch + 1,
            "backbone_trainable": backbone_trainable,
            "train_loss": train_loss,
            "val_nll": val_nll,
            "val_macro_f1": val_f1,
            "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
            "val_tail_macro_f1": float(val_metrics["tail_macro_f1"]),
            "lr_head": float(optimizer.param_groups[1]["lr"]),
        }
        history.append(row)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch + 1
            no_improve = 0
            _atomic_torch_save(
                {
                    "model_key": model_key,
                    "backbone_name": backbone_name,
                    "img_size": img_size,
                    "epoch": epoch + 1,
                    "best_val_f1": best_val_f1,
                    "model_state": model.state_dict(),
                },
                best_ckpt_path,
            )
        else:
            no_improve += 1

        _atomic_torch_save(
            {
                "epoch": epoch,
                "best_val_f1": best_val_f1,
                "best_epoch": best_epoch,
                "no_improve": no_improve,
                "history": history,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "scaler_state": scaler.state_dict(),
            },
            last_ckpt_path,
        )
        pd.DataFrame(history).to_csv(history_path, index=False)

        LOGGER.info(
            "[%s] Epoch %d/%d | train_loss=%.4f | val_nll=%.4f | val_macro_f1=%.4f | val_tail_f1=%.4f (best=%.4f @%d)",
            model_key,
            epoch + 1,
            epochs,
            train_loss,
            val_nll,
            val_f1,
            row["val_tail_macro_f1"],
            best_val_f1,
            best_epoch,
        )

        if no_improve >= int(patience):
            LOGGER.info("[%s] Early stopping triggered after %d epochs without improvement", model_key, patience)
            break

    # Load best checkpoint and export final val & test predictions + confusion matrix bundles.
    best_ckpt = torch.load(best_ckpt_path, map_location=resolved_device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])

    results: dict[str, Any] = {
        "model_key": model_key,
        "backbone_name": backbone_name,
        "best_epoch": int(best_ckpt["epoch"]),
        "history": pd.DataFrame(history),
        "output_dir": str(out_dir),
    }

    for split_name in ("val", "test"):
        s_logits, s_probs, s_y = _predict_loader(
            model, loaders[split_name], resolved_device, use_amp
        )
        s_df = split_dfs[split_name]
        pred_df = build_predictions_dataframe(s_df, s_logits, s_probs, classes)
        pred_path = out_dir / f"{split_name}_predictions.parquet"
        pred_df.to_parquet(pred_path, index=False)

        metrics = save_evaluation_bundle(
            out_dir,
            prefix=f"{model_key}_{split_name}",
            y_true=s_y,
            y_pred=pred_df["pred_idx"].to_numpy(),
            classes=classes,
            probs=s_probs,
            is_path_a=pred_df["is_path_a"].to_numpy(),
            is_ir_grayscale=pred_df["is_ir_grayscale"].to_numpy(),
            title=f"{model_key} ({backbone_name}) — {split_name.upper()} Split",
        )
        results[f"{split_name}_predictions"] = pred_df
        results[f"{split_name}_metrics"] = metrics

    return results
