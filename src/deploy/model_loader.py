"""Model loading and caching bundle for Stage 2 + Stage 3 inference."""

from __future__ import annotations

import logging
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import xgboost as xgb
import yaml

from src.common.config import Config, load_config
from src.deploy.detector import AnimalDetector
from src.deploy.weights import ensure_detector_downloaded, ensure_models_downloaded
from src.stage2.dl_model import (
    UnifiedDualPathClassifier,
    _create_timm_backbone,
    _resolve_backbone_norm,
)

LOGGER = logging.getLogger(__name__)
DEFAULT_TEMP_A = 1.9453
DEFAULT_TEMP_B = 2.0782


@dataclass
class GPUModelBundle:
    """Stage 1 detector and Stage 2 neural networks loaded on the selected device."""

    classes: tuple[str, ...]
    prep_cfg: Config
    device: str
    lite_mode: bool
    m2a_model: UnifiedDualPathClassifier
    m2a_img_size: int
    m2a_norm: tuple[tuple[float, float, float], tuple[float, float, float]]
    m2b_model: UnifiedDualPathClassifier | None = None
    m2b_img_size: int = 378
    m2b_norm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    m1_backbone: Any = None
    m1_img_size: int = 378
    m1_norm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    detector: AnimalDetector | None = None


@dataclass
class CPUModelBundle:
    """CPU-side calibration, PCA/XGBoost head, and metadata."""

    classes: tuple[str, ...]
    prep_cfg: Config
    lite_mode: bool
    temp_a: float
    temp_b: float
    m2a_img_size: int
    m2a_norm: tuple[tuple[float, float, float], tuple[float, float, float]]
    m2b_img_size: int = 378
    m2b_norm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    m1_img_size: int = 378
    m1_norm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    m1_scaler: Any = None
    m1_pca: Any = None
    m1_xgb: xgb.XGBClassifier | None = None
    detector_available: bool = False


@dataclass
class ModelBundle:
    """Loaded Stage 2 models, normalization stats, and calibrated Stage 3 temperatures."""

    classes: tuple[str, ...]
    prep_cfg: Config
    device: str
    lite_mode: bool
    temp_a: float
    temp_b: float
    m2a_model: UnifiedDualPathClassifier
    m2a_img_size: int
    m2a_norm: tuple[tuple[float, float, float], tuple[float, float, float]]
    m2b_model: UnifiedDualPathClassifier | None = None
    m2b_img_size: int = 378
    m2b_norm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    m1_backbone: Any = None
    m1_img_size: int = 378
    m1_norm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    m1_scaler: Any = None
    m1_pca: Any = None
    m1_xgb: xgb.XGBClassifier | None = None
    detector: AnimalDetector | None = None


def _resolve_device(device: str) -> str:
    if device == "auto":
        configured_device = os.environ.get("BAIKAL_DEVICE", "auto").strip().lower()
        if configured_device == "cpu":
            return "cpu"
        if configured_device == "cuda":
            return "cuda"
        if configured_device != "auto":
            raise ValueError("BAIKAL_DEVICE harus berupa 'auto', 'cpu', atau 'cuda'.")

        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _load_dl_classifier(
    *,
    ckpt_path: Path,
    backbone_name: str,
    num_classes: int,
    img_size: int,
    dropout: float,
    device: str,
) -> tuple[UnifiedDualPathClassifier, tuple[tuple[float, float, float], tuple[float, float, float]]]:
    model = UnifiedDualPathClassifier(
        backbone_name=backbone_name,
        num_classes=num_classes,
        pretrained=False,
        img_size=img_size,
        dropout=dropout,
        grad_checkpointing=False,
    )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
    model.load_state_dict(state_dict)
    for param in model.parameters():
        param.requires_grad_(False)
    model.to(device)
    model.eval()
    norm = _resolve_backbone_norm(model.backbone)
    return model, norm


def _resolve_configs(
    repo_root: str | Path | None = None,
) -> tuple[Path, Config, dict[str, Any]]:
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    prep_cfg = load_config(root / "configs" / "preprocess_v1.yaml")
    stage2_cfg = yaml.safe_load((root / "configs" / "stage2_v1.yaml").read_text(encoding="utf-8"))
    return root, prep_cfg, stage2_cfg


def load_gpu_bundle(
    *,
    repo_root: str | Path | None = None,
    models_dir: str | Path | None = None,
    device: str = "auto",
    lite_mode: bool | None = None,
    load_detector: bool = True,
) -> GPUModelBundle:
    """Load PyTorch neural models onto the target device."""
    root, prep_cfg, stage2_cfg = _resolve_configs(repo_root)
    classes = tuple(stage2_cfg["classes"])
    resolved_device = _resolve_device(device)
    if lite_mode is None:
        lite_mode = os.environ.get("DEPLOY_MODE", "full").strip().lower() == "lite"

    weights_dir = ensure_models_downloaded(models_dir, lite_mode=lite_mode)

    m2a_cfg = stage2_cfg["m2a_convnext"]
    m2a_img_size = int(m2a_cfg["img_size"])
    m2a_model, m2a_norm = _load_dl_classifier(
        ckpt_path=weights_dir / "M2a_ConvNeXtV2_Tiny" / "best_model.pt",
        backbone_name=str(m2a_cfg["backbone"]),
        num_classes=len(classes),
        img_size=m2a_img_size,
        dropout=float(m2a_cfg["dropout"]),
        device=resolved_device,
    )

    if lite_mode:
        return GPUModelBundle(
            classes=classes,
            prep_cfg=prep_cfg,
            device=resolved_device,
            lite_mode=True,
            m2a_model=m2a_model,
            m2a_img_size=m2a_img_size,
            m2a_norm=m2a_norm,
        )

    m2b_cfg = stage2_cfg["m2b_dinov2"]
    m2b_img_size = int(m2b_cfg["img_size"])
    m2b_model, m2b_norm = _load_dl_classifier(
        ckpt_path=weights_dir / "M2b_DINOv2_Base" / "best_model.pt",
        backbone_name=str(m2b_cfg["backbone"]),
        num_classes=len(classes),
        img_size=m2b_img_size,
        dropout=float(m2b_cfg["dropout"]),
        device=resolved_device,
    )

    m1_cfg = stage2_cfg["m1_xgboost"]
    m1_img_size = int(m1_cfg["img_size"])
    m1_backbone = _create_timm_backbone(
        str(m1_cfg["backbone"]),
        pretrained=True,
        img_size=m1_img_size,
        grad_checkpointing=False,
    )
    for param in m1_backbone.parameters():
        param.requires_grad_(False)
    m1_backbone.to(resolved_device)
    m1_backbone.eval()
    m1_norm = _resolve_backbone_norm(m1_backbone)

    detector: AnimalDetector | None = None
    if load_detector:
        try:
            det_path = ensure_detector_downloaded(models_dir)
            detector = AnimalDetector(det_path, device=resolved_device)
        except Exception as exc:
            LOGGER.warning("MegaDetector V6 unavailable (%s); falling back to Path_B", exc)

    return GPUModelBundle(
        classes=classes,
        prep_cfg=prep_cfg,
        device=resolved_device,
        lite_mode=False,
        m2a_model=m2a_model,
        m2a_img_size=m2a_img_size,
        m2a_norm=m2a_norm,
        m2b_model=m2b_model,
        m2b_img_size=m2b_img_size,
        m2b_norm=m2b_norm,
        m1_backbone=m1_backbone,
        m1_img_size=m1_img_size,
        m1_norm=m1_norm,
        detector=detector,
    )


def load_cpu_bundle(
    *,
    repo_root: str | Path | None = None,
    models_dir: str | Path | None = None,
    lite_mode: bool | None = None,
    gpu_bundle: GPUModelBundle | None = None,
    temp_a: float = DEFAULT_TEMP_A,
    temp_b: float = DEFAULT_TEMP_B,
) -> CPUModelBundle:
    """Load CPU-only PCA/XGBoost artifacts and metadata without touching CUDA."""
    _, prep_cfg, stage2_cfg = _resolve_configs(repo_root)
    classes = tuple(stage2_cfg["classes"])
    if lite_mode is None:
        lite_mode = (
            gpu_bundle.lite_mode
            if gpu_bundle is not None
            else os.environ.get("DEPLOY_MODE", "full").strip().lower() == "lite"
        )

    m2a_cfg = stage2_cfg["m2a_convnext"]
    m2b_cfg = stage2_cfg["m2b_dinov2"]
    m1_cfg = stage2_cfg["m1_xgboost"]

    if gpu_bundle is not None:
        m2a_norm = gpu_bundle.m2a_norm
        m2b_norm = gpu_bundle.m2b_norm
        m1_norm = gpu_bundle.m1_norm
        detector_available = gpu_bundle.detector is not None
    else:
        m2a_dummy = _create_timm_backbone(
            str(m2a_cfg["backbone"]), pretrained=False, img_size=int(m2a_cfg["img_size"])
        )
        m2a_norm = _resolve_backbone_norm(m2a_dummy)
        m2b_dummy = _create_timm_backbone(
            str(m2b_cfg["backbone"]), pretrained=False, img_size=int(m2b_cfg["img_size"])
        )
        m2b_norm = _resolve_backbone_norm(m2b_dummy)
        m1_norm = m2b_norm
        detector_available = False

    if lite_mode:
        return CPUModelBundle(
            classes=classes,
            prep_cfg=prep_cfg,
            lite_mode=True,
            temp_a=float(temp_a),
            temp_b=float(temp_b),
            m2a_img_size=int(m2a_cfg["img_size"]),
            m2a_norm=m2a_norm,
            detector_available=detector_available,
        )

    weights_dir = ensure_models_downloaded(models_dir, lite_mode=False)
    with open(weights_dir / "M1_XGBoost" / "visual_pca.pkl", "rb") as fh:
        pca_payload = pickle.load(fh)
    m1_scaler = pca_payload["scaler"]
    m1_pca = pca_payload["pca"]

    m1_xgb = xgb.XGBClassifier()
    m1_xgb.load_model(str(weights_dir / "M1_XGBoost" / "xgb_model.json"))
    # Avoid OpenMP threadpool spin-up overhead on single-burst 1-8 row batches.
    m1_xgb.set_params(n_jobs=1)

    return CPUModelBundle(
        classes=classes,
        prep_cfg=prep_cfg,
        lite_mode=False,
        temp_a=float(temp_a),
        temp_b=float(temp_b),
        m2a_img_size=int(m2a_cfg["img_size"]),
        m2a_norm=m2a_norm,
        m2b_img_size=int(m2b_cfg["img_size"]),
        m2b_norm=m2b_norm,
        m1_img_size=int(m1_cfg["img_size"]),
        m1_norm=m1_norm,
        m1_scaler=m1_scaler,
        m1_pca=m1_pca,
        m1_xgb=m1_xgb,
        detector_available=detector_available,
    )


def load_model_bundle(
    *,
    repo_root: str | Path | None = None,
    models_dir: str | Path | None = None,
    device: str = "auto",
    lite_mode: bool | None = None,
    load_detector: bool = True,
    temp_a: float = DEFAULT_TEMP_A,
    temp_b: float = DEFAULT_TEMP_B,
) -> ModelBundle:
    """Ensure model weights exist and load Stage 2 + Stage 3 inference components."""
    gpu_bundle = load_gpu_bundle(
        repo_root=repo_root,
        models_dir=models_dir,
        device=device,
        lite_mode=lite_mode,
        load_detector=load_detector,
    )
    cpu_bundle = load_cpu_bundle(
        repo_root=repo_root,
        models_dir=models_dir,
        lite_mode=gpu_bundle.lite_mode,
        gpu_bundle=gpu_bundle,
        temp_a=temp_a,
        temp_b=temp_b,
    )
    return ModelBundle(
        classes=gpu_bundle.classes,
        prep_cfg=gpu_bundle.prep_cfg,
        device=gpu_bundle.device,
        lite_mode=gpu_bundle.lite_mode,
        temp_a=cpu_bundle.temp_a,
        temp_b=cpu_bundle.temp_b,
        m2a_model=gpu_bundle.m2a_model,
        m2a_img_size=gpu_bundle.m2a_img_size,
        m2a_norm=gpu_bundle.m2a_norm,
        m2b_model=gpu_bundle.m2b_model,
        m2b_img_size=gpu_bundle.m2b_img_size,
        m2b_norm=gpu_bundle.m2b_norm,
        m1_backbone=gpu_bundle.m1_backbone,
        m1_img_size=gpu_bundle.m1_img_size,
        m1_norm=gpu_bundle.m1_norm,
        m1_scaler=cpu_bundle.m1_scaler,
        m1_pca=cpu_bundle.m1_pca,
        m1_xgb=cpu_bundle.m1_xgb,
        detector=gpu_bundle.detector,
    )
