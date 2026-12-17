"""Shared download helper for Stage 1 detector & Stage 2 deployment weights."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

MODEL_ARTIFACTS: dict[str, str] = {
    "M2a_ConvNeXtV2_Tiny/best_model.pt": "1ROuFTICPC-Cr6tfbjDMNNqAm1wChZpoL",
    "M2b_DINOv2_Base/best_model.pt": "1yVufL3TN-oCTxolrHJPWiKR7HLD6hoRg",
    "M1_XGBoost/xgb_model.json": "1JW6WtikUX0xsbpUGTMDDQopv72n3sQ4_",
    "M1_XGBoost/visual_pca.pkl": "15uAuTnQuLqvczSecW9vqmBBELfs1aSjt",
}

LITE_ARTIFACTS: tuple[str, ...] = ("M2a_ConvNeXtV2_Tiny/best_model.pt",)

MDV6_FILENAME = "MDV6-yolov10-e.pt"
MDV6_ZENODO_URL = (
    "https://zenodo.org/records/15398270/files/MDV6-yolov10-e.pt?download=1"
)


def default_models_dir() -> Path:
    """Return the default local directory holding Stage 2 deployment weights."""
    return Path(__file__).resolve().parents[2] / "models" / "stage2_v1"


def default_detector_path(models_dir: str | Path | None = None) -> Path:
    """Return the local path for MegaDetector V6 weights (``models/stage1/MDV6-yolov10-e.pt``)."""
    stage2_dir = Path(models_dir) if models_dir else default_models_dir()
    return stage2_dir.parent / "stage1" / MDV6_FILENAME


def ensure_models_downloaded(
    models_dir: str | Path | None = None,
    *,
    lite_mode: bool = False,
    hf_repo: str | None = None,
    hf_token: str | None = None,
) -> Path:
    """Ensure required Stage 2 model artifacts exist locally, downloading any missing files."""
    target_root = Path(models_dir) if models_dir else default_models_dir()
    target_root.mkdir(parents=True, exist_ok=True)

    repo_id = (hf_repo or os.environ.get("HF_MODEL_REPO", "")).strip()
    token = (hf_token or os.environ.get("HF_TOKEN", "")).strip() or None
    keys = LITE_ARTIFACTS if lite_mode else tuple(MODEL_ARTIFACTS.keys())

    for rel_path in keys:
        dest = target_root / rel_path
        if dest.is_file() and dest.stat().st_size > 0:
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")

        if repo_id:
            from huggingface_hub import hf_hub_download

            cached = hf_hub_download(repo_id=repo_id, filename=rel_path, token=token)
            shutil.copyfile(cached, tmp)
        else:
            import gdown

            gdown.download(id=MODEL_ARTIFACTS[rel_path], output=str(tmp), quiet=False)

        if not tmp.is_file() or tmp.stat().st_size == 0:
            raise RuntimeError(f"Failed to download model artifact: {rel_path}")
        os.replace(tmp, dest)

    return target_root


def ensure_detector_downloaded(
    models_dir: str | Path | None = None,
    *,
    hf_repo: str | None = None,
    hf_token: str | None = None,
) -> Path:
    """Ensure ``MDV6-yolov10-e.pt`` exists locally, downloading from HF Repo or Zenodo."""
    dest = default_detector_path(models_dir)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")

    repo_id = (hf_repo or os.environ.get("HF_MODEL_REPO", "")).strip()
    token = (hf_token or os.environ.get("HF_TOKEN", "")).strip() or None

    downloaded_via_hf = False
    if repo_id:
        try:
            from huggingface_hub import hf_hub_download

            cached = hf_hub_download(
                repo_id=repo_id,
                filename=f"stage1/{MDV6_FILENAME}",
                token=token,
            )
            shutil.copyfile(cached, tmp)
            downloaded_via_hf = True
        except Exception:
            downloaded_via_hf = False

    if not downloaded_via_hf:
        import requests

        with requests.get(MDV6_ZENODO_URL, stream=True, timeout=180) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as handle:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)

    if not tmp.is_file() or tmp.stat().st_size == 0:
        raise RuntimeError(f"Failed to download detector weights: {MDV6_FILENAME}")
    os.replace(tmp, dest)
    return dest
