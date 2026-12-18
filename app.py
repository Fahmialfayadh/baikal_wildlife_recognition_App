"""FastAPI server and lightweight static UI for Baikal wildlife burst recognition."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

import spaces
import gradio as gr
import numpy as np
import yaml
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from gradio.oauth import OAUTH_CLIENT_SECRET, attach_oauth, require_oauth_token
from gradio.utils import get_space
from PIL import Image
from spaces.zero import context as zerogpu_context
from spaces.zero.errors import (
    ZeroGPUClientError,
    ZeroGPUIllegalDuration,
    ZeroGPUPendingCreditsExceeded,
    ZeroGPUQueueTimeout,
    ZeroGPUQuotaExceeded,
    ZeroGPUTaskAborted,
    ZeroGPUTaskException,
)
from starlette.middleware.sessions import SessionMiddleware

REPO_ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.config import load_config  # noqa: E402
from src.data.geometry import Box  # noqa: E402
from src.deploy.fuzzy_engine import FuzzyBundle, load_fuzzy_bundle, run_fuzzy_inference  # noqa: E402
from src.deploy.inference import (  # noqa: E402
    RARE_SPECIES,
    finalize_stage3_from_gpu,
    run_gpu_stage,
)
from src.deploy.model_loader import (  # noqa: E402
    DEFAULT_TEMP_A,
    DEFAULT_TEMP_B,
    CPUModelBundle,
    GPUModelBundle,
    load_cpu_bundle,
    load_gpu_bundle,
)
from src.deploy.preprocessing import (  # noqa: E402
    PreprocessedFrame,
    build_preprocessed_frame,
    crop_model_input,
    ensure_rgb,
    preprocess_pil_image,
)
from src.stage2.data import TABULAR_FEATURE_COLUMNS  # noqa: E402

STATIC_DIR = REPO_ROOT / "static"
ASSETS_DIR = REPO_ROOT / "assets"
DEFAULT_LITE_MODE = os.environ.get("BAIKAL_LITE_MODE", "0").strip() == "1"
SKIP_PRELOAD = os.environ.get("BAIKAL_SKIP_PRELOAD", "0").strip() == "1"


class _AppState:
    def __init__(self) -> None:
        self.gpu_bundle: GPUModelBundle | None = None
        self.cpu_bundle: CPUModelBundle | None = None
        self.fuzzy_bundle: FuzzyBundle | None = None

    def get_gpu_bundle(self, *, lite_mode: bool | None = None) -> GPUModelBundle:
        if self.gpu_bundle is None:
            resolved_lite = DEFAULT_LITE_MODE if lite_mode is None else lite_mode
            self.gpu_bundle = load_gpu_bundle(
                repo_root=REPO_ROOT,
                lite_mode=resolved_lite,
            )
        return self.gpu_bundle

    def get_cpu_bundle(self) -> CPUModelBundle:
        if self.cpu_bundle is None:
            self.cpu_bundle = load_cpu_bundle(
                repo_root=REPO_ROOT,
                lite_mode=self.gpu_bundle.lite_mode if self.gpu_bundle else DEFAULT_LITE_MODE,
                gpu_bundle=self.gpu_bundle,
            )
        return self.cpu_bundle

    def get_fuzzy_bundle(self) -> FuzzyBundle:
        if self.fuzzy_bundle is None:
            self.fuzzy_bundle = load_fuzzy_bundle(repo_root=REPO_ROOT)
        return self.fuzzy_bundle


STATE = _AppState()

# Load CUDA neural models on the main thread at module import time so ZeroGPU's
# TorchFunctionMode tracks every tensor before ZeroGPUMiddleware runs zerogpu_startup()
# -> torch.pack() during ASGI lifespan.startup. CPU-only XGBoost/Fuzzy stay deferred.
if not SKIP_PRELOAD:
    STATE.get_gpu_bundle(lite_mode=DEFAULT_LITE_MODE)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not SKIP_PRELOAD:
        STATE.get_gpu_bundle(lite_mode=DEFAULT_LITE_MODE)
        STATE.get_cpu_bundle()
        STATE.get_fuzzy_bundle()
    yield


app = FastAPI(
    title="Baikal Wildlife Recognition API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
if ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


def _encode_preview_jpeg(img: Image.Image, max_side: int = 640) -> str:
    preview = img.copy()
    preview.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    preview.convert("RGB").save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_manual_boxes(
    boxes_json: str | None,
    count: int,
) -> list[tuple[Box | None, float]] | None:
    if not boxes_json:
        return None
    try:
        raw = json.loads(boxes_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"boxes_json tidak valid: {exc}") from exc
    if not isinstance(raw, list) or len(raw) != count:
        raise ValueError("Panjang boxes_json harus sama dengan jumlah file.")

    parsed: list[tuple[Box | None, float]] = []
    for item in raw:
        if item is None:
            parsed.append((None, 0.0))
            continue
        if not isinstance(item, dict):
            raise ValueError("Setiap kotak manual harus berupa objek atau null.")
        try:
            box = Box(
                float(item["x0"]),
                float(item["y0"]),
                float(item["x1"]),
                float(item["y1"]),
            )
            conf = float(item.get("conf", 1.0))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Kotak manual tidak valid: {exc}") from exc
        parsed.append((box if box.is_valid() else None, conf))
    return parsed


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="static/index.html tidak ditemukan.")
    return FileResponse(index_path)


@app.get("/health")
async def health() -> dict[str, Any]:
    gpu_bundle = STATE.gpu_bundle
    cpu_bundle = STATE.cpu_bundle
    loaded_modes: list[bool] = []
    if gpu_bundle is not None:
        loaded_modes = [True] if gpu_bundle.lite_mode else [False, True]
    meta_bundle = gpu_bundle or cpu_bundle
    return {
        "status": "ok",
        "models_loaded": gpu_bundle is not None and cpu_bundle is not None,
        "loaded_lite_modes": loaded_modes,
        "device": gpu_bundle.device if gpu_bundle else None,
        "fuzzy_loaded": STATE.fuzzy_bundle is not None,
        "detector_available": bool(
            (gpu_bundle and gpu_bundle.detector is not None)
            or (cpu_bundle and cpu_bundle.detector_available)
        ),
        "classes": list(meta_bundle.classes) if meta_bundle else [],
    }


@app.get("/api/pipeline")
async def pipeline_info() -> dict[str, Any]:
    prep_cfg = load_config(REPO_ROOT / "configs" / "preprocess_v1.yaml")
    stage2_cfg = yaml.safe_load((REPO_ROOT / "configs" / "stage2_v1.yaml").read_text(encoding="utf-8"))
    fuzzy_bundle = STATE.get_fuzzy_bundle()
    consequents = fuzzy_bundle.model.base_tsk_.consequents_
    rules = [
        {
            "rank": int(row["rank"]),
            "iteration": int(row["iteration"]),
            "rule_id": int(row["rule_id"]),
            "premise_text": str(row["premise_text"]),
            "consequent": [
                round(float(c), 4)
                for c in consequents[int(row["rule_id"])]
            ] if consequents is not None else [],
            "weighted_error": float(row["weighted_error"]),
            "beta": float(row["beta"]),
            "voting_strength": float(row["voting_strength"]),
        }
        for row in fuzzy_bundle.star_rules_df.to_dict(orient="records")
    ]
    return {
        "classes": list(stage2_cfg["classes"]),
        "rare_species": sorted(RARE_SPECIES),
        "preprocess": {
            "route_conf_floor": float(prep_cfg.geometry.route_conf_floor),
            "path_a_margin": float(prep_cfg.geometry.path_a_margin),
            "path_b_bottom_strip": float(prep_cfg.geometry.path_b_bottom_strip),
            "output_size": int(prep_cfg.geometry.output_size),
            "tabular_features": list(TABULAR_FEATURE_COLUMNS),
        },
        "models": {
            "detector": "MDV6-yolov10-e",
            "m2a_convnext": {
                "backbone": stage2_cfg["m2a_convnext"]["backbone"],
                "img_size": int(stage2_cfg["m2a_convnext"]["img_size"]),
                "tau": float(stage2_cfg["m2a_convnext"]["tau"]),
            },
            "m2b_dinov2": {
                "backbone": stage2_cfg["m2b_dinov2"]["backbone"],
                "img_size": int(stage2_cfg["m2b_dinov2"]["img_size"]),
                "tau": float(stage2_cfg["m2b_dinov2"]["tau"]),
            },
            "m1_xgboost": {
                "backbone": stage2_cfg["m1_xgboost"]["backbone"],
                "img_size": int(stage2_cfg["m1_xgboost"]["img_size"]),
                "pca_components": int(stage2_cfg["m1_xgboost"]["pca_components"]),
                "n_estimators": int(stage2_cfg["m1_xgboost"]["n_estimators"]),
                "max_depth": int(stage2_cfg["m1_xgboost"]["max_depth"]),
            },
        },
        "calibration": {
            "temperature_a": DEFAULT_TEMP_A,
            "temperature_b": DEFAULT_TEMP_B,
            "triage_standard_threshold": 30.0,
            "triage_critical_threshold": 65.0,
        },
        "fuzzy": {
            "n_mfs": 3,
            "lambda_reg": 0.01,
            "sigma_init": 0.20,
            "max_iter": 27,
            "selected_rules_count": len(rules),
            "star_rules": rules,
        },
    }


def _gpu_forward_duration(gpu_payload: dict[str, Any]) -> int:
    items = gpu_payload.get("raw_images") or gpu_payload.get("crops_384") or []
    frame_count = len(items) if isinstance(items, list) else 1
    return min(60, max(10, 8 + 2 * frame_count))


@spaces.GPU(duration=_gpu_forward_duration)
def _run_gpu_forward(gpu_payload: dict[str, Any]) -> dict[str, Any]:
    """Run ONLY PyTorch CUDA models (detector + Stage 2 neural networks) inside ZeroGPU."""
    gpu_bundle = STATE.get_gpu_bundle()
    lite_mode = bool(gpu_payload.get("lite_mode", False))
    use_detector = bool(gpu_payload.get("use_detector", False))
    conf_floor = float(gpu_payload.get("conf_floor", 0.15))

    det_metadata: list[tuple[tuple[float, float, float, float] | None, float, int]] | None = None
    returned_crops_384: list[np.ndarray] | None = None

    if use_detector and gpu_bundle.detector is not None:
        raw_images: list[bytes] = gpu_payload["raw_images"]
        rgb_images = [
            ensure_rgb(Image.open(io.BytesIO(raw)))
            for raw in raw_images
        ]
        det_outcomes = gpu_bundle.detector.detect_batch(rgb_images, conf_floor=conf_floor)

        crop_images: list[Image.Image] = []
        det_metadata = []
        returned_crops_384 = []
        for rgb, det in zip(rgb_images, det_outcomes):
            crop_384, _, _, active_box, active_conf, active_dets = crop_model_input(
                rgb,
                prep_cfg=gpu_bundle.prep_cfg,
                box=det.box,
                det_conf=det.conf,
                num_detections=det.num_detections,
                force_path_b=False,
            )
            crop_images.append(crop_384)
            returned_crops_384.append(np.asarray(crop_384, dtype=np.uint8))
            box_tuple = (
                (active_box.x0, active_box.y0, active_box.x1, active_box.y1)
                if active_box is not None
                else None
            )
            det_metadata.append((box_tuple, active_conf, active_dets))
    else:
        crops_arr: list[np.ndarray] = gpu_payload["crops_384"]
        crop_images = [Image.fromarray(arr, mode="RGB") for arr in crops_arr]

    gpu_outputs = run_gpu_stage(gpu_bundle, crop_images, lite_mode=lite_mode)
    result: dict[str, Any] = {
        "logits_dl1": gpu_outputs["logits_dl1"],
        "logits_dl2": gpu_outputs.get("logits_dl2"),
        "embeddings": gpu_outputs.get("embeddings"),
    }
    if det_metadata is not None and returned_crops_384 is not None:
        result["det_metadata"] = det_metadata
        result["crops_384"] = returned_crops_384
    return result


def _decode_raw_images(raw_files: list[tuple[str, bytes]]) -> list[tuple[str, Image.Image]]:
    decoded: list[tuple[str, Image.Image]] = []
    for frame_index, (filename, raw_bytes) in enumerate(raw_files, start=1):
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                rgb = ensure_rgb(img).copy()
        except Exception as exc:
            raise ValueError(f"Gagal membaca gambar '{filename}': {exc}") from exc
        decoded.append((filename or f"frame_{frame_index}.jpg", rgb))
    return decoded


def _execute_prediction(
    raw_files: list[tuple[str, bytes]],
    *,
    routing_mode: str,
    aggregation_mode: str,
    lite_mode: bool,
    boxes_json: str | None,
    status_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    if routing_mode not in {"auto", "path_b", "manual"}:
        raise ValueError(f"routing_mode tidak valid: {routing_mode}")
    if aggregation_mode not in {"fuzzy", "simple"}:
        raise ValueError(f"aggregation_mode tidak valid: {aggregation_mode}")
    if not isinstance(lite_mode, bool):
        raise ValueError("lite_mode harus berupa boolean.")
    if boxes_json is not None and not isinstance(boxes_json, str):
        raise ValueError("boxes_json harus berupa teks atau null.")
    if not raw_files:
        raise ValueError("Minimal satu gambar harus diberikan untuk inference.")

    t0 = time.perf_counter()
    gpu_bundle = STATE.get_gpu_bundle(lite_mode=lite_mode)
    if gpu_bundle.lite_mode and not lite_mode:
        raise ValueError("Server berjalan dalam BAIKAL_LITE_MODE=1 sehingga hanya mode Ringan yang tersedia.")

    cpu_bundle = STATE.get_cpu_bundle()
    manual_boxes = _parse_manual_boxes(boxes_json, len(raw_files))
    decoded_images = _decode_raw_images(raw_files)
    filenames = [name for name, _ in decoded_images]
    rgb_images = [img for _, img in decoded_images]

    use_detector = routing_mode == "auto" and (
        gpu_bundle.detector is not None or cpu_bundle.detector_available
    )
    preps: list[PreprocessedFrame] = []

    if use_detector:
        if status_cb is not None:
            status_cb("Menjalankan MegaDetector V6 dan model klasifikasi...")
        gpu_res = _run_gpu_forward({
            "use_detector": True,
            "lite_mode": lite_mode,
            "conf_floor": float(cpu_bundle.prep_cfg.geometry.route_conf_floor),
            "raw_images": [raw for _, raw in raw_files],
        })
        det_metadata = gpu_res["det_metadata"]
        crops_384 = gpu_res["crops_384"]
        for rgb, (box_tuple, active_conf, active_dets), crop_arr in zip(
            rgb_images, det_metadata, crops_384
        ):
            active_box = Box(*box_tuple) if box_tuple is not None else None
            use_path_a = active_box is not None
            route = "Path_A" if use_path_a else "Path_B"
            preps.append(
                build_preprocessed_frame(
                    rgb,
                    prep_cfg=cpu_bundle.prep_cfg,
                    letterbox_384=Image.fromarray(crop_arr, mode="RGB"),
                    route=route,
                    use_path_a=use_path_a,
                    active_box=active_box,
                    active_conf=float(active_conf),
                    active_dets=int(active_dets),
                )
            )
    else:
        for idx, rgb in enumerate(rgb_images):
            if routing_mode == "manual":
                box, det_conf = manual_boxes[idx] if manual_boxes is not None else (None, 0.0)
                num_dets = 1 if box is not None else 0
                force_path_b = False
            else:
                box, det_conf, num_dets, force_path_b = None, 0.0, 0, True
            preps.append(
                preprocess_pil_image(
                    rgb,
                    prep_cfg=cpu_bundle.prep_cfg,
                    box=box,
                    det_conf=det_conf,
                    num_detections=num_dets,
                    force_path_b=force_path_b,
                )
            )
        if status_cb is not None:
            status_cb("Menjalankan inferensi model pada GPU...")
        gpu_res = _run_gpu_forward({
            "use_detector": False,
            "lite_mode": lite_mode,
            "crops_384": [np.asarray(prep.letterbox_384, dtype=np.uint8) for prep in preps],
        })

    if status_cb is not None:
        status_cb("Menghitung kalibrasi, XGBoost, dan agregasi burst...")

    stage3_res = finalize_stage3_from_gpu(
        filenames,
        preps,
        gpu_res,
        cpu_bundle,
        lite_mode=lite_mode,
    )

    fuzzy_res = None
    if aggregation_mode == "fuzzy":
        fuzzy_bundle = STATE.get_fuzzy_bundle()
        fuzzy_res = run_fuzzy_inference(stage3_res, fuzzy_bundle, cpu_bundle.classes)

    classes = cpu_bundle.classes
    active_probs = fuzzy_res.burst_probs if fuzzy_res is not None else stage3_res.burst_probs
    sorted_probs = [
        {"class": cls_name, "prob": float(active_probs[idx])}
        for idx, cls_name in sorted(
            enumerate(classes),
            key=lambda item: float(active_probs[item[0]]),
            reverse=True,
        )
    ]

    frames_payload: list[dict[str, Any]] = []
    for idx, frame in enumerate(stage3_res.frames):
        orig_img = rgb_images[idx]
        prep = frame.preprocessed
        model_votes = {
            model_name: {
                "pred_class": classes[int(probs.argmax())],
                "confidence": float(probs.max()),
                "probs": {
                    class_name: float(probs[class_idx])
                    for class_idx, class_name in enumerate(classes)
                },
            }
            for model_name, probs in frame.model_probs.items()
        }

        frame_entry: dict[str, Any] = {
            "filename": frame.filename,
            "path": prep.route,
            "det_conf": float(prep.det_conf),
            "num_detections": int(prep.quality.num_detections),
            "box": [prep.box.x0, prep.box.y0, prep.box.x1, prep.box.y1] if prep.box else None,
            "image_size": [orig_img.width, orig_img.height],
            "quality": {
                "is_ir_grayscale": bool(prep.quality.is_ir_grayscale),
                "mean_luminance": round(float(prep.quality.mean_luminance), 1),
                "laplacian_sharpness": round(float(prep.quality.laplacian_sharpness), 1),
                "local_contrast": round(float(prep.quality.local_contrast), 1),
                "bbox_area_ratio": round(float(prep.quality.bbox_area_ratio), 4),
            },
            "pred_class": frame.pred_class,
            "confidence": float(frame.confidence),
            "model_votes": model_votes,
            "preview_data_url": _encode_preview_jpeg(prep.preview_original),
            "crop_data_url": _encode_preview_jpeg(prep.letterbox_384, max_side=512),
        }
        if fuzzy_res is not None:
            fuzzy_frame = fuzzy_res.frames[idx]
            frame_entry["fuzzy"] = {
                "w_fuzzy": float(fuzzy_frame.w_fuzzy),
                "margin_dl": float(fuzzy_frame.margin_dl),
                "margin_xgb": float(fuzzy_frame.margin_xgb),
                "cosine_sim": float(fuzzy_frame.cosine_sim),
                "pred_class": fuzzy_frame.pred_class,
                "confidence": float(fuzzy_frame.confidence),
            }
        frames_payload.append(frame_entry)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "pred_class": fuzzy_res.pred_class if fuzzy_res else stage3_res.pred_class,
        "confidence": float(fuzzy_res.confidence if fuzzy_res else stage3_res.confidence),
        "status": fuzzy_res.triage_status if fuzzy_res else stage3_res.status,
        "is_rare_species": bool(
            fuzzy_res.is_rare_species if fuzzy_res else stage3_res.is_rare_species
        ),
        "models_agree": bool(stage3_res.models_agree),
        "aggregation_mode": aggregation_mode,
        "routing_mode": routing_mode,
        "lite_mode": lite_mode,
        "detector_used": bool(use_detector),
        "triage_score": float(fuzzy_res.triage_score) if fuzzy_res else None,
        "mean_reliability": float(fuzzy_res.mean_reliability) if fuzzy_res else None,
        "stage3_baseline": {
            "pred_class": stage3_res.pred_class,
            "confidence": float(stage3_res.confidence),
            "status": stage3_res.status,
        },
        "class_probabilities": sorted_probs,
        "frames": frames_payload,
        "latency_ms": latency_ms,
    }


def run_gpu_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    """Gradio-compatible JSON entrypoint delegating GPU work cleanly to _run_gpu_forward."""
    if not isinstance(payload, dict):
        raise ValueError("Payload prediksi harus berupa objek.")

    routing_mode = payload.get("routing_mode")
    aggregation_mode = payload.get("aggregation_mode")
    lite_mode = payload.get("lite_mode")
    boxes_json = payload.get("boxes_json")
    file_payloads = payload.get("files")

    if not isinstance(file_payloads, list) or not file_payloads:
        raise ValueError("Minimal satu gambar harus diberikan untuk inference.")

    raw_files: list[tuple[str, bytes]] = []
    for frame_index, file_payload in enumerate(file_payloads, start=1):
        if not isinstance(file_payload, dict):
            raise ValueError("Data gambar harus berupa objek.")
        filename = file_payload.get("filename")
        image_base64 = file_payload.get("image_base64")
        if not isinstance(filename, str) or not isinstance(image_base64, str):
            raise ValueError("Nama file dan data gambar wajib tersedia.")
        try:
            raw_bytes = base64.b64decode(image_base64, validate=True)
        except Exception as exc:
            raise ValueError(f"Gagal membaca gambar '{filename}': {exc}") from exc
        raw_files.append((filename or f"frame_{frame_index}.jpg", raw_bytes))

    return _execute_prediction(
        raw_files,
        routing_mode=str(routing_mode),
        aggregation_mode=str(aggregation_mode),
        lite_mode=bool(lite_mode) if isinstance(lite_mode, bool) else lite_mode,  # type: ignore[arg-type]
        boxes_json=boxes_json,
    )


with gr.Blocks() as demo:
    gpu_payload = gr.JSON(label="Inference payload")
    gpu_result = gr.JSON(label="Inference result")
    gr.Button("Run inference on ZeroGPU").click(
        fn=run_gpu_prediction,
        inputs=gpu_payload,
        outputs=gpu_result,
        api_name="predict",
    )


@app.get("/_gpu/login/huggingface", include_in_schema=False)
async def legacy_login_redirect(request: Request) -> RedirectResponse:
    target = "/login/huggingface"
    if request.url.query:
        target = f"{target}?{request.url.query}"
    return RedirectResponse(target)


app = gr.mount_gradio_app(app, demo, path="/_gpu", ssr_mode=False)

if get_space() is not None:
    attach_oauth(app)
else:
    oauth_session_secret = hashlib.sha256(
        f"{OAUTH_CLIENT_SECRET or ''}-v4".encode("utf-8")
    ).hexdigest()
    app.add_middleware(
        SessionMiddleware,
        secret_key=oauth_session_secret,
        same_site="none",
        https_only=True,
    )


def _prediction_context(request: Request) -> zerogpu_context.ZeroGPUContext:
    base_ctx = zerogpu_context.get()
    headers = dict(base_ctx.headers or {})
    try:
        oauth_token = require_oauth_token(request)
    except HTTPException as exc:
        if exc.status_code != 401:
            raise
    else:
        headers["x-ip-token"] = oauth_token

    return zerogpu_context.ZeroGPUContext(
        log_emitter=base_ctx.log_emitter,
        worker_contextualizer=base_ctx.worker_contextualizer,
        disconnect_detector=base_ctx.disconnect_detector,
        connection_state=base_ctx.connection_state,
        server_ports=base_ctx.server_ports,
        headers=headers,
    )


async def _read_validated_uploads(
    files: list[UploadFile],
    routing_mode: str,
    aggregation_mode: str,
    boxes_json: str | None,
) -> list[tuple[str, bytes]]:
    if not files:
        raise HTTPException(status_code=400, detail="Minimal satu gambar harus diunggah.")
    if routing_mode not in {"auto", "path_b", "manual"}:
        raise HTTPException(status_code=400, detail=f"routing_mode tidak valid: {routing_mode}")
    if aggregation_mode not in {"fuzzy", "simple"}:
        raise HTTPException(status_code=400, detail=f"aggregation_mode tidak valid: {aggregation_mode}")

    raw_files: list[tuple[str, bytes]] = []
    for upload in files:
        raw_bytes = await upload.read()
        if not raw_bytes:
            continue
        try:
            with Image.open(io.BytesIO(raw_bytes)) as image:
                image.verify()
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Gagal membaca gambar '{upload.filename}': {exc}",
            ) from exc
        raw_files.append((upload.filename or f"frame_{len(raw_files) + 1}.jpg", raw_bytes))

    if not raw_files:
        raise HTTPException(status_code=400, detail="Tidak ada berkas gambar valid yang terbaca.")

    try:
        _parse_manual_boxes(boxes_json, len(raw_files))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return raw_files


def _map_prediction_error(exc: Exception) -> tuple[int, str]:
    if isinstance(exc, ValueError):
        return 400, str(exc)
    if isinstance(exc, (ZeroGPUQuotaExceeded, ZeroGPUPendingCreditsExceeded)):
        return 429, str(exc)
    if isinstance(exc, ZeroGPUIllegalDuration):
        return 400, str(exc)
    if isinstance(exc, ZeroGPUQueueTimeout):
        return 503, str(exc)
    if isinstance(exc, ZeroGPUTaskAborted):
        return 504, "Worker ZeroGPU terhenti sebelum selesai. Silakan coba lagi."
    if isinstance(exc, ZeroGPUTaskException):
        inner = getattr(exc, "exception", None)
        if isinstance(inner, ValueError):
            return 400, str(inner)
        LOGGER.exception("ZeroGPU worker exception: %s", exc.detail.get("traceback", exc))
        return 500, f"Kesalahan saat inferensi GPU: {inner or exc}"
    if isinstance(exc, ZeroGPUClientError):
        if str(exc).casefold() == "expired zerogpu proxy token":
            return (
                401,
                "Sesi ZeroGPU kedaluwarsa. Muat ulang halaman, pilih gambar lagi, lalu coba kembali.",
            )
        return 503, str(exc)
    LOGGER.exception("Unexpected prediction error")
    return 500, str(exc) or "Inferensi gagal dijalankan."


@app.post("/api/predict")
async def predict(
    request: Request,
    files: list[UploadFile] = File(...),
    routing_mode: str = Form("auto"),
    aggregation_mode: str = Form("fuzzy"),
    lite_mode: bool = Form(False),
    boxes_json: str | None = Form(None),
) -> dict[str, Any]:
    raw_files = await _read_validated_uploads(files, routing_mode, aggregation_mode, boxes_json)
    prediction_ctx = _prediction_context(request)

    def run_with_ctx() -> dict[str, Any]:
        with zerogpu_context.set_context_var(prediction_ctx):
            return _execute_prediction(
                raw_files,
                routing_mode=routing_mode,
                aggregation_mode=aggregation_mode,
                lite_mode=lite_mode,
                boxes_json=boxes_json,
            )

    try:
        return await run_in_threadpool(run_with_ctx)
    except Exception as exc:
        status_code, detail = _map_prediction_error(exc)
        raise HTTPException(status_code=status_code, detail=detail) from exc


@app.post("/api/predict/stream")
async def predict_stream(
    request: Request,
    files: list[UploadFile] = File(...),
    routing_mode: str = Form("auto"),
    aggregation_mode: str = Form("fuzzy"),
    lite_mode: bool = Form(False),
    boxes_json: str | None = Form(None),
) -> StreamingResponse:
    raw_files = await _read_validated_uploads(files, routing_mode, aggregation_mode, boxes_json)

    loop = asyncio.get_running_loop()
    event_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    disconnected_flag = False
    base_ctx = _prediction_context(request)

    def push_event(event: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(event_queue.put_nowait, event)

    def push_status(message: str) -> None:
        push_event({"type": "status", "message": message})

    def stream_log_emitter(log: zerogpu_context.ZeroGPULog) -> None:
        msg = log.get("message") or ""
        if msg:
            push_status(msg)

    stream_ctx = zerogpu_context.ZeroGPUContext(
        log_emitter=stream_log_emitter,
        worker_contextualizer=base_ctx.worker_contextualizer,
        disconnect_detector=lambda: disconnected_flag,
        connection_state=base_ctx.connection_state,
        server_ports=base_ctx.server_ports,
        headers=base_ctx.headers,
    )

    def run_with_ctx() -> dict[str, Any]:
        with zerogpu_context.set_context_var(stream_ctx):
            return _execute_prediction(
                raw_files,
                routing_mode=routing_mode,
                aggregation_mode=aggregation_mode,
                lite_mode=lite_mode,
                boxes_json=boxes_json,
                status_cb=push_status,
            )

    async def worker_task() -> None:
        try:
            result = await run_in_threadpool(run_with_ctx)
            await event_queue.put({"type": "result", "data": result})
        except Exception as exc:
            status_code, detail = _map_prediction_error(exc)
            await event_queue.put({"type": "error", "status": status_code, "detail": detail})
        finally:
            await event_queue.put(None)

    async def event_generator():
        nonlocal disconnected_flag
        task = asyncio.create_task(worker_task())
        try:
            yield json.dumps({"type": "status", "message": "Menyiapkan gambar dan antrean GPU..."}) + "\n"
            while True:
                if await request.is_disconnected():
                    disconnected_flag = True
                    break
                try:
                    item = await asyncio.wait_for(event_queue.get(), timeout=3.0)
                except asyncio.TimeoutError:
                    yield json.dumps({"type": "ping"}) + "\n"
                    continue
                if item is None:
                    break
                yield json.dumps(item) + "\n"
        finally:
            disconnected_flag = True
            if not task.done():
                task.cancel()

    return StreamingResponse(
        event_generator(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
