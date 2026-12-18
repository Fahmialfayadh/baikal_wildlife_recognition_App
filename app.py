"""FastAPI server and lightweight static UI for Baikal wildlife burst recognition."""

from __future__ import annotations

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
from typing import Any

import spaces
import gradio as gr
import yaml
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from gradio.oauth import OAUTH_CLIENT_SECRET, attach_oauth
from gradio.utils import get_space
from PIL import Image, ImageOps
from spaces.zero import context as zerogpu_context
from spaces.zero.errors import ZeroGPUClientError, ZeroGPUQuotaExceeded, ZeroGPUTaskAborted
from starlette.middleware.sessions import SessionMiddleware

REPO_ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger(__name__)


def _zerogpu_stub() -> None:
    """Stub @spaces.GPU function so the ZeroGPU startup scan sees a GPU function."""
    return None


def _zerogpu_handshake() -> None:
    if get_space() is None:
        return

    try:
        import spaces
        from spaces.zero import client as zero_client

        spaces.GPU(_zerogpu_stub)   # populate decorated_cache
        zero_client.startup_report()  # POST /startup-report to HF orchestrator
        LOGGER.info("ZeroGPU startup report sent.")
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("ZeroGPU handshake gagal: %r", exc)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.config import load_config  # noqa: E402
from src.data.geometry import Box  # noqa: E402
from src.deploy.fuzzy_engine import FuzzyBundle, load_fuzzy_bundle, run_fuzzy_inference  # noqa: E402
from src.deploy.inference import RARE_SPECIES, predict_frames  # noqa: E402
from src.deploy.model_loader import (  # noqa: E402
    DEFAULT_TEMP_A,
    DEFAULT_TEMP_B,
    ModelBundle,
    load_model_bundle,
)
from src.deploy.preprocessing import draw_box_preview  # noqa: E402
from src.stage2.data import TABULAR_FEATURE_COLUMNS  # noqa: E402

STATIC_DIR = REPO_ROOT / "static"
ASSETS_DIR = REPO_ROOT / "assets"


class _AppState:
    def __init__(self) -> None:
        self.model_bundles: dict[bool, ModelBundle] = {}
        self.fuzzy_bundle: FuzzyBundle | None = None

    def get_model_bundle(self, lite_mode: bool) -> ModelBundle:
        if lite_mode not in self.model_bundles:
            self.model_bundles[lite_mode] = load_model_bundle(
                repo_root=REPO_ROOT,
                lite_mode=lite_mode,
            )
        return self.model_bundles[lite_mode]

    def get_fuzzy_bundle(self) -> FuzzyBundle:
        if self.fuzzy_bundle is None:
            self.fuzzy_bundle = load_fuzzy_bundle(repo_root=REPO_ROOT)
        return self.fuzzy_bundle


STATE = _AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    default_lite = os.environ.get("BAIKAL_LITE_MODE", "0").strip() == "1"
    if os.environ.get("BAIKAL_SKIP_PRELOAD", "0").strip() != "1":
        STATE.get_model_bundle(lite_mode=default_lite)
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
    loaded_modes = list(STATE.model_bundles.keys())
    bundle = STATE.model_bundles.get(False) or STATE.model_bundles.get(True)
    return {
        "status": "ok",
        "models_loaded": bool(loaded_modes),
        "loaded_lite_modes": loaded_modes,
        "device": bundle.device if bundle else None,
        "fuzzy_loaded": STATE.fuzzy_bundle is not None,
        "detector_available": bool(bundle and bundle.detector is not None),
        "classes": list(bundle.classes) if bundle else [],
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


def _gpu_prediction_duration(payload: dict[str, Any]) -> int:
    files = payload.get("files")
    frame_count = len(files) if isinstance(files, list) else 1
    return min(300, max(60, 30 + 15 * frame_count))


@spaces.GPU(duration=_gpu_prediction_duration)
def run_gpu_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Payload prediksi harus berupa objek.")

    routing_mode = payload.get("routing_mode")
    aggregation_mode = payload.get("aggregation_mode")
    lite_mode = payload.get("lite_mode")
    boxes_json = payload.get("boxes_json")
    file_payloads = payload.get("files")

    if routing_mode not in {"auto", "path_b", "manual"}:
        raise ValueError(f"routing_mode tidak valid: {routing_mode}")
    if aggregation_mode not in {"fuzzy", "simple"}:
        raise ValueError(f"aggregation_mode tidak valid: {aggregation_mode}")
    if not isinstance(lite_mode, bool):
        raise ValueError("lite_mode harus berupa boolean.")
    if boxes_json is not None and not isinstance(boxes_json, str):
        raise ValueError("boxes_json harus berupa teks atau null.")
    if not isinstance(file_payloads, list) or not file_payloads:
        raise ValueError("Minimal satu gambar harus diberikan untuk inference.")

    t0 = time.perf_counter()
    images: list[tuple[str, Image.Image]] = []
    for frame_index, file_payload in enumerate(file_payloads, start=1):
        if not isinstance(file_payload, dict):
            raise ValueError("Data gambar harus berupa objek.")
        filename = file_payload.get("filename")
        image_base64 = file_payload.get("image_base64")
        if not isinstance(filename, str) or not isinstance(image_base64, str):
            raise ValueError("Nama file dan data gambar wajib tersedia.")
        try:
            raw_bytes = base64.b64decode(image_base64, validate=True)
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
        except Exception as exc:
            raise ValueError(f"Gagal membaca gambar '{filename}': {exc}") from exc
        images.append((filename or f"frame_{frame_index}.jpg", image))

    manual_boxes = _parse_manual_boxes(boxes_json, len(images))
    bundle = STATE.get_model_bundle(lite_mode=lite_mode)
    stage3_res = predict_frames(
        images,
        bundle,
        routing_mode=routing_mode,
        boxes=manual_boxes,
    )

    fuzzy_res = None
    if aggregation_mode == "fuzzy":
        fuzzy_bundle = STATE.get_fuzzy_bundle()
        fuzzy_res = run_fuzzy_inference(stage3_res, fuzzy_bundle, bundle.classes)

    classes = bundle.classes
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
        orig_img = images[idx][1]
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
        "detector_used": bool(bundle.detector is not None and routing_mode == "auto"),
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
async def legacy_oauth_login(request: Request) -> RedirectResponse:
    target = "/login/huggingface"
    if request.url.query:
        target = f"{target}?{request.url.query}"
    return RedirectResponse(target)


app = gr.mount_gradio_app(app, demo, path="/_gpu", ssr_mode=False)

_zerogpu_handshake()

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
    request_ip_token = request.headers.get("x-ip-token")
    if request_ip_token:
        headers["x-ip-token"] = request_ip_token

    return zerogpu_context.ZeroGPUContext(
        log_emitter=base_ctx.log_emitter,
        worker_contextualizer=base_ctx.worker_contextualizer,
        disconnect_detector=base_ctx.disconnect_detector,
        connection_state=base_ctx.connection_state,
        server_ports=base_ctx.server_ports,
        headers=headers,
    )


@app.post("/api/predict")
async def predict(
    request: Request,
    files: list[UploadFile] = File(...),
    routing_mode: str = Form("path_b"),
    aggregation_mode: str = Form("fuzzy"),
    lite_mode: bool = Form(False),
    boxes_json: str | None = Form(None),
) -> dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="Minimal satu gambar harus diunggah.")
    if routing_mode not in {"auto", "path_b", "manual"}:
        raise HTTPException(status_code=400, detail=f"routing_mode tidak valid: {routing_mode}")
    if aggregation_mode not in {"fuzzy", "simple"}:
        raise HTTPException(status_code=400, detail=f"aggregation_mode tidak valid: {aggregation_mode}")

    prediction_ctx = _prediction_context(request)

    image_payloads: list[dict[str, str]] = []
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
        image_payloads.append({
            "filename": upload.filename or f"frame_{len(image_payloads) + 1}.jpg",
            "image_base64": base64.b64encode(raw_bytes).decode("ascii"),
        })

    if not image_payloads:
        raise HTTPException(status_code=400, detail="Tidak ada berkas gambar valid yang terbaca.")

    try:
        _parse_manual_boxes(boxes_json, len(image_payloads))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    payload = {
        "files": image_payloads,
        "routing_mode": routing_mode,
        "aggregation_mode": aggregation_mode,
        "lite_mode": lite_mode,
        "boxes_json": boxes_json,
    }

    def run_with_context() -> dict[str, Any]:
        with zerogpu_context.set_context_var(prediction_ctx):
            return run_gpu_prediction(payload)

    try:
        return await run_in_threadpool(run_with_context)
    except ZeroGPUQuotaExceeded as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ZeroGPUTaskAborted as exc:
        raise HTTPException(
            status_code=504,
            detail=(
                "ZeroGPU menghentikan prediksi sebelum selesai. "
                "Mode Otomatis menjalankan MegaDetector; pilih Full frame untuk melewatinya."
            ),
        ) from exc
    except ZeroGPUClientError as exc:
        if str(exc).casefold() == "expired zerogpu proxy token":
            raise HTTPException(
                status_code=401,
                detail="Sesi ZeroGPU kedaluwarsa. Muat ulang halaman, pilih gambar lagi, lalu coba kembali.",
            ) from exc
        raise


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
