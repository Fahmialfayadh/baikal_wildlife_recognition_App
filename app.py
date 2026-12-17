"""Studio-grade minimalist monochrome Streamlit UI for Baikal Wildlife Recognition."""

from __future__ import annotations

import hashlib
import html
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.geometry import Box  # noqa: E402
from src.deploy.fuzzy_engine import FuzzyBundle, FuzzyBurstResult, load_fuzzy_bundle, run_fuzzy_inference  # noqa: E402
from src.deploy.inference import BurstInferenceResult, predict_frames  # noqa: E402
from src.deploy.model_loader import ModelBundle, load_model_bundle  # noqa: E402
from src.deploy.preprocessing import draw_box_preview  # noqa: E402

st.set_page_config(
    page_title="Baikal Wildlife Recognition",
    layout="wide",
    initial_sidebar_state="collapsed",
)

SCIENTIFIC_NAMES: dict[str, str] = {
    "badger": "Meles meles",
    "bear": "Ursus arctos",
    "boar": "Sus scrofa",
    "deer": "Capreolus pygargus",
    "hare": "Lepus timidus",
    "lynx": "Lynx lynx",
    "wolf": "Canis lupus",
    "no_animals": "Background / Empty Frame",
}

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "M2a ConvNeXtV2": "ConvNeXtV2",
    "M2b DINOv2": "DINOv2",
    "M1 XGBoost": "XGBoost",
}

MODEL_SUBTITLES: dict[str, str] = {
    "M2a ConvNeXtV2": "Model Visual CNN - Input 384x384 - Kalibrasi suhu T=1.95",
    "M2b DINOv2": "Model Visual Transformer - Input 378x378 - Kalibrasi suhu T=2.08",
    "M1 XGBoost": "Model Tabular - 128 fitur visual PCA + 10 fitur kualitas foto",
}

MONOCHROME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,500;0,6..72,600;1,6..72,400&family=Poppins:wght@400;500;600;700&display=swap');

html, body, .stApp, .stMarkdown p,
[data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"],
[data-testid="stExpander"] p, [data-testid="stExpander"] label,
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label,
[data-testid="stFileUploaderDropzoneInstructions"] *,
[data-testid="stTabs"] button,
button, input {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #09090B;
}

#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden;
    height: 0;
}

.block-container {
    max-width: 1180px;
    padding-top: 1.75rem;
    padding-bottom: 3rem;
}

/* Top bar */
.topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
    padding-bottom: 1.15rem;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid #E4E4E7;
}
.brand-row {
    display: flex;
    align-items: center;
    gap: 0.85rem;
}
.brand-mark {
    width: 38px;
    height: 38px;
    border-radius: 8px;
    background: #09090B;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.brand-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.62rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #09090B;
    line-height: 1.1;
}
.brand-sub {
    font-size: 0.84rem;
    color: #52525B;
    margin-top: 0.18rem;
}

/* Section headers */
.panel-kicker {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #71717A;
    margin-bottom: 0.55rem;
}

/* File uploader polish */
[data-testid="stFileUploaderDropzone"] {
    background-color: #FAFAFA;
    border: 1.5px dashed #D4D4D8;
    border-radius: 10px;
    padding: 1.1rem;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #09090B;
    background-color: #F4F4F5;
}

/* Buttons */
.stButton > button, .stDownloadButton > button {
    background-color: #09090B;
    color: #FFFFFF;
    border: 1px solid #09090B;
    border-radius: 8px;
    font-weight: 600;
    font-size: 0.9rem;
    padding: 0.62rem 1.2rem;
    transition: background-color 0.15s ease, transform 0.1s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background-color: #27272A;
    border-color: #27272A;
    color: #FFFFFF;
}
.stButton > button:disabled {
    background-color: #F4F4F5;
    border-color: #E4E4E7;
    color: #A1A1AA;
}
.stDownloadButton > button {
    background-color: #FFFFFF;
    color: #09090B;
    border: 1px solid #D4D4D8;
    font-size: 0.82rem;
    padding: 0.45rem 0.9rem;
}
.stDownloadButton > button:hover {
    background-color: #F4F4F5;
    border-color: #09090B;
    color: #09090B;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 1.25rem;
    border-bottom: 1px solid #E4E4E7;
}
.stTabs [data-baseweb="tab"] {
    padding: 0.55rem 0.15rem;
    font-size: 0.86rem;
    font-weight: 500;
    color: #71717A;
}
.stTabs [aria-selected="true"] {
    color: #09090B !important;
    font-weight: 600 !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    background-color: #09090B !important;
}

/* Hero Prediction Card */
.hero-card {
    background: #09090B;
    color: #FFFFFF;
    border-radius: 12px;
    padding: 1.5rem 1.65rem;
    margin-bottom: 1rem;
    border: 1px solid #18181B;
}
.hero-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    flex-wrap: wrap;
}
.hero-kicker {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.7rem;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #A1A1AA;
    margin-bottom: 0.35rem;
}
.hero-species {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 2.55rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    line-height: 1.05;
    color: #FFFFFF;
}
.hero-latin {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1rem;
    font-style: italic;
    color: #A1A1AA;
    margin-top: 0.28rem;
}
.hero-score-wrap {
    text-align: right;
}
.hero-score {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 2.05rem;
    font-weight: 600;
    letter-spacing: -0.03em;
    line-height: 1.05;
    color: #FFFFFF;
}
.hero-margin {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.74rem;
    color: #A1A1AA;
    margin-top: 0.22rem;
}
.hero-meter-track {
    background: #27272A;
    height: 6px;
    border-radius: 999px;
    margin-top: 1.05rem;
    overflow: hidden;
}
.hero-meter-fill {
    background: #FFFFFF;
    height: 100%;
    border-radius: 999px;
}
.hero-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.95rem;
}
.hero-tag {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.7rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 0.22rem 0.62rem;
    border-radius: 999px;
    border: 1px solid #3F3F46;
    color: #E4E4E7;
}
.hero-tag-solid {
    background: #FFFFFF;
    color: #09090B;
    border-color: #FFFFFF;
    font-weight: 600;
}

/* KPI Strip */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.65rem;
    margin-bottom: 1rem;
}
.kpi-tile {
    background: #FAFAFA;
    border: 1px solid #E4E4E7;
    border-radius: 9px;
    padding: 0.72rem 0.9rem;
}
.kpi-label {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #71717A;
}
.kpi-value {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.95rem;
    font-weight: 600;
    color: #09090B;
    margin-top: 0.2rem;
}

/* Ranked Probability Bars */
.prob-list {
    margin-top: 0.4rem;
    margin-bottom: 0.9rem;
}
.prob-item {
    display: grid;
    grid-template-columns: 28px 138px 1fr 62px;
    align-items: center;
    gap: 0.65rem;
    padding: 0.44rem 0.55rem;
    border-radius: 6px;
}
.prob-item-top {
    background: #F4F4F5;
}
.prob-rank {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.74rem;
    color: #71717A;
}
.prob-name {
    font-size: 0.87rem;
    font-weight: 600;
    color: #09090B;
    line-height: 1.15;
}
.prob-sub {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 0.78rem;
    color: #71717A;
    font-style: italic;
}
.prob-track {
    background: #E4E4E7;
    height: 8px;
    border-radius: 999px;
    overflow: hidden;
}
.prob-fill-main {
    background: #09090B;
    height: 100%;
    border-radius: 999px;
}
.prob-fill-other {
    background: #71717A;
    height: 100%;
    border-radius: 999px;
}
.prob-pct {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.83rem;
    font-weight: 600;
    text-align: right;
    color: #09090B;
}

/* Model Consensus Cards */
.model-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 0.75rem;
    margin-top: 0.45rem;
}
.model-card {
    background: #FAFAFA;
    border: 1px solid #E4E4E7;
    border-radius: 10px;
    padding: 0.95rem 1rem;
}
.model-card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.4rem;
}
.model-card-name {
    font-size: 0.84rem;
    font-weight: 700;
    color: #09090B;
}
.model-badge {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.66rem;
    padding: 0.14rem 0.45rem;
    border-radius: 999px;
    border: 1px solid #D4D4D8;
    color: #3F3F46;
}
.model-badge-match {
    background: #09090B;
    color: #FFFFFF;
    border-color: #09090B;
}
.model-card-sub {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.7rem;
    color: #71717A;
    margin-top: 0.22rem;
}
.model-card-pred {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.3rem;
    font-weight: 600;
    color: #09090B;
    margin-top: 0.75rem;
}
.model-card-conf {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.84rem;
    color: #52525B;
    margin-top: 0.12rem;
}

/* Telemetry grid */
.tele-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.55rem;
    margin-top: 0.75rem;
    margin-bottom: 0.85rem;
}
.tele-tile {
    background: #FAFAFA;
    border: 1px solid #E4E4E7;
    border-radius: 8px;
    padding: 0.55rem 0.7rem;
}
.tele-k {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.65rem;
    text-transform: uppercase;
    color: #71717A;
}
.tele-v {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.86rem;
    font-weight: 600;
    color: #09090B;
    margin-top: 0.15rem;
}

/* Empty State */
.empty-card {
    background: #FAFAFA;
    border: 1px solid #E4E4E7;
    border-radius: 12px;
    padding: 2rem 1.85rem;
}
.empty-head {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin-bottom: 0.85rem;
}
.empty-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.28rem;
    font-weight: 600;
    color: #09090B;
}
.empty-desc {
    font-size: 0.89rem;
    color: #52525B;
    line-height: 1.55;
    margin-bottom: 1.25rem;
}
.chip-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 0.42rem;
}
.species-chip {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.74rem;
    color: #27272A;
    background: #FFFFFF;
    border: 1px solid #E4E4E7;
    border-radius: 999px;
    padding: 0.24rem 0.65rem;
}
.info-callout {
    display: flex;
    align-items: flex-start;
    gap: 0.65rem;
    background: #FAFAFA;
    border: 1px solid #E4E4E7;
    border-radius: 8px;
    padding: 0.7rem 0.85rem;
    margin-top: 0.45rem;
    margin-bottom: 0.75rem;
    font-size: 0.79rem;
    line-height: 1.5;
    color: #3F3F46;
}
.info-callout-warn {
    border-color: #09090B;
    background: #F4F4F5;
    color: #09090B;
}
.info-icon {
    width: 20px;
    height: 20px;
    border-radius: 999px;
    background: #09090B;
    color: #FFFFFF;
    font-weight: 700;
    font-size: 0.75rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 0.1rem;
}
.triage-wrap {
    background: #FAFAFA;
    border: 1px solid #E4E4E7;
    border-radius: 10px;
    padding: 0.95rem 1.05rem;
    margin-top: 0.65rem;
    margin-bottom: 0.85rem;
}
.triage-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 0.5rem;
}
.triage-title {
    font-size: 0.85rem;
    font-weight: 600;
    color: #09090B;
}
.triage-val {
    font-family: 'Poppins', -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: tabular-nums;
    font-size: 0.85rem;
    font-weight: 600;
    color: #09090B;
}
.triage-track {
    position: relative;
    height: 10px;
    border-radius: 999px;
    background: linear-gradient(90deg, #E4E4E7 0%, #E4E4E7 30%, #A1A1AA 30%, #A1A1AA 65%, #18181B 65%, #18181B 100%);
    margin-bottom: 0.45rem;
}
.triage-marker {
    position: absolute;
    top: -4px;
    width: 4px;
    height: 18px;
    background: #09090B;
    border: 1.5px solid #FFFFFF;
    border-radius: 2px;
    transform: translateX(-50%);
}
.triage-legend {
    display: flex;
    justify-content: space-between;
    font-size: 0.72rem;
    color: #71717A;
}
.cmp-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.65rem;
    margin-bottom: 0.9rem;
}
</style>
"""


@st.cache_resource(show_spinner="Memuat model klasifikasi & kalibrasi...")
def get_model_bundle(lite_mode: bool) -> ModelBundle:
    return load_model_bundle(repo_root=REPO_ROOT, lite_mode=lite_mode)


@st.cache_resource(show_spinner="Melatih TSK Fuzzy AdaBoost.R2 pada split Val...")
def get_fuzzy_bundle() -> FuzzyBundle:
    return load_fuzzy_bundle(repo_root=REPO_ROOT)


def _format_species(name: str) -> str:
    if name == "no_animals":
        return "No Animals"
    return name.replace("_", " ").title()


def _upload_signature(
    files: list[object],
    force_path_b: bool,
    manual_box: Box | None,
    manual_conf: float,
) -> str:
    digest = hashlib.sha256()
    for f in files:
        digest.update(f.name.encode("utf-8"))
        digest.update(f.getvalue())
    box_key = (manual_box.x0, manual_box.y0, manual_box.x1, manual_box.y1) if manual_box else None
    digest.update(repr((force_path_b, box_key, manual_conf)).encode("utf-8"))
    return digest.hexdigest()


def _render_topbar() -> None:
    svg_logo = (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
        'stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/>'
        '<path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/>'
        '<circle cx="12" cy="12" r="3.5"/></svg>'
    )
    st.markdown(
        f"""
        <div class="topbar">
            <div class="brand-row">
                <div class="brand-mark">{svg_logo}</div>
                <div>
                    <div class="brand-title">Baikal Wildlife Recognition</div>
                    <div class="brand-sub">Klasifikasi Satwa Liar Camera Trap</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_empty_state(classes: tuple[str, ...]) -> None:
    reticle_svg = (
        '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" '
        'stroke="#09090B" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="3" width="18" height="18" rx="3"/>'
        '<circle cx="8.5" cy="8.5" r="1.5"/>'
        '<path d="m21 15-5-5L5 21"/></svg>'
    )
    chips = "".join(
        f'<span class="species-chip">{html.escape(_format_species(c))}</span>'
        for c in classes
    )
    st.markdown(
        f"""
        <div class="empty-card">
            <div class="empty-head">
                {reticle_svg}
                <div class="empty-title">Siap Menganalisis Foto Camera Trap</div>
            </div>
            <div class="empty-desc">
                Unggah satu foto atau serangkaian foto burst pada panel kiri, lalu tekan
                <strong>Jalankan Prediksi</strong> untuk melihat hasil klasifikasi spesies.
            </div>
            <div class="panel-kicker">8 Kelas Target</div>
            <div class="chip-wrap">{chips}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_probability_bars(classes: tuple[str, ...], probs: np.ndarray) -> None:
    order = np.argsort(probs)[::-1]
    items: list[str] = []
    for rank, idx in enumerate(order):
        cname = classes[int(idx)]
        pct = float(probs[idx]) * 100.0
        row_cls = "prob-item prob-item-top" if rank == 0 else "prob-item"
        fill_cls = "prob-fill-main" if rank == 0 else "prob-fill-other"
        latin = SCIENTIFIC_NAMES.get(cname, "")
        items.append(
            f'<div class="{row_cls}">'
            f'<div class="prob-rank">{rank + 1:02d}</div>'
            f'<div><div class="prob-name">{html.escape(_format_species(cname))}</div>'
            f'<div class="prob-sub">{html.escape(latin)}</div></div>'
            f'<div class="prob-track"><div class="{fill_cls}" style="width:{max(pct, 0.5):.2f}%"></div></div>'
            f'<div class="prob-pct">{pct:.1f}%</div>'
            f"</div>"
        )
    st.markdown(f'<div class="prob-list">{"".join(items)}</div>', unsafe_allow_html=True)


def _render_model_consensus_cards(result: BurstInferenceResult, bundle: ModelBundle) -> None:
    model_names = list(result.frames[0].model_probs.keys())
    cards_html: list[str] = []
    for m_name in model_names:
        mean_probs = np.mean([f.model_probs[m_name] for f in result.frames], axis=0)
        top_i = int(np.argmax(mean_probs))
        m_class = bundle.classes[top_i]
        agrees = m_class == result.pred_class
        badge_cls = "model-badge model-badge-match" if agrees else "model-badge"
        badge_txt = "Sepakat" if agrees else "Berbeda"
        sub = MODEL_SUBTITLES.get(m_name, "Model Prediksi")
        display_name = MODEL_DISPLAY_NAMES.get(m_name, m_name)
        cards_html.append(
            f'<div class="model-card">'
            f'<div class="model-card-header">'
            f'<span class="model-card-name">{html.escape(display_name)}</span>'
            f'<span class="{badge_cls}">{badge_txt}</span>'
            f"</div>"
            f'<div class="model-card-sub">{html.escape(sub)}</div>'
            f'<div class="model-card-pred">{html.escape(_format_species(m_class))}</div>'
            f'<div class="model-card-conf">{mean_probs[top_i] * 100:.2f}%</div>'
            f"</div>"
        )
    st.markdown(f'<div class="model-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def _build_export_payload(
    result: BurstInferenceResult,
    bundle: ModelBundle,
    elapsed_s: float,
    fuzzy_res: FuzzyBurstResult | None = None,
) -> str:
    active_probs = fuzzy_res.burst_probs if fuzzy_res is not None else result.burst_probs
    payload: dict[str, object] = {
        "mode": "tsk_fuzzy_adaboost" if fuzzy_res is not None else "simple_average",
        "pred_class": fuzzy_res.pred_class if fuzzy_res is not None else result.pred_class,
        "confidence": round(fuzzy_res.confidence if fuzzy_res is not None else result.confidence, 6),
        "status": fuzzy_res.triage_status if fuzzy_res is not None else result.status,
        "is_rare_species": fuzzy_res.is_rare_species if fuzzy_res is not None else result.is_rare_species,
        "models_agree": result.models_agree,
        "elapsed_seconds": round(elapsed_s, 3),
        "class_probabilities": {
            cname: round(float(active_probs[i]), 6)
            for i, cname in enumerate(bundle.classes)
        },
        "frames": [
            {
                "filename": f.filename,
                "route": f.preprocessed.route,
                "is_ir_grayscale": f.preprocessed.quality.is_ir_grayscale,
                "pred_class": fuzzy_res.frames[idx].pred_class if fuzzy_res is not None else f.pred_class,
                "confidence": round(fuzzy_res.frames[idx].confidence if fuzzy_res is not None else f.confidence, 6),
                **({"w_fuzzy": round(fuzzy_res.frames[idx].w_fuzzy, 6)} if fuzzy_res is not None else {}),
            }
            for idx, f in enumerate(result.frames)
        ],
    }
    if fuzzy_res is not None:
        payload["fuzzy_triage"] = {
            "mean_reliability_w": round(fuzzy_res.mean_reliability, 6),
            "triage_score": round(fuzzy_res.triage_score, 2),
            "triage_status": fuzzy_res.triage_status,
        }
    return json.dumps(payload, indent=2)


def _format_triage_status(status: str) -> str:
    mapping = {
        "AUTO_ACCEPT": "Auto-Accept",
        "STANDARD_REVIEW": "Standard Review",
        "CRITICAL_REVIEW": "Critical Review",
    }
    return mapping.get(status, status)


def _render_fuzzy_tab(
    stage3_res: BurstInferenceResult,
    fuzzy_res: FuzzyBurstResult,
) -> None:
    mean_x1 = float(np.mean([f.margin_dl for f in fuzzy_res.frames]))
    mean_x2 = float(np.mean([f.margin_xgb for f in fuzzy_res.frames]))
    mean_x3 = float(np.mean([f.cosine_sim for f in fuzzy_res.frames]))

    st.markdown('<div class="panel-kicker">3 Fitur Input TSK &amp; Bobot Reliabilitas</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="tele-grid">
            <div class="tele-tile">
                <div class="tele-k">Margin DL (x1)</div>
                <div class="tele-v">{mean_x1:.3f}</div>
            </div>
            <div class="tele-tile">
                <div class="tele-k">Margin XGB (x2)</div>
                <div class="tele-v">{mean_x2:.3f}</div>
            </div>
            <div class="tele-tile">
                <div class="tele-k">Cosine Sim (x3)</div>
                <div class="tele-v">{mean_x3:.3f}</div>
            </div>
            <div class="tele-tile">
                <div class="tele-k">Reliabilitas (w̄)</div>
                <div class="tele-v">{fuzzy_res.mean_reliability:.3f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    triage_label = _format_triage_status(fuzzy_res.triage_status)
    marker_pos = min(max(fuzzy_res.triage_score, 1.0), 99.0)
    st.markdown(
        f"""
        <div class="triage-wrap">
            <div class="triage-head">
                <span class="triage-title">Human Triage Risk Score - {html.escape(triage_label)}</span>
                <span class="triage-val">{fuzzy_res.triage_score:.1f} / 100</span>
            </div>
            <div class="triage-track">
                <div class="triage-marker" style="left:{marker_pos:.1f}%"></div>
            </div>
            <div class="triage-legend">
                <span>0–30 Auto-Accept</span>
                <span>30–65 Standard Review</span>
                <span>65–100 Critical Review</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="panel-kicker">Perbandingan Simple Average vs TSK Fuzzy</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="cmp-grid">
            <div class="kpi-tile">
                <div class="kpi-label">Simple Average</div>
                <div class="kpi-value">{html.escape(_format_species(stage3_res.pred_class))} ({stage3_res.confidence * 100:.1f}%)</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-label">TSK Fuzzy (AdaBoost.R2)</div>
                <div class="kpi-value">{html.escape(_format_species(fuzzy_res.pred_class))} ({fuzzy_res.confidence * 100:.1f}%)</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="panel-kicker">Top 5 Star Rules (TSK + AdaBoost.R2)</div>', unsafe_allow_html=True)
    top_rules = fuzzy_res.star_rules_df.head(5)[["rank", "rule_id", "premise_text", "voting_strength"]].rename(
        columns={
            "rank": "Rank",
            "rule_id": "Rule",
            "premise_text": "Aturan Premis TSK",
            "voting_strength": "Voting Strength (α)",
        }
    )
    st.dataframe(top_rules, use_container_width=True, hide_index=True)


def _render_results(
    result: BurstInferenceResult,
    bundle: ModelBundle,
    elapsed_s: float,
    fuzzy_res: FuzzyBurstResult | None = None,
) -> None:
    use_fuzzy = fuzzy_res is not None
    active_class = fuzzy_res.pred_class if fuzzy_res is not None else result.pred_class
    active_probs = fuzzy_res.burst_probs if fuzzy_res is not None else result.burst_probs
    active_conf = fuzzy_res.confidence if fuzzy_res is not None else result.confidence
    is_rare = fuzzy_res.is_rare_species if fuzzy_res is not None else result.is_rare_species

    species_label = _format_species(active_class)
    latin_label = SCIENTIFIC_NAMES.get(active_class, "")
    n_frames = len(result.frames)
    if use_fuzzy:
        kicker = (
            f"TSK FUZZY ADABOOST.R2 - {n_frames} FRAMES"
            if n_frames > 1
            else "TSK FUZZY ADABOOST.R2 - SINGLE FRAME"
        )
    else:
        kicker = (
            f"PREDIKSI BURST - {n_frames} FRAME - ENSEMBLE"
            if n_frames > 1
            else "PREDIKSI TUNGGAL - ENSEMBLE"
        )

    sorted_probs = np.sort(active_probs)[::-1]
    margin_pct = (float(sorted_probs[0]) - float(sorted_probs[1])) * 100.0
    conf_pct = active_conf * 100.0

    primary_badge = (
        f"Triage: {_format_triage_status(fuzzy_res.triage_status)}"
        if fuzzy_res is not None
        else result.status
    )
    tags = [f'<span class="hero-tag hero-tag-solid">{html.escape(primary_badge)}</span>']
    if is_rare:
        tags.append('<span class="hero-tag">Rare Species</span>')
    if bundle.lite_mode:
        tags.append('<span class="hero-tag">Lite Mode</span>')

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-top">
                <div>
                    <div class="hero-kicker">{html.escape(kicker)}</div>
                    <div class="hero-species">{html.escape(species_label)}</div>
                    <div class="hero-latin">{html.escape(latin_label)}</div>
                </div>
                <div class="hero-score-wrap">
                    <div class="hero-score">{conf_pct:.1f}%</div>
                    <div class="hero-margin">Margin Top-2: +{margin_pct:.1f}%</div>
                </div>
            </div>
            <div class="hero-meter-track">
                <div class="hero-meter-fill" style="width:{min(max(conf_pct, 2.0), 100.0):.2f}%"></div>
            </div>
            <div class="hero-tags">{"".join(tags)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    first_prep = result.frames[0].preprocessed
    sensor_label = "IR" if first_prep.quality.is_ir_grayscale else "RGB"

    if fuzzy_res is not None:
        kpi_2_label, kpi_2_val = "Reliabilitas (w̄)", f"{fuzzy_res.mean_reliability:.3f}"
        kpi_3_label, kpi_3_val = "Skor Triage", f"{fuzzy_res.triage_score:.1f} / 100"
    else:
        kpi_2_label, kpi_2_val = "Jumlah Frame", f"{n_frames} Frame"
        kpi_3_label, kpi_3_val = "Rute & Sensor", f"{first_prep.route} - {sensor_label}"

    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-tile">
                <div class="kpi-label">Waktu Inferensi</div>
                <div class="kpi-value">{elapsed_s:.2f} dtk</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-label">{html.escape(kpi_2_label)}</div>
                <div class="kpi-value">{html.escape(kpi_2_val)}</div>
            </div>
            <div class="kpi-tile">
                <div class="kpi-label">{html.escape(kpi_3_label)}</div>
                <div class="kpi-value">{html.escape(kpi_3_val)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_names = ["Distribusi Kelas", "Konsensus Model", "Inspeksi Visual & Kualitas"]
    if fuzzy_res is not None:
        tab_names.append("Analisis Fuzzy & Triage")
    tabs = st.tabs(tab_names)

    with tabs[0]:
        _render_probability_bars(bundle.classes, active_probs)
        st.download_button(
            "Unduh Ringkasan Prediksi (JSON)",
            data=_build_export_payload(result, bundle, elapsed_s, fuzzy_res=fuzzy_res),
            file_name=f"baikal_pred_{active_class}.json",
            mime="application/json",
        )

    with tabs[1]:
        _render_model_consensus_cards(result, bundle)

    with tabs[2]:
        selected_idx = 0
        if n_frames > 1:
            selected_idx = st.selectbox(
                "Pilih Frame untuk Diinspeksi",
                options=list(range(n_frames)),
                format_func=lambda i: f"{i + 1}. {result.frames[i].filename} ({_format_species(result.frames[i].pred_class)})",
            )
        inspected = result.frames[selected_idx]
        prep = inspected.preprocessed
        q = prep.quality

        v1, v2 = st.columns(2, gap="medium")
        v1.image(prep.preview_original, caption="Input Asli", use_container_width=True)
        v2.image(prep.letterbox_384, caption=f"Input Model 384x384 ({prep.route})", use_container_width=True)

        st.markdown(
            f"""
            <div class="tele-grid">
                <div class="tele-tile">
                    <div class="tele-k">Sensor</div>
                    <div class="tele-v">{"IR Grayscale" if q.is_ir_grayscale else "RGB Color"}</div>
                </div>
                <div class="tele-tile">
                    <div class="tele-k">Luminance</div>
                    <div class="tele-v">{q.mean_luminance:.1f}</div>
                </div>
                <div class="tele-tile">
                    <div class="tele-k">Sharpness</div>
                    <div class="tele-v">{q.laplacian_sharpness:.1f}</div>
                </div>
                <div class="tele-tile">
                    <div class="tele-k">Contrast</div>
                    <div class="tele-v">{q.local_contrast:.1f}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if n_frames > 1:
            st.markdown('<div class="panel-kicker">Ringkasan Semua Frame dalam Burst</div>', unsafe_allow_html=True)
            frame_rows = [
                {
                    "Frame": f.filename,
                    "Rute": f.preprocessed.route,
                    "Sensor": "IR" if f.preprocessed.quality.is_ir_grayscale else "RGB",
                    "Prediksi": _format_species(
                        fuzzy_res.frames[i].pred_class if fuzzy_res is not None else f.pred_class
                    ),
                    "Keyakinan": f"{(fuzzy_res.frames[i].confidence if fuzzy_res is not None else f.confidence) * 100:.2f}%",
                    **({"Bobot Fuzzy (w)": f"{fuzzy_res.frames[i].w_fuzzy:.3f}"} if fuzzy_res is not None else {}),
                }
                for i, f in enumerate(result.frames)
            ]
            st.dataframe(pd.DataFrame(frame_rows), use_container_width=True, hide_index=True)

    if fuzzy_res is not None:
        with tabs[3]:
            _render_fuzzy_tab(result, fuzzy_res)


def main() -> None:
    st.markdown(MONOCHROME_CSS, unsafe_allow_html=True)

    lite_default = os.environ.get("DEPLOY_MODE", "full").strip().lower() == "lite"
    try:
        bundle = get_model_bundle(lite_mode=lite_default)
    except Exception as exc:
        st.error(f"Gagal memuat model: {exc}")
        st.info("Pastikan bobot model sudah diunduh dengan `python scripts/download_models.py`.")
        return

    _render_topbar()

    col_left, col_right = st.columns([0.95, 1.35], gap="large")

    with col_left:
        st.markdown('<div class="panel-kicker">01 / Input Foto</div>', unsafe_allow_html=True)
        mode = st.radio(
            "Mode Unggah",
            options=("Single Photo", "Burst (Multi-Photo)"),
            horizontal=True,
            label_visibility="collapsed",
        )
        allow_multi = mode == "Burst (Multi-Photo)"

        agg_mode = st.radio(
            "Metode Agregasi",
            options=("Simple Average", "TSK Fuzzy (AdaBoost.R2)"),
            horizontal=True,
            disabled=bundle.lite_mode,
            help="Simple Average merata-ratakan suara model secara seragam. TSK Fuzzy (AdaBoost.R2) memberi bobot reliabilitas per frame dan skor Human Triage.",
        )
        use_fuzzy_mode = agg_mode.startswith("TSK Fuzzy") and not bundle.lite_mode

        uploaded = st.file_uploader(
            "Unggah Foto Camera Trap",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=allow_multi,
            label_visibility="collapsed",
        )
        files = list(uploaded) if isinstance(uploaded, list) else ([uploaded] if uploaded else [])

        manual_box: Box | None = None
        manual_conf = 0.0
        force_path_b = True
        with st.expander("Opsi Preprocessing (Path_A / Path_B)"):
            st.caption(
                "Default menggunakan Path_B (Full-Frame): seluruh foto dipakai dan hanya memotong 10% bagian "
                "paling bawah agar tulisan timestamp/jam kamera tidak terbaca, lalu disesuaikan ke ukuran "
                "384×384 (letterbox). Jika hewan terlihat kecil atau jauh, aktifkan Path_A (ROI Cropping) "
                "di bawah agar model fokus memotong area kotak hewan (+ ruang tepi/margin 18%)."
            )
            use_manual_box = st.checkbox(
                "Aktifkan Path_A — ROI Cropping Manual",
                value=False,
                help="Memotong (crop) foto pada kotak area hewan (ROI) yang kamu tentukan dengan tambahan margin 18% sebelum diubah ke 384×384.",
            )
            if use_manual_box:
                force_path_b = False
                st.markdown(
                    """
                    <div class="info-callout">
                        <span class="info-icon">!</span>
                        <div>
                            <strong>Panduan koordinat ROI Cropping (skala 0.0 – 1.0):</strong><br>
                            • <strong>Batas Kiri (x0)</strong> &amp; <strong>Batas Kanan (x1)</strong>: posisi tepi kiri &amp; kanan kotak dihitung dari sisi kiri foto.<br>
                            • <strong>Batas Atas (y0)</strong> &amp; <strong>Batas Bawah (y1)</strong>: posisi tepi atas &amp; bawah kotak dihitung dari sisi atas foto.<br>
                            <em>Contoh: x0=0.20, x1=0.80 berarti kotak berada di tengah secara horizontal.</em>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                c1, c2 = st.columns(2)
                x0 = c1.slider(
                    "Batas Kiri (x0)", 0.0, 0.95, 0.20, 0.05,
                    help="Jarak tepi kiri kotak dari ujung kiri foto (0.0 = paling kiri).",
                )
                y0 = c2.slider(
                    "Batas Atas (y0)", 0.0, 0.95, 0.20, 0.05,
                    help="Jarak tepi atas kotak dari ujung atas foto (0.0 = paling atas).",
                )
                x1 = c1.slider(
                    "Batas Kanan (x1)", 0.05, 1.0, 0.80, 0.05,
                    help="Jarak tepi kanan kotak dari ujung kiri foto (1.0 = paling kanan; harus > Batas Kiri).",
                )
                y1 = c2.slider(
                    "Batas Bawah (y1)", 0.05, 1.0, 0.80, 0.05,
                    help="Jarak tepi bawah kotak dari ujung atas foto (1.0 = paling bawah; harus > Batas Atas).",
                )
                manual_conf = st.slider(
                    "Keyakinan Area Hewan", 0.15, 1.0, 0.90, 0.05,
                    help="Skor kepercayaan bahwa kotak tersebut berisi satwa (dipakai oleh model XGBoost).",
                )
                if x1 > x0 and y1 > y0:
                    manual_box = Box(x0, y0, x1, y1)
                else:
                    st.markdown(
                        """
                        <div class="info-callout info-callout-warn">
                            <span class="info-icon">!</span>
                            <div>
                                <strong>Ukuran kotak belum valid:</strong> Batas Kanan (x1) harus lebih besar dari
                                Batas Kiri (x0), dan Batas Bawah (y1) harus lebih besar dari Batas Atas (y0).
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        run_clicked = st.button("Jalankan Prediksi", use_container_width=True, disabled=not files)

        if files:
            sig = _upload_signature(files, force_path_b, manual_box, manual_conf)
            if run_clicked:
                pil_items = [(f.name, Image.open(f)) for f in files]
                boxes = [(manual_box, manual_conf) for _ in pil_items]
                prog = st.progress(0.0)
                t0 = time.perf_counter()
                result = predict_frames(
                    pil_items,
                    bundle,
                    force_path_b=force_path_b,
                    boxes=boxes,
                    progress_callback=lambda done, tot: prog.progress(done / max(tot, 1)),
                )
                elapsed_s = time.perf_counter() - t0
                prog.empty()
                st.session_state["last_sig"] = sig
                st.session_state["last_result"] = result
                st.session_state["last_elapsed"] = elapsed_s

            st.markdown('<div class="panel-kicker" style="margin-top:0.85rem;">Preview Unggahan</div>', unsafe_allow_html=True)
            if len(files) == 1:
                prev_img = ImageOps.exif_transpose(Image.open(files[0])).convert("RGB")
                if manual_box is not None:
                    prev_img = draw_box_preview(prev_img, manual_box)
                st.image(prev_img, caption=files[0].name, use_container_width=True)
            else:
                cols_prev = st.columns(min(len(files), 3), gap="small")
                for idx, f in enumerate(files[:6]):
                    thumb = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
                    if manual_box is not None:
                        thumb = draw_box_preview(thumb, manual_box)
                    cols_prev[idx % min(len(files), 3)].image(
                        thumb,
                        caption=f.name,
                        use_container_width=True,
                    )
                if len(files) > 6:
                    st.caption(f"+ {len(files) - 6} foto lainnya dalam burst.")

    with col_right:
        st.markdown('<div class="panel-kicker">02 / Hasil Klasifikasi</div>', unsafe_allow_html=True)
        active_result: BurstInferenceResult | None = None
        elapsed_s = 0.0
        if files:
            sig = _upload_signature(files, force_path_b, manual_box, manual_conf)
            if st.session_state.get("last_sig") == sig:
                active_result = st.session_state.get("last_result")
                elapsed_s = float(st.session_state.get("last_elapsed", 0.0))

        if active_result is None:
            _render_empty_state(bundle.classes)
        else:
            fuzzy_res: FuzzyBurstResult | None = None
            if use_fuzzy_mode:
                try:
                    fuzzy_bundle = get_fuzzy_bundle()
                    fuzzy_res = run_fuzzy_inference(active_result, fuzzy_bundle, bundle.classes)
                except Exception as exc:
                    st.warning(f"Mode TSK Fuzzy tidak tersedia ({exc}); menampilkan hasil Simple Average.")
            _render_results(active_result, bundle, elapsed_s, fuzzy_res=fuzzy_res)


if __name__ == "__main__":
    main()
