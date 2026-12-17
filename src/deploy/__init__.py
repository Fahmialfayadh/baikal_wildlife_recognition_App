"""Deployment package for Streamlit inference (Stage 2+3 and KK TSK Fuzzy)."""

from src.deploy.detector import AnimalDetector, DetectionOutcome
from src.deploy.fuzzy_engine import (
    FuzzyBundle,
    FuzzyBurstResult,
    FuzzyFrameDetail,
    load_fuzzy_bundle,
    run_fuzzy_inference,
)
from src.deploy.inference import BurstInferenceResult, FrameInferenceResult, predict_frames
from src.deploy.model_loader import ModelBundle, load_model_bundle

__all__ = [
    "BurstInferenceResult",
    "FrameInferenceResult",
    "FuzzyBundle",
    "FuzzyBurstResult",
    "FuzzyFrameDetail",
    "ModelBundle",
    "load_fuzzy_bundle",
    "load_model_bundle",
    "predict_frames",
    "run_fuzzy_inference",
]
