"""CLI script to pre-download Stage 2 model artifacts to ``models/stage2_v1/``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.deploy.weights import default_models_dir, ensure_models_downloaded  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Baikal Stage 2 deployment weights.")
    parser.add_argument("--models-dir", type=Path, default=default_models_dir())
    parser.add_argument("--lite", action="store_true", help="Only download M2a_ConvNeXtV2_Tiny.")
    parser.add_argument("--hf-repo", type=str, default=None, help="Optional HF Model Repo ID.")
    args = parser.parse_args()

    out = ensure_models_downloaded(args.models_dir, lite_mode=args.lite, hf_repo=args.hf_repo)
    print(f"Model artifacts ready in: {out}")


if __name__ == "__main__":
    main()
