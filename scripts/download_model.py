"""Verify or download models/final_model/model.safetensors for split backend deployment."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.models.transformer import ensure_final_model_weights, has_transformer_weights  # noqa: E402
from ml.utils import MODELS_DIR  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or download final IndicBERTv2 model weights.")
    parser.add_argument("--check-only", action="store_true", help="Exit 0 if weights exist locally, 1 otherwise.")
    args = parser.parse_args()

    final_dir = Path(MODELS_DIR) / "final_model"
    if args.check_only:
        ok = has_transformer_weights(final_dir)
        print(f"final_model_dir={final_dir} weights_present={ok}")
        sys.exit(0 if ok else 1)

    ok = ensure_final_model_weights(final_dir)
    if not ok:
        print(
            "ERROR: models/final_model/model.safetensors is missing and neither FINAL_MODEL_REPO nor MODEL_WEIGHTS_URL is set.",
            file=sys.stderr,
        )
        sys.exit(1)

    safetensors = final_dir / "model.safetensors"
    size_mb = round(safetensors.stat().st_size / (1024 * 1024), 2) if safetensors.exists() else 0.0
    print(f"OK: final_model ready at {final_dir} (model.safetensors={size_mb} MB)")


if __name__ == "__main__":
    main()
