"""Generate 3-class climate stance predictions for faculty evaluation input.csv (e.g., 1,000 Indic samples).

Usage:
    python scripts/generate_predictions.py --input input.csv --output predictions.csv
    python scripts/generate_predictions.py --input input.csv --output predictions.csv --model muril
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.models.classical import CLASSICAL_MODEL_SPECS, predict_classical_batch  # noqa: E402
from ml.models.specs import TRANSFORMER_MODEL_SPECS  # noqa: E402
from ml.preprocessing.cleaner import clean_text, detect_script_language  # noqa: E402
from ml.utils import LABELS, METRICS_DIR, MODELS_DIR, TRAINED_CLASSICAL_DIR  # noqa: E402


def resolve_selected_model(requested_model: str | None = None) -> tuple[str, Path, str]:
    """Return (model_key, artifact_path, kind) for the selected trained model."""
    if requested_model:
        key = requested_model.strip()
        if key == "final_model" and (MODELS_DIR / "final_model" / "config.json").exists():
            return key, MODELS_DIR / "final_model", "transformer"
        if key in TRANSFORMER_MODEL_SPECS and (MODELS_DIR / key / "config.json").exists():
            return key, MODELS_DIR / key, "transformer"
        if key in CLASSICAL_MODEL_SPECS and (TRAINED_CLASSICAL_DIR / f"{key}.joblib").exists():
            return key, TRAINED_CLASSICAL_DIR / f"{key}.joblib", "classical"
        raise FileNotFoundError(f"Requested trained model '{key}' not found on disk.")

    final_dir = MODELS_DIR / "final_model"
    if (final_dir / "config.json").exists():
        meta_path = final_dir / "selection_meta.json"
        key = "muril"
        if meta_path.exists():
            key = json.loads(meta_path.read_text(encoding="utf-8")).get("selected_model_key", key)
        return key, final_dir, "transformer"

    summary_path = METRICS_DIR / "evaluation_summary.json"
    if summary_path.exists():
        best_key = json.loads(summary_path.read_text(encoding="utf-8")).get("best_model_key")
        if best_key:
            return resolve_selected_model(best_key)

    raise FileNotFoundError("No trained model checkpoint found. Train a model or provide --model.")


def generate_predictions(
    input_path: Path,
    output_path: Path,
    model_key: str | None = None,
    batch_size: int = 32,
) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path, keep_default_na=False)
    required_cols = {"Id", "text"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV missing required column(s): {sorted(missing)}")

    resolved_key, artifact_path, kind = resolve_selected_model(model_key)
    raw_texts = df["text"].astype(str).tolist()
    cleaned_texts = [clean_text(t) for t in raw_texts]
    detected_langs = [detect_script_language(c if c else r)[0] for r, c in zip(raw_texts, cleaned_texts)]

    non_empty_indices = [i for i, c in enumerate(cleaned_texts) if c]
    non_empty_texts = [cleaned_texts[i] for i in non_empty_indices]

    preds_full = ["None"] * len(df)
    probs_full = [[0.0, 0.0, 1.0] for _ in range(len(df))]
    classes_order = list(LABELS)

    if non_empty_texts:
        if kind == "transformer":
            from transformers import AutoConfig
            from ml.models.transformer import predict_with_saved_transformer

            preds_ne, probs_ne = predict_with_saved_transformer(
                artifact_path,
                non_empty_texts,
                batch_size=batch_size,
                use_cache=False,
            )
            cfg = AutoConfig.from_pretrained(artifact_path)
            model_classes = [str(cfg.id2label[i]) for i in range(len(cfg.id2label))]
        else:
            pipe = joblib.load(artifact_path)
            preds_ne, probs_ne, model_classes = predict_classical_batch(pipe, non_empty_texts)

        col_idx = {c: idx for idx, c in enumerate(model_classes)}
        for pos, orig_idx in enumerate(non_empty_indices):
            preds_full[orig_idx] = preds_ne[pos]
            probs_full[orig_idx] = [
                round(float(probs_ne[pos][col_idx[lbl]]), 4) if lbl in col_idx else 0.0
                for lbl in classes_order
            ]

    out_df = pd.DataFrame(
        {
            "Id": df["Id"],
            "text": df["text"],
            "prediction": preds_full,
            "confidence": [round(float(max(p)), 4) for p in probs_full],
            "prob_favour": [p[0] for p in probs_full],
            "prob_against": [p[1] for p in probs_full],
            "prob_none": [p[2] for p in probs_full],
            "detected_language": detected_langs,
            "model_key": resolved_key,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Wrote {len(out_df):,} predictions using '{resolved_key}' ({artifact_path}) -> {output_path}")
    print("Prediction counts:", out_df["prediction"].value_counts().to_dict())
    print("Detected languages:", out_df["detected_language"].value_counts().to_dict())
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate stance predictions on input.csv.")
    parser.add_argument("--input", type=Path, default=Path("input.csv"))
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--model", type=str, default=None, help="Optional model key override (e.g., muril).")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    generate_predictions(
        input_path=args.input,
        output_path=args.output,
        model_key=args.model,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
