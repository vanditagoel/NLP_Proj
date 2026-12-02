"""Validate prediction output CSV against CSET346 Milestone 3 final submission requirements.

Usage:
    python scripts/validate_output.py --predictions predictions.csv --input input.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.preprocessing.cleaner import detect_script_language  # noqa: E402
from ml.utils import LABELS  # noqa: E402

VALID_LABELS = set(LABELS)


def validate_predictions(
    predictions_path: Path,
    input_path: Path | None = None,
    expected_rows: int = 1000,
    expected_bengali: int = 500,
    expected_hindi: int = 500,
    strict_counts: bool = True,
) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    if not predictions_path.exists():
        return {"valid": False, "errors": [f"Predictions file not found: {predictions_path}"], "warnings": []}

    pred_df = pd.read_csv(predictions_path, keep_default_na=False)
    required_cols = {"Id", "text", "prediction"}
    missing_cols = required_cols - set(pred_df.columns)
    if missing_cols:
        errors.append(f"Missing required column(s): {sorted(missing_cols)}")

    if "Id" in pred_df.columns:
        empty_ids = int((pred_df["Id"].astype(str).str.strip() == "").sum())
        if empty_ids > 0:
            errors.append(f"Found {empty_ids} empty Id values.")
        dup_ids = int(pred_df["Id"].duplicated().sum())
        if dup_ids > 0:
            errors.append(f"Found {dup_ids} duplicate Id values.")

    if "prediction" in pred_df.columns:
        preds = pred_df["prediction"].astype(str).tolist()
        invalid_preds = sorted(set(preds) - VALID_LABELS)
        if invalid_preds:
            errors.append(f"Invalid prediction label(s) found: {invalid_preds}. Allowed: {sorted(VALID_LABELS)}")

    if "confidence" in pred_df.columns:
        try:
            conf = pd.to_numeric(pred_df["confidence"], errors="raise")
            if ((conf < 0.0) | (conf > 1.0)).any():
                errors.append("Confidence values outside [0.0, 1.0].")
        except Exception as exc:
            errors.append(f"Non-numeric confidence values: {exc}")

    if strict_counts and len(pred_df) != expected_rows:
        errors.append(f"Expected {expected_rows} rows, found {len(pred_df)}.")

    lang_counts: dict[str, int] = {}
    if "text" in pred_df.columns:
        langs = [detect_script_language(str(t))[0] for t in pred_df["text"].tolist()]
        lang_counts = {lbl: langs.count(lbl) for lbl in sorted(set(langs))}
        if strict_counts:
            if lang_counts.get("Bengali", 0) != expected_bengali:
                warnings.append(
                    f"Detected Bengali count={lang_counts.get('Bengali', 0)} (expected {expected_bengali})."
                )
            if lang_counts.get("Hindi", 0) != expected_hindi:
                warnings.append(
                    f"Detected Hindi count={lang_counts.get('Hindi', 0)} (expected {expected_hindi})."
                )

    if input_path is not None:
        if not input_path.exists():
            errors.append(f"Reference input file not found: {input_path}")
        else:
            in_df = pd.read_csv(input_path, keep_default_na=False)
            if len(in_df) != len(pred_df):
                errors.append(f"Row count mismatch vs input.csv: input={len(in_df)}, predictions={len(pred_df)}")
            if "Id" in in_df.columns and "Id" in pred_df.columns:
                if in_df["Id"].astype(str).tolist() != pred_df["Id"].astype(str).tolist():
                    errors.append("Id ordering/values do not match input.csv 1-to-1.")

    report = {
        "valid": len(errors) == 0,
        "row_count": int(len(pred_df)),
        "label_distribution": (
            {str(k): int(v) for k, v in pred_df["prediction"].value_counts().items()}
            if "prediction" in pred_df.columns
            else {}
        ),
        "detected_language_distribution": lang_counts,
        "errors": errors,
        "warnings": warnings,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate generated stance prediction CSV.")
    parser.add_argument("--predictions", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--expected-rows", type=int, default=1000)
    parser.add_argument("--expected-bengali", type=int, default=500)
    parser.add_argument("--expected-hindi", type=int, default=500)
    parser.add_argument("--no-strict-counts", action="store_true")
    args = parser.parse_args()

    res = validate_predictions(
        predictions_path=args.predictions,
        input_path=args.input,
        expected_rows=args.expected_rows,
        expected_bengali=args.expected_bengali,
        expected_hindi=args.expected_hindi,
        strict_counts=not args.no_strict_counts,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not res["valid"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
