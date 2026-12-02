"""Phase 3 — Cross-dataset external generalization experiments (Experiments A, B, and C).

Uses genuinely independent `data/external/climabench_climate_stance.csv` (900 tweets, 0 overlap
with the primary 22,202-row dataset) with strict hold-out of `external_test` (180 rows).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.evaluation.metrics import compute_classification_metrics  # noqa: E402
from ml.models.classical import (  # noqa: E402
    CLASSICAL_MODEL_SPECS,
    build_classical_pipeline,
    predict_classical_batch,
)
from ml.models.specs import TRANSFORMER_MODEL_SPECS  # noqa: E402
from ml.models.transformer import (  # noqa: E402
    predict_with_saved_transformer,
    train_transformer_model,
)
from ml.utils import LABELS, MODELS_DIR, SPLITS_DIR, TRAINED_CLASSICAL_DIR  # noqa: E402


def prepare_external_splits(ext_csv: Path, out_dir: Path, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(ext_csv, keep_default_na=False)
    train_df, temp_df = train_test_split(
        df, test_size=0.40, stratify=df["label"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=seed
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "external_train.csv", index=False)
    val_df.to_csv(out_dir / "external_val.csv", index=False)
    test_df.to_csv(out_dir / "external_test.csv", index=False)

    assert set(train_df["text"]).isdisjoint(set(test_df["text"]))
    assert set(val_df["text"]).isdisjoint(set(test_df["text"]))
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def _eval_classical(pipe: Any, df: pd.DataFrame, model_key: str, model_name: str) -> dict[str, Any]:
    texts = df["text"].astype(str).tolist()
    t0 = time.perf_counter()
    preds, _, _ = predict_classical_batch(pipe, texts)
    inf_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(texts))
    return compute_classification_metrics(
        y_true=df["label"].astype(str).tolist(),
        y_pred=preds,
        labels=LABELS,
        languages=df["language"].astype(str).tolist() if "language" in df.columns else None,
        model_key=model_key,
        model_name=model_name,
        avg_inference_ms=inf_ms,
    )


def _eval_transformer(model_dir: Path, df: pd.DataFrame, model_key: str, model_name: str) -> dict[str, Any]:
    texts = df["text"].astype(str).tolist()
    t0 = time.perf_counter()
    preds, _ = predict_with_saved_transformer(model_dir, texts, batch_size=16, use_cache=False)
    inf_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(texts))
    return compute_classification_metrics(
        y_true=df["label"].astype(str).tolist(),
        y_pred=preds,
        labels=LABELS,
        languages=df["language"].astype(str).tolist() if "language" in df.columns else None,
        model_key=model_key,
        model_name=model_name,
        avg_inference_ms=inf_ms,
    )


def run_experiments(exp_c_transformers: list[str] | None = None) -> list[dict[str, Any]]:
    ext_csv = ROOT_DIR / "data" / "external" / "climabench_climate_stance.csv"
    ext_splits_dir = ROOT_DIR / "data" / "external" / "splits"
    ext_full = pd.read_csv(ext_csv, keep_default_na=False)
    ext_train, ext_val, ext_test = prepare_external_splits(ext_csv, ext_splits_dir, seed=42)

    prim_train = pd.read_csv(SPLITS_DIR / "climate_train.csv", keep_default_na=False)
    prim_val = pd.read_csv(SPLITS_DIR / "climate_validation.csv", keep_default_na=False)
    prim_test = pd.read_csv(SPLITS_DIR / "climate_test.csv", keep_default_na=False)

    label2id = {lbl: idx for idx, lbl in enumerate(LABELS)}
    records: list[dict[str, Any]] = []

    def _record(exp_name: str, eval_split: str, m: dict[str, Any], train_rows: int) -> None:
        pc = m["per_class"]
        records.append(
            {
                "experiment": exp_name,
                "eval_split": eval_split,
                "train_samples": train_rows,
                "eval_samples": m["test_samples"],
                "model_key": m["model_key"],
                "model_name": m["model_name"],
                "accuracy": m["accuracy"],
                "macro_f1": m["macro_f1"],
                "weighted_f1": m["weighted_f1"],
                "precision_macro": m["precision_macro"],
                "recall_macro": m["recall_macro"],
                "favour_f1": pc["Favour"]["f1"],
                "against_f1": pc["Against"]["f1"],
                "none_f1": pc["None"]["f1"],
                "avg_inference_ms": m["avg_inference_ms"],
            }
        )
        print(
            f"[{exp_name} | {eval_split}] {m['model_key']:<14} | "
            f"Acc={m['accuracy']:.4f} | MacroF1={m['macro_f1']:.4f}"
        )

    # Experiment A: Zero-shot transfer from primary-trained models to external dataset
    for key, spec in CLASSICAL_MODEL_SPECS.items():
        art = TRAINED_CLASSICAL_DIR / f"{key}.joblib"
        if not art.exists():
            continue
        pipe = joblib.load(art)
        _record("Exp_A_ZeroShot_Transfer", "external_full_900", _eval_classical(pipe, ext_full, key, spec["name"]), len(prim_train))
        _record("Exp_A_ZeroShot_Transfer", "external_test_180", _eval_classical(pipe, ext_test, key, spec["name"]), len(prim_train))

    for key, spec in TRANSFORMER_MODEL_SPECS.items():
        mdir = MODELS_DIR / key
        if not (mdir / "config.json").exists():
            continue
        _record("Exp_A_ZeroShot_Transfer", "external_full_900", _eval_transformer(mdir, ext_full, key, spec["name"]), len(prim_train))
        _record("Exp_A_ZeroShot_Transfer", "external_test_180", _eval_transformer(mdir, ext_test, key, spec["name"]), len(prim_train))

    # Experiment B: Train and evaluate on external dataset (held-out external_test_180)
    exp_b_dir = MODELS_DIR / "external_experiments" / "exp_b"
    exp_b_dir.mkdir(parents=True, exist_ok=True)
    for key, spec in CLASSICAL_MODEL_SPECS.items():
        pipe = build_classical_pipeline(key, seed=42)
        pipe.fit(ext_train["text"].astype(str).tolist(), ext_train["label"].astype(str).tolist())
        _record("Exp_B_External_Only", "external_test_180", _eval_classical(pipe, ext_test, key, spec["name"]), len(ext_train))

    for key, spec in TRANSFORMER_MODEL_SPECS.items():
        out_dir = exp_b_dir / key
        train_transformer_model(
            model_key=key,
            train_texts=ext_train["text"].astype(str).tolist(),
            train_labels=[label2id[l] for l in ext_train["label"]],
            val_texts=ext_val["text"].astype(str).tolist(),
            val_labels=[label2id[l] for l in ext_val["label"]],
            label_names=LABELS,
            output_dir=out_dir,
            epochs=4,
            batch_size=16,
            learning_rate=3e-5,
            max_length=96,
            gradient_accumulation_steps=1,
            early_stopping_patience=2,
            seed=42,
        )
        _record("Exp_B_External_Only", "external_test_180", _eval_transformer(out_dir, ext_test, key, spec["name"]), len(ext_train))

    # Experiment C: Combined training (primary_train + external_train) evaluated on untouched test sets
    comb_train = pd.concat([prim_train[["text", "label"]], ext_train[["text", "label"]]], ignore_index=True)
    comb_val = pd.concat([prim_val[["text", "label"]], ext_val[["text", "label"]]], ignore_index=True)
    exp_c_dir = MODELS_DIR / "external_experiments" / "exp_c"
    exp_c_dir.mkdir(parents=True, exist_ok=True)

    for key, spec in CLASSICAL_MODEL_SPECS.items():
        pipe = build_classical_pipeline(key, seed=42)
        pipe.fit(comb_train["text"].astype(str).tolist(), comb_train["label"].astype(str).tolist())
        _record("Exp_C_Combined", "external_test_180", _eval_classical(pipe, ext_test, key, spec["name"]), len(comb_train))
        _record("Exp_C_Combined", "primary_test_3369", _eval_classical(pipe, prim_test, key, spec["name"]), len(comb_train))

    c_t_keys = exp_c_transformers if exp_c_transformers is not None else ["muril"]
    for key in c_t_keys:
        if key not in TRANSFORMER_MODEL_SPECS:
            continue
        spec = TRANSFORMER_MODEL_SPECS[key]
        out_dir = exp_c_dir / key
        train_transformer_model(
            model_key=key,
            train_texts=comb_train["text"].astype(str).tolist(),
            train_labels=[label2id[l] for l in comb_train["label"]],
            val_texts=comb_val["text"].astype(str).tolist(),
            val_labels=[label2id[l] for l in comb_val["label"]],
            label_names=LABELS,
            output_dir=out_dir,
            epochs=2,
            batch_size=16,
            learning_rate=3e-5,
            max_length=96,
            gradient_accumulation_steps=1,
            early_stopping_patience=2,
            seed=42,
        )
        _record("Exp_C_Combined", "external_test_180", _eval_transformer(out_dir, ext_test, key, spec["name"]), len(comb_train))
        _record("Exp_C_Combined", "primary_test_3369", _eval_transformer(out_dir, prim_test, key, spec["name"]), len(comb_train))

    out_csv = ROOT_DIR / "reports" / "cross_dataset_evaluation.csv"
    pd.DataFrame(records).to_csv(out_csv, index=False)
    print(f"Saved cross-dataset CSV -> {out_csv}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 external cross-dataset experiments.")
    parser.add_argument("--exp-c-transformers", nargs="*", default=["muril"])
    args = parser.parse_args()
    run_experiments(exp_c_transformers=args.exp_c_transformers)


if __name__ == "__main__":
    main()
