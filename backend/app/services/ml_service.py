"""ML inference, model registry, evaluation, dataset inspection, and background training service."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.models.classical import CLASSICAL_MODEL_SPECS
from ml.models.specs import TRANSFORMER_MODEL_SPECS
from ml.preprocessing.cleaner import clean_text, detect_script_language
from ml.utils import (
    CHARTS_DIR,
    LABELS,
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    TRAINED_CLASSICAL_DIR,
    load_config,
)

_CLASSICAL_CACHE: dict[str, Any] = {}
_TRAIN_LOCK = threading.Lock()
_TRAIN_STATUS: dict[str, Any] = {
    "running": False,
    "current_model": None,
    "last_completed": [],
    "last_error": None,
    "started_at": None,
    "finished_at": None,
}


def get_project_overview() -> dict[str, Any]:
    cfg = load_config()
    eval_data = get_evaluation_summary()
    stats = get_dataset_stats()
    models_list = list_models()
    return {
        "project_title": cfg["project_title"],
        "course_code": cfg["course_code"],
        "target_claim": cfg["target_claim"],
        "labels": cfg["labels"],
        "languages": cfg["languages"],
        "dataset_source": cfg["dataset_source"],
        "best_model_key": eval_data.get("best_model_key"),
        "best_model_name": eval_data.get("best_model_name"),
        "total_samples": stats.get("total_samples", 0) if stats else 0,
        "trained_models_count": sum(1 for m in models_list if m["trained"]),
        "total_models_count": len(models_list),
    }


def list_models() -> list[dict[str, Any]]:
    eval_summary = get_evaluation_summary()
    metrics_by_key = {m["model_key"]: m for m in eval_summary.get("models", [])}

    models: list[dict[str, Any]] = []
    for key, spec in CLASSICAL_MODEL_SPECS.items():
        art_path = TRAINED_CLASSICAL_DIR / f"{key}.joblib"
        trained = art_path.exists()
        m_metrics = metrics_by_key.get(key)
        models.append(
            {
                "model_key": key,
                "name": spec["name"],
                "family": spec["family"],
                "kind": "classical",
                "description": spec["description"],
                "trained": trained,
                "status": "Trained" if trained else "Model not trained",
                "metrics": m_metrics,
            }
        )

    for key, spec in TRANSFORMER_MODEL_SPECS.items():
        model_dir = _resolve_transformer_dir(key)
        trained = _has_transformer_weights(model_dir)
        m_metrics = metrics_by_key.get(key)
        models.append(
            {
                "model_key": key,
                "name": spec["name"],
                "family": spec["family"],
                "kind": "transformer",
                "hf_id": spec["hf_id"],
                "description": spec["description"],
                "trained": trained,
                "status": "Trained" if trained else "Model not trained",
                "metrics": m_metrics,
            }
        )
    return models


def get_evaluation_summary() -> dict[str, Any]:
    summary_path = METRICS_DIR / "evaluation_summary.json"
    if not summary_path.exists():
        return {"best_model_key": None, "best_model_name": None, "models": []}
    with open(summary_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_dataset_stats() -> dict[str, Any] | None:
    stats_path = METRICS_DIR / "dataset_stats.json"
    prepare_meta_path = METRICS_DIR / "dataset_prepare_meta.json"
    pol_inspect_path = METRICS_DIR / "pol_nli_inspection.json"
    pol_aux_path = METRICS_DIR / "pol_nli_prepare_meta.json"

    if not stats_path.exists():
        return None
    with open(stats_path, "r", encoding="utf-8") as f:
        stats = json.load(f)

    if prepare_meta_path.exists():
        with open(prepare_meta_path, "r", encoding="utf-8") as f:
            stats["prepare_meta"] = json.load(f)
    if pol_inspect_path.exists():
        with open(pol_inspect_path, "r", encoding="utf-8") as f:
            stats["pol_nli_inspection"] = json.load(f)
    if pol_aux_path.exists():
        with open(pol_aux_path, "r", encoding="utf-8") as f:
            stats["pol_nli_auxiliary"] = json.load(f)

    available_charts = sorted([p.name for p in CHARTS_DIR.glob("*.png")]) if CHARTS_DIR.exists() else []
    stats["charts"] = available_charts
    return stats


def get_dataset_samples(
    language: str | None = None,
    label: str | None = None,
    split: str | None = None,
    limit: int = 25,
) -> list[dict[str, Any]]:
    csv_path = PROCESSED_DIR / "climate_stance_dataset.csv"
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path, keep_default_na=False)
    if language and language != "All":
        df = df[df["language"] == language]
    if label and label != "All":
        df = df[df["label"] == label]
    if split and split != "All":
        df = df[df["split"] == split]
    cols = [
        c
        for c in ("id", "text", "original_text", "language", "label", "split", "translation_status", "original_source")
        if c in df.columns
    ]
    return df[cols].head(limit).fillna("").to_dict(orient="records")


def _load_classical_model(model_key: str) -> Any:
    art_path = TRAINED_CLASSICAL_DIR / f"{model_key}.joblib"
    if not art_path.exists():
        raise FileNotFoundError("Model not trained")
    if model_key not in _CLASSICAL_CACHE:
        _CLASSICAL_CACHE[model_key] = joblib.load(art_path)
    return _CLASSICAL_CACHE[model_key]


def _format_prob_dict(classes: list[str], probs_row: np.ndarray) -> dict[str, float]:
    out = {lbl: 0.0 for lbl in LABELS}
    for cls_name, val in zip(classes, probs_row):
        if cls_name in out:
            out[cls_name] = round(float(val), 4)
    return out


_WEIGHT_FILE_NAMES = ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")


def _has_transformer_weights(model_dir: Path) -> bool:
    if not (model_dir / "config.json").exists():
        return False
    return any((model_dir / fname).exists() for fname in _WEIGHT_FILE_NAMES)


def _get_final_selected_key() -> str | None:
    final_meta = MODELS_DIR / "final_model" / "selection_meta.json"
    if final_meta.exists():
        try:
            sel_key = json.loads(final_meta.read_text(encoding="utf-8")).get("selected_model_key")
            if sel_key:
                return str(sel_key)
        except Exception:
            pass
    return "indicbert" if (MODELS_DIR / "final_model" / "config.json").exists() else None


def get_default_model_key() -> str:
    env_key = os.getenv("DEFAULT_MODEL_KEY", "").strip()
    if env_key:
        return env_key
    eval_data = get_evaluation_summary()
    best_key = eval_data.get("best_model_key")
    if best_key:
        if _has_transformer_weights(MODELS_DIR / best_key) or (TRAINED_CLASSICAL_DIR / f"{best_key}.joblib").exists():
            return str(best_key)
    if _has_transformer_weights(MODELS_DIR / "xlmr"):
        return "xlmr"
    sel_key = _get_final_selected_key()
    final_dir = MODELS_DIR / "final_model"
    if sel_key and (_has_transformer_weights(MODELS_DIR / sel_key) or _has_transformer_weights(final_dir)):
        return str(sel_key)
    for m in list_models():
        if m["trained"]:
            return str(m["model_key"])
    return "xlmr"


def _resolve_transformer_dir(model_key: str) -> Path:
    specific_dir = MODELS_DIR / model_key
    if _has_transformer_weights(specific_dir):
        return specific_dir

    default_key = os.getenv("DEFAULT_MODEL_KEY", "xlmr").strip() or "xlmr"
    if model_key == default_key and (
        os.getenv("FINAL_MODEL_REPO", "").strip() or os.getenv("MODEL_WEIGHTS_URL", "").strip()
    ):
        try:
            from ml.models.transformer import ensure_final_model_weights

            ensure_final_model_weights(specific_dir)
        except Exception:
            pass
        if _has_transformer_weights(specific_dir):
            return specific_dir

    final_dir = MODELS_DIR / "final_model"
    selected_key = _get_final_selected_key()
    if model_key == "final_model" or (selected_key and model_key == selected_key):
        indic_repo = os.getenv("INDICBERT_MODEL_REPO", "").strip()
        if not indic_repo:
            cand_repo = os.getenv("FINAL_MODEL_REPO", "").strip()
            if "indicbert" in cand_repo.lower():
                indic_repo = cand_repo
        if not _has_transformer_weights(final_dir) and indic_repo:
            try:
                from ml.models.transformer import ensure_final_model_weights

                ensure_final_model_weights(final_dir, repo_id=indic_repo)
            except Exception:
                pass
        if (final_dir / "config.json").exists():
            return final_dir
    return specific_dir


def get_readiness_info() -> dict[str, Any]:
    """Return deployment health/readiness metadata for the active default model checkpoint."""
    default_key = get_default_model_key()
    if default_key in CLASSICAL_MODEL_SPECS:
        art_path = TRAINED_CLASSICAL_DIR / f"{default_key}.joblib"
        ready = art_path.exists()
        size_mb = round(art_path.stat().st_size / (1024 * 1024), 2) if ready else 0.0
        return {
            "default_model_key": default_key,
            "final_model_dir": str(art_path),
            "final_model_ready": ready,
            "weights_file": art_path.name if ready else None,
            "weights_size_mb": size_mb,
            "model_type": "classical",
            "remote_weights_configured": False,
        }

    active_dir = _resolve_transformer_dir(default_key)
    weights_path = next((active_dir / name for name in _WEIGHT_FILE_NAMES if (active_dir / name).exists()), None)
    weights_size_mb = round(weights_path.stat().st_size / (1024 * 1024), 2) if weights_path else 0.0
    final_ready = _has_transformer_weights(active_dir)
    model_type = None
    cfg_path = active_dir / "config.json"
    if cfg_path.exists():
        try:
            model_type = json.loads(cfg_path.read_text(encoding="utf-8")).get("model_type")
        except Exception:
            pass
    return {
        "default_model_key": default_key,
        "final_model_dir": str(active_dir),
        "final_model_ready": final_ready,
        "weights_file": weights_path.name if weights_path else None,
        "weights_size_mb": weights_size_mb,
        "model_type": model_type,
        "remote_weights_configured": bool(
            os.getenv("FINAL_MODEL_REPO", "").strip() or os.getenv("MODEL_WEIGHTS_URL", "").strip()
        ),
    }


def predict_single(text: str, language: str = "Auto", model_key: str | None = None) -> dict[str, Any]:
    resolved_key = model_key.strip() if model_key and model_key.strip() else get_default_model_key()
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Input text cannot be empty.")

    det_lang, det_code = detect_script_language(cleaned)
    resolved_lang = det_lang if language in ("Auto", "", None) else language

    t0 = time.perf_counter()
    if resolved_key in CLASSICAL_MODEL_SPECS:
        pipe = _load_classical_model(resolved_key)
        pred = str(pipe.predict([cleaned])[0])
        probs_row = pipe.predict_proba([cleaned])[0]
        classes = [str(c) for c in pipe.classes_]
        prob_map = _format_prob_dict(classes, probs_row)
        model_name = CLASSICAL_MODEL_SPECS[resolved_key]["name"]
    elif resolved_key in TRANSFORMER_MODEL_SPECS or resolved_key == "final_model":
        model_dir = _resolve_transformer_dir(resolved_key)
        if not _has_transformer_weights(model_dir):
            raise FileNotFoundError("Model not trained")
        from ml.models.transformer import predict_with_saved_transformer
        from transformers import AutoConfig

        preds, probs_mat = predict_with_saved_transformer(model_dir, [cleaned], use_cache=True)
        pred = preds[0]
        cfg = AutoConfig.from_pretrained(model_dir)
        classes = [str(cfg.id2label[i]) for i in range(len(cfg.id2label))]
        prob_map = _format_prob_dict(classes, probs_mat[0])
        model_name = TRANSFORMER_MODEL_SPECS.get(resolved_key, {}).get("name", "IndicBERTv2 Final Model")
    else:
        raise ValueError(f"Unknown model key '{resolved_key}'.")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    confidence = round(float(max(prob_map.values()) if prob_map else 0.0), 4)

    return {
        "text": text,
        "cleaned_text": cleaned,
        "detected_language": det_lang,
        "detected_language_code": det_code,
        "selected_language": resolved_lang,
        "model_key": resolved_key,
        "model_name": model_name,
        "stance": pred,
        "confidence": confidence,
        "probabilities": prob_map,
        "processing_time_ms": elapsed_ms,
    }


def predict_batch_texts(texts: list[str], model_key: str) -> list[dict[str, Any]]:
    cleaned_list = [clean_text(t) for t in texts]
    if model_key in CLASSICAL_MODEL_SPECS:
        pipe = _load_classical_model(model_key)
        t0 = time.perf_counter()
        preds = [str(p) for p in pipe.predict(cleaned_list)]
        probs = pipe.predict_proba(cleaned_list)
        classes = [str(c) for c in pipe.classes_]
        per_row_ms = round(((time.perf_counter() - t0) * 1000.0) / max(1, len(texts)), 2)
    elif model_key in TRANSFORMER_MODEL_SPECS or model_key == "final_model":
        model_dir = _resolve_transformer_dir(model_key)
        if not _has_transformer_weights(model_dir):
            raise FileNotFoundError("Model not trained")
        from ml.models.transformer import predict_with_saved_transformer
        from transformers import AutoConfig

        t0 = time.perf_counter()
        preds, probs = predict_with_saved_transformer(model_dir, cleaned_list, use_cache=True)
        per_row_ms = round(((time.perf_counter() - t0) * 1000.0) / max(1, len(texts)), 2)
        cfg = AutoConfig.from_pretrained(model_dir)
        classes = [str(cfg.id2label[i]) for i in range(len(cfg.id2label))]
    else:
        raise ValueError(f"Unknown model key '{model_key}'.")

    rows: list[dict[str, Any]] = []
    for raw, cln, pred, p_row in zip(texts, cleaned_list, preds, probs):
        det_lang, _ = detect_script_language(cln)
        prob_map = _format_prob_dict(classes, p_row)
        rows.append(
            {
                "text": raw,
                "detected_language": det_lang,
                "stance": pred,
                "confidence": round(float(max(prob_map.values())), 4),
                "probabilities": prob_map,
                "processing_time_ms": per_row_ms,
            }
        )
    return rows


def predict_compare(
    text: str,
    language: str = "Auto",
    model_keys: list[str] | None = None,
) -> dict[str, Any]:
    trained_keys = [m["model_key"] for m in list_models() if m["trained"]]
    target_keys = model_keys if model_keys else trained_keys
    if not target_keys:
        raise FileNotFoundError("Model not trained")

    predictions = []
    errors = []
    for key in target_keys:
        try:
            predictions.append(predict_single(text=text, language=language, model_key=key))
        except FileNotFoundError:
            errors.append({"model_key": key, "error": "Model not trained"})

    if not predictions:
        raise FileNotFoundError("Model not trained")

    stances = [p["stance"] for p in predictions]
    unique_stances = set(stances)
    if len(unique_stances) == 1:
        agreement = {
            "status": "unanimous",
            "consensus": stances[0],
            "summary": f"All {len(predictions)} models agree on '{stances[0]}'.",
        }
    else:
        counts = {s: stances.count(s) for s in unique_stances}
        top_s, top_c = max(counts.items(), key=lambda kv: kv[1])
        agreement = {
            "status": "disagreement",
            "consensus": top_s if top_c > len(predictions) / 2 else None,
            "summary": f"Models disagree ({', '.join(f'{k}: {v}' for k, v in counts.items())}).",
        }

    return {
        "text": text,
        "detected_language": predictions[0]["detected_language"],
        "predictions": predictions,
        "untrained": errors,
        "agreement": agreement,
    }


def start_background_training(model_keys: list[str], epochs: int | None = None) -> dict[str, Any]:
    with _TRAIN_LOCK:
        if _TRAIN_STATUS["running"]:
            return {"started": False, "reason": "Training already in progress", "status": dict(_TRAIN_STATUS)}

        _TRAIN_STATUS.update(
            {
                "running": True,
                "current_model": ", ".join(model_keys),
                "last_completed": [],
                "last_error": None,
                "started_at": time.time(),
                "finished_at": None,
            }
        )

    def _worker() -> None:
        try:
            from ml.evaluation.evaluate import evaluate_all_trained_models

            classical_keys = [k for k in model_keys if k in CLASSICAL_MODEL_SPECS]
            transformer_keys = [k for k in model_keys if k in TRANSFORMER_MODEL_SPECS]
            if classical_keys:
                from ml.training.train_classical import train_classical_models

                train_classical_models(mode="climate_stance", selected_keys=classical_keys)
                for ck in classical_keys:
                    _CLASSICAL_CACHE.pop(ck, None)
                    _TRAIN_STATUS["last_completed"].append(ck)

            if transformer_keys:
                from ml.training.train_transformer import run_transformer_training

                for tk in transformer_keys:
                    _TRAIN_STATUS["current_model"] = tk
                    run_transformer_training(model_key=tk, epochs=epochs)
                    _TRAIN_STATUS["last_completed"].append(tk)

            evaluate_all_trained_models()
        except Exception as exc:
            _TRAIN_STATUS["last_error"] = str(exc)
        finally:
            _TRAIN_STATUS["running"] = False
            _TRAIN_STATUS["current_model"] = None
            _TRAIN_STATUS["finished_at"] = time.time()

    threading.Thread(target=_worker, daemon=True).start()
    return {"started": True, "status": dict(_TRAIN_STATUS)}


def get_training_status() -> dict[str, Any]:
    return dict(_TRAIN_STATUS)
