"""Hugging Face Indic & multilingual transformer models (MuRIL, mBERT, XLM-R, IndicBERT)."""
from __future__ import annotations

import gc
import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    Adafactor,
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from ml.models.specs import TRANSFORMER_MODEL_SPECS


class StanceDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int] | None, tokenizer: Any, max_length: int = 96) -> None:
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=False,
            max_length=max_length,
        )
        self.labels = labels

    def __len__(self) -> int:
        return int(len(self.encodings["input_ids"]))

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item: dict[str, Any] = {k: v[idx] for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def check_transformer_compatibility(model_key: str) -> dict[str, Any]:
    """Verify tokenizer/config loadability on Hugging Face Hub without fabricating results."""
    spec = TRANSFORMER_MODEL_SPECS[model_key]
    hf_id = spec["hf_id"]
    try:
        cfg = AutoConfig.from_pretrained(hf_id)
        tok = AutoTokenizer.from_pretrained(hf_id)
        sample_enc = tok("जलवायु परिवर्तन गंभीर है। জলবায়ু পরিবর্তন গুরুতর।", truncation=True)
        return {
            "model_key": model_key,
            "hf_id": hf_id,
            "compatible": True,
            "vocab_size": int(getattr(cfg, "vocab_size", len(tok))),
            "model_type": str(getattr(cfg, "model_type", "unknown")),
            "sample_token_count": len(sample_enc["input_ids"]),
        }
    except Exception as exc:
        return {
            "model_key": model_key,
            "hf_id": hf_id,
            "compatible": False,
            "error": str(exc),
        }


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _empty_device_cache(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def train_transformer_model(
    model_key: str,
    train_texts: list[str],
    train_labels: list[int],
    val_texts: list[str],
    val_labels: list[int],
    label_names: list[str],
    output_dir: Path,
    epochs: int = 2,
    batch_size: int = 8,
    learning_rate: float = 3e-5,
    max_length: int = 96,
    weight_decay: float = 0.01,
    gradient_accumulation_steps: int = 2,
    early_stopping_patience: int = 2,
    use_fp16: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune one transformer at a time with gradient accumulation, validation checkpointing, and early stopping."""
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    spec = TRANSFORMER_MODEL_SPECS[model_key]
    hf_id = spec["hf_id"]

    device = _get_device()
    fp16_active = bool(use_fp16 and device.type == "cuda")
    mps_bf16 = device.type == "mps"
    print(f"\n=== Training {spec['name']} on {device} (fp16={fp16_active}, bf16={mps_bf16}) ===")

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    id2label = {i: lbl for i, lbl in enumerate(label_names)}
    label2id = {lbl: i for i, lbl in enumerate(label_names)}
    load_kwargs: dict[str, Any] = {
        "num_labels": len(label_names),
        "id2label": id2label,
        "label2id": label2id,
    }
    if device.type == "mps":
        load_kwargs["attn_implementation"] = "eager"
    model = AutoModelForSequenceClassification.from_pretrained(hf_id, **load_kwargs)
    if device.type == "mps":
        for p_name, param in model.named_parameters():
            if "embeddings" in p_name or any(f"encoder.layer.{i}." in p_name for i in range(6)):
                param.requires_grad = False
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable_params:,} / {total_params:,}", flush=True)
    model.to(device)

    collator = DataCollatorWithPadding(tokenizer)
    train_ds = StanceDataset(train_texts, train_labels, tokenizer, max_length=max_length)
    val_ds = StanceDataset(val_texts, val_labels, tokenizer, max_length=max_length)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    trainable_param_list = [p for p in model.parameters() if p.requires_grad]
    if device.type == "mps":
        optimizer: torch.optim.Optimizer = Adafactor(
            trainable_param_list,
            lr=learning_rate,
            scale_parameter=False,
            relative_step=False,
            weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(trainable_param_list, lr=learning_rate, weight_decay=weight_decay)
    total_steps = max(1, (len(train_loader) // max(1, gradient_accumulation_steps)) * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=fp16_active)

    output_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    no_improve = 0
    history: list[dict[str, float]] = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for step, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            autocast_device = "mps" if mps_bf16 else "cuda"
            autocast_dtype = torch.bfloat16 if mps_bf16 else torch.float16
            with torch.amp.autocast(autocast_device, dtype=autocast_dtype, enabled=(fp16_active or mps_bf16)):
                out = model(**batch)
                loss = out.loss / max(1, gradient_accumulation_steps)

            if fp16_active:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += float(out.loss.item())
            if (step + 1) % max(1, gradient_accumulation_steps) == 0 or (step + 1) == len(train_loader):
                if fp16_active:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            if device.type == "mps" and (step + 1) % 100 == 0:
                _empty_device_cache(device)
            if (step + 1) % 200 == 0 or (step + 1) == len(train_loader):
                print(
                    f"  Epoch {epoch}/{epochs} step {step + 1}/{len(train_loader)} | avg_loss={total_loss / (step + 1):.4f}",
                    flush=True,
                )

        model.eval()
        val_preds: list[int] = []
        _empty_device_cache(device)
        with torch.inference_mode():
            for batch in val_loader:
                inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                with torch.amp.autocast("mps", dtype=torch.bfloat16, enabled=mps_bf16):
                    logits = model(**inputs).logits
                val_preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())

        val_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
        avg_loss = total_loss / max(1, len(train_loader))
        print(f"Epoch {epoch}/{epochs} | train_loss={avg_loss:.4f} | val_macro_f1={val_f1:.4f}")
        history.append({"epoch": float(epoch), "train_loss": avg_loss, "val_macro_f1": val_f1})

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            no_improve = 0
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
        else:
            no_improve += 1
            if no_improve >= early_stopping_patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    elapsed = round(time.perf_counter() - t_start, 2)
    meta = {
        "model_key": model_key,
        "hf_id": hf_id,
        "label_names": label_names,
        "best_val_macro_f1": round(best_val_f1, 4),
        "training_seconds": elapsed,
        "epochs_completed": len(history),
        "history": history,
        "device_used": str(device),
        "trainable_params": trainable_params,
        "total_params": total_params,
    }
    with open(output_dir / "training_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    del model, optimizer, scheduler, train_loader, val_loader
    gc.collect()
    _empty_device_cache(device)

    return meta


_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}
_WEIGHT_DOWNLOAD_LOCK = threading.Lock()
_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")


def has_transformer_weights(model_dir: Path) -> bool:
    """Return True only when config.json and serialized weight files exist on disk."""
    if not (model_dir / "config.json").exists():
        return False
    return any((model_dir / fname).exists() for fname in _WEIGHT_FILES)


def ensure_final_model_weights(model_dir: Path, repo_id: str | None = None) -> bool:
    """Download transformer weights from a Hugging Face Hub repo or MODEL_WEIGHTS_URL if absent."""
    if has_transformer_weights(model_dir):
        return True

    hf_repo = (repo_id if repo_id is not None else os.getenv("FINAL_MODEL_REPO", "")).strip()
    weights_url = os.getenv("MODEL_WEIGHTS_URL", "").strip()
    if not hf_repo and not weights_url:
        return False

    with _WEIGHT_DOWNLOAD_LOCK:
        if has_transformer_weights(model_dir):
            return True
        model_dir.mkdir(parents=True, exist_ok=True)
        if hf_repo:
            from huggingface_hub import snapshot_download

            token = os.getenv("HF_TOKEN", "").strip() or None
            snapshot_download(
                repo_id=hf_repo,
                local_dir=str(model_dir),
                token=token,
            )
        elif weights_url:
            dest = model_dir / "model.safetensors"
            tmp_dest = model_dir / "model.safetensors.part"
            req = urllib.request.Request(weights_url, headers={"User-Agent": "IndicClimateAI/1.0"})
            with urllib.request.urlopen(req, timeout=600) as resp, open(tmp_dest, "wb") as out:
                while chunk := resp.read(1024 * 1024):
                    out.write(chunk)
            tmp_dest.replace(dest)

    return has_transformer_weights(model_dir)


def predict_with_saved_transformer(
    model_dir: Path,
    texts: list[str],
    max_length: int = 96,
    batch_size: int = 16,
    use_cache: bool = False,
) -> tuple[list[str], np.ndarray]:
    if not has_transformer_weights(model_dir):
        raise FileNotFoundError(f"Model weights not found at {model_dir}")

    device = _get_device()
    cache_key = str(model_dir.resolve())
    if use_cache and cache_key in _MODEL_CACHE:
        tokenizer, model = _MODEL_CACHE[cache_key]
    else:
        if use_cache and _MODEL_CACHE:
            _MODEL_CACHE.clear()
            gc.collect()
            _empty_device_cache(device)
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        model.to(device)
        model.eval()
        if use_cache:
            _MODEL_CACHE[cache_key] = (tokenizer, model)

    collator = DataCollatorWithPadding(tokenizer)
    ds = StanceDataset(texts, None, tokenizer, max_length=max_length)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collator)

    probs_all: list[np.ndarray] = []
    mps_bf16 = device.type == "mps"
    with torch.inference_mode():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("mps", dtype=torch.bfloat16, enabled=mps_bf16):
                logits = model(**inputs).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            probs_all.append(probs)

    probs_mat = np.vstack(probs_all) if probs_all else np.zeros((0, len(model.config.id2label)))
    id2label = model.config.id2label
    pred_labels = [str(id2label[int(idx)]) for idx in np.argmax(probs_mat, axis=1)]

    if not use_cache:
        del model
        gc.collect()
        _empty_device_cache(device)
    return pred_labels, probs_mat
