"""Colab Pro / GPU 5-fold Transformer & LLM LoRA trainer for Name That LLM.

Uses the exact same deterministic GroupKFold split from src/cv.py.
Supports:
  - Encoder models: answerdotai/ModernBERT-large, microsoft/deberta-v3-large, roberta-large
  - Decoder LLMs with LoRA/QLoRA: Qwen/Qwen2.5-7B, Qwen/Qwen2.5-14B, Qwen/Qwen3-8B, etc.

Example usage on Colab Pro (A100/L4):
  python src/train_encoder_colab.py \
      --model-name answerdotai/ModernBERT-large \
      --run-name modernbert_large_v1 \
      --epochs 6 --batch-size 16 --lr 3e-5 --add-typo-prefix

  python src/train_encoder_colab.py \
      --model-name Qwen/Qwen2.5-7B \
      --run-name qwen25_7b_lora_v1 \
      --use-lora --load-in-4bit --epochs 4 --batch-size 4 --grad-accum 4 --lr 1.5e-4 --add-typo-prefix
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from cv import CLASSES, OUT_DIR, load_train_with_folds


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_typo_prefix(text: str) -> str:
    """Explicit typographic & structural header so tokenizers never lose punctuation signals."""
    n_words = len(text.split())
    n_emdash = text.count("\u2014")
    n_emdash_sp = text.count(" \u2014 ")
    n_endash = text.count("\u2013")
    n_curly_s = text.count("\u2019") + text.count("\u2018")
    n_curly_d = text.count("\u201c") + text.count("\u201d")
    n_straight_s = text.count("'")
    n_straight_d = text.count('"')
    n_colon = text.count(":")
    n_semi = text.count(";")
    n_latex = text.count("$") + text.count("\\(") + text.count("\\[")
    return (
        f"[META words={n_words} em={n_emdash} em_sp={n_emdash_sp} en={n_endash} "
        f"csq={n_curly_s} cdq={n_curly_d} ssq={n_straight_s} sdq={n_straight_d} "
        f"col={n_colon} sem={n_semi} tex={n_latex}]\n"
    )


def format_texts(texts: list[str], add_typo_prefix: bool) -> list[str]:
    if not add_typo_prefix:
        return texts
    return [make_typo_prefix(t) + t for t in texts]


class TextClsDataset(Dataset):
    def __init__(self, texts: list[str], labels: np.ndarray | None, tokenizer, max_len: int):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding=False,
        )
        item = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def make_collate_fn(pad_token_id: int):
    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        max_l = max(len(x["input_ids"]) for x in batch)
        input_ids = []
        attention_mask = []
        for x in batch:
            pad_n = max_l - len(x["input_ids"])
            input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
            attention_mask.append(x["attention_mask"] + [0] * pad_n)
        out = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
        if "labels" in batch[0]:
            out["labels"] = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
        return out

    return collate


def build_model(args, tokenizer):
    num_labels = len(CLASSES)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    if args.use_lora:
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        quant_cfg = None
        if args.load_in_4bit:
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )

        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            num_labels=num_labels,
            quantization_config=quant_cfg,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        if args.load_in_4bit:
            model = prepare_model_for_kbit_training(model)

        target_modules = args.lora_targets.split(",")
        lora_cfg = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=target_modules,
            modules_to_save=["score", "classifier"],
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()
        return model

    cfg = AutoConfig.from_pretrained(
        args.model_name,
        num_labels=num_labels,
        trust_remote_code=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        config=cfg,
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    return model


@torch.no_grad()
def predict_probs(model, loader, device, use_bf16: bool) -> np.ndarray:
    model.eval()
    all_logits = []
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        all_logits.append(logits.float().cpu().numpy())
    logits = np.concatenate(all_logits, axis=0)
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def train_fold(args, df: pd.DataFrame, fold: int, save_dir: Path) -> tuple[np.ndarray, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Quick diagnostic on fold 0 to verify whether tokenizer preserves curly quotes & em-dash
    if fold == 0:
        sample_toks = tokenizer.tokenize("It’s vs It's — test")
        print(f"[Tokenizer check] 'It’s vs It\\'s — test' -> {sample_toks}")

    tr_df = df[df["fold"] != fold].reset_index(drop=True)
    va_df = df[df["fold"] == fold].reset_index(drop=True)

    tr_texts = format_texts(tr_df["text"].tolist(), args.add_typo_prefix)
    va_texts = format_texts(va_df["text"].tolist(), args.add_typo_prefix)

    tr_ds = TextClsDataset(tr_texts, tr_df["target"].values, tokenizer, args.max_len)
    va_ds = TextClsDataset(va_texts, va_df["target"].values, tokenizer, args.max_len)

    collate = make_collate_fn(tokenizer.pad_token_id)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=2)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate, num_workers=2)

    model = build_model(args, tokenizer)
    if not args.use_lora:
        model.to(device)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    total_steps = (len(tr_loader) // args.grad_accum + 1) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16 and torch.cuda.is_available()))
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    best_score = -1.0
    best_probs = None
    fold_dir = save_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0

        for step, batch in enumerate(tr_loader, 1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                loss = criterion(logits, labels) / args.grad_accum

            scaler.scale(loss).backward()
            running_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

        va_probs = predict_probs(model, va_loader, device, use_bf16)
        va_score = float(balanced_accuracy_score(va_df["target"].values, va_probs.argmax(1)))
        avg_loss = running_loss / max(len(tr_loader), 1)
        print(f"[Fold {fold}] Epoch {epoch}/{args.epochs} | loss={avg_loss:.4f} | val_bal_acc={va_score:.4f}")

        if va_score > best_score:
            best_score = va_score
            best_probs = va_probs
            model.save_pretrained(fold_dir)
            tokenizer.save_pretrained(fold_dir)

    del model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    assert best_probs is not None
    return best_probs, best_score


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", type=str, required=True)
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--folds", type=str, default="0,1,2,3,4")
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--add-typo-prefix", action="store_true")
    p.add_argument("--use-lora", action="store_true")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", type=str, default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    p.add_argument("--output-root", type=str, default=str(OUT_DIR))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    df = load_train_with_folds(n_splits=5, seed=42)
    save_dir = Path(args.output_root) / args.run_name
    save_dir.mkdir(parents=True, exist_ok=True)

    oof = np.zeros((len(df), len(CLASSES)), dtype=np.float64)
    oof_path = save_dir / f"oof_{args.run_name}.npy"
    if oof_path.exists():
        oof = np.load(oof_path)

    fold_list = [int(x) for x in args.folds.split(",")]
    scores = {}

    for fold in fold_list:
        va_idx = np.where(df["fold"].values == fold)[0]
        va_probs, best_sc = train_fold(args, df, fold, save_dir)
        oof[va_idx] = va_probs
        scores[f"fold_{fold}"] = best_sc
        np.save(oof_path, oof)

    # Evaluate overall OOF if all 5 folds populated
    if np.all(oof.sum(axis=1) > 0):
        full_sc = float(balanced_accuracy_score(df["target"].values, oof.argmax(1)))
        scores["oof_balanced_acc"] = full_sc
        print(f"\n=== {args.run_name} FULL 5-FOLD OOF BALANCED ACC: {full_sc:.4f} ===")

    meta = {"args": vars(args), "scores": scores}
    (save_dir / "run_summary.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
