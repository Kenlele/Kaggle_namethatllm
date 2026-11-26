"""Kaggle GPU 5-fold GroupKFold trainer for ModernBERT-large (Name That LLM).

Runs completely autonomously on Kaggle GPU, saves:
  - /kaggle/working/oof_modernbert_large.npy
  - /kaggle/working/run_summary.json
  - /kaggle/working/modernbert_large/fold_{0..4}/  (attachable via kernel_sources to offline sub!)
"""
import gc
import json
import os
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import random
import subprocess
import sys
from pathlib import Path

# Ensure transformers supports ModernBERT (>=4.48)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.48.0", "accelerate"])

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

MODEL_NAME = "answerdotai/ModernBERT-large"
SEED = 42
N_SPLITS = 5
MAX_LEN = 512
EPOCHS = 6
BATCH_SIZE = 8
GRAD_ACCUM = 2
LR = 3e-5
WEIGHT_DECAY = 0.01
LABEL_SMOOTHING = 0.05

DATA_DIR = next(Path("/kaggle/input").rglob("train.csv")).parent
print("Detected DATA_DIR:", DATA_DIR, flush=True)
OUT_DIR = Path("/kaggle/working")
SAVE_DIR = OUT_DIR / "modernbert_large"
SAVE_DIR.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_typo_prefix(text: str) -> str:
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


def build_folds(train: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    classes = sorted(train["model"].unique().tolist())
    c2i = {c: i for i, c in enumerate(classes)}
    rng = np.random.default_rng(SEED)
    unique_prompts = np.array(sorted(train["prompt_id"].unique()))
    shuffled = rng.permutation(unique_prompts)
    p2r = {p: i for i, p in enumerate(shuffled)}
    order = train["prompt_id"].map(p2r).argsort(kind="mergesort").values
    gkf = GroupKFold(n_splits=N_SPLITS)
    folds = np.full(len(train), -1, dtype=int)
    for f, (_, va) in enumerate(gkf.split(order, train["model"].values[order], groups=train["prompt_id"].values[order])):
        folds[order[va]] = f
    train = train.copy()
    train["fold"] = folds
    train["target"] = train["model"].map(c2i)
    return train, classes


class TextClsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(self.texts[idx], truncation=True, max_length=self.max_len, padding=False)
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": int(self.labels[idx])}


def make_collate(pad_id):
    def collate(batch):
        ml = max(len(x["input_ids"]) for x in batch)
        ids = [x["input_ids"] + [pad_id] * (ml - len(x["input_ids"])) for x in batch]
        msk = [x["attention_mask"] + [0] * (ml - len(x["attention_mask"])) for x in batch]
        lbl = [x["labels"] for x in batch]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(msk, dtype=torch.long),
            "labels": torch.tensor(lbl, dtype=torch.long),
        }
    return collate


@torch.no_grad()
def predict_probs(model, loader, device, amp_dtype):
    model.eval()
    all_logits = []
    for batch in loader:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
        all_logits.append(logits.float().cpu().numpy())
    logits = np.concatenate(all_logits, axis=0)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def main():
    seed_everything(SEED)
    print("CUDA available:", torch.cuda.is_available(), "Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    print(f"Using amp_dtype={amp_dtype}")

    train_raw = pd.read_csv(DATA_DIR / "train.csv")
    df, classes = build_folds(train_raw)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print("Tokenizer check:", tokenizer.tokenize("It’s vs It's — test"))

    oof = np.zeros((len(df), len(classes)), dtype=np.float64)
    scores = {}

    for fold in range(N_SPLITS):
        tr_df = df[df["fold"] != fold].reset_index(drop=True)
        va_df = df[df["fold"] == fold].reset_index(drop=True)
        va_idx = np.where(df["fold"].values == fold)[0]

        tr_texts = [make_typo_prefix(t) + t for t in tr_df["text"].tolist()]
        va_texts = [make_typo_prefix(t) + t for t in va_df["text"].tolist()]

        collate = make_collate(tokenizer.pad_token_id)
        tr_loader = DataLoader(TextClsDataset(tr_texts, tr_df["target"].values, tokenizer, MAX_LEN), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate, num_workers=2)
        va_loader = DataLoader(TextClsDataset(va_texts, va_df["target"].values, tokenizer, MAX_LEN), batch_size=BATCH_SIZE * 2, shuffle=False, collate_fn=collate, num_workers=2)

        cfg = AutoConfig.from_pretrained(MODEL_NAME, num_labels=len(classes))
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, config=cfg, attn_implementation="sdpa"
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        total_steps = (len(tr_loader) // GRAD_ACCUM + 1) * EPOCHS
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
        criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)
        scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

        best_sc = -1.0
        best_probs = None
        fold_dir = SAVE_DIR / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, EPOCHS + 1):
            model.train()
            optimizer.zero_grad()
            running_loss = 0.0
            for step, batch in enumerate(tr_loader, 1):
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(
                        input_ids=batch["input_ids"].to(device),
                        attention_mask=batch["attention_mask"].to(device),
                    ).logits
                    loss = criterion(logits, batch["labels"].to(device)) / GRAD_ACCUM
                scaler.scale(loss).backward()
                running_loss += loss.item() * GRAD_ACCUM
                if step % GRAD_ACCUM == 0 or step == len(tr_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
                    scheduler.step()

            va_probs = predict_probs(model, va_loader, device, amp_dtype)
            va_sc = float(balanced_accuracy_score(va_df["target"].values, va_probs.argmax(1)))
            print(f"[Fold {fold}] Epoch {epoch}/{EPOCHS} | loss={running_loss/len(tr_loader):.4f} | val_bal_acc={va_sc:.4f}", flush=True)
            if va_sc > best_sc:
                best_sc = va_sc
                best_probs = va_probs
                model.save_pretrained(fold_dir)
                tokenizer.save_pretrained(fold_dir)

        oof[va_idx] = best_probs
        scores[f"fold_{fold}"] = best_sc
        np.save(OUT_DIR / "oof_modernbert_large.npy", oof)

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    full_sc = float(balanced_accuracy_score(df["target"].values, oof.argmax(1)))
    scores["oof_balanced_acc"] = full_sc
    print(f"\n=== MODERNBERT-LARGE FULL 5-FOLD OOF BALANCED ACC: {full_sc:.4f} ===")

    # Sinkhorn check per fold
    oof_sk = np.zeros_like(oof)
    for fold in range(N_SPLITS):
        va = df["fold"].values == fold
        p = np.clip(oof[va], 1e-12, 1.0)
        tc = len(p) / len(classes)
        for _ in range(40):
            p = p / np.clip(p.sum(0, keepdims=True), 1e-12, None) * tc
            p = p / np.clip(p.sum(1, keepdims=True), 1e-12, None)
        oof_sk[va] = p
    sk_sc = float(balanced_accuracy_score(df["target"].values, oof_sk.argmax(1)))
    scores["oof_sinkhorn_balanced_acc"] = sk_sc
    print(f"=== MODERNBERT-LARGE + SINKHORN BALANCED ACC: {sk_sc:.4f} ===")

    (OUT_DIR / "run_summary.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
