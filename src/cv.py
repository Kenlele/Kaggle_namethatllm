"""Deterministic prompt-grouped CV split shared across all models."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "outputs"

CLASSES = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASSES)}

FAMILIES = {
    "claude-fable-5": "claude",
    "claude-opus-4-6": "claude",
    "claude-opus-4-8": "claude",
    "claude-opus-5": "claude",
    "claude-sonnet-5": "claude",
    "gemini-3.1-pro-preview": "gemini",
    "gemini-3.6-flash": "gemini",
    "gemini-3.7-flash": "gemini",
    "gemini-3.8-flash": "gemini",
    "glm-5.3": "glm",
    "glm-5.3-flash": "glm",
    "gpt-5.5": "gpt",
    "gpt-5.6-luna": "gpt",
    "gpt-5.6-sol": "gpt",
    "gpt-5.6-terra": "gpt",
    "gpt-6-astra": "gpt",
    "kimi-k3": "kimi",
    "qwen3.8-max": "qwen",
}


def make_folds(n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Create deterministic GroupKFold split grouped by prompt_id."""
    train = pd.read_csv(DATA_DIR / "train.csv")
    assert sorted(train["model"].unique().tolist()) == CLASSES, "Class list mismatch!"

    # Shuffle prompt_ids deterministically before GroupKFold so fold assignment is randomized across prompt order
    rng = np.random.default_rng(seed)
    unique_prompts = np.array(sorted(train["prompt_id"].unique()))
    shuffled_prompts = rng.permutation(unique_prompts)
    prompt_to_rank = {p: i for i, p in enumerate(shuffled_prompts)}

    # Sort by shuffled prompt rank, then assign GroupKFold
    order = train["prompt_id"].map(prompt_to_rank).argsort(kind="mergesort").values
    gkf = GroupKFold(n_splits=n_splits)

    folds = np.full(len(train), -1, dtype=int)
    for fold, (_, val_idx) in enumerate(
        gkf.split(order, train["model"].values[order], groups=train["prompt_id"].values[order])
    ):
        folds[order[val_idx]] = fold

    train["fold"] = folds
    train["target"] = train["model"].map(CLASS_TO_IDX)

    # Verify zero prompt leakage across folds
    for f in range(n_splits):
        val_p = set(train.loc[train["fold"] == f, "prompt_id"])
        tr_p = set(train.loc[train["fold"] != f, "prompt_id"])
        assert len(val_p & tr_p) == 0, f"Prompt leakage in fold {f}!"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fold_path = OUT_DIR / "folds.csv"
    train[["id", "prompt_id", "model", "target", "fold"]].to_csv(fold_path, index=False)
    print(f"Saved {n_splits}-fold GroupKFold split to {fold_path}")
    print("Prompts per fold:", train.groupby("fold")["prompt_id"].nunique().to_dict())
    print("Rows per fold:", train["fold"].value_counts().sort_index().to_dict())
    return train


def load_train_with_folds(n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    fold_path = OUT_DIR / "folds.csv"
    train = pd.read_csv(DATA_DIR / "train.csv")
    if not fold_path.exists():
        return make_folds(n_splits=n_splits, seed=seed)
    folds = pd.read_csv(fold_path)
    merged = train.merge(folds[["id", "target", "fold"]], on="id", how="left")
    assert merged["fold"].isna().sum() == 0
    return merged


if __name__ == "__main__":
    make_folds()
