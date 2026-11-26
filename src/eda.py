"""Comprehensive EDA for Kaggle 'Name That LLM'."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    sub = pd.read_parquet(DATA_DIR / "sample_submission.parquet")

    print("=== SHAPES & COLUMNS ===")
    print(f"train: {train.shape}, cols={list(train.columns)}")
    print(f"test:  {test.shape}, cols={list(test.columns)}")
    print(f"sub:   {sub.shape}, cols={list(sub.columns)}, dtypes={sub.dtypes.to_dict()}")
    print("\nSample submission head:")
    print(sub.head())

    print("\n=== MISSING VALUES & DUPLICATES ===")
    print("train nulls:\n", train.isnull().sum())
    print("test nulls:\n", test.isnull().sum())
    print("exact duplicate texts in train:", train["text"].duplicated().sum())
    print("unique prompt_ids in train:", train["prompt_id"].nunique())
    if "prompt_id" in test.columns:
        overlap = set(train["prompt_id"]).intersection(set(test["prompt_id"]))
        print("test unique prompt_ids:", test["prompt_id"].nunique(), "overlap with train:", len(overlap))

    print("\n=== TARGET CLASS DISTRIBUTION (18 MODELS) ===")
    vc = train["model"].value_counts().sort_index()
    print(vc.to_string())
    print(f"Total classes: {len(vc)}, min={vc.min()}, max={vc.max()}")

    print("\n=== PROMPT x MODEL MATRIX CHECK ===")
    ct = pd.crosstab(train["prompt_id"], train["model"])
    print("Entries per prompt distribution:", ct.sum(axis=1).value_counts().to_dict())
    print("Max occurrences of (prompt_id, model):", ct.values.max())
    missing_pairs = (ct == 0).sum().sum()
    print(f"Missing (prompt_id, model) pairs out of {ct.size}: {missing_pairs}")
    if missing_pairs > 0:
        print("Missing pairs:")
        for pid in ct.index:
            for m in ct.columns:
                if ct.loc[pid, m] == 0:
                    print(f"  prompt_id={pid}, model={m}")

    # Stylometric summary per model
    train["char_len"] = train["text"].str.len()
    train["word_len"] = train["text"].str.split().str.len()
    train["n_newlines"] = train["text"].str.count("\n")
    train["n_emdash"] = train["text"].str.count("\u2014")
    train["n_endash"] = train["text"].str.count("\u2013")
    train["n_double_hyphen"] = train["text"].str.count("--")
    train["n_bold"] = train["text"].str.count(r"\*\*")
    train["n_italic"] = train["text"].str.count(r"(?<!\*)\*(?!\*)")
    train["n_colon"] = train["text"].str.count(":")
    train["n_semicolon"] = train["text"].str.count(";")
    train["n_curly_quote"] = train["text"].str.count(r"[\u2018\u2019\u201c\u201d]")
    train["n_straight_quote"] = train["text"].str.count(r"['\"]")
    train["n_bullet"] = train["text"].str.count(r"(?m)^\s*[-*•]\s")
    train["n_latex"] = train["text"].str.count(r"\$|\\\[|\\\(")
    train["has_non_ascii"] = train["text"].apply(lambda s: any(ord(c) > 127 for c in s)).astype(int)

    cols = [
        "char_len", "word_len", "n_newlines", "n_emdash", "n_endash",
        "n_bold", "n_semicolon", "n_colon", "n_curly_quote",
        "n_straight_quote", "n_latex", "has_non_ascii",
    ]
    print("\n=== PER-MODEL STYLOMETRY MEANS ===")
    summary = train.groupby("model")[cols].mean().round(2)
    print(summary.to_string())

    # Check special unicode characters per model
    print("\n=== TOP NON-ASCII CHARS OVERALL ===")
    non_ascii = Counter(c for t in train["text"] for c in t if ord(c) > 127)
    for ch, cnt in non_ascii.most_common(20):
        print(f"  U+{ord(ch):04X} ({repr(ch)}): {cnt}")

    # Check prompt_id grouping structure in test.csv
    print("\n=== TEST.CSV PREVIEW ===")
    print(test.head(5))


if __name__ == "__main__":
    main()
