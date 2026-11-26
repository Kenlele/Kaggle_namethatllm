"""Evaluate & optimize multi-model OOF ensemble + post-processing on 5-fold GroupKFold."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from cv import CLASSES, FAMILIES, IDX_TO_CLASS, OUT_DIR, load_train_with_folds
from postprocess import (
    assign_within_clusters,
    blend_probs,
    cluster_prompts_tfidf,
    optimize_blend_weights,
    sinkhorn_knopp,
)


def main() -> None:
    df = load_train_with_folds(n_splits=5, seed=42)
    y = df["target"].values

    oof_files = sorted(OUT_DIR.glob("**/oof_*.npy"))
    if not oof_files:
        print("No OOF files found in outputs/. Run baseline.py or train_encoder_colab.py first.")
        return

    oof_dict: dict[str, np.ndarray] = {}
    print("=== INDIVIDUAL MODEL OOF BALANCED ACCURACY ===")
    for p in oof_files:
        arr = np.load(p)
        if arr.shape != (len(df), len(CLASSES)) or not np.all(arr.sum(axis=1) > 0):
            print(f"  [skip incomplete] {p.name}: shape={arr.shape}")
            continue
        name = p.stem.replace("oof_", "")
        oof_dict[name] = arr
        sc = balanced_accuracy_score(y, arr.argmax(axis=1))
        print(f"  {name:32s}: {sc:.4f}")

    if len(oof_dict) < 2:
        print("Need at least 2 complete OOF files to ensemble.")
        return

    # Nested out-of-fold weight optimization to prevent overfitting ensemble weights
    names = list(oof_dict.keys())
    oof_arith = np.zeros((len(df), len(CLASSES)), dtype=np.float64)
    oof_geom = np.zeros((len(df), len(CLASSES)), dtype=np.float64)

    for fold in range(5):
        tr = df["fold"].values != fold
        va = df["fold"].values == fold
        tr_dict = {n: oof_dict[n][tr] for n in names}
        va_mats = [oof_dict[n][va] for n in names]

        w_a, _, _ = optimize_blend_weights(tr_dict, y[tr], geometric=False)
        oof_arith[va] = blend_probs(va_mats, np.array([w_a[n] for n in names]), geometric=False)

        w_g, _, _ = optimize_blend_weights(tr_dict, y[tr], geometric=True)
        oof_geom[va] = blend_probs(va_mats, np.array([w_g[n] for n in names]), geometric=True)

    sc_arith = balanced_accuracy_score(y, oof_arith.argmax(1))
    sc_geom = balanced_accuracy_score(y, oof_geom.argmax(1))
    best_oof = oof_geom if sc_geom >= sc_arith else oof_arith
    best_kind = "geometric" if sc_geom >= sc_arith else "arithmetic"

    # Full-OOF fit weights for reporting / inference
    final_weights, _, _ = optimize_blend_weights(oof_dict, y, geometric=(best_kind == "geometric"))

    # Sweep Sinkhorn temperatures per fold
    best_sk_sc, best_sk_temp = -1.0, 1.0
    for temp in [0.5, 0.7, 0.85, 1.0, 1.2, 1.5]:
        sk = np.zeros_like(best_oof)
        for fold in range(5):
            va = df["fold"].values == fold
            sk[va] = sinkhorn_knopp(best_oof[va], temp=temp, n_iters=50)
        sc = balanced_accuracy_score(y, sk.argmax(1))
        if sc > best_sk_sc:
            best_sk_sc, best_sk_temp = sc, temp

    # Unsupervised prompt clustering + Hungarian per fold
    hung_preds = np.zeros(len(df), dtype=int)
    for fold in range(5):
        va = np.where(df["fold"].values == fold)[0]
        cids = cluster_prompts_tfidf(df["text"].iloc[va].tolist(), cluster_size=18)
        hung_preds[va] = assign_within_clusters(best_oof[va], cids, mode="hungarian")
    sc_hung = balanced_accuracy_score(y, hung_preds)

    print("\n================ NESTED OOF ENSEMBLE SUMMARY ================")
    print(f"Arithmetic Blend            : {sc_arith:.4f}")
    print(f"Geometric Blend             : {sc_geom:.4f}")
    print(f"Best ({best_kind}) + Sinkhorn (T={best_sk_temp}): {best_sk_sc:.4f}")
    print(f"Best ({best_kind}) + Unsup Cluster Hungarian : {sc_hung:.4f}")
    print("\nRecommended weights:", json.dumps(final_weights, indent=2))


if __name__ == "__main__":
    main()
