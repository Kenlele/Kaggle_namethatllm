"""Phase 1 Local Baseline: Multi-view TF-IDF + Stylometry on 5-fold GroupKFold.

Also tests:
1. Balanced Accuracy post-processing (class multiplier / Sinkhorn balancing)
2. Unsupervised prompt clustering + Soft/Hard Bipartite Assignment (Hungarian / Sinkhorn per cluster)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix, hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from cv import CLASSES, FAMILIES, IDX_TO_CLASS, OUT_DIR, load_train_with_folds
from features import extract_stylometry_df


def sinkhorn_normalize(probs: np.ndarray, n_iters: int = 30, temp: float = 1.0) -> np.ndarray:
    """Adjust class columns so predicted class marginals match uniform (for Balanced Accuracy)."""
    p = np.clip(probs, 1e-12, 1.0) ** (1.0 / temp)
    p = p / p.sum(axis=1, keepdims=True)
    n, k = p.shape
    target_col = n / k
    for _ in range(n_iters):
        p = p / np.clip(p.sum(axis=0, keepdims=True), 1e-12, None) * target_col
        p = p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
    return p


def build_feature_matrix(
    train_texts: list[str],
    val_texts: list[str],
    styl_tr: np.ndarray,
    styl_va: np.ndarray,
) -> tuple[csr_matrix, csr_matrix]:
    # 1. Case-insensitive word n-grams (captures lexical style & phrases)
    vec_word = TfidfVectorizer(
        ngram_range=(1, 3),
        min_df=2,
        max_features=80000,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    # 2. Punctuation & case-preserving token n-grams (captures —, ’, ', :, ;, capitalization)
    vec_punct_word = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=60000,
        lowercase=False,
        sublinear_tf=True,
        token_pattern=r"(?u)[\w']+|[—–’‘“”'\":;,.!?()$-]+",
    )
    # 3. Character n-grams (case-sensitive, preserves EVERY typographic detail!)
    vec_char = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=3,
        max_features=120000,
        lowercase=False,
        sublinear_tf=True,
    )
    # 4. Character word-boundary n-grams (captures prefixes/suffixes)
    vec_char_wb = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=80000,
        lowercase=False,
        sublinear_tf=True,
    )

    X_tr_list = [
        vec_word.fit_transform(train_texts),
        vec_punct_word.fit_transform(train_texts),
        vec_char.fit_transform(train_texts),
        vec_char_wb.fit_transform(train_texts),
        csr_matrix(styl_tr * 0.15),  # balanced scaling alongside L2-normalized TF-IDF
    ]
    X_va_list = [
        vec_word.transform(val_texts),
        vec_punct_word.transform(val_texts),
        vec_char.transform(val_texts),
        vec_char_wb.transform(val_texts),
        csr_matrix(styl_va * 0.15),
    ]
    return hstack(X_tr_list, format="csr"), hstack(X_va_list, format="csr")


def evaluate_oracle_prompt_hungarian(oof_probs: np.ndarray, df: pd.DataFrame) -> float:
    """Upper-bound check: if prompt clusters are known, what does 1-to-1 Hungarian assignment give?"""
    preds = np.zeros(len(df), dtype=int)
    for pid, grp in df.groupby("prompt_id"):
        idx = grp.index.values
        log_p = np.log(np.clip(oof_probs[idx], 1e-12, 1.0))
        row_ind, col_ind = linear_sum_assignment(-log_p)
        preds[idx[row_ind]] = col_ind
    return float(balanced_accuracy_score(df["target"].values, preds))


def cluster_prompts_unsupervised(texts: list[str], cluster_size: int = 18) -> np.ndarray:
    """Reconstruct prompt clusters from text alone (NO prompt_id used!) using TF-IDF cosine graph."""
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.4,
        sublinear_tf=True,
        stop_words="english",
    )
    X = vec.fit_transform(texts)
    sim = (X @ X.T).toarray()
    np.fill_diagonal(sim, -1.0)

    n = len(texts)
    assigned = np.full(n, -1, dtype=int)
    cid = 0

    # Greedy high-cohesion clustering of size ~18
    unassigned = set(range(n))
    while unassigned:
        # Pick unassigned node with strongest top-(cluster_size-1) affinity among remaining nodes
        rem = np.array(sorted(unassigned))
        if len(rem) <= cluster_size:
            for idx in rem:
                assigned[idx] = cid
            break
        sub_sim = sim[np.ix_(rem, rem)]
        # Sum of top (cluster_size - 1) similarities per node
        k = min(cluster_size - 1, len(rem) - 1)
        part = np.partition(sub_sim, -k, axis=1)[:, -k:]
        best_local = int(np.argmax(part.sum(axis=1)))
        # Take seed + its top-(k) neighbors
        nbrs_local = np.argsort(sub_sim[best_local])[::-1][:k]
        members = [rem[best_local]] + [rem[j] for j in nbrs_local]
        for m in members:
            assigned[m] = cid
            unassigned.remove(m)
        cid += 1
    return assigned


def evaluate_unsupervised_cluster_hungarian(oof_probs: np.ndarray, df: pd.DataFrame) -> tuple[float, float]:
    """Run unsupervised clustering per fold (mimicking test.csv where prompt_id is hidden!) + Hungarian."""
    preds = np.zeros(len(df), dtype=int)
    purities = []
    for fold in sorted(df["fold"].unique()):
        val_mask = df["fold"].values == fold
        val_idx = np.where(val_mask)[0]
        val_texts = df.loc[val_mask, "text"].tolist()
        val_pids = df.loc[val_mask, "prompt_id"].values

        cids = cluster_prompts_unsupervised(val_texts, cluster_size=18)
        for c in np.unique(cids):
            local = np.where(cids == c)[0]
            # Cluster purity wrt true prompt_id
            vals, counts = np.unique(val_pids[local], return_counts=True)
            purities.append(counts.max() / len(local))

            g_idx = val_idx[local]
            log_p = np.log(np.clip(oof_probs[g_idx], 1e-12, 1.0))
            if len(local) <= len(CLASSES):
                row_ind, col_ind = linear_sum_assignment(-log_p)
                preds[g_idx[row_ind]] = col_ind
            else:
                preds[g_idx] = np.argmax(log_p, axis=1)
    return float(balanced_accuracy_score(df["target"].values, preds)), float(np.mean(purities))


def main() -> None:
    df = load_train_with_folds(n_splits=5, seed=42)
    y = df["target"].values
    n_classes = len(CLASSES)

    print("Extracting stylometric features...")
    styl_df = extract_stylometry_df(df["text"].tolist())
    print(f"Stylometry features shape: {styl_df.shape}")

    oof_lr = np.zeros((len(df), n_classes), dtype=np.float64)
    oof_svc = np.zeros((len(df), n_classes), dtype=np.float64)
    oof_styl_lr = np.zeros((len(df), n_classes), dtype=np.float64)

    for fold in range(5):
        tr_idx = np.where(df["fold"].values != fold)[0]
        va_idx = np.where(df["fold"].values == fold)[0]

        scaler = StandardScaler()
        styl_tr = np.clip(scaler.fit_transform(styl_df.iloc[tr_idx].values), -5, 5)
        styl_va = np.clip(scaler.transform(styl_df.iloc[va_idx].values), -5, 5)

        X_tr, X_va = build_feature_matrix(
            df["text"].iloc[tr_idx].tolist(),
            df["text"].iloc[va_idx].tolist(),
            styl_tr,
            styl_va,
        )
        y_tr = y[tr_idx]
        y_va = y[va_idx]

        # 1. Stylometry-only LogisticRegression
        clf_styl = LogisticRegression(C=0.5, max_iter=2000)
        clf_styl.fit(styl_tr, y_tr)
        oof_styl_lr[va_idx] = clf_styl.predict_proba(styl_va)

        # 2. Multi-view TF-IDF + Stylometry LogisticRegression
        clf_lr = LogisticRegression(C=4.0, max_iter=2000)
        clf_lr.fit(X_tr, y_tr)
        oof_lr[va_idx] = clf_lr.predict_proba(X_va)

        # 3. Multi-view TF-IDF + Stylometry Calibrated LinearSVC
        base_svc = LinearSVC(C=0.6, dual="auto", max_iter=5000)
        clf_svc = CalibratedClassifierCV(base_svc, cv=3, method="sigmoid")
        clf_svc.fit(X_tr, y_tr)
        oof_svc[va_idx] = clf_svc.predict_proba(X_va)

        f_lr = balanced_accuracy_score(y_va, oof_lr[va_idx].argmax(1))
        f_svc = balanced_accuracy_score(y_va, oof_svc[va_idx].argmax(1))
        f_st = balanced_accuracy_score(y_va, oof_styl_lr[va_idx].argmax(1))
        print(f"Fold {fold} | Styl-LR: {f_st:.4f} | TFIDF+Styl LR: {f_lr:.4f} | TFIDF+Styl SVC: {f_svc:.4f}")

    # Overall OOF evaluation
    oof_blend = 0.45 * oof_lr + 0.50 * oof_svc + 0.05 * oof_styl_lr
    sc_styl = balanced_accuracy_score(y, oof_styl_lr.argmax(1))
    sc_lr = balanced_accuracy_score(y, oof_lr.argmax(1))
    sc_svc = balanced_accuracy_score(y, oof_svc.argmax(1))
    sc_blend = balanced_accuracy_score(y, oof_blend.argmax(1))

    # Sinkhorn global marginal balancing (no clustering assumptions)
    oof_sinkhorn = np.zeros_like(oof_blend)
    for fold in range(5):
        va_idx = np.where(df["fold"].values == fold)[0]
        oof_sinkhorn[va_idx] = sinkhorn_normalize(oof_blend[va_idx], n_iters=30, temp=1.0)
    sc_sinkhorn = balanced_accuracy_score(y, oof_sinkhorn.argmax(1))

    # Unsupervised prompt clustering + Hungarian assignment (per fold, NO prompt_id used!)
    sc_unsup_hung, avg_purity = evaluate_unsupervised_cluster_hungarian(oof_blend, df)
    sc_oracle_hung = evaluate_oracle_prompt_hungarian(oof_blend, df)

    # Family-level accuracy
    y_fam = [FAMILIES[IDX_TO_CLASS[i]] for i in y]
    p_fam = [FAMILIES[IDX_TO_CLASS[i]] for i in oof_blend.argmax(1)]
    fam_acc = balanced_accuracy_score(y_fam, p_fam)

    print("\n================ 5-FOLD GROUPKFOLD OOF SUMMARY ================")
    print(f"Stylometry-only LR          : {sc_styl:.4f}")
    print(f"TF-IDF + Stylometry LR      : {sc_lr:.4f}")
    print(f"TF-IDF + Stylometry CalSVC  : {sc_svc:.4f}")
    print(f"Classical Blend (raw)       : {sc_blend:.4f}")
    print(f"Classical Blend + Sinkhorn  : {sc_sinkhorn:.4f}")
    print(f"Family-level Balanced Acc   : {fam_acc:.4f}")
    print(f"Unsup Cluster + Hungarian   : {sc_unsup_hung:.4f} (cluster purity={avg_purity:.4f})")
    print(f"Oracle Prompt + Hungarian   : {sc_oracle_hung:.4f} (upper bound if test is 1-per-model)")

    # Per-class recall & top confusions
    preds = oof_blend.argmax(1)
    cm = confusion_matrix(y, preds)
    print("\n=== PER-CLASS RECALL (RAW BLEND) ===")
    for i, c in enumerate(CLASSES):
        rec = cm[i, i] / cm[i].sum()
        # top confused class
        row = cm[i].copy()
        row[i] = -1
        j = int(np.argmax(row))
        print(f"  {c:24s} | recall={rec:.3f} | top confusion -> {CLASSES[j]} ({cm[i, j]})")

    # Save OOF arrays for downstream ensembling with Colab GPU models
    np.save(OUT_DIR / "oof_classical_lr.npy", oof_lr)
    np.save(OUT_DIR / "oof_classical_svc.npy", oof_svc)
    np.save(OUT_DIR / "oof_classical_styl.npy", oof_styl_lr)
    np.save(OUT_DIR / "oof_classical_blend.npy", oof_blend)

    metrics = {
        "styl_lr": sc_styl,
        "tfidf_styl_lr": sc_lr,
        "tfidf_styl_svc": sc_svc,
        "classical_blend": sc_blend,
        "classical_blend_sinkhorn": sc_sinkhorn,
        "family_balanced_acc": fam_acc,
        "unsup_cluster_hungarian": sc_unsup_hung,
        "unsup_cluster_purity": avg_purity,
        "oracle_prompt_hungarian": sc_oracle_hung,
    }
    (OUT_DIR / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
