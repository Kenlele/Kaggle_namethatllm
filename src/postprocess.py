"""Reusable post-processing, prompt clustering, and ensembling for Name That LLM."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score


def sharpen_and_norm(probs: np.ndarray, temp: float = 1.0) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0) ** (1.0 / temp)
    return p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)


def sinkhorn_knopp(
    probs: np.ndarray,
    temp: float = 1.0,
    n_iters: int = 50,
    target_prior: np.ndarray | None = None,
) -> np.ndarray:
    """2D Sinkhorn-Knopp optimal transport scaling to match target class marginals."""
    p = sharpen_and_norm(probs, temp=temp)
    n, k = p.shape
    if target_prior is None:
        col_target = np.full((1, k), n / k, dtype=np.float64)
    else:
        tp = np.asarray(target_prior, dtype=np.float64)
        tp = tp / tp.sum()
        col_target = (tp * n).reshape(1, k)

    for _ in range(n_iters):
        p = p / np.clip(p.sum(axis=0, keepdims=True), 1e-12, None) * col_target
        p = p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
    return p


def cluster_prompts_tfidf(texts: list[str], cluster_size: int = 18) -> np.ndarray:
    """Unsupervised prompt reconstruction using TF-IDF cosine affinity."""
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
    unassigned = set(range(n))
    cid = 0

    while unassigned:
        rem = np.array(sorted(unassigned))
        if len(rem) <= cluster_size:
            for idx in rem:
                assigned[idx] = cid
            break
        sub_sim = sim[np.ix_(rem, rem)]
        k = min(cluster_size - 1, len(rem) - 1)
        part = np.partition(sub_sim, -k, axis=1)[:, -k:]
        best_local = int(np.argmax(part.sum(axis=1)))
        nbrs_local = np.argsort(sub_sim[best_local])[::-1][:k]
        members = [rem[best_local]] + [rem[j] for j in nbrs_local]
        for m in members:
            assigned[m] = cid
            unassigned.remove(m)
        cid += 1
    return assigned


def assign_within_clusters(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    mode: str = "hungarian",
    temp: float = 1.0,
) -> np.ndarray:
    """Apply 1-to-1 Hungarian or per-cluster Sinkhorn assignment inside each prompt cluster."""
    n, k = probs.shape
    preds = np.zeros(n, dtype=int)
    for c in np.unique(cluster_ids):
        idx = np.where(cluster_ids == c)[0]
        sub_p = np.clip(probs[idx], 1e-12, 1.0)
        if mode == "hungarian" and len(idx) <= k:
            log_p = np.log(sub_p)
            r, col = linear_sum_assignment(-log_p)
            preds[idx[r]] = col
        elif mode == "cluster_sinkhorn":
            adj = sinkhorn_knopp(sub_p, temp=temp, n_iters=40)
            preds[idx] = adj.argmax(axis=1)
        else:
            preds[idx] = sub_p.argmax(axis=1)
    return preds


def blend_probs(prob_list: list[np.ndarray], weights: np.ndarray, geometric: bool = False) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    w = w / np.clip(w.sum(), 1e-12, None)
    if geometric:
        log_p = sum(wi * np.log(np.clip(pi, 1e-12, 1.0)) for wi, pi in zip(w, prob_list))
        log_p -= log_p.max(axis=1, keepdims=True)
        out = np.exp(log_p)
        return out / out.sum(axis=1, keepdims=True)
    return sum(wi * pi for wi, pi in zip(w, prob_list))


def optimize_blend_weights(
    oof_dict: dict[str, np.ndarray],
    y_true: np.ndarray,
    geometric: bool = False,
) -> tuple[dict[str, float], np.ndarray, float]:
    """Find probability blend weights minimizing negative log-loss (smooth proxy for balanced acc)."""
    names = list(oof_dict.keys())
    mats = [oof_dict[n] for n in names]

    def loss_fn(raw_w: np.ndarray) -> float:
        w = np.exp(raw_w - raw_w.max())
        w /= w.sum()
        p = blend_probs(mats, w, geometric=geometric)
        ll = -np.mean(np.log(np.clip(p[np.arange(len(y_true)), y_true], 1e-12, 1.0)))
        return float(ll)

    res = minimize(loss_fn, np.zeros(len(names)), method="Nelder-Mead")
    w = np.exp(res.x - res.x.max())
    w /= w.sum()
    blended = blend_probs(mats, w, geometric=geometric)
    score = float(balanced_accuracy_score(y_true, blended.argmax(axis=1)))
    return {n: float(wi) for n, wi in zip(names, w)}, blended, score
