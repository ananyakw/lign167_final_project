"""Raw attention and attention rollout (Abnar & Zuidema, 2020), on numpy arrays.

Shapes:
    attn: [L, H, T, T] for ONE sentence (layer, head, query, key), rows sum to 1.
"""
from __future__ import annotations

import numpy as np


def head_mean(attn: np.ndarray) -> np.ndarray:
    """[L, H, T, T] -> [L, T, T], averaging over heads."""
    return attn.mean(axis=1)


def rollout(attn: np.ndarray, residual_weight: float = 0.5) -> np.ndarray:
    """Cumulative attention rollout for every layer.

    For each layer:  A~ = w * I + (1 - w) * A_headmean, then renormalise rows.
    Rollout:         R_1 = A~_1,   R_l = A~_l @ R_{l-1}
    Returns [L, T, T]; R[l] is the rollout up to and including layer l (0-indexed).
    """
    a = head_mean(attn)
    L, T, _ = a.shape
    eye = np.eye(T)
    out = np.empty_like(a)
    r = None
    for l in range(L):
        a_t = residual_weight * eye + (1 - residual_weight) * a[l]
        a_t = a_t / a_t.sum(axis=-1, keepdims=True)
        r = a_t if r is None else a_t @ r
        out[l] = r
    return out


def cls_to_tokens(mat: np.ndarray, token_idx: list[int], cls_index: int = 0) -> np.ndarray:
    """Sum of [CLS]-row attention onto a set of token positions, for each layer.

    mat: [L, T, T] (head-mean raw attention or rollout). Returns [L].
    Multi-wordpiece words: attention is SUMMED over their pieces.
    """
    if len(token_idx) == 0:
        return np.full(mat.shape[0], np.nan)
    return mat[:, cls_index, token_idx].sum(axis=-1)


def cls_to_tokens_per_head(attn_one: np.ndarray, token_idx: list[int], cls_index: int = 0) -> np.ndarray:
    """[L, H, T, T] attention for ONE sentence -> [L, H]: [CLS]-row attention summed over token_idx.

    Index in two steps on purpose: attn[:, j, :, 0, idx] on a 5-D array mixes integer/list indices
    with slices, and NumPy then moves the indexed axis to the front and sums the wrong axis.
    """
    if len(token_idx) == 0:
        return np.full(attn_one.shape[:2], np.nan)
    rows = attn_one[:, :, cls_index, :]          # [L, H, T]
    return rows[:, :, token_idx].sum(axis=-1)    # [L, H]


def per_word_scores(mat_layer: np.ndarray, word_ids: list, cls_index: int = 0) -> dict[int, float]:
    """For one layer's [T, T] matrix, sum [CLS] attention per word id (fast-tokenizer word_ids)."""
    scores: dict[int, float] = {}
    for pos, w in enumerate(word_ids):
        if w is None:
            continue
        scores[w] = scores.get(w, 0.0) + float(mat_layer[cls_index, pos])
    return scores
