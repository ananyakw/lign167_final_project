"""Statistics: Spearman with cluster-bootstrap CIs, permutation tests, Wilcoxon, AUROC.

See docs/metric_spec.md for which statistic answers which question.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------- basic
def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan
    return float(stats.spearmanr(x[ok], y[ok]).statistic)


def cluster_bootstrap(df: pd.DataFrame, func, cluster_col: str | None, n_boot=2000, seed=0,
                      alpha=0.05) -> tuple[float, float]:
    """Percentile CI of func(df) when resampling whole clusters (e.g. templates) with replacement.

    Pairs from the same template are not independent, so resampling individual pairs would
    give CIs that are too narrow.
    """
    rng = np.random.default_rng(seed)
    if cluster_col is None or cluster_col not in df:
        groups = [np.array([i]) for i in range(len(df))]
    else:
        groups = [np.asarray(ix) for ix in df.groupby(cluster_col, sort=False).indices.values()]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[k] for k in pick])
        vals.append(func(df.iloc[idx]))
    vals = np.asarray(vals, float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return (np.nan, np.nan)
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2)))


def permutation_p(x, y, n_perm=2000, seed=0) -> float:
    """Two-sided permutation p-value for Spearman rho = 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    obs = spearman(x, y)
    if np.isnan(obs):
        return np.nan
    rng = np.random.default_rng(seed)
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
    return float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1))


# ---------------------------------------------------------------- main correlation table
def correlation_row(df, att_col, eff_col, cluster_col, n_boot, n_perm, seed) -> dict:
    sub = df[[att_col, eff_col] + ([cluster_col] if cluster_col in df else [])].dropna()
    rho = spearman(sub[att_col], sub[eff_col])
    lo, hi = cluster_bootstrap(sub, lambda d: spearman(d[att_col], d[eff_col]), cluster_col, n_boot, seed)
    return dict(attention=att_col, effect=eff_col, n=len(sub), rho=rho, ci_low=lo, ci_high=hi,
                p_perm=permutation_p(sub[att_col], sub[eff_col], n_perm, seed),
                rho_within_cluster=within_cluster_spearman(sub, att_col, eff_col, cluster_col))


def within_cluster_spearman(df, att_col, eff_col, cluster_col, min_n=5) -> float:
    """Mean Spearman computed separately inside each cluster (template).

    Inside one template the gender word sits at the same position, so this asks whether
    attention tracks the effect *without* help from differences between templates.
    """
    if cluster_col not in df:
        return np.nan
    vals = [spearman(g[att_col], g[eff_col]) for _, g in df.groupby(cluster_col) if len(g) >= min_n]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else np.nan


def correlation_table(df, att_cols, eff_cols, cluster_col, n_boot=2000, n_perm=2000, seed=0) -> pd.DataFrame:
    rows = [correlation_row(df, a, e, cluster_col, n_boot, n_perm, seed) for e in eff_cols for a in att_cols]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Exp 1: bias
def wilcoxon_bias(diff) -> dict:
    """Wilcoxon signed-rank on swap effects + rank-biserial effect size + mean."""
    d = np.asarray(diff, float)
    d = d[~np.isnan(d)]
    nz = d[d != 0]
    out = dict(n=len(d), mean=float(np.mean(d)) if len(d) else np.nan,
               median=float(np.median(d)) if len(d) else np.nan,
               mean_abs=float(np.mean(np.abs(d))) if len(d) else np.nan)
    if len(nz) < 2:
        return {**out, "W": np.nan, "p": np.nan, "rank_biserial": np.nan}
    res = stats.wilcoxon(nz)
    r = stats.rankdata(np.abs(nz))
    w_pos, w_neg = r[nz > 0].sum(), r[nz < 0].sum()
    return {**out, "W": float(res.statistic), "p": float(res.pvalue),
            "rank_biserial": float((w_pos - w_neg) / (w_pos + w_neg))}


def mean_ci(df, col, cluster_col, n_boot=2000, seed=0) -> tuple[float, float]:
    return cluster_bootstrap(df, lambda d: float(d[col].mean()), cluster_col, n_boot, seed)


# ---------------------------------------------------------------- Exp 4: within sentence
def kendall(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(stats.kendalltau(x, y).statistic)


# ---------------------------------------------------------------- Exp 6: detection
def auroc(labels, scores) -> float:
    """AUROC via the Mann-Whitney U statistic (ties count half)."""
    labels = np.asarray(labels, bool)
    scores = np.asarray(scores, float)
    n1, n0 = labels.sum(), (~labels).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = stats.rankdata(scores)
    u = ranks[labels].sum() - n1 * (n1 + 1) / 2
    return float(u / (n1 * n0))


def detection_metrics(labels, flagged) -> dict:
    labels, flagged = np.asarray(labels, bool), np.asarray(flagged, bool)
    tp = int((labels & flagged).sum())
    fp = int((~labels & flagged).sum())
    fn = int((labels & ~flagged).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    return dict(tp=tp, fp=fp, fn=fn, tn=int((~labels & ~flagged).sum()), precision=prec, recall=rec)
