"""Figures. Matplotlib only; every function saves to a path and closes the figure."""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def _layer(col: str) -> int:
    return int(re.search(r"L(\d+)$", col).group(1))


def rho_by_layer(table: pd.DataFrame, path: Path, title: str = "") -> None:
    """Exp 3: Spearman rho per layer for raw attention and rollout, one panel per effect."""
    effects = list(dict.fromkeys(table.effect))
    fig, axes = plt.subplots(1, len(effects), figsize=(4.2 * len(effects), 3.4), sharey=True, squeeze=False)
    for ax, eff in zip(axes[0], effects):
        t = table[table.effect == eff]
        for kind, style in (("raw_L", "-o"), ("roll_L", "--s")):
            s = t[t.attention.str.startswith(kind)].copy()
            if s.empty:
                continue
            s["layer"] = s.attention.map(_layer)
            s = s.sort_values("layer")
            ax.plot(s.layer, s.rho, style, label="raw" if kind == "raw_L" else "rollout", ms=4)
            ax.fill_between(s.layer, s.ci_low, s.ci_high, alpha=0.2)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(eff)
        ax.set_xlabel("layer")
    axes[0][0].set_ylabel("Spearman ρ (95% cluster-bootstrap CI)")
    axes[0][0].legend(frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def scatter_attention_effect(pairs: pd.DataFrame, att_col: str, eff_col: str, path: Path,
                             hue: str | None = "word_type") -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    groups = pairs.groupby(hue) if hue and hue in pairs else [("all", pairs)]
    for name, g in groups:
        ax.scatter(g[att_col], g[eff_col], s=8, alpha=0.5, label=str(name))
    ax.set_xlabel(f"attention ({att_col})")
    ax.set_ylabel(eff_col)
    ax.legend(frameon=False, fontsize=7, markerscale=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def breakdown_bars(table: pd.DataFrame, group_col: str, path: Path, title: str = "") -> None:
    """Exp 5: rho with CI for each subgroup."""
    t = table.sort_values("rho")
    fig, ax = plt.subplots(figsize=(5, 0.4 * len(t) + 1.2))
    y = np.arange(len(t))
    ax.errorbar(t.rho, y, xerr=[t.rho - t.ci_low, t.ci_high - t.rho], fmt="o", capsize=3)
    ax.set_yticks(y, t[group_col].astype(str))
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Spearman ρ")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def swap_hist(pairs: pd.DataFrame, path: Path, by: str = "word_type") -> None:
    """Exp 1: distribution of swap effects per group."""
    groups = list(pairs.groupby(by)) if by in pairs else [("all", pairs)]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.boxplot([g.swap.dropna() for _, g in groups], showfliers=False)
    ax.set_xticks(range(1, len(groups) + 1), [str(n) for n, _ in groups])  # works on all mpl versions
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("swap effect (log-odds, male − female)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
