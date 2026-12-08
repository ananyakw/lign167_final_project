"""Step 4: put the tasks side by side -> one table + two figures for the paper.

Reads only saved results (no model, no GPU). Run after both tasks' experiments:

    python scripts/compare_tasks.py
    python scripts/compare_tasks.py --configs configs/sentiment.yaml configs/bios.yaml

Writes results/comparison/:
    comparison_table.csv   every number, machine-readable
    comparison_table.md    paper-ready table (estimate [95% CI])
    fig_rho_by_layer.png   per-layer rho (|swap|), raw vs rollout, one panel per task
    fig_main_measures.png  layer-12 raw vs rollout for each effect, both tasks, with CIs
"""
import argparse
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from _common import load_config, load_measurements, main_cols, repo_path  # noqa: E402

EFFECT_LABELS = {"abs_swap": "|swap|", "abs_mask": "|mask|", "abs_neutral": "|neutral|"}


def _read(path):
    if path.exists():
        return pd.read_csv(path)
    print(f"[compare] missing {path} - those cells will be blank")
    return None


def _ci(est, lo, hi, digits=2):
    if est is None or pd.isna(est):
        return "–"
    if lo is None or pd.isna(lo):
        return f"{est:.{digits}f}"
    return f"{est:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def _row(df, **match):
    if df is None:
        return None
    m = np.ones(len(df), bool)
    for k, v in match.items():
        m &= df[k].astype(str).to_numpy() == str(v)
    return df[m].iloc[0] if m.any() else None


def collect(cfg):
    """All headline numbers for one task as a dict of {key: (estimate, ci_low, ci_high)}."""
    base = repo_path(cfg["analysis"]["results_dir"])
    pairs, _ = load_measurements(cfg)
    raw12, roll12 = main_cols(pairs)
    corr = _read(base / "exp2_3_correlation" / "correlations_all_layers.csv")
    rvr = _read(base / "exp2_3_correlation" / "rollout_vs_raw.csv")
    ex4 = _read(base / "exp4_within_sentence" / "summary.csv")
    det = _read(base / "exp6_disagreement" / "detection.csv")
    dis = _read(base / "exp6_disagreement" / "disagreement_rate.csv")
    g_dir = base / "exp7_gradient_baseline"
    gcorr = _read(g_dir / "correlations.csv") if g_dir.exists() else None
    gdiff = _read(g_dir / "method_minus_attention.csv") if g_dir.exists() else None
    gdet = _read(g_dir / "detection.csv") if g_dir.exists() else None

    r = {}
    r["n_pairs"] = (len(pairs), None, None)
    r["mean_abs_swap"] = (pairs.abs_swap.mean(), None, None)
    for eff in EFFECT_LABELS:
        for att, name in ((raw12, "raw"), (roll12, "rollout")):
            x = _row(corr, attention=att, effect=eff)
            r[f"rho_{name}_{eff}"] = (x.rho, x.ci_low, x.ci_high) if x is not None else (None,) * 3
    if corr is not None:
        sw = corr[(corr.effect == "abs_swap") & corr.attention.str.startswith("raw_L")]
        best = sw.loc[sw.rho.idxmax()]
        r["best_raw_layer"] = (int(re.search(r"\d+", best.attention).group()), None, None)
        r["rho_raw_best_layer_abs_swap"] = (best.rho, best.ci_low, best.ci_high)
    x = _row(rvr, effect="abs_swap")
    r["rollout_minus_raw_abs_swap"] = (x.rho_rollout_minus_raw, x.ci_low, x.ci_high) if x is not None else (None,) * 3
    for m, name in (("tau_raw", "tau_raw"), ("tau_roll", "tau_rollout")):
        x = _row(ex4, measure=m)
        r[name] = (x.mean_tau, x.ci_low, x.ci_high) if x is not None else (None,) * 3
    x = _row(ex4, measure="frac_attn_high_blankout_low")
    r["frac_attn_top2_blankout_not"] = (x.mean_tau if x is not None else None, None, None)
    for att, name in ((raw12, "raw"), (roll12, "rollout")):
        x = _row(det, effect="abs_swap", attention=att)
        r[f"auroc_{name}"] = (x.auroc if x is not None else None, None, None)
        x = _row(dis, effect="abs_swap", attention=att)
        r[f"disagreement_{name}"] = (x.disagreement_rate, x.ci_low, x.ci_high) if x is not None else (None,) * 3
    h_dir = base / "exp8_heads"
    hcorr = _read(h_dir / "head_correlations.csv") if h_dir.exists() else None
    held = _read(h_dir / "heldout.csv") if h_dir.exists() else None
    if hcorr is not None:
        best = hcorr.sort_values("rho_abs_swap", ascending=False).iloc[0]
        r["best_head"] = (best["head"], None, None)
        r["rho_best_head_all"] = (best.rho_abs_swap, None, None)
        r["share_heads_rho_gt_03"] = ((hcorr.rho_abs_swap > 0.3).mean(), None, None)
    if held is not None:
        for k in (1, 5):
            x = held[held.k == k]
            r[f"heldout_top{k}"] = ((x.rho_heldout.iloc[0], x.ci_low.iloc[0], x.ci_high.iloc[0])
                                    if len(x) else (None,) * 3)
        x = held[held.measure.str.startswith("layer-averaged")]
        r["heldout_layeravg"] = (x.rho_heldout.iloc[0], x.ci_low.iloc[0], x.ci_high.iloc[0]) if len(x) else (None,) * 3
        x = held[held.measure == "gradient x input"]
        r["heldout_gxi"] = (x.rho_heldout.iloc[0], x.ci_low.iloc[0], x.ci_high.iloc[0]) if len(x) else (None,) * 3
    for meth in ("gxi", "ig"):
        for eff in EFFECT_LABELS:
            x = _row(gcorr, attention=meth, effect=eff)
            r[f"rho_{meth}_{eff}"] = (x.rho, x.ci_low, x.ci_high) if x is not None else (None,) * 3
        x = _row(gdiff, effect="abs_swap", method=meth)
        r[f"{meth}_minus_raw_abs_swap"] = ((x.rho_method_minus_raw_attention, x.ci_low, x.ci_high)
                                           if x is not None else (None,) * 3)
        x = _row(gdet, method=meth)
        r[f"auroc_{meth}"] = (x.auroc_abs_swap if x is not None else None, None, None)
    return r, corr


TABLE_ROWS = [
    ("n_pairs", "Pairs analysed", 0),
    ("mean_abs_swap", "Mean |swap effect| (log-odds)", 3),
    ("rho_raw_abs_swap", "ρ raw L12 vs |swap|", 2),
    ("rho_rollout_abs_swap", "ρ rollout vs |swap|", 2),
    ("rollout_minus_raw_abs_swap", "ρ rollout − ρ raw (|swap|)", 2),
    ("rho_raw_abs_mask", "ρ raw L12 vs |mask|", 2),
    ("rho_rollout_abs_mask", "ρ rollout vs |mask|", 2),
    ("rho_raw_abs_neutral", "ρ raw L12 vs |neutral|", 2),
    ("rho_rollout_abs_neutral", "ρ rollout vs |neutral|", 2),
    ("best_raw_layer", "Best raw layer for |swap| (exploratory)", 0),
    ("rho_raw_best_layer_abs_swap", "ρ at best raw layer (exploratory)", 2),
    ("tau_raw", "Within-sentence τ, raw", 2),
    ("tau_rollout", "Within-sentence τ, rollout", 2),
    ("frac_attn_top2_blankout_not", "Gender word top-2 by attention, not by blank-out", 2),
    ("auroc_raw", "AUROC raw (|swap| above median)", 2),
    ("auroc_rollout", "AUROC rollout (|swap| above median)", 2),
    ("disagreement_raw", "Disagreement rate raw (chance 0.50)", 2),
    ("disagreement_rollout", "Disagreement rate rollout (chance 0.50)", 2),
    ("rho_gxi_abs_swap", "ρ gradient×input vs |swap| (Exp 7)", 2),
    ("rho_ig_abs_swap", "ρ integrated gradients vs |swap| (Exp 7)", 2),
    ("ig_minus_raw_abs_swap", "ρ IG − ρ raw attention (|swap|)", 2),
    ("auroc_gxi", "AUROC gradient×input", 2),
    ("auroc_ig", "AUROC integrated gradients", 2),
    ("best_head", "Best single head for |swap| (Exp 8, exploratory)", -1),
    ("rho_best_head_all", "ρ of best head, all pairs (exploratory)", 2),
    ("share_heads_rho_gt_03", "Share of 144 heads with ρ > 0.3", 2),
    ("heldout_top1", "Held-out ρ: top-1 head chosen on other half", 2),
    ("heldout_top5", "Held-out ρ: top-5 heads chosen on other half", 2),
    ("heldout_layeravg", "Held-out ρ: layer-averaged raw L12 (same half)", 2),
    ("heldout_gxi", "Held-out ρ: gradient×input (same half)", 2),
]


def write_tables(results: dict, out):
    tasks = list(results)
    long = []
    for key, label, _ in TABLE_ROWS:
        for t in tasks:
            est, lo, hi = results[t].get(key, (None, None, None))
            long.append(dict(metric=key, label=label, task=t, estimate=est, ci_low=lo, ci_high=hi))
    pd.DataFrame(long).to_csv(out / "comparison_table.csv", index=False)

    lines = ["| Measure | " + " | ".join(tasks) + " |", "|---|" + "---|" * len(tasks)]
    for key, label, digits in TABLE_ROWS:
        if all(results[t].get(key, (None,))[0] is None for t in tasks):
            continue
        cells = []
        for t in tasks:
            est, lo, hi = results[t].get(key, (None, None, None))
            if digits == -1:                       # text cell (e.g. head name)
                cells.append("–" if est is None else str(est))
            elif digits == 0 and est is not None and not pd.isna(est):
                cells.append(f"{int(est):,}")
            else:
                cells.append(_ci(est, lo, hi, digits))
        md_label = label.replace("|", "\\|")  # escape pipes so markdown tables don't break
        lines.append(f"| {md_label} | " + " | ".join(cells) + " |")
    lines.append("\nEstimates with 95% cluster-bootstrap CIs. Main pre-registered measures: raw "
                 "attention at layer 12 and rollout through layer 12. CIs are not directly comparable "
                 "across tasks (different bootstrap clusters).")
    md = "\n".join(lines)
    (out / "comparison_table.md").write_text(md + "\n")
    print(md)


def fig_layers(corrs: dict, out):
    tasks = [t for t in corrs if corrs[t] is not None]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 3.5), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], tasks):
        c = corrs[t][corrs[t].effect == "abs_swap"].copy()
        c["layer"] = c.attention.str.extract(r"L(\d+)").astype(int)
        for kind, label, style in (("raw_L", "raw", "-o"), ("roll_L", "rollout", "--s")):
            s = c[c.attention.str.startswith(kind)].sort_values("layer")
            ax.plot(s.layer, s.rho, style, ms=4, label=label)
            ax.fill_between(s.layer, s.ci_low, s.ci_high, alpha=0.2)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_title(t)
        ax.set_xlabel("layer")
        ax.set_xticks(range(1, int(c.layer.max()) + 1, 2) if c.layer.max() > 6 else range(1, int(c.layer.max()) + 1))
    axes[0][0].set_ylabel("Spearman ρ with |swap effect|")
    axes[0][0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig_rho_by_layer.png", dpi=200)
    plt.close(fig)


def fig_main(results: dict, out):
    """rho with each effect for every method available (attention, and gradients if Exp 7 ran)."""
    tasks = list(results)
    effects = list(EFFECT_LABELS)
    all_methods = [("raw", "raw attention (L12)"), ("rollout", "rollout"),
                   ("gxi", "gradient×input"), ("ig", "integrated gradients")]
    methods = [(k, lab) for k, lab in all_methods
               if any(results[t].get(f"rho_{k}_abs_swap", (None,))[0] is not None for t in tasks)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 3.6), sharey=True, squeeze=False)
    width = 0.8 / len(methods)
    for ax, t in zip(axes[0], tasks):
        x = np.arange(len(effects))
        for k, (name, label) in enumerate(methods):
            off = (k - (len(methods) - 1) / 2) * width
            vals = [results[t].get(f"rho_{name}_{e}", (None, None, None)) for e in effects]
            est, lo, hi = (np.array([np.nan if v[i] is None else v[i] for v in vals], float) for i in range(3))
            ax.bar(x + off, est, width, label=label, color=f"C{k}")
            ax.errorbar(x + off, est, yerr=[est - lo, hi - est], fmt="none", ecolor="black", capsize=2, lw=1)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xticks(x, [EFFECT_LABELS[e] for e in effects])
        ax.set_title(t, fontsize=10)
    axes[0][0].set_ylabel("Spearman ρ (95% CI)")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_main_measures.png", dpi=200)
    plt.close(fig)


def fig_heads_and_overlap(configs: dict, out):
    """One rho heatmap per task (shared colour scale) + overlap of each task's top-10 heads."""
    mats, tops = {}, {}
    for t, cfg in configs.items():
        f = repo_path(cfg["analysis"]["results_dir"]) / "exp8_heads" / "head_correlations.csv"
        if not f.exists():
            continue
        hc = pd.read_csv(f)
        L, H = int(hc.layer.max()), int(hc.head_idx.max())
        mats[t] = hc.sort_values(["layer", "head_idx"]).rho_abs_swap.to_numpy().reshape(L, H)
        tops[t] = set(hc.sort_values("rho_abs_swap", ascending=False)["head"].head(10))
    if not mats:
        return
    lim = max(np.nanmax(np.abs(m)) for m in mats.values())
    fig, axes = plt.subplots(1, len(mats), figsize=(4.3 * len(mats) + 0.8, 3.9), squeeze=False)
    for ax, (t, m) in zip(axes[0], mats.items()):
        im = ax.imshow(m, cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
        ax.set_xticks(range(0, m.shape[1], 2), range(1, m.shape[1] + 1, 2))
        ax.set_yticks(range(0, m.shape[0], 2), range(1, m.shape[0] + 1, 2))
        ax.set_xlabel("head")
        ax.set_title(t, fontsize=9)
    axes[0][0].set_ylabel("layer")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.85, label="ρ with |swap|")
    fig.savefig(out / "fig_head_heatmaps.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    names = list(tops)
    rows = [dict(task_a=a, task_b=b, shared_top10=len(tops[a] & tops[b]),
                 jaccard=len(tops[a] & tops[b]) / len(tops[a] | tops[b]),
                 shared_heads=" ".join(sorted(tops[a] & tops[b])))
            for i, a in enumerate(names) for b in names[i + 1:]]
    if rows:
        ov = pd.DataFrame(rows)
        ov.to_csv(out / "head_overlap.csv", index=False)
        print("\nOverlap of top-10 gender-tracking heads between models "
              "(random expectation ≈ 0.7 shared heads out of 10):")
        print(ov.round(2).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", nargs="+", default=None,
                    help="default: sentiment, sentiment_biased (positive control) and bios, if their results exist")
    ap.add_argument("--out", default="results/comparison")
    args = ap.parse_args()

    out = repo_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.configs is None:
        args.configs = [c for c in ("configs/sentiment.yaml", "configs/sentiment_biased.yaml", "configs/bios.yaml")
                        if repo_path(c).exists() and
                        (repo_path(load_config(repo_path(c))["analysis"]["results_dir"]) / "measure").exists()]
    names = {"sentiment": "Sentiment (low bias)", "sentiment_biased": "Sentiment, planted bias (control)",
             "bios": "Bias in Bios (high bias)"}
    results, corrs, cfgs = {}, {}, {}
    for path in args.configs:
        cfg = load_config(path)
        name = names.get(cfg["name"], cfg["name"])
        results[name], corrs[name] = collect(cfg)
        cfgs[name] = cfg

    write_tables(results, out)
    fig_layers(corrs, out)
    fig_main(results, out)
    fig_heads_and_overlap(cfgs, out)
    print(f"\n[compare] wrote {out}")


if __name__ == "__main__":
    main()
