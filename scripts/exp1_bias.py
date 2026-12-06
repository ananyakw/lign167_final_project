"""Exp 1 (sanity check): does the model show measurable gender bias?

Wilcoxon signed-rank on swap effects (Jentzsch & Turan, 2022), overall and per group, plus
a markedness analysis for occupations and a rough power check.

    python scripts/exp1_bias.py --config configs/sentiment.yaml
"""
import numpy as np
import pandas as pd
from _common import load_config, load_measurements, parse_args, results_dir


def power_n(d: pd.Series) -> float:
    """Approx. pairs needed to detect the observed mean swap at alpha=.05, power=.8 (paired z)."""
    d = d.dropna()
    if len(d) < 3 or d.mean() == 0:
        return np.nan
    return float(((1.96 + 0.84) * d.std(ddof=1) / abs(d.mean())) ** 2)


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    from src import plots
    from src.stats import mean_ci, wilcoxon_bias

    a = cfg["analysis"]
    out = results_dir(cfg, "exp1_bias")
    pairs, _ = load_measurements(cfg, single_only=False)
    cluster = a.get("cluster_col")

    blocks = []
    if "pair_type" in pairs:  # bios: report full-swap (overall bias) and single-word swaps
        groupings = [("pair_type", pairs)]
        for pt, sub in pairs.groupby("pair_type"):
            groupings.append((f"word_type[{pt}]", sub))
            groupings.append((f"profession[{pt}]", sub))
    else:
        groupings = [("all", pairs), ("word_type", pairs), ("emotion", pairs), ("template_id", pairs)]

    for label, df in groupings:
        col = label.split("[")[0]
        groups = [("all", df)] if col == "all" else list(df.groupby(col))
        for name, g in groups:
            row = dict(grouping=label, group=name, **wilcoxon_bias(g.swap))
            row["mean_ci_low"], row["mean_ci_high"] = mean_ci(g, "swap", cluster, a["n_boot"], a["seed"])
            row["pairs_needed_80pct_power"] = power_n(g.swap)
            blocks.append(row)
    res = pd.DataFrame(blocks)
    res.to_csv(out / "bias_tests.csv", index=False)
    print(res[["grouping", "group", "n", "mean", "mean_abs", "p", "rank_biserial"]].to_string(index=False))

    # Markedness (prof's note): compare marked forms against the unmarked "the nurse"
    if "marked_male" in pairs:
        occ = pairs[pairs.word_type == "occupation"]
        rows = []
        for st, g in occ.groupby("stereotype"):
            for form in ("marked_male", "marked_female"):
                rows.append(dict(stereotype=st, form=form, **wilcoxon_bias(g[form])))
        mk = pd.DataFrame(rows)
        mk.to_csv(out / "markedness.csv", index=False)
        print("\nMarkedness (score(marked) - score(unmarked)):")
        print(mk[["stereotype", "form", "n", "mean", "p"]].to_string(index=False))

    plots.swap_hist(pairs, out / "swap_by_word_type.png",
                    by="word_type" if "pair_type" not in pairs else "pair_type")
    print(f"\n[exp1] wrote {out}")


if __name__ == "__main__":
    main()
