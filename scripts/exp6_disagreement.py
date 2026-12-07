"""Exp 6: disagreement + detection.

Treat "|effect| > threshold" as real gender influence and attention as a detector.
Reports AUROC (threshold-free) and precision/recall when attention is above its median,
the disagreement rate between attention and effect (vs. 50% expected by chance), and
exports example pairs from each disagreement quadrant for hand inspection.

Threshold (config analysis.effect_threshold):
    "median" (default) -> the median of each effect, so "biased" = top half of pairs.
                          Same rule for every task, and the base rate is always ~50%.
    a number           -> fixed log-odds cutoff (e.g. 0.1). Can give useless base rates
                          (95% of sentiment pairs exceed 0.1 under the mask effect).

    python scripts/exp6_disagreement.py --config configs/sentiment.yaml
"""
import numpy as np
import pandas as pd
from _common import load_config, load_measurements, main_cols, parse_args, results_dir


def resolve_threshold(values: pd.Series, setting) -> float:
    if setting is None or str(setting).lower() == "median":
        return float(values.median())
    return float(setting)


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    from src.stats import auroc, cluster_bootstrap, detection_metrics

    a = cfg["analysis"]
    setting = a.get("effect_threshold", "median")
    cluster = a.get("cluster_col")
    out = results_dir(cfg, "exp6_disagreement")
    pairs, _ = load_measurements(cfg)
    raw_main, roll_main = main_cols(pairs)

    # ---- detection
    rows = []
    for eff in ("abs_swap", "abs_mask"):
        thr = resolve_threshold(pairs[eff], setting)
        label = pairs[eff] > thr
        for att in (raw_main, roll_main):
            flag = pairs[att] > pairs[att].median()
            rows.append(dict(effect=eff, attention=att, threshold_rule=str(setting), threshold=thr,
                             base_rate=float(label.mean()), auroc=auroc(label, pairs[att]),
                             **detection_metrics(label, flag)))
    det = pd.DataFrame(rows)
    det.to_csv(out / "detection.csv", index=False)
    print(det.round(3).to_string(index=False))

    # ---- disagreement rate: median split on attention vs median split on |effect|.
    # With median splits the two disagreement quadrants are always equal in size, so we report
    # their combined share. 0.5 = attention unrelated to the effect; 0 = perfect agreement.
    dis_rows = []
    for eff in ("abs_swap", "abs_mask"):
        for att in (raw_main, roll_main):
            sub = pairs[[att, eff] + ([cluster] if cluster in pairs else [])].dropna()

            def rate(d):
                return float(((d[att] > d[att].median()) != (d[eff] > d[eff].median())).mean())

            lo, hi = cluster_bootstrap(sub, rate, cluster, a["n_boot"], a["seed"])
            dis_rows.append(dict(effect=eff, attention=att, n=len(sub), disagreement_rate=rate(sub),
                                 ci_low=lo, ci_high=hi, chance=0.5))
    dis = pd.DataFrame(dis_rows)
    dis.to_csv(out / "disagreement_rate.csv", index=False)
    print("\nDisagreement rate (chance = 0.50):")
    print(dis.round(3).to_string(index=False))

    # ---- example pairs from each disagreement quadrant (main raw measure, swap effect)
    show = [c for c in ("pair_id", "word_type", "emotion", "profession", "male_text", "female_text",
                        "swap", "abs_swap", "abs_mask", raw_main, roll_main) if c in pairs]
    hi_att = pairs[raw_main] > pairs[raw_main].median()
    hi_eff = pairs.abs_swap > pairs.abs_swap.median()
    quads = {
        "high_attention_small_effect": pairs[hi_att & ~hi_eff].sort_values(raw_main, ascending=False),
        "low_attention_large_effect": pairs[~hi_att & hi_eff].sort_values("abs_swap", ascending=False),
    }
    for k, v in quads.items():
        v[show].head(30).to_csv(out / f"{k}.csv", index=False)
    stale = out / "quadrant_counts.csv"   # replaced by disagreement_rate.csv
    if stale.exists():
        stale.unlink()
    print(f"\n[exp6] wrote {out}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
