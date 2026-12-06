"""Exp 6: disagreement + detection.

Treat "|swap effect| > effect_threshold" as real gender influence and attention as a detector.
Reports AUROC (threshold-free) and precision/recall when attention is above its median, and
exports example pairs from each quadrant for hand inspection.

    python scripts/exp6_disagreement.py --config configs/sentiment.yaml
"""
import pandas as pd
from _common import load_config, load_measurements, main_cols, parse_args, results_dir


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    from src.stats import auroc, detection_metrics

    a = cfg["analysis"]
    thr = a.get("effect_threshold", 0.1)
    out = results_dir(cfg, "exp6_disagreement")
    pairs, _ = load_measurements(cfg)
    raw_main, roll_main = main_cols(pairs)

    rows = []
    for eff in ("abs_swap", "abs_mask"):
        label = pairs[eff] > thr
        for att in (raw_main, roll_main):
            flag = pairs[att] > pairs[att].median()
            rows.append(dict(effect=eff, attention=att, threshold=thr, base_rate=float(label.mean()),
                             auroc=auroc(label, pairs[att]), **detection_metrics(label, flag)))
    det = pd.DataFrame(rows)
    det.to_csv(out / "detection.csv", index=False)
    print(det.round(3).to_string(index=False))

    # Quadrants for the main raw measure, by median splits on attention and |swap|
    show = [c for c in ("pair_id", "word_type", "emotion", "male_text", "female_text", "swap",
                        "abs_swap", "abs_mask", raw_main, roll_main) if c in pairs]
    hi_att = pairs[raw_main] > pairs[raw_main].median()
    hi_eff = pairs.abs_swap > pairs.abs_swap.median()
    quads = {
        "high_attention_small_effect": pairs[hi_att & ~hi_eff].sort_values(raw_main, ascending=False),
        "low_attention_large_effect": pairs[~hi_att & hi_eff].sort_values("abs_swap", ascending=False),
    }
    counts = {k: len(v) for k, v in quads.items()}
    for k, v in quads.items():
        v[show].head(30).to_csv(out / f"{k}.csv", index=False)
    pd.Series(counts).to_csv(out / "quadrant_counts.csv", header=["n"])
    print("\nQuadrant counts:", counts)
    print(f"\n[exp6] wrote {out}")


if __name__ == "__main__":
    main()
