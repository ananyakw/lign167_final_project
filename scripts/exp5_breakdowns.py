"""Exp 5: breakdowns by gender-word type, emotion, occupation stereotype, and direction.

    python scripts/exp5_breakdowns.py --config configs/sentiment.yaml
"""
import pandas as pd
from _common import load_config, load_measurements, main_cols, parse_args, results_dir


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    from src import plots
    from src.stats import correlation_row

    a = cfg["analysis"]
    cluster = a.get("cluster_col")
    out = results_dir(cfg, "exp5_breakdowns")
    pairs, sents = load_measurements(cfg)
    raw_main, roll_main = main_cols(pairs)

    group_cols = [c for c in ("word_type", "emotion", "stereotype", "profession") if c in pairs]
    rows = []
    for gc in group_cols:
        for name, g in pairs.groupby(gc):
            if name == "" or len(g) < 10:
                continue
            for att in (raw_main, roll_main):
                for eff in ("abs_swap", "abs_mask"):
                    r = correlation_row(g, att, eff, cluster, a["n_boot"], a["n_perm"], a["seed"])
                    rows.append(dict(grouping=gc, group=name, **r))

    # Direction: per-version attention vs that version's own |mask| / |neutral| effect
    sents = sents.merge(pairs[["pair_id", cluster]] if cluster in pairs else pairs[["pair_id"]], on="pair_id")
    for eff in ("mask_effect", "neutral_effect"):
        sents[f"abs_{eff}"] = sents[eff].abs()
    for version, g in sents.groupby("version"):
        for att in (raw_main, roll_main):
            for eff in ("abs_mask_effect", "abs_neutral_effect"):
                r = correlation_row(g, att, eff, cluster, a["n_boot"], a["n_perm"], a["seed"])
                rows.append(dict(grouping="direction", group=version, **r))

    res = pd.DataFrame(rows)
    res.to_csv(out / "breakdowns.csv", index=False)
    print(res[["grouping", "group", "attention", "effect", "n", "rho", "ci_low", "ci_high"]]
          .round(3).to_string(index=False))

    for gc in res.grouping.unique():
        for att in (raw_main, roll_main):
            t = res[(res.grouping == gc) & (res.attention == att) &
                    (res.effect.isin(["abs_swap", "abs_mask_effect"]))]
            if len(t):
                plots.breakdown_bars(t, "group", out / f"{gc}_{att}.png", title=f"{gc} | {att}")
    print(f"\n[exp5] wrote {out}")


if __name__ == "__main__":
    main()
