"""Exp 2 + 3: does attention to the gender word agree with its effects? Which layer / raw vs rollout?

Primary statistic (docs/metric_spec.md): Spearman rho across pairs between pair-averaged
attention and |effect|, with 95% cluster-bootstrap CIs (clusters = templates) and a
permutation p-value. Also the raw-vs-rollout difference with its own bootstrap CI.

    python scripts/exp2_3_correlation.py --config configs/sentiment.yaml
"""
import pandas as pd
from _common import EFFECTS, attention_cols, load_config, load_measurements, main_cols, parse_args, results_dir


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    from src import plots
    from src.stats import cluster_bootstrap, correlation_table, spearman

    a = cfg["analysis"]
    cluster = a.get("cluster_col")
    out = results_dir(cfg, "exp2_3_correlation")
    pairs, _ = load_measurements(cfg)
    att = attention_cols(pairs)
    raw_main, roll_main = main_cols(pairs)

    table = correlation_table(pairs, att, EFFECTS, cluster, a["n_boot"], a["n_perm"], a["seed"])
    table.to_csv(out / "correlations_all_layers.csv", index=False)

    main = table[table.attention.isin([raw_main, roll_main])]
    main.to_csv(out / "correlations_main.csv", index=False)
    print("Main measures:")
    print(main.round(3).to_string(index=False))

    # Exp 3: rollout - raw (last layer), per effect
    diffs = []
    for eff in EFFECTS:
        sub = pairs[[raw_main, roll_main, eff] + ([cluster] if cluster in pairs else [])].dropna()

        def diff(d):
            return spearman(d[roll_main], d[eff]) - spearman(d[raw_main], d[eff])

        lo, hi = cluster_bootstrap(sub, diff, cluster, a["n_boot"], a["seed"])
        diffs.append(dict(effect=eff, rho_rollout_minus_raw=diff(sub), ci_low=lo, ci_high=hi))
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(out / "rollout_vs_raw.csv", index=False)
    print("\nRollout minus raw (last layer):")
    print(diffs.round(3).to_string(index=False))

    plots.rho_by_layer(table, out / "rho_by_layer.png", title=cfg["name"])
    for att_col in (raw_main, roll_main):
        plots.scatter_attention_effect(pairs, att_col, "abs_swap", out / f"scatter_{att_col}_abs_swap.png")
    print(f"\n[exp2_3] wrote {out}")


if __name__ == "__main__":
    main()
