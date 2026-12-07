"""Exp 7: is attention better or worse than gradient-based explanations?

Computes saliency, gradient x input and integrated gradients for the gender word in every pair
measured by measure.py, then reports the same statistics as Exp 2 and Exp 6 for all methods
side by side, plus rho(method) - rho(raw attention) with cluster-bootstrap CIs.
This turns "attention gets rho = 0.3" into something interpretable: 0.3 compared with what?

Needs the model (GPU recommended). Run after measure.py:

    python scripts/exp7_gradient_baseline.py --config configs/sentiment.yaml
"""
import json

import numpy as np
import pandas as pd
from _common import EFFECTS, load_config, load_measurements, main_cols, parse_args, repo_path, results_dir

METHODS = ["saliency", "gxi", "ig"]


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    from src.effects import get_targets
    from src.gradients import attribute_texts
    from src.models import load_model
    from src.stats import auroc, cluster_bootstrap, correlation_table, spearman
    from src.utils import get_device, set_seed

    a = cfg["analysis"]
    cluster = a.get("cluster_col")
    set_seed(a.get("seed", 0))
    out = results_dir(cfg, "exp7_gradient_baseline")
    pairs, _ = load_measurements(cfg)               # single-swap pairs, with attention + effects
    raw12, roll12 = main_cols(pairs)

    src = pd.read_csv(repo_path(cfg["data"]["pairs_csv"]), keep_default_na=False)
    src = src[src.pair_id.isin(pairs.pair_id)].set_index("pair_id").loc[pairs.pair_id].reset_index()
    targets = get_targets(src, cfg["model"]["target_label"])

    device = get_device(cfg["measure"].get("device", "auto"))
    mpath = cfg["model"]["path"]
    if repo_path(mpath).exists():
        mpath = str(repo_path(mpath))
    tok, model = load_model(mpath, device)
    steps = int(a.get("ig_steps", 20))
    bs = max(1, cfg["measure"].get("batch_size", 32) // 2)   # backward passes need more memory
    print(f"[exp7] {len(src)} pairs | IG steps = {steps} | device = {device}")

    per_version = {}
    for version in ("male", "female"):
        spans = [json.loads(s) for s in src[f"{version}_spans"]]
        g = attribute_texts(model, tok, src[f"{version}_text"].tolist(), spans, targets, device,
                            cfg["model"]["max_length"], bs, steps, desc=f"{version} gradients")
        g.insert(0, "version", version)
        g.insert(0, "pair_id", src.pair_id.to_numpy())
        per_version[version] = g
    sent = pd.concat(per_version.values(), ignore_index=True)
    sent.to_csv(out / "sentences_gradients.csv", index=False)

    m, f = per_version["male"].set_index("pair_id"), per_version["female"].set_index("pair_id")
    merged = pairs.set_index("pair_id")
    for meth in METHODS:
        merged[meth] = (m[meth] + f[meth]) / 2
    merged = merged.reset_index()
    merged[["pair_id"] + METHODS].to_csv(out / "pairs_gradients.csv", index=False)

    # IG sanity check: attributions should sum to score(x) - score(baseline)
    rel_gap = (sent.ig_completeness_gap.abs() / sent.ig_target.abs().clip(lower=1e-3)).median()
    print(f"[exp7] IG completeness: median relative gap = {rel_gap:.3f} (should be small, e.g. < 0.1)")

    methods = [raw12, roll12] + METHODS
    table = correlation_table(merged, methods, EFFECTS, cluster, a["n_boot"], a["n_perm"], a["seed"])
    table.to_csv(out / "correlations.csv", index=False)
    print("\nSpearman rho with each effect (attention vs gradient methods):")
    print(table[["attention", "effect", "n", "rho", "ci_low", "ci_high"]]
          .rename(columns={"attention": "method"}).round(3).to_string(index=False))

    diffs = []
    for eff in EFFECTS:
        for meth in ("gxi", "ig"):
            sub = merged[[raw12, meth, eff] + ([cluster] if cluster in merged else [])].dropna()

            def d(df, meth=meth, eff=eff):
                return spearman(df[meth], df[eff]) - spearman(df[raw12], df[eff])

            lo, hi = cluster_bootstrap(sub, d, cluster, a["n_boot"], a["seed"])
            diffs.append(dict(effect=eff, method=meth, rho_method_minus_raw_attention=d(sub),
                              ci_low=lo, ci_high=hi))
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(out / "method_minus_attention.csv", index=False)
    print("\nrho(gradient method) - rho(raw attention, L12):")
    print(diffs.round(3).to_string(index=False))

    det = []
    label = merged.abs_swap > merged.abs_swap.median()
    for meth in methods:
        det.append(dict(method=meth, auroc_abs_swap=auroc(label, merged[meth])))
    det = pd.DataFrame(det)
    det.to_csv(out / "detection.csv", index=False)
    print("\nAUROC for |swap| above median:")
    print(det.round(3).to_string(index=False))
    pd.DataFrame([dict(ig_steps=steps, ig_median_relative_completeness_gap=rel_gap)]).to_csv(
        out / "diagnostics.csv", index=False)
    print(f"\n[exp7] wrote {out}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
