"""Exp 4: within-sentence ranking (Abnar & Zuidema, 2020).

Mask every word in a sentence to get blank-out importances, then compare the attention
ranking of words with the blank-out ranking (Kendall tau per sentence). Also records where
the gender word ranks under each. Needs the model.

    python scripts/exp4_within_sentence.py --config configs/sentiment.yaml
"""
import json

import numpy as np
import pandas as pd
from _common import load_config, parse_args, repo_path, results_dir
from tqdm import tqdm


def rank_of_gender(words: pd.DataFrame, col: str) -> float:
    """1 = the gender word is the most important word under `col`."""
    if not words.is_gender.any():
        return np.nan
    r = words[col].rank(ascending=False, method="average")
    return float(r[words.is_gender].min())


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    from src.effects import blankout_sentence, get_targets
    from src.models import load_model
    from src.stats import cluster_bootstrap, kendall
    from src.utils import get_device

    a = cfg["analysis"]
    cluster = a.get("cluster_col")
    out = results_dir(cfg, "exp4_within_sentence")
    df = pd.read_csv(repo_path(cfg["data"]["pairs_csv"]))
    if "pair_type" in df:
        df = df[df.pair_type == "single"]
    df = df.sample(min(len(df), a.get("blankout_n_sentences", 500)), random_state=a["seed"])
    targets = get_targets(df, cfg["model"]["target_label"])

    device = get_device(cfg["measure"].get("device", "auto"))
    mpath = cfg["model"]["path"]
    if repo_path(mpath).exists():
        mpath = str(repo_path(mpath))
    tok, model = load_model(mpath, device)

    rows, all_words = [], []
    for (_, r), tgt in tqdm(zip(df.iterrows(), targets), total=len(df), desc="blank-out"):
        for version in ("male", "female"):
            w = blankout_sentence(model, tok, r[f"{version}_text"], int(tgt), device,
                                  cfg["model"]["max_length"], json.loads(r[f"{version}_spans"]))
            rows.append(dict(
                pair_id=r.pair_id, version=version, template_id=r.get("template_id", ""),
                # bootstrap cluster: the config's cluster column (template_id / bio_id) if the pairs
                # have it, otherwise the pair, so the male and female versions stay together
                cluster=r[cluster] if cluster in r.index else r.pair_id,
                word_type=r.word_type, n_words=len(w),
                tau_raw=kendall(w.raw_last, w.abs_blankout),
                tau_roll=kendall(w.roll_last, w.abs_blankout),
                gender_rank_raw=rank_of_gender(w, "raw_last"),
                gender_rank_roll=rank_of_gender(w, "roll_last"),
                gender_rank_blankout=rank_of_gender(w, "abs_blankout"),
            ))
            w.insert(0, "version", version)
            w.insert(0, "pair_id", r.pair_id)
            all_words.append(w)

    res = pd.DataFrame(rows)
    res.to_csv(out / "per_sentence.csv", index=False)
    pd.concat(all_words).to_csv(out / "per_word_blankout_raw.csv", index=False)

    summ = []
    for col in ("tau_raw", "tau_roll"):
        lo, hi = cluster_bootstrap(res.dropna(subset=[col]), lambda d: d[col].mean(), "cluster",
                                   a["n_boot"], a["seed"])
        summ.append(dict(measure=col, mean_tau=res[col].mean(), ci_low=lo, ci_high=hi))
    # "attention ranks gender word high but blank-out ranks it low"
    res["attn_high_blankout_low"] = (res.gender_rank_raw <= 2) & (res.gender_rank_blankout > 2)
    summ.append(dict(measure="frac_attn_high_blankout_low", mean_tau=res.attn_high_blankout_low.mean(),
                     ci_low=np.nan, ci_high=np.nan))
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "summary.csv", index=False)
    print(summ.round(3).to_string(index=False))
    print(f"\n[exp4] wrote {out}")


if __name__ == "__main__":
    main()
