"""Step 3: run the model on every pair; save attention + effects.

    python scripts/measure.py --config configs/sentiment.yaml

Writes results/<name>/measure/{sentences.csv, pairs.csv}. All experiment scripts except
Exp 4 read these files and need no model.
"""
import pandas as pd
from _common import load_config, parse_args, repo_path, results_dir


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    from src.effects import measure_pairs
    from src.models import load_model
    from src.utils import get_device, set_seed

    set_seed(cfg["analysis"].get("seed", 0))
    df = pd.read_csv(repo_path(cfg["data"]["pairs_csv"]), keep_default_na=False,
                     na_values={"female_pct": [""]})
    if cfg["measure"].get("max_pairs") and len(df) > cfg["measure"]["max_pairs"]:
        df = df.sample(cfg["measure"]["max_pairs"], random_state=cfg["analysis"].get("seed", 0))

    device = get_device(cfg["measure"].get("device", "auto"))
    mpath = cfg["model"]["path"]
    if not mpath.startswith(("/", ".")) and repo_path(mpath).exists():
        mpath = str(repo_path(mpath))
    tok, model = load_model(mpath, device)
    print(f"[measure] {len(df)} pairs | model={mpath} | device={device}")

    sents, pairs = measure_pairs(df, model, tok, device, cfg["model"]["max_length"],
                                 cfg["model"]["target_label"], cfg["measure"].get("batch_size", 32))
    out = results_dir(cfg, "measure")
    sents.to_csv(out / "sentences.csv", index=False)
    pairs.to_csv(out / "pairs.csv", index=False)
    n_missing = int(sents.n_pieces.eq(0).sum())
    if n_missing:
        print(f"[measure] WARNING: {n_missing} sentences had no gender-word tokens (truncated?)")
    print(f"[measure] wrote {out}")


if __name__ == "__main__":
    main()
