"""Step 1: build minimal pairs -> data/processed/<task>_pairs.csv

    python scripts/build_pairs.py --config configs/sentiment.yaml
    python scripts/build_pairs.py --config configs/bios.yaml
"""
from _common import load_config, parse_args, repo_path


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    d = cfg["data"]
    out = repo_path(d["pairs_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)

    if cfg["task"] == "sentiment":
        from src.templates import build_pairs, summarize

        tok = None
        if d.get("filter_single_wordpiece_names", True):
            try:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(cfg["model"]["path"])
            except Exception as e:  # offline or checkpoint not trained yet
                try:
                    from transformers import AutoTokenizer

                    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
                except Exception:
                    print(f"[build_pairs] WARNING: no tokenizer ({e}); names NOT filtered.")
        df = build_pairs(repo_path(d["wordlists_dir"]), tok, tuple(d.get("stereotype_thresholds", (30, 70))))
        print(summarize(df))
    elif cfg["task"] == "bios":
        from src.bios import build_bios_pairs

        df = build_bios_pairs(cfg)
        print(df.groupby(["pair_type", "profession", "original_gender"]).size())
    else:
        raise ValueError(cfg["task"])

    df.to_csv(out, index=False)
    print(f"[build_pairs] wrote {len(df)} pairs -> {out}")


if __name__ == "__main__":
    main()
