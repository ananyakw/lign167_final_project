"""Step 2: fine-tune BERT (needs a GPU for Bias in Bios).

    python scripts/finetune.py --config configs/finetune_sst2.yaml
    python scripts/finetune.py --config configs/finetune_bios.yaml
"""
from _common import load_config, parse_args


def main():
    args = parse_args(__doc__)
    cfg = load_config(args.config)
    from src.finetune import finetune

    out = finetune(cfg)
    print(f"[finetune] saved model -> {out}")


if __name__ == "__main__":
    main()
