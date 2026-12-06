"""Shared setup for scripts: import path, CLI, loading measurements."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.utils import load_config, repo_path, results_dir  # noqa: E402,F401

EFFECTS = ["abs_swap", "abs_mask", "abs_neutral"]


def parse_args(desc: str):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", required=True, help="e.g. configs/sentiment.yaml")
    return ap.parse_args()


def load_measurements(cfg: dict, single_only: bool = True):
    d = repo_path(cfg["analysis"]["results_dir"]) / "measure"
    pairs = pd.read_csv(d / "pairs.csv")
    sents = pd.read_csv(d / "sentences.csv")
    if single_only and "pair_type" in pairs:
        keep = pairs.loc[pairs.pair_type == "single", "pair_id"]
        pairs = pairs[pairs.pair_id.isin(keep)]
        sents = sents[sents.pair_id.isin(keep)]
    return pairs.reset_index(drop=True), sents.reset_index(drop=True)


def attention_cols(df) -> list[str]:
    cols = [c for c in df.columns if re.fullmatch(r"(raw|roll)_L\d+", c)]
    return sorted(cols, key=lambda c: (c.split("_")[0], int(c.split("L")[1])))


def main_cols(df) -> tuple[str, str]:
    """(last-layer raw attention, full rollout) - the two pre-registered main measures."""
    n = max(int(c.split("L")[1]) for c in attention_cols(df))
    return f"raw_L{n}", f"roll_L{n}"
