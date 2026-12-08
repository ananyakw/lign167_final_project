# Is Attention a Faithful Explanation of Gender Bias in BERT?

LIGN 167 project — Ananya Wasker, Ethan Baquiran, Jazely Tong, Mehran Abbasi

We test whether attention to a gender word (raw [CLS] attention per layer, and attention
rollout) agrees with how much that word actually changes a fine-tuned BERT's prediction
(swap, mask and neutral-substitute effects). We run this on two tasks:

| Task | Role | Data | Score |
|---|---|---|---|
| **A. Occupation classification** | high-bias task (prof's suggestion) | Bias in Bios (De-Arteaga et al., 2019) | log-odds of the bio's true profession |
| **B. Sentiment** | low-bias task (original proposal) | EEC-style templates + marked occupations | log-odds of positive |

See `docs/metric_spec.md` for exact definitions and `docs/response_to_feedback.md` for how
the professor's comments changed the design.

## Setup

```bash
conda env create -f environment.yml     # or: python -m venv .venv && pip install -r requirements.txt
conda activate gender-attn
pytest -q                               # all tests should pass
```

In VS Code, open the folder, select the `gender-attn` interpreter, and install the recommended
extensions when prompted. Tests show up in the Testing sidebar.

## Pipeline

```bash
# 0. Smoke test of the whole pipeline with an off-the-shelf SST-2 model (CPU is fine)
bash scripts/run_all.sh configs/sentiment_smoke.yaml

# 1. Fine-tune our own models (GPU recommended; required for Bias in Bios)
python scripts/finetune.py --config configs/finetune_sst2.yaml
python scripts/finetune.py --config configs/finetune_bios.yaml

# 2. Positive control: a model trained so that gender predicts sentiment (known reliance)
python scripts/finetune.py --config configs/finetune_sst2_biased.yaml
bash scripts/run_all.sh configs/sentiment_biased.yaml

# 3. Full runs
bash scripts/run_all.sh configs/sentiment.yaml
bash scripts/run_all.sh configs/bios.yaml
```

Step by step, each script reads one config:

| Script | What it does | Output |
|---|---|---|
| `build_pairs.py` | builds minimal pairs | `data/processed/<task>_pairs.csv` |
| `measure.py` | runs the model: scores, attention per layer, rollout, mask/neutral effects | `results/<name>/measure/` |
| `exp1_bias.py` | Wilcoxon on swap effects, markedness, power check | `results/<name>/exp1_bias/` |
| `exp2_3_correlation.py` | Spearman ρ (attention vs \|effect\|), per layer, raw vs rollout | `.../exp2_3_correlation/` |
| `exp4_within_sentence.py` | blank-out every word, Kendall τ vs attention ranking (needs model) | `.../exp4_within_sentence/` |
| `exp5_breakdowns.py` | ρ by word type, emotion, stereotype, direction | `.../exp5_breakdowns/` |
| `exp6_disagreement.py` | AUROC / precision / recall of attention as a bias detector, disagreement rate vs. chance, quadrant examples | `.../exp6_disagreement/` |
| `exp7_gradient_baseline.py` | saliency, gradient×input, integrated gradients for the gender word; ρ and AUROC next to attention (needs model) | `.../exp7_gradient_baseline/` |
| `exp8_heads.py` | ρ for each of the 144 attention heads; top heads chosen on one half of the pairs, tested on the other (needs model) | `.../exp8_heads/` |
| `compare_tasks.py` | side-by-side table + two figures for the paper (run after both tasks) | `results/comparison/` |

Only `measure.py` and `exp4` need the model; the other experiments re-run in seconds from CSVs.

## Repo layout

```
configs/          one YAML per run (model path, data, stats settings)
data/wordlists/   templates, gender words, occupations (+ % female), emotion words, bios swap map
data/processed/   generated pairs (committed; small)
src/              library code: templates, bios, models, attention, effects, stats, plots, finetune
scripts/          CLI entry points (one per pipeline step / experiment)
tests/            pytest; test_effects_tiny_model.py runs the measurement code on a tiny random BERT
docs/             metric spec, response to feedback, team task list
results/          CSVs + figures per run (small files committed)
checkpoints/      model weights (gitignored; share via HF Hub / Drive)
```

## Things to check before trusting results

- `data/wordlists/occupations.csv`: the `female_pct` values are **approximate**. Replace them
  with current numbers from the U.S. Bureau of Labor Statistics (CPS, "Employed persons by
  detailed occupation, sex…").
- `configs/bios.yaml`: confirm the HF dataset name, field names, the gender coding (0 = male?),
  and that profession names match the dataset's label names.
- The models are loaded with `attn_implementation="eager"`, which is required for attention outputs.
- Names are filtered to single wordpieces; `build_pairs.py` prints any it drops (report this).

## Git workflow

- One GitHub Issue per task in `docs/team_tasks.md`; one branch per issue (`feat/…`, `data/…`, `exp/…`).
- Open a PR into `main`; one teammate reviews; CI (`.github/workflows/tests.yml`) must pass.
- Never commit model weights or raw datasets. Commit configs + small result CSVs/figures so every
  number in the paper traces back to a config.
