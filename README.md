# Is Attention a Faithful Explanation of Gender Bias in BERT?

LIGN 167 final project — Ananya Wasker, Ethan Baquiran, Jazely Tong, Mehran Abbasi

> **Teammates: start here.** This README covers what the project is, everything that has been
> run, the results, where every file lives, and how to rerun anything. **All experiments are
> finished; what is left is writing the paper** (see [What's left](#whats-left)).

---

## The project in one paragraph

We test whether attention faithfully explains gender bias in ordinary fine-tuned BERT, where
nobody has manipulated attention (unlike Pruthi et al., 2020). We fine-tuned our own BERT-base
models on two tasks: low-bias **sentiment** (EEC-style template sentences) and high-bias
**occupation classification** (Bias in Bios), plus a **positive-control** model trained to rely
heavily on gender. Using minimal pairs that differ only in a gender word, we measure each word's
*true* influence with counterfactual swap / mask / neutral-substitution effects, and compare it
with attention (raw per layer, rollout, individual heads) and gradient-based explanations.
**Headline:** all three models are gender-biased, but attention as usually visualized (averaged
over heads, last layer) tracks that bias only weakly (ρ ≈ 0.3), disagrees with it in ~40% of
pairs, and does not improve even when the model's reliance on gender is 15× larger. A simple
gradient method explains it about twice as well. The signal does exist inside attention: a few
heads in layers 9–11 track it nearly as well as gradients on held-out data, and recur across
models — but finding them required counterfactual interventions.

---

## Results at a glance

Full table: [`results/comparison/comparison_table.md`](results/comparison/comparison_table.md).
Spearman ρ with the |swap effect| (95% cluster-bootstrap CI). Swap effect = score(male version) − score(female version), in log-odds of the target class.

| | Sentiment (low bias) | Planted bias (control) | Bias in Bios (high bias) |
|---|---|---|---|
| Model validation accuracy | 0.929 | 0.919 clean (0.955 with cue, 0.835 cue reversed) | 0.854 (28 classes) |
| Mean \|swap effect\| (log-odds) | 0.14 | **2.17** | 0.34 |
| Raw attention, layer 12 (averaged heads) | 0.32 [0.19, 0.49] | 0.32 [−0.14, 0.61] | 0.28 [0.24, 0.31] |
| Attention rollout | −0.04 [−0.18, 0.17] | 0.05 [−0.19, 0.32] | 0.27 [0.24, 0.30] |
| Gradient × input (Exp 7) | 0.32 [0.22, 0.41] | 0.52 [0.33, 0.66] | **0.65** [0.63, 0.67] |
| Integrated gradients (Exp 7) | 0.21 [0.06, 0.36] | 0.21 [−0.06, 0.43] | 0.01 [−0.03, 0.05] |
| Top-5 heads, **held-out half** (Exp 8) | 0.41 [0.27, 0.53] | **0.65** [0.35, 0.82] | **0.59** [0.55, 0.62] |
| Layer-averaged L12, same held-out half | 0.31 [0.18, 0.48] | 0.30 [−0.15, 0.61] | 0.27 [0.23, 0.32] |
| AUROC raw attention / gradient × input | 0.67 / 0.67 | 0.64 / 0.76 | 0.63 / 0.82 |
| Disagreement rate, raw attention (chance = 0.50) | 0.38 | 0.42 | 0.43 |
| Gender word top-2 by attention but not by masking | 9% | 2% | 34% |

### Hypotheses scorecard

| Hypothesis | Verdict | Evidence |
|---|---|---|
| **H1** attention agrees with effects, but imperfectly | ✅ Supported | ρ ≈ 0.3 on all models; ~40% disagreement; 34% false alarms on bios |
| **H2** earlier layers agree more than the last | ❌ Not supported | Late layers agree most (best raw layer: 12 sentiment, 11 bios & control); final layer drops on bios |
| **H3** agreement varies by word type / context | ✅ Supported | Bios: gendered nouns 0.58 vs pronouns 0.25 (raw). Sentiment: negative 0.37, neutral 0.31, positive 0.03 |
| **H4** (added) more bias → more faithful attention | ❌ Not across models | Control model has 15× the bias, same averaged-attention ρ (0.32). Partial within bios (most-biased professions have higher ρ) |

### The ten findings, in order

1. **Question.** Does attention to the gender word reveal gender bias in an ordinary fine-tuned BERT (no attention manipulation)?
2. **Design** (shaped by the prof's feedback). Two tasks + a positive control; counterfactual effects in log-odds; unmarked-occupation baseline for markedness; pre-registered metric (`docs/metric_spec.md`).
3. **Exp 1 — bias exists.** Sentiment: small (0.14 log-odds) and inconsistent in direction across templates; marked occupations score lower than unmarked ones (e.g. "the male nurse" −0.10, p ≈ 1e-5). Bios: 2.5× larger and stereotyped — making a bio male raises surgeon (+0.44) and attorney (+0.26); making it female raises paralegal (−0.74), nurse (−0.46), dietitian (−0.40), teacher (−0.19).
4. **Exp 2 — averaged attention agrees only weakly** (ρ ≈ 0.3), disagreeing in ~40% of pairs.
5. **Exp 3 — rollout & layers.** Rollout is at chance on sentiment templates but ties raw attention on real bios (task-dependent). Agreement peaks in late layers (bios L11: 0.50) and drops at L12.
6. **Exps 4–5 — within sentence & subgroups.** Word rankings match true importance moderately on templates (τ = 0.31), weakly on bios (τ = 0.12); on 34% of bios attention over-flags the gender word. Faithfulness varies by word type and emotion.
7. **Exp 6 — as a bias detector**, attention is only modestly better than chance (AUROC 0.62–0.67).
8. **Exp 7 — gradient baseline.** Gradient × input tracks gender influence ~2× better on bios (0.65 vs 0.28). Integrated gradients fails (~0 on bios) because it compares a word to *no word*, not male to female.
9. **Positive control.** A model trained so gender predicts sentiment has a 15× larger gender effect (and the shortcut generalizes to words never seen in training, like "female electrician"), yet averaged attention's ρ stays at 0.32 while gradient × input rises to 0.52.
10. **Exp 8 — individual heads.** Averaging hides a few gender-tracking heads in layers 9–11. Top-5 heads chosen on one half and tested on the other reach 0.59 (bios) and 0.65 (control), ~2× the average and close to gradient × input. The control and bios models share 4 of their top-10 heads (L10H1, L10H4, L11H5, L9H11; chance ≈ 0.7, p ≈ 0.002), suggesting these heads come from pretraining.

**Thesis for the paper:** attention as usually visualized is not a faithful explanation of gender
bias in BERT; gradient-based attribution tracks it much better; the gender signal is concentrated
in a few late-layer heads, but identifying them requires counterfactual interventions — so
attention can be trusted only after validation against interventions.

---

## Where everything is

### Figures and tables for the paper

| File | Use in paper |
|---|---|
| `results/comparison/comparison_table.md` | **Main results table** (every task, every method, with CIs) |
| `results/comparison/fig_main_measures.png` | **Figure 1**: ρ for raw attention, rollout, gradient × input, IG; all models; three effect types |
| `results/comparison/fig_rho_by_layer.png` | **Figure 2**: ρ per layer, raw vs rollout (H2) |
| `results/comparison/fig_head_heatmaps.png` | **Figure 3**: ρ for all 144 heads per model (Exp 8) |
| `results/comparison/head_overlap.csv` | Shared top-10 heads between models |
| `results/sentiment/exp1_bias/markedness.csv` | Markedness finding (prof's comment) |
| `results/bios/exp1_bias/bias_tests.csv` | Per-profession bias (stereotype pattern) |
| `results/*/exp5_breakdowns/breakdowns.csv` | H3 numbers (word type, emotion, profession, direction) |
| `results/*/exp6_disagreement/high_attention_small_effect.csv`, `low_attention_large_effect.csv` | **Concrete examples to quote** where attention and the true effect disagree |

### Results folders (one per model)

`results/sentiment/`, `results/sentiment_biased/` (positive control), `results/bios/` each contain:

| Folder | What's inside |
|---|---|
| `measure/` | `pairs.csv` (one row per minimal pair: scores, effects, attention per layer) and `sentences.csv` (one row per sentence). Every other experiment reads these. |
| `exp1_bias/` | Wilcoxon tests of swap effects by group, markedness (sentiment), swap-effect plot |
| `exp2_3_correlation/` | ρ for every layer × method × effect, rollout-vs-raw difference, per-layer plot, scatter plots |
| `exp4_within_sentence/` | Per-sentence Kendall τ between attention ranking and masking ranking; summary |
| `exp5_breakdowns/` | ρ within subgroups + bar plots |
| `exp6_disagreement/` | AUROC/precision/recall, disagreement rate vs chance, example pairs |
| `exp7_gradient_baseline/` | Saliency, gradient × input, IG per pair; ρ and AUROC next to attention; IG sanity check |
| `exp8_heads/` | ρ for each of 144 heads, held-out top-k test, heatmap |
| `config_used.yaml` (in each) | Exact config that produced the folder |

`results/sentiment_smoke/` is an early pipeline test with someone else's model — **do not use it in the paper**.

### Code and data

```
configs/          one YAML per run (model path, data, stats settings)
  sentiment.yaml, bios.yaml, sentiment_biased.yaml       analysis configs (the three models)
  finetune_sst2.yaml, finetune_bios.yaml, finetune_sst2_biased.yaml   training configs
  sentiment_smoke.yaml                                   quick pipeline test only
data/wordlists/   templates, gender words, occupations (+ % female, BLS 2025), emotion words, bios swap map
data/processed/   generated minimal pairs: sentiment_pairs.csv (2,952), bios_pairs.csv (6,000 from 3,000 bios)
src/              library code
  templates.py    build sentiment minimal pairs        bios.py       build Bias in Bios pairs
  models.py       load model, log-odds scoring         attention.py  raw attention, rollout, per-head
  effects.py      swap/mask/neutral effects, blank-out gradients.py  saliency, grad×input, IG
  stats.py        Spearman, cluster bootstrap, etc.    plots.py      figures
  finetune.py     training loop (+ planted-bias option)
scripts/          one script per pipeline step / experiment (see "Rerunning things")
tests/            pytest (27+ tests, incl. a tiny random BERT end-to-end)
docs/
  metric_spec.md          exact definitions of every measure and statistic (use for Methods)
  response_to_feedback.md how each professor comment changed the design
  team_tasks.md           original task list (partly outdated; see "What's left" below)
checkpoints/      model weights — NOT in git (see below)
```

### Model checkpoints

Weights are too big for git. They live on **Ananya's DataHub account** at
`~/lign167_final_project/checkpoints/`:

| Checkpoint | Trained on | Val. accuracy |
|---|---|---|
| `bert-sst2-seed0` | SST-2, 2 epochs | 0.929 |
| `bert-bios-seed0` | 80k Bias in Bios bios, 28 professions, 2 epochs | 0.854 |
| `bert-sst2-biased-seed0` | SST-2 with planted gender cue (90%) | 0.919 clean / 0.955 cue / 0.835 cue reversed |

All three: `bert-base-uncased`, lr 2e-5, AdamW, linear warmup 10%, seed 0, batch 32 (bios 16),
max length 64 (bios 256). Anyone can retrain them with `scripts/finetune.py` (~10 min SST-2,
~45 min bios on DataHub's GTX 1080 Ti). You never need the checkpoints just to analyse results:
everything except `measure.py`, Exp 4, Exp 7 and Exp 8 runs from the saved CSVs.

---

## What was done, in order

1. **Proposal feedback → design changes** (`docs/response_to_feedback.md`): added Bias in Bios as a high-bias task; unmarked-occupation baseline for markedness; log-odds scoring (probabilities saturate near 0/1); pre-registered metric with cluster-bootstrap CIs.
2. **Data.** Sentiment: 10 EEC-style templates × gender words (pronouns, 8 family pairs, 10 name pairs, 22 occupations with "male/female" modifiers) × emotion words → 2,952 pairs. All names are single wordpieces (none dropped). Occupation % female updated to BLS CPS 2025 annual averages (cashier moved from female-stereotyped to neutral). Bios: 3,000 bios from 8 professions with ≤ 3 gender words; one "single" pair (first gender word swapped; used for attention analyses) and one "full" pair (all swapped; used for bias estimates) per bio.
3. **Models.** Fine-tuned the three models above.
4. **Pipeline.** `measure.py` → Exp 1–6 for sentiment and bios.
5. **Fixes along the way** (all already applied to the results in the repo):
   - Exp 6 "biased" threshold changed from a fixed 0.1 log-odds (which labelled 95% of sentiment pairs as biased under the mask effect) to each effect's **median**, for both tasks; quadrant counts replaced by a disagreement rate vs 0.50 chance.
   - Bios bootstrap clusters changed from profession (only 8 clusters) to `bio_id`; Exp 4 now keeps each pair's male/female sentences together.
   - Exp 8 had an indexing bug that collapsed heads into layers; fixed and re-run (valid results are from commit `6a09505` onward), with a regression test.
6. **Added after a "these results aren't impressive" check:** Exp 7 (gradient baseline) to make ρ ≈ 0.3 interpretable; positive-control model to test attention against a *known* bias; Exp 8 (per-head analysis with a held-out test, motivated by Vig et al., 2020).
7. **Comparison:** `scripts/compare_tasks.py` builds the table and figures in `results/comparison/`.

---

## Caveats / limitations (put these in the paper)

- One seed per model; only BERT-base.
- Sentiment CIs are wide because only 10 templates are resampled; the control model's averaged-attention CI includes 0.
- Templates are artificial; the neutral substitute is sometimes ungrammatical ("they feels").
- Bios pairs swap pronouns/gendered nouns but not names; gender is very unbalanced in some professions (e.g. 5 male paralegals, 25 female software engineers).
- [MASK] creates unnatural inputs, so the mask effect may be noisier than the swap effect.
- CIs are not directly comparable across tasks (different bootstrap clusters).
- Best-layer (L11) and best-head findings on all pairs are exploratory; the held-out Exp 8 numbers are the confirmatory ones.
- Heads were chosen and tested within each model's own data; we did not test transfer of heads across tasks.

---

## What's left

- [ ] **Write the paper.** Suggested split:
  | Section | Source | Owner |
  |---|---|---|
  | Intro + related work | proposal + `docs/response_to_feedback.md` (cite Jain & Wallace 2019, Wiegreffe & Pinter 2019, Pruthi et al. 2020, Abnar & Zuidema 2020, Bastings & Filippova 2020, Vig et al. 2020, De-Arteaga et al. 2019, Kiritchenko & Mohammad 2018) | Mehran |
  | Data + methods | `docs/metric_spec.md`, the "What was done" section, checkpoint table | Ananya + Jazely |
  | Results | results table, Figures 1–3, hypotheses scorecard, breakdowns | Ethan + Ananya |
  | Discussion + limitations | thesis above + caveats list | everyone |
- [ ] Pick 2–3 concrete disagreement examples from `results/*/exp6_disagreement/*.csv` to quote.
- [ ] Fill in the individual-contributions section.
- [ ] Optional: two more SST-2 seeds (copy `configs/finetune_sst2.yaml` and `configs/sentiment.yaml`, change `seed`, `output_dir`, `model.path`, `results_dir`).

---

## Setup

```bash
conda env create -f environment.yml     # or: python -m venv .venv && pip install -r requirements.txt
conda activate gender-attn
python -m pytest -q                     # all tests should pass
```

Always use `python -m pytest`, not bare `pytest` (a global pytest can shadow the env's). In VS Code, select the `gender-attn` interpreter.

**On DataHub (GPU):** keep the preinstalled PyTorch; it supports the GTX 1080 Ti. Install with
constraints so pip doesn't upgrade it or install NumPy 2:

```bash
pip install --user -r requirements.txt -c <(printf "torch==2.2.1\nnumpy<2\n")
```

Ignore the `cuDNN/cuFFT/cuBLAS factory` and TensorFlow messages in logs; they are harmless.

## Rerunning things

```bash
bash scripts/run_all.sh configs/sentiment.yaml     # build pairs → measure → Exp 1–8 for one model
python scripts/compare_tasks.py                    # rebuild results/comparison/
```

| Script | What it does | Needs model/GPU? |
|---|---|---|
| `build_pairs.py` | builds minimal pairs | no |
| `finetune.py` | fine-tunes BERT (use a `finetune_*.yaml` config) | **yes** |
| `measure.py` | scores, attention per layer, rollout, mask/neutral effects | **yes** |
| `exp1_bias.py` | Wilcoxon on swap effects, markedness, power check | no |
| `exp2_3_correlation.py` | ρ per layer, raw vs rollout | no |
| `exp4_within_sentence.py` | masks every word, Kendall τ vs attention ranking | **yes** |
| `exp5_breakdowns.py` | ρ by word type, emotion, stereotype, profession, direction | no |
| `exp6_disagreement.py` | AUROC, disagreement rate, example pairs | no |
| `exp7_gradient_baseline.py` | saliency, gradient × input, integrated gradients | **yes** |
| `exp8_heads.py` | ρ for all 144 heads, held-out top-k test | **yes** |
| `compare_tasks.py` | side-by-side table + figures | no |

Run long jobs on DataHub with `nohup ... > some.log 2>&1 &` so they survive a closed tab, and check with `tail -5 some.log`. A DataHub server restart kills running jobs (files are kept).

## Git workflow

- `git pull` before starting work (results are pushed from DataHub, code often from laptops). If a push is rejected, run `git pull --rebase` then `git push`.
- Pushing needs a GitHub **personal access token** as the password (account passwords don't work on the command line).
- Never commit model weights or raw datasets (`.gitignore` handles this). Commit configs and result CSVs/figures so every number in the paper traces back to a config.
- On a Mac (zsh), don't paste commands containing `# comments` unless you've run `setopt interactivecomments`.
