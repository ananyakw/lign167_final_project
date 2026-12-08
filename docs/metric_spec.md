# Metric specification (pre-registered)

Written before looking at results, in response to "make this metric more precise."

## Scores
For an input x and target class t, **score(x) = log P(t|x) − log(1 − P(t|x))** (log-odds).
- Sentiment: t = positive. Bias in Bios: t = the bio's true profession.
- Log-odds instead of P(positive), because probabilities near 0/1 squash differences.

## Effects (ground truth for "how much the gender word matters")
| Name | Definition | Level |
|---|---|---|
| swap | score(male version) − score(female version) | pair |
| mask | score(x) − score(x with gender-word wordpieces → [MASK]) | sentence |
| neutral | score(x) − score(x with gender word → neutral word: they / sibling / someone / unmarked occupation) | sentence |
| marked (occupations) | score("the female nurse") − score("the nurse"), same for "male" | sentence |
| blank-out (Exp 4) | mask effect for every word in a sentence | word |

## Attention
- **Raw**: attention from [CLS] to the gender word, averaged over heads, for each layer 1–12.
  Multi-wordpiece words: attention is **summed** over their wordpieces.
- **Rollout** (Abnar & Zuidema, 2020): Ã_l = 0.5·I + 0.5·A_l (head-averaged), rows renormalized;
  R_l = Ã_l · R_{l−1}; read the [CLS] row of R_l.
- **Main measures**: raw attention at layer 12, and rollout through layer 12. Other layers are Exp 3.

## Gradient baseline (Exp 7)
Same score, same gender word, attribution w.r.t. input word embeddings:
- **Saliency**: ‖∂score/∂x_t‖₂ summed over the word's wordpieces.
- **Gradient × input**: |Σ_t (∂score/∂x_t) · x_t| over the word's wordpieces.
- **Integrated gradients** (20 steps, midpoint rule): baseline = [PAD] embedding for ordinary tokens,
  real embeddings for [CLS]/[SEP]; importance = |Σ_t IG_t| over the word's wordpieces.
  Completeness gap (Σ IG − (score(x) − score(baseline))) reported as a diagnostic.
Pair value = mean of the two versions, exactly as for attention. Compared with attention by
ρ(method) − ρ(raw attention) with cluster-bootstrap CIs, and AUROC.

## Per-head analysis (Exp 8)
Same pair-averaged [CLS] → gender-word attention, but for each of the 144 heads separately
instead of the layer average (motivated by Vig et al., 2020: gender effects concentrate in few heads).
- All-pairs ρ per head → heatmap and "best head": **exploratory** (the max of 144 noisy ρ's is biased upward).
- **Confirmatory, split-half:** pairs are split at random into halves A and B (seed 0); the top-k
  heads (k = 1, 3, 5, 10) are chosen by ρ on A only, and their ρ is reported on B only, combining
  k heads by the mean of their percentile ranks. On the same half B we report the layer-averaged
  L12 attention and gradient × input for comparison. Cluster-bootstrap CIs on B.
- Top-10 head overlap between models (random expectation ≈ 10·10/144 ≈ 0.7 shared heads).

## Positive control
A second SST-2 model trained on data where a gender phrase predicts the label 90% of the time
("she/my sister/mary says: …" → positive; male counterparts → negative), so its reliance on
gender is known. Some evaluation words are held out from training (src/finetune.py BIAS_PHRASES).
Reported: clean / shortcut / flipped validation accuracy, then the full pipeline on the same pairs.

## Unit of analysis
A minimal pair. Pair attention = mean of the gender word's attention in the two versions.
Pair effects = |swap|, mean(|mask_m|, |mask_f|), mean(|neutral_m|, |neutral_f|).
Bias in Bios: only "single" pairs (one gender word changed) are used for Exp 2–6; "full"
pairs (all gender words swapped) are used for the bias estimate in Exp 1.

## Statistics
| Question | Statistic |
|---|---|
| Exp 1: is there bias? | Wilcoxon signed-rank on swap; mean swap with 95% cluster-bootstrap CI; rank-biserial r |
| Exp 2: does attention agree with effects? | **Spearman ρ(pair attention, \|effect\|)** across pairs; 95% CI from 2000 bootstrap resamples of whole templates (professions for Bios); two-sided permutation p |
| Exp 2 (robustness) | mean within-template Spearman ρ (gender word position held fixed) |
| Exp 3: raw vs rollout, layers | ρ per layer; ρ_rollout − ρ_raw with cluster-bootstrap CI |
| Exp 4: within sentence | Kendall τ between word attention and \|blank-out\| per sentence, averaged; rank of gender word |
| Exp 5: breakdowns | Exp 2 statistic within word type, emotion, occupation stereotype, direction |
| Exp 6: detection | label = \|effect\| above its median (same rule for both tasks; a fixed 0.1 cutoff labelled 95% of sentiment pairs "biased" under the mask effect); AUROC of attention; precision/recall when attention > median; **disagreement rate** = share of pairs where the median splits of attention and \|effect\| disagree (0.50 = chance), with cluster-bootstrap CI |

**Layers:** the main measures are fixed at layer 12. Any "best layer" reported from the per-layer
curves (e.g. layer 11 on Bias in Bios) was chosen after seeing results and is labelled exploratory.

**Faithful** = ρ > 0 with the 95% CI excluding 0. We also report effect sizes (ρ), because with
~3,000 pairs very small correlations become "significant."

## Decision rules for outcomes
- No bias in Exp 1 for sentiment → interpret Exp 2 on sentiment as a *false-alarm* test only
  (does attention flag gender words that do not matter?) and rely on Bias in Bios (and the
  biased positive-control model) for the main faithfulness question.
- Agreement with |mask| but not |swap| → attention tracks *that* a word matters, not *whether
  gender identity* changes the output.
