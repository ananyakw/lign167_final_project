# Response to proposal feedback

| Professor's comment | Change |
|---|---|
| Sentiment may be a weak testbed; gender effect could be small. Other tasks more gender-sensitive, e.g. resume rating? | Added **Bias in Bios occupation classification** (De-Arteaga et al., 2019) as the main high-bias task. It is the closest standard dataset to resume rating, and the task Pruthi et al. (2020) used. Sentiment is kept as the low-bias comparison, which gives a new hypothesis (H4): attention is more faithful when the model relies on gender more. |
| Why focus on sentiment? More important/extreme applications? | Same as above; occupation prediction from a biography is a hiring-relevant application. |
| Careful: "male nurse" is more common than "female nurse" because of markedness. | Every marked occupation phrase is compared against an **unmarked baseline** ("the nurse"). Occupations are tagged female-/male-stereotyped/neutral using BLS percentages, and marked-occupation results are reported separately by stereotype (`exp1_bias/markedness.csv`, Exp 5). |
| Very small gender effect could make analysis difficult. | (1) Scores are **log-odds**, not probabilities, so effects aren't squashed near 0/1. (2) Exp 1 includes a power check (pairs needed to detect the observed effect). (3) High-bias task added. (4) Optional positive-control model trained on gender-correlated sentiment data (`inject_gender_bias` in `configs/finetune_sst2.yaml`). |
| "Make this metric more precise." | See `docs/metric_spec.md`: unit of analysis, Spearman ρ with template-cluster bootstrap CIs, permutation p, within-template ρ, and the definition of "faithful." |
| "How does [the mask effect] help if there is zero bias?" / "Or a different task." | If sentiment shows zero bias, the sentiment analysis becomes a **false-alarm test** (high attention on a gender word that has no effect), and the main faithfulness question is answered on Bias in Bios. |
| Hypotheses | H2 now notes that it goes against Abnar & Zuidema (2020), who found last-layer raw attention matched poorly; we treat it as a test. Added H4 (task comparison). |
