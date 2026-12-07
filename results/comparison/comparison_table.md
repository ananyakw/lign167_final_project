| Measure | Sentiment (low bias) | Bias in Bios (high bias) |
|---|---|---|
| Pairs analysed | 2,952 | 3,000 |
| Mean \|swap effect\| (log-odds) | 0.139 | 0.344 |
| ρ raw L12 vs \|swap\| | 0.32 [0.19, 0.49] | 0.28 [0.24, 0.31] |
| ρ rollout vs \|swap\| | -0.04 [-0.18, 0.17] | 0.27 [0.24, 0.30] |
| ρ rollout − ρ raw (\|swap\|) | -0.36 [-0.61, -0.11] | -0.00 [-0.04, 0.03] |
| ρ raw L12 vs \|mask\| | 0.14 [0.02, 0.30] | 0.28 [0.24, 0.31] |
| ρ rollout vs \|mask\| | 0.10 [-0.11, 0.35] | 0.34 [0.30, 0.37] |
| ρ raw L12 vs \|neutral\| | 0.34 [0.17, 0.56] | 0.32 [0.29, 0.35] |
| ρ rollout vs \|neutral\| | 0.03 [-0.06, 0.24] | 0.33 [0.29, 0.36] |
| Best raw layer for \|swap\| (exploratory) | 12 | 11 |
| ρ at best raw layer (exploratory) | 0.32 [0.19, 0.49] | 0.50 [0.47, 0.53] |
| Within-sentence τ, raw | 0.31 [0.17, 0.42] | 0.12 [0.10, 0.14] |
| Within-sentence τ, rollout | 0.14 [0.05, 0.20] | 0.08 [0.07, 0.09] |
| Gender word top-2 by attention, not by blank-out | 0.09 | 0.34 |
| AUROC raw (\|swap\| above median) | 0.67 | 0.63 |
| AUROC rollout (\|swap\| above median) | 0.49 | 0.62 |
| Disagreement rate raw (chance 0.50) | 0.38 [0.30, 0.45] | 0.43 [0.41, 0.44] |
| Disagreement rate rollout (chance 0.50) | 0.50 [0.42, 0.57] | 0.40 [0.38, 0.42] |

Estimates with 95% cluster-bootstrap CIs. Main pre-registered measures: raw attention at layer 12 and rollout through layer 12. CIs are not directly comparable across tasks (different bootstrap clusters).
