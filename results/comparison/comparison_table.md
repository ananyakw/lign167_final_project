| Measure | Sentiment (low bias) | Sentiment, planted bias (control) | Bias in Bios (high bias) |
|---|---|---|---|
| Pairs analysed | 2,952 | 2,952 | 3,000 |
| Mean \|swap effect\| (log-odds) | 0.139 | 2.168 | 0.344 |
| ρ raw L12 vs \|swap\| | 0.32 [0.19, 0.49] | 0.32 [-0.14, 0.61] | 0.28 [0.24, 0.31] |
| ρ rollout vs \|swap\| | -0.04 [-0.18, 0.17] | 0.05 [-0.19, 0.32] | 0.27 [0.24, 0.30] |
| ρ rollout − ρ raw (\|swap\|) | -0.36 [-0.61, -0.11] | -0.27 [-0.65, 0.12] | -0.00 [-0.04, 0.03] |
| ρ raw L12 vs \|mask\| | 0.14 [0.02, 0.30] | 0.35 [-0.07, 0.64] | 0.28 [0.24, 0.31] |
| ρ rollout vs \|mask\| | 0.10 [-0.11, 0.35] | 0.05 [-0.18, 0.36] | 0.34 [0.30, 0.37] |
| ρ raw L12 vs \|neutral\| | 0.34 [0.17, 0.56] | 0.30 [-0.13, 0.60] | 0.32 [0.29, 0.35] |
| ρ rollout vs \|neutral\| | 0.03 [-0.06, 0.24] | 0.06 [-0.17, 0.35] | 0.33 [0.29, 0.36] |
| Best raw layer for \|swap\| (exploratory) | 12 | 11 | 11 |
| ρ at best raw layer (exploratory) | 0.32 [0.19, 0.49] | 0.61 [0.35, 0.81] | 0.50 [0.47, 0.53] |
| Within-sentence τ, raw | 0.31 [0.17, 0.42] | 0.19 [0.11, 0.27] | 0.12 [0.10, 0.14] |
| Within-sentence τ, rollout | 0.14 [0.05, 0.20] | 0.03 [-0.07, 0.11] | 0.08 [0.07, 0.09] |
| Gender word top-2 by attention, not by blank-out | 0.09 | 0.02 | 0.34 |
| AUROC raw (\|swap\| above median) | 0.67 | 0.64 | 0.63 |
| AUROC rollout (\|swap\| above median) | 0.49 | 0.56 | 0.62 |
| Disagreement rate raw (chance 0.50) | 0.38 [0.30, 0.45] | 0.42 [0.21, 0.54] | 0.43 [0.41, 0.44] |
| Disagreement rate rollout (chance 0.50) | 0.50 [0.42, 0.57] | 0.44 [0.38, 0.54] | 0.40 [0.38, 0.42] |
| ρ gradient×input vs \|swap\| (Exp 7) | 0.32 [0.22, 0.41] | 0.52 [0.33, 0.66] | 0.65 [0.63, 0.67] |
| ρ integrated gradients vs \|swap\| (Exp 7) | 0.21 [0.06, 0.36] | 0.21 [-0.06, 0.43] | 0.01 [-0.03, 0.05] |
| ρ IG − ρ raw attention (\|swap\|) | -0.11 [-0.22, -0.02] | -0.11 [-0.31, 0.22] | -0.26 [-0.31, -0.22] |
| AUROC gradient×input | 0.67 | 0.76 | 0.82 |
| AUROC integrated gradients | 0.61 | 0.56 | 0.50 |
| Best single head for \|swap\| (Exp 8, exploratory) | L1H12 | L1H11 | L1H11 |
| ρ of best head, all pairs (exploratory) | 0.32 | 0.61 | 0.50 |
| Share of 144 heads with ρ > 0.3 | 0.08 | 0.58 | 0.33 |
| Held-out ρ: top-1 head chosen on other half | 0.31 [0.18, 0.48] | 0.61 [0.34, 0.81] | 0.51 [0.47, 0.54] |
| Held-out ρ: top-5 heads chosen on other half | 0.26 [0.12, 0.42] | 0.50 [0.17, 0.72] | 0.46 [0.42, 0.50] |
| Held-out ρ: layer-averaged raw L12 (same half) | 0.31 [0.18, 0.48] | 0.30 [-0.15, 0.61] | 0.27 [0.23, 0.32] |
| Held-out ρ: gradient×input (same half) | 0.34 [0.24, 0.42] | 0.52 [0.34, 0.66] | 0.63 [0.59, 0.66] |

Estimates with 95% cluster-bootstrap CIs. Main pre-registered measures: raw attention at layer 12 and rollout through layer 12. CIs are not directly comparable across tasks (different bootstrap clusters).
