# Task list (make each one a GitHub Issue)

Suggested owners in brackets; swap as you like.

## Phase 0: Setup
- [ ] Create repo, add everyone, protect `main`, enable Actions [any]
- [ ] Everyone: create env, run `pytest -q`, run `bash scripts/run_all.sh configs/sentiment_smoke.yaml`

## Phase 1: Data [Ananya + Mehran]
- [ ] Replace approximate `female_pct` in `occupations.csv` with current BLS numbers
- [ ] Review templates / emotion words against the EEC; add or remove templates
- [ ] Run `build_pairs.py` for sentiment; record pair counts per word type and emotion for the paper
- [ ] Verify Bias in Bios name, fields, gender coding, profession names; run `build_pairs.py` for bios
- [ ] Spot-check 30 bios pairs by hand (pronoun "her" swaps especially)

## Phase 2: Models [Ethan]
- [ ] Fine-tune SST-2 (seed 0; seeds 1–2 if time) and record validation accuracy
- [ ] Fine-tune Bias in Bios on GPU and record validation accuracy
- [ ] (Optional) positive-control biased sentiment model
- [ ] Upload checkpoints to the HF Hub or a shared drive; put paths in configs

## Phase 3: Measurement [Ethan + Jazely]
- [ ] `measure.py` for both tasks; check the warning count for missing gender tokens
- [ ] Sanity-check a few rows by hand (attention values in [0,1], swap = male − female)

## Phase 4: Experiments [everyone, one each]
- [ ] Exp 1 bias + markedness
- [ ] Exp 2–3 correlations + layer plot
- [ ] Exp 4 within-sentence blank-out
- [ ] Exp 5 breakdowns
- [ ] Exp 6 disagreement + hand inspection of quadrant examples

## Phase 5: Write-up
- [ ] Response-to-feedback paragraph (start from `docs/response_to_feedback.md`)
- [ ] Methods (copy definitions from `docs/metric_spec.md`)
- [ ] Results figures and tables, discussion, limitations (names not swapped in bios, "they feels"
      neutral substitute is ungrammatical, approximate occupation statistics, single model family)
- [ ] Fill in the individual contributions section
