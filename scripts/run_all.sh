#!/usr/bin/env bash
# Run the full pipeline for one task config.
#   bash scripts/run_all.sh configs/sentiment_smoke.yaml
set -euo pipefail
CFG=${1:?usage: run_all.sh <config.yaml>}
cd "$(dirname "$0")/.."

python scripts/build_pairs.py          --config "$CFG"
python scripts/measure.py              --config "$CFG"
python scripts/exp1_bias.py            --config "$CFG"
python scripts/exp2_3_correlation.py   --config "$CFG"
python scripts/exp4_within_sentence.py --config "$CFG"
python scripts/exp5_breakdowns.py      --config "$CFG"
python scripts/exp6_disagreement.py    --config "$CFG"
python scripts/exp7_gradient_baseline.py --config "$CFG"
python scripts/exp8_heads.py           --config "$CFG"
echo "Done. Results in $(python -c "import yaml,sys;print(yaml.safe_load(open('$CFG'))['analysis']['results_dir'])")"
