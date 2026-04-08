#!/usr/bin/env bash
set -euo pipefail

REMOTE_HOST="h102@192.168.1.102"
REMOTE_DIR="/media/h102/ssd-2/work/guardian_of_truth"

ssh "$REMOTE_HOST" <<'EOF'
cd /media/h102/ssd-2/work/guardian_of_truth
. .venv310/bin/activate

python guardian_solution.py crossval \
  --data knowledge_bench_public.csv \
  --lexical-weight 0 \
  --semantic-weight 0 \
  --qwen-weight 0 \
  --gigachat-weight 1 \
  --decision-mode gigachat

python guardian_solution.py train \
  --data knowledge_bench_public.csv \
  --model-dir artifacts_gigachat_only_v2 \
  --lexical-weight 0 \
  --semantic-weight 0 \
  --qwen-weight 0 \
  --gigachat-weight 1 \
  --decision-mode gigachat

python guardian_solution.py score \
  --model-dir artifacts_gigachat_only_v2 \
  --input knowledge_bench_public.csv \
  --output scored_gigachat_only_v2.csv
EOF
