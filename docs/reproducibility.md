# Reproducibility

## Local Assumptions

Python environment should contain:

- `torch`
- `transformers`
- `sentence-transformers`
- `scikit-learn`
- `pandas`
- `numpy`
- `joblib`
- `matplotlib`

See `requirements.txt`.

## Data Files

Expected public preview file:

- `knowledge_bench_public.csv`

The CLI also supports scoring files where the answer column is named `answer` instead of `model_answer`.

## Best Validated Public Run

Cross-validation:

```bash
python guardian_solution.py crossval \
  --data knowledge_bench_public.csv \
  --lexical-weight 0 \
  --semantic-weight 0 \
  --qwen-weight 0 \
  --gigachat-weight 1 \
  --decision-mode gigachat
```

Training:

```bash
python guardian_solution.py train \
  --data knowledge_bench_public.csv \
  --model-dir artifacts_gigachat_only_v2 \
  --lexical-weight 0 \
  --semantic-weight 0 \
  --qwen-weight 0 \
  --gigachat-weight 1 \
  --decision-mode gigachat
```

Scoring:

```bash
python guardian_solution.py score \
  --model-dir artifacts_gigachat_only_v2 \
  --input knowledge_bench_public.csv \
  --output scored_gigachat_only_v2.csv
```

## Remote Execution

Remote environment used during development:

- host: `h102@192.168.1.102`
- working directory: `/media/h102/ssd-2/work/guardian_of_truth`
- model directory: `/media/h102/ssd-2/models/GigaChat3-10B-A1.8B-bf16`

The helper script `scripts/run_best_gigachat_remote.sh` contains the canonical remote commands.

## Figure Generation

Benchmark figures can be regenerated with:

```bash
python scripts/generate_research_figures.py
```

This script reads `results/benchmark_summary.json` and writes outputs into `figures/`.
