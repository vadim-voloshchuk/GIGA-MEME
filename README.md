# NeuroFlex RnD

Research repository for factual hallucination detection in LLM-generated short answers.

## Abstract

This repository contains a production-oriented research stack for hallucination detection on the `Guardian of Truth` task. The project started from a lightweight lexical-semantic baseline, evolved into a multi-expert `NeuroFlex` detector, and currently converges to a stronger `GigaChat` white-box regime that reaches `PR-AUC = 0.8029` on the public preview benchmark.

The core result is simple:

- the strongest signal in this workspace is the internal white-box probe from `ai-sage/GigaChat3-10B-A1.8B-bf16`
- more complex meta-routing did add useful analysis tools, but in the current benchmark it degraded the final ensemble
- the best validated public setup is therefore `decision_mode=gigachat`

## Main Result

Best validated public run:

- `ensemble_mean_ap = 0.8029`
- `decision_mode = gigachat`
- `weights = lexical 0.0 / semantic 0.0 / qwen 0.0 / gigachat 1.0`

Remote validated artifacts:

- model: `/media/h102/ssd-2/work/guardian_of_truth/artifacts_gigachat_only_v2`
- cross-validation report: `/media/h102/ssd-2/work/guardian_of_truth/neuroflex_gigachat_crossval.json`
- scored preview csv: `/media/h102/ssd-2/work/guardian_of_truth/scored_gigachat_only_v2.csv`

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── guardian_solution.py
├── baseline.ipynb
├── docs/
│   ├── method.md
│   ├── experiments.md
│   ├── reproducibility.md
│   └── repository_map.md
├── figures/
│   ├── pipeline_overview.svg
│   ├── benchmark_progress.png
│   └── benchmark_components.png
├── results/
│   ├── benchmark_summary.json
│   └── run_log.md
├── configs/
│   ├── best_gigachat_only_v2.json
│   └── neuroflex_v2_meta.json
└── scripts/
    ├── generate_research_figures.py
    └── run_best_gigachat_remote.sh
```

Legacy working notes and hackathon material are kept in the root directory to preserve provenance.

## Method Overview

The codebase implements several detector families:

1. `Lexical baseline`
TF-IDF over `prompt + answer` with a linear classifier.

2. `Semantic baseline`
Multilingual sentence embeddings, pairwise interaction features, and lightweight numeric cues.

3. `White-box uncertainty probes`
Token log-probability, entropy, prompt-side uncertainty, logit-lens statistics, hidden-state dynamics, HSIC-style decoupling, and layer trajectory features from `Qwen3` and `GigaChat`.

4. `Type-aware extensions`
Question routing into `year_date`, `number`, `person`, `location`, and `definition_open`, plus specialist heads and retrieval verification for gray-zone factual cases.

5. `Decision modes`
The current implementation supports direct selection between `meta`, `weighted_base`, and `gigachat`. The best public result comes from the last one.

## Figures

Pipeline overview:

![Pipeline](figures/pipeline_overview.svg)

Benchmark progression:

![Progress](figures/benchmark_progress.png)

Component comparison:

![Components](figures/benchmark_components.png)

## Quick Start

Local cross-validation with the best validated configuration:

```bash
python guardian_solution.py crossval \
  --data knowledge_bench_public.csv \
  --lexical-weight 0 \
  --semantic-weight 0 \
  --qwen-weight 0 \
  --gigachat-weight 1 \
  --decision-mode gigachat
```

Train the best model:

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

Score a CSV:

```bash
python guardian_solution.py score \
  --model-dir artifacts_gigachat_only_v2 \
  --input knowledge_bench_public.csv \
  --output scored_gigachat_only_v2.csv
```

Remote execution helper:

```bash
bash scripts/run_best_gigachat_remote.sh
```

## Key Files

- `guardian_solution.py`: main detector implementation and CLI
- `docs/method.md`: full pipeline description
- `docs/experiments.md`: experiment history and ablations
- `results/benchmark_summary.json`: machine-readable benchmark summary
- `scripts/generate_research_figures.py`: figure generation from stored metrics

## Related Notes

This repository intentionally separates:

- the best validated public benchmark solution
- the broader `NeuroFlex v2` research line with specialists, retrieval, and uncertainty layers

That separation matters because not every additional module improved the final public metric. The repository preserves both the strongest operational mode and the broader research track.
