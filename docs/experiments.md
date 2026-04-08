# Experiments

## Benchmark Summary

Public benchmark metric:

- `PR-AUC`

Hardware assumption from the task:

- 1 GPU
- forward pass of `ai-sage/GigaChat3-10B-A1.8B-bf16` can be excluded from the official latency budget

## Evolution of the Repository

### Stage 1. Lexical + Semantic baseline

- `lexical_mean_ap ≈ 0.618`
- `semantic_mean_ap ≈ 0.637`
- `ensemble_mean_ap ≈ 0.640`

Interpretation:

- a useful baseline
- not competitive enough

### Stage 2. Qwen-enhanced ensemble

- `qwen_mean_ap ≈ 0.656`
- `ensemble_mean_ap ≈ 0.678`

Interpretation:

- external white-box confidence from another model helps
- still below the later `GigaChat` probe

### Stage 3. NeuroFlex v1

- `gigachat_mean_ap ≈ 0.750`
- `ensemble_mean_ap ≈ 0.762`

Interpretation:

- direct `GigaChat` probing became the dominant signal
- the first substantial jump over previous baselines

### Stage 4. NeuroFlex v2 meta stack

Added:

- prompt-risk head
- type specialists
- gray-zone retrieval verifier
- harder structured white-box features
- hard negative synthesis

Measured:

- `gigachat_mean_ap = 0.8029`
- `specialist_mean_ap = 0.7466`
- `ensemble_mean_ap = 0.7470`

Interpretation:

- the underlying `GigaChat` feature extractor improved a lot
- the final meta layer degraded the best signal
- the problem was not feature extraction but the fusion policy

### Stage 5. Gigachat-only v2

Configuration:

- `lexical_weight = 0`
- `semantic_weight = 0`
- `qwen_weight = 0`
- `gigachat_weight = 1`
- `decision_mode = gigachat`

Measured:

- `gigachat_mean_ap = 0.8029`
- `ensemble_mean_ap = 0.8029`

Interpretation:

- this is the current best validated public configuration
- the repository now keeps the richer research stack, but defaults the best validated path to the strongest white-box branch

## Main Ablation Conclusion

The strongest empirical statement in this repository is:

`better features` did help, `more fusion` did not.

In other words:

- `GigaChat` white-box probing got stronger in `NeuroFlex v2`
- specialist routing and retrieval blending were analytically interesting
- but the final public benchmark improved only after bypassing the harmful meta decision layer

## Current Recommendation

Use `decision_mode=gigachat` for validated public performance.

Keep `NeuroFlex v2` meta mode as:

- an analysis scaffold
- a place for future external retrieval
- a staging area for stronger calibration or external verification
