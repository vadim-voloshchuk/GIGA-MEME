# Method

## Problem Setting

The repository targets factual hallucination detection for short-form question answering. Each sample contains:

- `prompt`
- `model_answer`
- binary label `is_hallucination`
- optional factual reference `correct_answer`
- optional note `comment`

The practical goal is to detect whether the answer is likely factually wrong before it reaches the end user.

## Core Design Principle

The project treats hallucination detection as a structured inference problem rather than a single classifier problem.

The method decomposes the signal into:

- lexical agreement
- semantic compatibility
- white-box uncertainty
- hidden-state dynamics
- prompt-side risk
- factual verification cues

## Detector Families

### Lexical

`TF-IDF(word 1-2 gram + char 3-5 gram) -> LogisticRegression`

This branch is cheap, stable, and useful as a shallow anchor. It is intentionally retained even after adding stronger white-box models because it captures stylistic and surface-level mismatches efficiently.

### Semantic

`SentenceTransformer(prompt, answer)` features include:

- prompt embedding
- answer embedding
- embedding difference
- elementwise product
- cosine similarity
- numeric and structural cues

This branch is stronger than pure lexical matching on paraphrastic cases but still weaker than white-box probing on confident factual errors.

### White-box Qwen

The `Qwen3` branch extracts:

- token log-probability summary
- entropy statistics
- prompt-side uncertainty
- hidden-state norms
- prompt-answer cosine and HSIC-like dependence
- layer trajectory features

### White-box GigaChat

The `GigaChat` branch is the strongest validated expert in this repository. It extracts:

- answer token uncertainty
- prompt-only uncertainty
- logit-lens entropy across probe layers
- prompt and answer state norms
- prompt-answer drift
- HSIC-like prompt-answer decoupling
- reasoning-subspace and semantic-subspace projections
- entropy drop across layers
- trajectory statistics

## Type-aware Layer

The extended `NeuroFlex v2` line introduces question routing:

- `year_date`
- `number`
- `person`
- `location`
- `definition_open`

This layer exists because factual errors are not homogeneous. A one-year shift, a wrong entity name, and a verbose but false definition produce different decision boundaries.

## Retrieval Verifier

The retrieval verifier is not an internet-facing RAG module. It is an internal verifier built from the train split:

- prompt embedding bank
- evidence bank from `correct_answer` and `comment`
- type-aware similarity features
- exact, alias-like, span, year, and numeric agreement features

In the current benchmark this module is analytically useful, but the final best public score still comes from bypassing the full meta stack and selecting the direct `GigaChat` expert.

## Hard Negatives

Synthetic negatives are constructed from `correct_answer` to sharpen factual boundaries:

- year shifts
- numeric distortions
- answer swaps inside the same type
- short correct fact plus irrelevant continuation

The goal is to reduce style overfitting and expose narrow factual failure modes during training.

## Decision Modes

The repository now supports three operational regimes:

- `meta`
- `weighted_base`
- `gigachat`

The best public preview result is currently obtained with:

- `decision_mode = gigachat`
- `gigachat_weight = 1.0`

This is an important research conclusion: the richer meta stack is useful for analysis, but the strongest final predictor is still the single strongest white-box expert.
