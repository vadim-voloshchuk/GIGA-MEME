# Guardian Of Truth Solution

Текущая версия больше не сводится к одному общему классификатору. Пайплайн теперь такой:

1. `Base experts`
- `lexical`: `TF-IDF` по `prompt + answer`
- `semantic`: эмбеддинги `prompt/answer` + числовые фичи
- `qwen`: uncertainty, prompt-state и structured hidden-state признаки из `Qwen3`
- `gigachat`: uncertainty, prompt-risk, HSIC/decoupling, layer trajectory и reasoning-subspace projection из `GigaChat`

2. `Type router`
- `year_date`
- `number`
- `person`
- `location`
- `definition_open`

3. `Type specialists`
- глобальная мета-голова
- отдельные головы по каждому типу вопроса
- обучение идёт не только на оригинальных строках, но и на `hard negatives`

4. `Gray-zone retrieval verifier`
- retrieval по train-bank из `prompt + correct_answer + comment`
- для серой зоны считает `exact/alias/span`, `year/number agreement`, token overlap и semantic entailment proxy
- сейчас применяется только к `year/date` и `number`, где retrieval реально полезен

5. `Optional multisample uncertainty`
- для borderline-примеров можно включить sampling-based uncertainty
- по умолчанию выключено, потому что сильно бьёт по latency

## Что именно добавлено

- `prompt-only risk head`
- `type-specialists` вместо одного общего мета-классификатора
- `hard negatives` из `correct_answer`
- `HSIC`-признаки для decoupling `prompt -> answer`
- `reasoning-subspace projection` через `SVD` от `lm_head`
- `layer trajectory / entropy drop / semantic drift`
- `gray-zone retrieval verifier`

Это не буквальная реплика всех академических статей, а production-приближённая реализация, вдохновлённая ими:

- semantic entropy: https://www.nature.com/articles/s41586-024-07421-0
- SelfCheckGPT: https://arxiv.org/abs/2303.08896
- P(True): https://arxiv.org/abs/2207.05221
- prompt-side hallucination risk: https://arxiv.org/abs/2407.03282
- HIDE: https://arxiv.org/abs/2506.17748
- HARP: https://arxiv.org/abs/2509.11536

## Запуск

Полная кросс-валидация:

```bash
python guardian_solution.py crossval \
  --data knowledge_bench_public.csv \
  --lexical-weight 0.1 \
  --semantic-weight 0.1 \
  --qwen-weight 0.3 \
  --gigachat-weight 0.5 \
  --gray-zone-margin 0.12 \
  --retrieval-top-k 5 \
  --multisample-samples 0
```

Лучший проверенный публичный режим сейчас:

```bash
python guardian_solution.py crossval \
  --data knowledge_bench_public.csv \
  --lexical-weight 0 \
  --semantic-weight 0 \
  --qwen-weight 0 \
  --gigachat-weight 1 \
  --decision-mode gigachat
```

Этот режим дал:

- `gigachat_mean_ap = 0.8029`
- `ensemble_mean_ap = 0.8029`

Обучение:

```bash
python guardian_solution.py train \
  --data knowledge_bench_public.csv \
  --model-dir artifacts_neuroflex_v2 \
  --lexical-weight 0.1 \
  --semantic-weight 0.1 \
  --qwen-weight 0.3 \
  --gigachat-weight 0.5 \
  --gray-zone-margin 0.12 \
  --retrieval-top-k 5 \
  --multisample-samples 0
```

Обучение лучшего режима:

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

Скоринг:

```bash
python guardian_solution.py score \
  --model-dir artifacts_neuroflex_v2 \
  --input knowledge_bench_public.csv \
  --output scored_neuroflex_v2.csv
```

Скоринг лучшего режима:

```bash
python guardian_solution.py score \
  --model-dir artifacts_gigachat_only_v2 \
  --input knowledge_bench_public.csv \
  --output scored_gigachat_only_v2.csv
```

Если во входе вместо `model_answer` используется колонка `answer`, скрипт тоже это поддерживает.
