# NeuroFlex v2 Pipeline

## Что это такое

`NeuroFlex v2` это не один классификатор и не просто среднее нескольких скорингов. Это каскадный пайплайн для детекции галлюцинаций в коротком factual QA, где каждый слой делает свою работу:

1. базовые эксперты дают независимые сигналы
2. роутер определяет тип вопроса
3. specialist-head подбирает более узкое decision boundary
4. retrieval verifier добивает только серую зону
5. optional multisample uncertainty добавляет ещё один сигнал на borderline-примерах

Идея пайплайна: не пытаться одной моделью одинаково хорошо решать `год`, `число`, `кто`, `где` и открытые формулировки. Для factual QA это обычно проигрышный подход.

## Данные

Ожидаемый train CSV:

- `prompt`
- `model_answer`
- `is_hallucination`
- `correct_answer`
- `comment` опционально

Ожидаемый score CSV:

- `prompt`
- `model_answer` или `answer`

На публичном наборе:

- `1044` строк
- `478` не галлюцинаций
- `566` галлюцинаций

Содержательно датасет смешанный, но в нём много коротких factual кейсов, где answer-type критичен.

## Высокоуровневая схема

```text
prompt + model_answer
    ->
Base Experts
    ->
Type Router
    ->
Specialist Meta Heads
    ->
Gray-Zone Retrieval Verifier
    ->
Optional Multisample Uncertainty
    ->
Final hallucination probability
```

## Stage 1. Base Experts

### 1. Lexical expert

Вход:

- `PROMPT: ... ANSWER: ...`

Модель:

- `TfidfVectorizer` по словам `1-2 gram`
- `TfidfVectorizer` по `char_wb 3-5 gram`
- `LogisticRegression`

Зачем нужен:

- хорошо ловит стилевые паттерны
- хорошо ловит поверхностные factual mismatch
- дешёвый и стабильный baseline

Слабое место:

- легко переобучается на стиль
- хуже переносится на open-ended случаи без явной лексической границы

### 2. Semantic expert

Модель эмбеддингов:

- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

Признаки:

- эмбеддинг `prompt`
- эмбеддинг `answer`
- разность `answer - prompt`
- поэлементное произведение `answer * prompt`
- cosine similarity
- базовые числовые/текстовые признаки

Зачем нужен:

- лучше lexical на paraphrase-случаях
- даёт устойчивый смысловой сигнал

Слабое место:

- без white-box сигналов не всегда видит confident confabulation

### 3. Prompt-risk head

Это отдельный эксперт, который смотрит на риск ещё до проверки финального ответа.

Признаки:

- эмбеддинг `prompt`
- длина вопроса
- количество чисел и годов
- флаги `когда`, `сколько`, `кто`, `где`, `что`, `какой`
- one-hot типа вопроса

Зачем нужен:

- некоторые типы запросов сами по себе более рискованные для генератора
- особенно полезен как независимый эксперт в смеси

### 4. Qwen expert

Модель:

- `Qwen/Qwen3-4B-Instruct-2507`

Сигналы:

- mean/min/max/std token logprob по answer-токенам
- entropy ответа
- `top1` confidence
- prompt-side entropy
- prompt-side top1
- structured hidden-state признаки по нескольким слоям
- cosine/HSIC между prompt-state и answer-state
- layer trajectory по hidden means

Зачем нужен:

- даёт white-box confidence сигнал из другой архитектуры
- полезен как внешний эксперт, независимый от `GigaChat`

### 5. GigaChat expert

Модель:

- `ai-sage/GigaChat3-10B-A1.8B-bf16`

Сигналы:

- uncertainty по токенам ответа
- prompt entropy и prompt confidence
- logit-lens entropy по `PROBE_LAYERS`
- нормы prompt/answer states
- cosine между prompt-state и answer-state
- `HSIC/decoupling` между prompt и answer скрытыми состояниями
- `reasoning-subspace projection`
- `semantic-subspace projection`
- `entropy drop`
- `layer trajectory`

Зачем нужен:

- это сейчас самый сильный white-box эксперт в стеке
- особенно полезен на factual кейсах, где модель звучит уверенно, но внутренняя репрезентация уже расходится

## Stage 2. Type Router

Роутер делит вопросы на пять классов:

- `year_date`
- `number`
- `person`
- `location`
- `definition_open`

Роутинг rule-based, без отдельной нейросети.

Что смотрит роутер:

- ключевые слова в `prompt`
- наличие годов/чисел
- формулировки типа `в каком году`, `сколько`, `кто`, `где`
- ответ-подсказку при train-time

Почему это важно:

- `2020 -> 2021` это не та же ошибка, что `Москва -> Петербург`
- `person` и `location` требуют больше entity-level discrimination
- `definition_open` хуже решается retrieval-only подходом

## Stage 3. Specialist Heads

После base experts строится мета-признаковое пространство:

- прогноз `lexical`
- прогноз `semantic`
- прогноз `qwen`
- прогноз `gigachat`
- прогноз `prompt_risk`
- прогноз `retrieval`
- weighted base score
- variance / range между экспертами
- абсолютные расхождения между экспертами
- базовые текстовые признаки
- one-hot типа вопроса

Дальше обучаются:

- одна глобальная `meta-head`
- отдельные `type-head` для каждого question type

На инференсе:

- сначала считается глобальная голова
- потом, если для текущего типа есть specialist-head, он подменяет глобальный скор
- но не жёстко: итоговый `specialist score` смешивается с `weighted base score`

Зачем смешивание, а не полная подмена:

- specialist на маленьком подмножестве легче переобучить
- weighted base даёт стабилизирующий prior

## Stage 4. Hard Negatives

`hard negatives` синтезируются автоматически из `correct_answer`.

Какие мутации используются:

- `2020 -> 2021`
- сильный numeric drift, например `1318 -> 356`-подобные сдвиги
- подмена на другой `correct_answer` того же типа
- `правильный факт + длинная вода`
- подмешивание альтернативной версии факта

Зачем это нужно:

- учить модель на тонкой factual boundary
- уменьшить переобучение на стилевые артефакты
- научить specialists и retrieval-head отличать почти правильный, но всё же ложный ответ

Важно:

`hard negatives` не используются как финальный prediction target отдельно. Они используются как дополнительный обучающий материал для внутренних голов.

## Stage 5. Retrieval Verifier

Retrieval verifier работает не как полноценный внешний RAG по интернету, а как внутренний verifier по train-bank.

### Что лежит в retrieval bank

Для каждого train примера хранится:

- `prompt`
- `correct_answer`
- `correct_answer + comment`, если `comment` есть
- эмбеддинг prompt
- эмбеддинг evidence
- тип вопроса

### Как работает retrieval

1. берём эмбеддинг текущего `prompt`
2. ищем top-k ближайших prompt из train-bank
3. сравниваем текущий `model_answer` с retrieved evidence
4. строим retrieval-признаки
5. отдельная `LogisticRegression` выдаёт `retrieval hallucination score`

### Какие признаки считает verifier

- similarity к лучшему retrieved prompt
- mean similarity по top-k
- similarity answer к evidence
- mean evidence similarity
- `exact match`
- `substring/span match`
- `alias-like set equality`
- token jaccard overlap
- same-type ratio
- `year exact agreement`
- `year mismatch`
- `number exact agreement`
- minimum relative numeric distance

### Почему verifier включается только в серой зоне

Потому что retrieval полезен не всегда:

- на `year_date` и `number` он часто очень силён
- на `definition_open` он может шуметь
- если base experts уже уверены, verifier только вносит лишний риск

Поэтому текущая логика такая:

- verifier влияет только на `factoid`-типы
- verifier влияет только если `specialist score` близко к порогу
- verifier влияет только если сам retrieval-score не выглядит нейтральным

Это сознательно консервативный режим.

## Stage 6. Gray-Zone Blend

`Gray zone` это полоса вокруг текущего `threshold`.

Параметр:

- `gray_zone_margin`, сейчас дефолт `0.12`

Логика:

- если пример далеко от порога, доверяем specialist-head
- если пример рядом с порогом и тип factual, разрешаем verifier подвинуть скор
- если включён multisample, он тоже подмешивается только тут

Итог:

- сильные confident кейсы не трогаются
- только сомнительные factual кейсы проходят дополнительную проверку

## Stage 7. Optional Multisample Uncertainty

Это самый дорогой слой, поэтому он выключен по умолчанию.

Что делает:

1. для borderline-примера несколько раз сэмплирует краткий ответ
2. сравнивает семантическую согласованность семплов между собой
3. сравнивает семплы с исходным `model_answer`
4. считает agreement по `year` или `number`, если тип factual
5. из этого строит дополнительный uncertainty score

Какие идеи за этим стоят:

- semantic entropy
- self-consistency
- P(True)-подобный confidence check

Почему не включён всегда:

- дорого по времени
- на полном датасете бессмысленно гонять на всех примерах
- на практике его стоит запускать только на `borderline` и лучше ещё кэшировать

## Обучение

### Что происходит в `train`

1. нормализация текстов
2. определение type labels
3. обучение `lexical`
4. построение semantic features и обучение `semantic`
5. построение `prompt-risk`
6. если включён `Qwen`, извлечение `Qwen` features и обучение `qwen-head`
7. если включён `GigaChat`, извлечение `GigaChat` features и обучение `gigachat-head`
8. построение retrieval bank и обучение `retrieval verifier`
9. генерация meta-features
10. обучение `global meta-head`
11. обучение `type-specialists`
12. подбор `threshold` по лучшему `F1`

### Что сериализуется

В `guardian_model.joblib` сохраняется:

- base experts
- скейлеры
- specialist-heads
- retrieval verifier
- ensemble weights
- threshold
- параметры серой зоны
- параметры multisample

## Инференс

### Что происходит в `score`

1. считаются base experts
2. определяется `question_type`
3. строятся meta-features
4. specialist-head выдаёт основной score
5. если пример в серой зоне, factual и retrieval уверен, score корректируется
6. если включён multisample и пример borderline, добавляется uncertainty signal
7. итог сравнивается с `threshold`

### Что выходит

В выходной CSV добавляются:

- `question_type`
- `is_hallucination_proba`
- `is_hallucination`

## CLI параметры

Основные:

- `--embedding-model`
- `--qwen-model`
- `--gigachat-model-dir`
- `--lexical-weight`
- `--semantic-weight`
- `--qwen-weight`
- `--gigachat-weight`
- `--gray-zone-margin`
- `--retrieval-top-k`
- `--multisample-samples`
- `--multisample-temperature`

Рабочий сильный режим сейчас такой:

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

## Почему это сильнее старого бейзлайна

Старый подход в духе одного общего probe-классификатора теряет много информации:

- не различает answer types
- не умеет аккуратно работать с серой зоной
- не использует retrieval как verifier
- не использует hard negatives
- не отделяет prompt-risk от answer-risk

Новый стек исправляет именно это:

- type-aware decision boundary
- factual verifier только там, где он действительно нужен
- white-box признаки из двух разных LLM
- synthetic negatives на тонкой factual границе

## Ограничения

### 1. Retrieval пока внутренний

Сейчас verifier смотрит только в train-bank. Это полезно, но это не полноценный open-world fact-checking.

Чтобы ещё сильнее поднять скор, следующий логичный шаг:

- Wikipedia / search retrieval
- alias normalization
- отдельный factual NLI-слой

### 2. Multisample пока без кэша

Функционально слой есть, но production-эффективным он станет только после:

- feature cache
- sampled answer cache
- батчинга генерации

### 3. Rule-based router ограничен

Он уже полезен, но его можно усилить:

- маленьким type-classifier поверх prompt embeddings
- явным `entity-vs-definition` classifier

### 4. Retrieval не должен доминировать open-text

Сейчас это специально зажато. И это правильно. Если дать retrieval слишком много власти на `definition_open`, он начнёт деградировать.

## Что ещё делать дальше

Если цель добивать скор дальше, следующий разумный порядок работ такой:

1. кеширование `Qwen/GigaChat` features
2. отдельный `type classifier` вместо полностью rule-based router
3. внешний retrieval по Wikipedia / web-corpus
4. alias normalization для `person/location`
5. батчевый multisample uncertainty
6. отдельный `entity verifier`
7. честный `OOF` stacking с calibration

## Связанные идеи и статьи

- semantic entropy: https://www.nature.com/articles/s41586-024-07421-0
- SelfCheckGPT: https://arxiv.org/abs/2303.08896
- P(True): https://arxiv.org/abs/2207.05221
- prompt-side hallucination risk: https://arxiv.org/abs/2407.03282
- HIDE: https://arxiv.org/abs/2506.17748
- HARP: https://arxiv.org/abs/2509.11536

## Где это в коде

Основные блоки:

- `RetrievalVerifier` в `guardian_solution.py`
- `_generate_hard_negatives`
- `_build_meta_features`
- `_blend_gray_zone`
- `GuardianEnsemble`
- `_multisample_uncertainty`
- `_fit_specialists`
- `_predict_specialists`
- `cross_validate`

Если смотреть код снизу вверх, логика лучше читается в таком порядке:

1. `cross_validate`
2. `GuardianEnsemble.fit`
3. `GuardianEnsemble.predict_proba`
4. `RetrievalVerifier`
5. генерация hard negatives
6. extraction white-box features
