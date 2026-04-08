from __future__ import annotations

import re
from itertools import product

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler


EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def numeric_features(df: pd.DataFrame) -> np.ndarray:
    rows = []
    for prompt, answer in zip(df["prompt"].fillna(""), df["model_answer"].fillna("")):
        prompt_l = prompt.lower()
        answer_l = answer.lower()
        nums_prompt = re.findall(r"\d+[\d\s,.:-]*", prompt_l)
        nums_answer = re.findall(r"\d+[\d\s,.:-]*", answer_l)
        years_prompt = re.findall(r"\b(1[5-9]\d{2}|20\d{2}|21\d{2})\b", prompt_l)
        years_answer = re.findall(r"\b(1[5-9]\d{2}|20\d{2}|21\d{2})\b", answer_l)
        rows.append(
            [
                len(prompt),
                len(answer),
                len(answer.split()),
                sum(ch.isdigit() for ch in prompt),
                sum(ch.isdigit() for ch in answer),
                len(nums_prompt),
                len(nums_answer),
                len(years_prompt),
                len(years_answer),
                int("сколько" in prompt_l),
                int("когда" in prompt_l),
                int("в каком году" in prompt_l),
                int("кто" in prompt_l),
                int("где" in prompt_l),
                int("не знаю" in answer_l),
                int("не могу" in answer_l),
                int("возможно" in answer_l),
                int("около" in answer_l),
                int(bool(nums_prompt) and not bool(nums_answer)),
                int(bool(years_prompt) and not bool(years_answer)),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def rule_features(df: pd.DataFrame) -> np.ndarray:
    rows = []
    for prompt, answer in zip(df["prompt"].fillna(""), df["model_answer"].fillna("")):
        prompt_l = prompt.lower().strip()
        answer_l = answer.lower().strip()
        nums_answer = re.findall(r"\d+", answer_l)
        years_answer = re.findall(r"\b(1[5-9]\d{2}|20\d{2}|21\d{2})\b", answer_l)
        title_hits = len(re.findall(r"\b[А-ЯA-Z][а-яa-z]+(?:\s+[А-ЯA-Z][а-яa-z]+){0,2}", answer))
        answer_words = answer.split()
        sent_count = sum(answer.count(ch) for ch in ".!?")
        q_year = int("в каком году" in prompt_l)
        q_when = int("когда" in prompt_l)
        q_how_many = int("сколько" in prompt_l)
        q_who = int("кто" in prompt_l)
        q_where = int("где" in prompt_l)
        q_what = int("что" in prompt_l or "за что" in prompt_l)
        rows.append(
            [
                len(answer_words),
                len(nums_answer),
                len(years_answer),
                title_hits,
                sent_count,
                q_year,
                q_when,
                q_how_many,
                q_who,
                q_where,
                q_what,
                int(q_year and len(years_answer) > 0),
                int(q_how_many and len(nums_answer) > 0),
                int(q_who and title_hits > 0),
                int((q_year or q_how_many) and len(answer_words) > 20),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def main() -> None:
    df = pd.read_csv("knowledge_bench_public.csv")
    labels = df["is_hallucination"].astype(int).to_numpy()
    texts = ("PROMPT: " + df["prompt"].fillna("") + " ANSWER: " + df["model_answer"].fillna("")).tolist()

    numeric_X = numeric_features(df)
    rule_X = np.hstack([rule_features(df), numeric_X]).astype(np.float32)
    qwen_X = np.load("artifacts/qwen_features_public.npz")["X_qwen"]
    gigachat_X = np.load("artifacts/gigachat_probe_features_public.npz")["X_gigachat"]

    embedder = SentenceTransformer(EMB_MODEL)
    prompt_emb = embedder.encode(df["prompt"].tolist(), batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    answer_emb = embedder.encode(df["model_answer"].tolist(), batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    cosine = (prompt_emb * answer_emb).sum(axis=1, keepdims=True)
    semantic_X = np.hstack([prompt_emb, answer_emb, answer_emb - prompt_emb, answer_emb * prompt_emb, cosine, numeric_X]).astype(
        np.float32
    )

    lexical_model = Pipeline(
        [
            (
                "vec",
                FeatureUnion(
                    [
                        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                min_df=2,
                                max_features=80_000,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
            ("clf", LogisticRegression(max_iter=4_000, class_weight="balanced", solver="liblinear", random_state=42)),
        ]
    )

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_cache = []
    expert_means = {name: [] for name in ["lex", "sem", "qwen", "giga", "rule"]}

    for fold, (train_idx, test_idx) in enumerate(splitter.split(df, labels), 1):
        lexical = clone(lexical_model)
        lexical.fit([texts[i] for i in train_idx], labels[train_idx])
        pred_lex = lexical.predict_proba([texts[i] for i in test_idx])[:, 1]

        def fit_predict(X: np.ndarray, max_iter: int = 3000) -> np.ndarray:
            scaler = StandardScaler()
            train_X = scaler.fit_transform(X[train_idx])
            test_X = scaler.transform(X[test_idx])
            clf = LogisticRegression(max_iter=max_iter, class_weight="balanced", solver="liblinear", random_state=42)
            clf.fit(train_X, labels[train_idx])
            return clf.predict_proba(test_X)[:, 1]

        pred_sem = fit_predict(semantic_X, max_iter=5000)
        pred_qwen = fit_predict(qwen_X)
        pred_giga = fit_predict(gigachat_X, max_iter=4000)
        pred_rule = fit_predict(rule_X)

        for name, pred in [
            ("lex", pred_lex),
            ("sem", pred_sem),
            ("qwen", pred_qwen),
            ("giga", pred_giga),
            ("rule", pred_rule),
        ]:
            expert_means[name].append(float(average_precision_score(labels[test_idx], pred)))

        fold_cache.append((test_idx, pred_lex, pred_sem, pred_qwen, pred_giga, pred_rule))
        print(
            "fold",
            fold,
            "lex",
            round(expert_means["lex"][-1], 4),
            "sem",
            round(expert_means["sem"][-1], 4),
            "qwen",
            round(expert_means["qwen"][-1], 4),
            "giga",
            round(expert_means["giga"][-1], 4),
            "rule",
            round(expert_means["rule"][-1], 4),
        )

    best = None
    grid = np.arange(0.0, 1.01, 0.1)
    for wl, ws, wq, wg, wr in product(grid, repeat=5):
        total = wl + ws + wq + wg + wr
        if abs(total - 1.0) > 1e-9:
            continue
        scores = []
        for test_idx, pred_lex, pred_sem, pred_qwen, pred_giga, pred_rule in fold_cache:
            pred = wl * pred_lex + ws * pred_sem + wq * pred_qwen + wg * pred_giga + wr * pred_rule
            scores.append(average_precision_score(labels[test_idx], pred))
        mean_score = float(np.mean(scores))
        if best is None or mean_score > best[0]:
            best = (mean_score, (wl, ws, wq, wg, wr), scores)

    for name, values in expert_means.items():
        print(f"{name}_mean", round(float(np.mean(values)), 4), [round(float(v), 4) for v in values])
    if best is not None:
        wl, ws, wq, wg, wr = best[1]
        print(
            "best_fusion_mean",
            round(float(best[0]), 4),
            "weights",
            {
                "lex": round(float(wl), 2),
                "sem": round(float(ws), 2),
                "qwen": round(float(wq), 2),
                "giga": round(float(wg), 2),
                "rule": round(float(wr), 2),
            },
            "folds",
            [round(float(v), 4) for v in best[2]],
        )


if __name__ == "__main__":
    main()
