from __future__ import annotations

import re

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


def base_numeric_features(df: pd.DataFrame) -> np.ndarray:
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


def neuroflex_rule_features(df: pd.DataFrame) -> np.ndarray:
    rows = []
    for prompt, answer in zip(df["prompt"].fillna(""), df["model_answer"].fillna("")):
        prompt_l = prompt.lower().strip()
        answer_l = answer.lower().strip()
        nums_answer = re.findall(r"\d+", answer_l)
        years_answer = re.findall(r"\b(1[5-9]\d{2}|20\d{2}|21\d{2})\b", answer_l)
        title_hits = len(re.findall(r"\b[А-ЯA-Z][а-яa-z]+(?:\s+[А-ЯA-Z][а-яa-z]+){0,2}", answer))
        comma_count = answer.count(",")
        sent_count = sum(answer.count(ch) for ch in ".!?")
        starts_cap = int(bool(answer[:1]) and answer[:1].isupper())
        has_paren = int("(" in answer or ")" in answer)
        has_dash = int("—" in answer or "-" in answer)
        has_colon = int(":" in answer)
        has_quotes = int("«" in answer or '"' in answer)
        answer_words = answer.split()
        first_chunk_words = len(re.split(r"[,.!?;:]", answer)[0].split()) if answer else 0
        q_year = int("в каком году" in prompt_l)
        q_when = int("когда" in prompt_l)
        q_how_many = int("сколько" in prompt_l)
        q_who = int("кто" in prompt_l)
        q_where = int("где" in prompt_l)
        q_what = int("что" in prompt_l or "за что" in prompt_l)
        rows.append(
            [
                len(answer_words),
                first_chunk_words,
                comma_count,
                sent_count,
                len(nums_answer),
                len(years_answer),
                title_hits,
                starts_cap,
                has_paren,
                has_dash,
                has_colon,
                has_quotes,
                q_year,
                q_when,
                q_how_many,
                q_who,
                q_where,
                q_what,
                int(q_year and len(years_answer) > 0),
                int(q_year and len(answer_words) <= 6),
                int(q_how_many and len(nums_answer) > 0),
                int(q_how_many and len(answer_words) <= 8),
                int(q_who and title_hits > 0),
                int(q_who and len(answer_words) <= 8),
                int(q_where and len(answer_words) <= 10),
                int((q_year or q_how_many) and len(answer_words) > 20),
                int((q_year or q_how_many) and sent_count > 1),
                int(q_who and len(nums_answer) > 0),
                int(q_where and len(nums_answer) > 0),
                int(q_what and len(answer_words) > 25),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def main() -> None:
    df = pd.read_csv("knowledge_bench_public.csv")
    labels = df["is_hallucination"].astype(int).to_numpy()
    texts = ("PROMPT: " + df["prompt"].fillna("") + " ANSWER: " + df["model_answer"].fillna("")).tolist()

    rule_X = neuroflex_rule_features(df)
    numeric_X = base_numeric_features(df)
    qwen_X = np.load("artifacts/qwen_features_public.npz")["X_qwen"]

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
    rule_scores = []
    semantic_scores = []
    qwen_scores = []
    meta_scores = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(df, labels), 1):
        lexical = clone(lexical_model)
        lexical.fit([texts[i] for i in train_idx], labels[train_idx])
        lexical_train = lexical.predict_proba([texts[i] for i in train_idx])[:, 1]
        lexical_test = lexical.predict_proba([texts[i] for i in test_idx])[:, 1]

        semantic_scaler = StandardScaler()
        train_semantic = semantic_scaler.fit_transform(semantic_X[train_idx])
        test_semantic = semantic_scaler.transform(semantic_X[test_idx])
        semantic_clf = LogisticRegression(max_iter=5_000, class_weight="balanced", solver="liblinear", random_state=42)
        semantic_clf.fit(train_semantic, labels[train_idx])
        semantic_train = semantic_clf.predict_proba(train_semantic)[:, 1]
        semantic_test = semantic_clf.predict_proba(test_semantic)[:, 1]

        qwen_scaler = StandardScaler()
        train_qwen = qwen_scaler.fit_transform(qwen_X[train_idx])
        test_qwen = qwen_scaler.transform(qwen_X[test_idx])
        qwen_clf = LogisticRegression(max_iter=3_000, class_weight="balanced", solver="liblinear", random_state=42)
        qwen_clf.fit(train_qwen, labels[train_idx])
        qwen_train = qwen_clf.predict_proba(train_qwen)[:, 1]
        qwen_test = qwen_clf.predict_proba(test_qwen)[:, 1]

        rule_scaler = StandardScaler()
        train_rule = rule_scaler.fit_transform(np.hstack([rule_X[train_idx], numeric_X[train_idx]]))
        test_rule = rule_scaler.transform(np.hstack([rule_X[test_idx], numeric_X[test_idx]]))
        rule_clf = LogisticRegression(max_iter=3_000, class_weight="balanced", solver="liblinear", random_state=42)
        rule_clf.fit(train_rule, labels[train_idx])
        rule_train = rule_clf.predict_proba(train_rule)[:, 1]
        rule_test = rule_clf.predict_proba(test_rule)[:, 1]

        meta_train = np.column_stack([lexical_train, semantic_train, qwen_train, rule_train])
        meta_test = np.column_stack([lexical_test, semantic_test, qwen_test, rule_test])
        meta_clf = LogisticRegression(max_iter=2_000, class_weight="balanced", solver="liblinear", random_state=42)
        meta_clf.fit(meta_train, labels[train_idx])
        meta_pred = meta_clf.predict_proba(meta_test)[:, 1]

        rule_scores.append(float(average_precision_score(labels[test_idx], rule_test)))
        semantic_scores.append(float(average_precision_score(labels[test_idx], semantic_test)))
        qwen_scores.append(float(average_precision_score(labels[test_idx], qwen_test)))
        meta_scores.append(float(average_precision_score(labels[test_idx], meta_pred)))
        print(
            "fold",
            fold,
            "rule",
            round(rule_scores[-1], 4),
            "meta",
            round(meta_scores[-1], 4),
        )

    print("rule_mean", round(float(np.mean(rule_scores)), 4), [round(float(v), 4) for v in rule_scores])
    print("semantic_mean", round(float(np.mean(semantic_scores)), 4), [round(float(v), 4) for v in semantic_scores])
    print("qwen_mean", round(float(np.mean(qwen_scores)), 4), [round(float(v), 4) for v in qwen_scores])
    print("meta_mean", round(float(np.mean(meta_scores)), 4), [round(float(v), 4) for v in meta_scores])


if __name__ == "__main__":
    main()
