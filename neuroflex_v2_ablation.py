from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from guardian_solution import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_GIGACHAT_MODEL_DIR,
    DEFAULT_QWEN_MODEL,
    DEFAULT_RANDOM_STATE,
    FACTOID_TYPES,
    QUESTION_TYPES,
    GuardianEnsemble,
    RetrievalVerifier,
    _blend_gray_zone,
    _build_lexical_pipeline,
    _build_meta_features,
    _build_prompt_risk_features,
    _build_semantic_matrix,
    _fit_head,
    _generate_hard_negatives,
    _normalize_texts,
    _predict_head,
    _question_types,
)


CACHE_PATH = Path("artifacts/neuroflex_v2_features_public.npz")
RESULTS_PATH = Path("artifacts/neuroflex_v2_ablation_results.json")


def _evidence_texts(df: pd.DataFrame) -> list[str]:
    comments = df["comment"] if "comment" in df.columns else pd.Series([""] * len(df))
    answers = _normalize_texts(df["correct_answer"])
    return [
        f"{answer}. {comment}" if not pd.isna(comment) and str(comment).strip() else answer
        for answer, comment in zip(answers, comments)
    ]


def prepare_cache(df: pd.DataFrame) -> dict[str, np.ndarray]:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if CACHE_PATH.exists():
        loaded = np.load(CACHE_PATH, allow_pickle=True)
        return {key: loaded[key] for key in loaded.files}

    prompts = _normalize_texts(df["prompt"])
    answers = _normalize_texts(df["model_answer"])
    correct_answers = _normalize_texts(df["correct_answer"])
    type_names = np.asarray(_question_types(prompts, correct_answers))

    embedder = SentenceTransformer(DEFAULT_EMBEDDING_MODEL)
    prompt_emb = embedder.encode(prompts, batch_size=64, show_progress_bar=False, normalize_embeddings=True).astype(np.float32)
    answer_emb = embedder.encode(answers, batch_size=64, show_progress_bar=False, normalize_embeddings=True).astype(np.float32)
    evidence_emb = embedder.encode(
        _evidence_texts(df),
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).astype(np.float32)
    semantic_X = _build_semantic_matrix(prompt_emb, answer_emb, prompts, answers).astype(np.float32)
    prompt_risk_X = _build_prompt_risk_features(prompt_emb, prompts, type_names.tolist()).astype(np.float32)

    detector = GuardianEnsemble(
        embedding_model_name=DEFAULT_EMBEDDING_MODEL,
        lexical_weight=0.1,
        semantic_weight=0.1,
        qwen_weight=0.3,
        qwen_model_name=DEFAULT_QWEN_MODEL,
        gigachat_weight=0.5,
        gigachat_model_dir=DEFAULT_GIGACHAT_MODEL_DIR,
    )
    qwen_X = detector._qwen_features(prompts, answers).astype(np.float32)
    gigachat_X = detector._gigachat_features(prompts, answers).astype(np.float32)

    payload = {
        "prompt_emb": prompt_emb,
        "answer_emb": answer_emb,
        "evidence_emb": evidence_emb,
        "semantic_X": semantic_X,
        "prompt_risk_X": prompt_risk_X,
        "qwen_X": qwen_X,
        "gigachat_X": gigachat_X,
        "type_names": type_names,
    }
    np.savez_compressed(CACHE_PATH, **payload)
    return payload


def fit_linear_oof(X: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray, y: np.ndarray, max_iter: int = 4000):
    head = _fit_head(X[train_idx], y[train_idx], max_iter=max_iter)
    train_pred = _predict_head(head, X[train_idx])
    test_pred = _predict_head(head, X[test_idx])
    return train_pred.astype(np.float32), test_pred.astype(np.float32)


def evaluate() -> dict[str, object]:
    df = pd.read_csv("knowledge_bench_public.csv")
    labels = df["is_hallucination"].astype(int).to_numpy()
    prompts = _normalize_texts(df["prompt"])
    answers = _normalize_texts(df["model_answer"])
    correct_answers = _normalize_texts(df["correct_answer"])
    texts = [f"PROMPT: {prompt} ANSWER: {answer}" for prompt, answer in zip(prompts, answers)]

    cache = prepare_cache(df)
    prompt_emb = cache["prompt_emb"]
    answer_emb = cache["answer_emb"]
    evidence_emb = cache["evidence_emb"]
    semantic_X = cache["semantic_X"]
    prompt_risk_X = cache["prompt_risk_X"]
    qwen_X = cache["qwen_X"]
    gigachat_X = cache["gigachat_X"]
    type_names = cache["type_names"].tolist()

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
    fold_cache: list[dict[str, object]] = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(semantic_X, labels), 1):
        lexical = clone(_build_lexical_pipeline())
        lexical.fit([texts[i] for i in train_idx], labels[train_idx])
        lexical_train = lexical.predict_proba([texts[i] for i in train_idx])[:, 1].astype(np.float32)
        lexical_test = lexical.predict_proba([texts[i] for i in test_idx])[:, 1].astype(np.float32)

        semantic_train, semantic_test = fit_linear_oof(semantic_X, train_idx, test_idx, labels, max_iter=5000)
        prompt_risk_train, prompt_risk_test = fit_linear_oof(prompt_risk_X, train_idx, test_idx, labels, max_iter=4000)
        qwen_train, qwen_test = fit_linear_oof(qwen_X, train_idx, test_idx, labels, max_iter=3000)
        gigachat_train, gigachat_test = fit_linear_oof(gigachat_X, train_idx, test_idx, labels, max_iter=4000)

        train_df = df.iloc[train_idx].reset_index(drop=True)
        train_types = [type_names[i] for i in train_idx]
        test_types = [type_names[i] for i in test_idx]
        train_negatives = _generate_hard_negatives(train_df)
        if len(train_negatives) > 0:
            embedder = SentenceTransformer(DEFAULT_EMBEDDING_MODEL)
            negative_answer_emb = embedder.encode(
                _normalize_texts(train_negatives["model_answer"]),
                batch_size=64,
                show_progress_bar=False,
                normalize_embeddings=True,
            ).astype(np.float32)
        else:
            negative_answer_emb = None

        verifier = RetrievalVerifier(top_k=5).fit(
            train_df,
            prompt_emb=prompt_emb[train_idx],
            answer_emb=answer_emb[train_idx],
            evidence_emb=evidence_emb[train_idx],
            type_names=train_types,
            negatives=train_negatives,
            negative_answer_emb=negative_answer_emb,
        )
        retrieval_train, _ = verifier.predict_proba(
            [prompts[i] for i in train_idx],
            [answers[i] for i in train_idx],
            train_types,
            prompt_emb[train_idx],
            answer_emb[train_idx],
        )
        retrieval_test, _ = verifier.predict_proba(
            [prompts[i] for i in test_idx],
            [answers[i] for i in test_idx],
            test_types,
            prompt_emb[test_idx],
            answer_emb[test_idx],
        )

        fold_cache.append(
            {
                "fold": fold,
                "train_idx": train_idx,
                "test_idx": test_idx,
                "train_types": train_types,
                "test_types": test_types,
                "train_prompts": [prompts[i] for i in train_idx],
                "test_prompts": [prompts[i] for i in test_idx],
                "train_answers": [answers[i] for i in train_idx],
                "test_answers": [answers[i] for i in test_idx],
                "lex_train": lexical_train,
                "lex_test": lexical_test,
                "sem_train": semantic_train,
                "sem_test": semantic_test,
                "prompt_train": prompt_risk_train,
                "prompt_test": prompt_risk_test,
                "qwen_train": qwen_train,
                "qwen_test": qwen_test,
                "giga_train": gigachat_train,
                "giga_test": gigachat_test,
                "retrieval_train": retrieval_train.astype(np.float32),
                "retrieval_test": retrieval_test.astype(np.float32),
            }
        )
        print(
            "fold",
            fold,
            "lex",
            round(float(average_precision_score(labels[test_idx], lexical_test)), 4),
            "sem",
            round(float(average_precision_score(labels[test_idx], semantic_test)), 4),
            "prompt",
            round(float(average_precision_score(labels[test_idx], prompt_risk_test)), 4),
            "qwen",
            round(float(average_precision_score(labels[test_idx], qwen_test)), 4),
            "giga",
            round(float(average_precision_score(labels[test_idx], gigachat_test)), 4),
            "retr",
            round(float(average_precision_score(labels[test_idx], retrieval_test)), 4),
        )

    weight_grid = np.arange(0.0, 1.01, 0.1)
    best_base: list[tuple[float, dict[str, float]]] = []
    for wl, ws, wq, wg in product(weight_grid, repeat=4):
        if abs((wl + ws + wq + wg) - 1.0) > 1e-9:
            continue
        scores = []
        for fold in fold_cache:
            base_test = wl * fold["lex_test"] + ws * fold["sem_test"] + wq * fold["qwen_test"] + wg * fold["giga_test"]
            scores.append(float(average_precision_score(labels[fold["test_idx"]], base_test)))
        best_base.append(
            (
                float(np.mean(scores)),
                {"lex": float(wl), "sem": float(ws), "qwen": float(wq), "giga": float(wg)},
            )
        )
    best_base.sort(key=lambda item: item[0], reverse=True)
    top_base = best_base[:8]

    results: list[dict[str, object]] = []
    retrieval_margins = [0.0, 0.04, 0.08, 0.12]
    global_alphas = [0.6, 0.7, 0.8, 0.9]
    type_head_strengths = [0.0, 0.2, 0.35, 0.5]
    factoid_only_modes = [True, False]

    for base_score, weights in top_base:
        for global_alpha, type_strength, margin, factoid_only in product(
            global_alphas,
            type_head_strengths,
            retrieval_margins,
            factoid_only_modes,
        ):
            fold_scores = []
            for fold in fold_cache:
                weighted_train = (
                    weights["lex"] * fold["lex_train"]
                    + weights["sem"] * fold["sem_train"]
                    + weights["qwen"] * fold["qwen_train"]
                    + weights["giga"] * fold["giga_train"]
                ).astype(np.float32)
                weighted_test = (
                    weights["lex"] * fold["lex_test"]
                    + weights["sem"] * fold["sem_test"]
                    + weights["qwen"] * fold["qwen_test"]
                    + weights["giga"] * fold["giga_test"]
                ).astype(np.float32)

                meta_train = _build_meta_features(
                    lexical=fold["lex_train"],
                    semantic=fold["sem_train"],
                    qwen=fold["qwen_train"],
                    gigachat=fold["giga_train"],
                    prompt_risk=fold["prompt_train"],
                    retrieval=fold["retrieval_train"],
                    prompts=fold["train_prompts"],
                    answers=fold["train_answers"],
                    type_names=fold["train_types"],
                    lexical_weight=weights["lex"],
                    semantic_weight=weights["sem"],
                    qwen_weight=weights["qwen"],
                    gigachat_weight=weights["giga"],
                )
                meta_test = _build_meta_features(
                    lexical=fold["lex_test"],
                    semantic=fold["sem_test"],
                    qwen=fold["qwen_test"],
                    gigachat=fold["giga_test"],
                    prompt_risk=fold["prompt_test"],
                    retrieval=fold["retrieval_test"],
                    prompts=fold["test_prompts"],
                    answers=fold["test_answers"],
                    type_names=fold["test_types"],
                    lexical_weight=weights["lex"],
                    semantic_weight=weights["sem"],
                    qwen_weight=weights["qwen"],
                    gigachat_weight=weights["giga"],
                )

                global_head = _fit_head(meta_train, labels[fold["train_idx"]])
                global_train = _predict_head(global_head, meta_train)
                global_test = _predict_head(global_head, meta_test)
                specialist_train = global_alpha * weighted_train + (1.0 - global_alpha) * global_train
                specialist_test = global_alpha * weighted_test + (1.0 - global_alpha) * global_test

                if type_strength > 0.0:
                    for type_name in QUESTION_TYPES:
                        train_sel = np.array(
                            [idx for idx, current_type in enumerate(fold["train_types"]) if current_type == type_name],
                            dtype=np.int32,
                        )
                        if len(train_sel) < 20 or len(np.unique(labels[fold["train_idx"]][train_sel])) < 2:
                            continue
                        test_sel = np.array(
                            [idx for idx, current_type in enumerate(fold["test_types"]) if current_type == type_name],
                            dtype=np.int32,
                        )
                        if len(test_sel) == 0:
                            continue
                        head = _fit_head(meta_train[train_sel], labels[fold["train_idx"]][train_sel], max_iter=2000)
                        type_train_pred = _predict_head(head, meta_train[train_sel])
                        type_test_pred = _predict_head(head, meta_test[test_sel])
                        specialist_train[train_sel] = (1.0 - type_strength) * specialist_train[train_sel] + type_strength * type_train_pred
                        specialist_test[test_sel] = (1.0 - type_strength) * specialist_test[test_sel] + type_strength * type_test_pred

                if margin > 0.0:
                    type_names_for_blend = fold["test_types"]
                    if factoid_only:
                        type_names_for_blend = [t if t in FACTOID_TYPES else "definition_open" for t in fold["test_types"]]
                    specialist_threshold = 0.5
                    final_test = _blend_gray_zone(
                        specialist_proba=specialist_test.astype(np.float32),
                        retrieval_proba=fold["retrieval_test"].astype(np.float32),
                        multisample_proba=None,
                        type_names=type_names_for_blend,
                        threshold=specialist_threshold,
                        margin=margin,
                    )
                else:
                    final_test = specialist_test.astype(np.float32)

                fold_scores.append(float(average_precision_score(labels[fold["test_idx"]], final_test)))

            results.append(
                {
                    "mean_ap": float(np.mean(fold_scores)),
                    "fold_ap": [float(v) for v in fold_scores],
                    "weights": weights,
                    "base_mean_ap": base_score,
                    "global_alpha": float(global_alpha),
                    "type_strength": float(type_strength),
                    "retrieval_margin": float(margin),
                    "factoid_only_retrieval": bool(factoid_only),
                }
            )

    results.sort(key=lambda item: item["mean_ap"], reverse=True)
    payload = {
        "top_base": [{"mean_ap": score, "weights": weights} for score, weights in top_base],
        "top_results": results[:20],
    }
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    results = evaluate()
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
