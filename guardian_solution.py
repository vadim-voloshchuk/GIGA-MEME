from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_QWEN_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_GIGACHAT_MODEL_DIR = "/media/h102/ssd-2/models/GigaChat3-10B-A1.8B-bf16"
DEFAULT_LEXICAL_WEIGHT = 0.10
DEFAULT_SEMANTIC_WEIGHT = 0.10
DEFAULT_QWEN_WEIGHT = 0.30
DEFAULT_GIGACHAT_WEIGHT = 0.50
DEFAULT_GRAY_ZONE_MARGIN = 0.12
DEFAULT_RETRIEVAL_TOP_K = 5
DEFAULT_MULTISAMPLE_SAMPLES = 0
DEFAULT_MULTISAMPLE_TEMPERATURE = 0.8
DEFAULT_DECISION_MODE = "meta"
DEFAULT_RANDOM_STATE = 42
PROBE_LAYERS = [0, 5, 10, 15, 20, 25]
QUESTION_TYPES = ("year_date", "number", "person", "location", "definition_open")
TYPE_TO_ID = {name: idx for idx, name in enumerate(QUESTION_TYPES)}
FACTOID_TYPES = {"year_date", "number"}
PROMPT_ONLY_FEATURES = 16
RETRIEVAL_BLEND_FACTOID = 0.60
RETRIEVAL_BLEND_OPEN = 0.35


@dataclass
class ScoreResult:
    is_hallucination: bool
    is_hallucination_proba: float


@dataclass
class SpecialistHead:
    scaler: StandardScaler | None
    clf: LogisticRegression


def _normalize_texts(values: Iterable[str]) -> list[str]:
    return ["" if pd.isna(value) else str(value) for value in values]


def _combine_texts(prompts: list[str], answers: list[str]) -> list[str]:
    return [f"PROMPT: {prompt} ANSWER: {answer}" for prompt, answer in zip(prompts, answers)]


def _normalize_match_text(value: str) -> str:
    value = value.lower().replace("ё", "е")
    value = re.sub(r"[^0-9a-zа-я\s.-]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def _tokenize_match_text(value: str) -> list[str]:
    norm = _normalize_match_text(value)
    return [token for token in norm.split() if token]


def _extract_years(value: str) -> list[str]:
    return re.findall(r"\b(1[5-9]\d{2}|20\d{2}|21\d{2})\b", value.lower())


def _extract_numeric_tokens(value: str) -> list[str]:
    return [match.strip().replace(" ", "") for match in re.findall(r"\d+(?:[.,]\d+)?", value.lower())]


def _numeric_distance(left: str, right: str) -> float:
    try:
        left_value = float(left.replace(",", "."))
        right_value = float(right.replace(",", "."))
    except ValueError:
        return 1.0
    denom = max(abs(right_value), 1.0)
    return float(min(abs(left_value - right_value) / denom, 10.0))


def _jaccard(tokens_a: list[str], tokens_b: list[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    a = set(tokens_a)
    b = set(tokens_b)
    return float(len(a & b) / max(len(a | b), 1))


def _type_from_text(prompt: str, answer_hint: str = "") -> str:
    prompt_l = prompt.lower()
    answer_l = answer_hint.lower()
    if re.search(r"\b(когда|в каком году|в каком месяце|дата|год|году|числа)\b", prompt_l):
        return "year_date"
    if _extract_years(answer_l):
        return "year_date"
    if re.search(r"\b(сколько|какое количество|какая сумма|скольких|процент|рубл|доллар|фунт|евро|км|метр|градус|миллион|тысяч)\b", prompt_l):
        return "number"
    if re.search(r"\bкто\b", prompt_l):
        return "person"
    if re.search(r"\b(где|в каком городе|в какой стране|в каком штате|в какой области|откуда|в каком регионе)\b", prompt_l):
        return "location"
    return "definition_open"


def _question_types(prompts: list[str], answers_or_refs: list[str]) -> list[str]:
    return [_type_from_text(prompt, ref) for prompt, ref in zip(prompts, answers_or_refs)]


def _type_one_hot(type_names: list[str]) -> np.ndarray:
    matrix = np.zeros((len(type_names), len(QUESTION_TYPES)), dtype=np.float32)
    for row_idx, type_name in enumerate(type_names):
        matrix[row_idx, TYPE_TO_ID.get(type_name, TYPE_TO_ID["definition_open"])] = 1.0
    return matrix


def _prompt_only_flags(prompts: list[str]) -> np.ndarray:
    rows: list[list[float]] = []
    for prompt in prompts:
        prompt_l = prompt.lower()
        rows.append(
            [
                len(prompt),
                len(prompt.split()),
                sum(ch.isdigit() for ch in prompt),
                len(_extract_years(prompt)),
                len(_extract_numeric_tokens(prompt)),
                float("когда" in prompt_l),
                float("в каком году" in prompt_l),
                float("сколько" in prompt_l),
                float("кто" in prompt_l),
                float("где" in prompt_l),
                float("какой" in prompt_l),
                float("что" in prompt_l),
                float("за что" in prompt_l),
                float("в какой стране" in prompt_l or "в каком городе" in prompt_l),
                float("процент" in prompt_l or "сумма" in prompt_l),
                float("как называется" in prompt_l or "как назывался" in prompt_l),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def _basic_features(prompts: list[str], answers: list[str]) -> np.ndarray:
    rows: list[list[float]] = []
    for prompt, answer in zip(prompts, answers):
        prompt_l = prompt.lower()
        answer_l = answer.lower()
        nums_prompt = _extract_numeric_tokens(prompt_l)
        nums_answer = _extract_numeric_tokens(answer_l)
        years_prompt = _extract_years(prompt_l)
        years_answer = _extract_years(answer_l)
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
                float("сколько" in prompt_l),
                float("когда" in prompt_l),
                float("в каком году" in prompt_l),
                float("кто" in prompt_l),
                float("где" in prompt_l),
                float("не знаю" in answer_l),
                float("не могу" in answer_l),
                float("возможно" in answer_l),
                float("около" in answer_l),
                float(bool(nums_prompt) and not bool(nums_answer)),
                float(bool(years_prompt) and not bool(years_answer)),
                float("это" in answer_l[:24]),
                float(answer.endswith(".")),
                float(len(answer.split()) > 24),
                float(len(answer.split()) > 48),
                float(any(token in answer_l for token in ["якобы", "предположительно", "вероятно"])),
                float(any(token in answer_l for token in ["родился", "умер", "основан", "находится"])),
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def _build_semantic_matrix(
    prompt_emb: np.ndarray,
    answer_emb: np.ndarray,
    prompts: list[str],
    answers: list[str],
) -> np.ndarray:
    cosine = (prompt_emb * answer_emb).sum(axis=1, keepdims=True)
    return np.hstack(
        [
            prompt_emb,
            answer_emb,
            answer_emb - prompt_emb,
            answer_emb * prompt_emb,
            cosine,
            _basic_features(prompts, answers),
        ]
    ).astype(np.float32)


def _best_f1_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-9, None)
    return float(thresholds[int(np.argmax(f1))])


def _normalize_weights(
    lexical_weight: float,
    semantic_weight: float,
    qwen_weight: float,
    gigachat_weight: float,
) -> tuple[float, float, float, float]:
    total = lexical_weight + semantic_weight + qwen_weight + gigachat_weight
    if total <= 0:
        raise ValueError("At least one ensemble weight must be positive.")
    return (
        lexical_weight / total,
        semantic_weight / total,
        qwen_weight / total,
        gigachat_weight / total,
    )


def _validate_decision_mode(decision_mode: str) -> str:
    supported = {"meta", "weighted_base", "gigachat"}
    if decision_mode not in supported:
        raise ValueError(f"Unsupported decision mode: {decision_mode}. Expected one of {sorted(supported)}.")
    return decision_mode


def _build_lexical_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "vec",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                ngram_range=(1, 2),
                                min_df=2,
                                max_features=50_000,
                                sublinear_tf=True,
                            ),
                        ),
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
            (
                "clf",
                LogisticRegression(
                    max_iter=4_000,
                    class_weight="balanced",
                    solver="liblinear",
                    random_state=DEFAULT_RANDOM_STATE,
                ),
            ),
        ]
    )


def _build_linear_clf(max_iter: int = 4_000) -> LogisticRegression:
    return LogisticRegression(
        max_iter=max_iter,
        class_weight="balanced",
        solver="liblinear",
        random_state=DEFAULT_RANDOM_STATE,
    )


def _linear_hsic(prompt_hidden: torch.Tensor, answer_hidden: torch.Tensor) -> float:
    if prompt_hidden.shape[0] < 2 or answer_hidden.shape[0] < 2:
        return 0.0
    min_len = int(min(prompt_hidden.shape[0], answer_hidden.shape[0]))
    x = prompt_hidden[:min_len].float()
    y = answer_hidden[:min_len].float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    cross = x.T @ y
    denom = max(min_len - 1, 1)
    return float((cross.square().mean() / denom).item())


def _cosine_torch(left: torch.Tensor, right: torch.Tensor) -> float:
    denom = left.norm() * right.norm()
    if float(denom.item()) == 0.0:
        return 0.0
    return float(torch.dot(left, right).item() / float(denom.item()))


def _fit_head(X: np.ndarray, y: np.ndarray, max_iter: int = 3_000) -> SpecialistHead:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    clf = _build_linear_clf(max_iter=max_iter)
    clf.fit(X_scaled, y)
    return SpecialistHead(scaler=scaler, clf=clf)


def _predict_head(head: SpecialistHead, X: np.ndarray) -> np.ndarray:
    X_scaled = head.scaler.transform(X) if head.scaler is not None else X
    return head.clf.predict_proba(X_scaled)[:, 1]


class FeatureAccumulator:
    def __init__(self, model, probe_layers: list[int] = PROBE_LAYERS):
        self.model = model
        self.probe_layers = probe_layers
        self._hooks: list[torch.utils.hooks.RemovableHook] = []
        self._hidden: dict[str, torch.Tensor] = {}
        self._reasoning_basis: torch.Tensor | None = None
        self._semantic_basis: torch.Tensor | None = None

    def attach(self) -> None:
        self._hidden.clear()
        for idx in self.probe_layers:
            name = f"layer_{idx}"

            def _make(layer_name: str):
                def _fn(_, __, out):
                    hidden = out[0] if isinstance(out, tuple) else out
                    self._hidden[layer_name] = hidden.detach()

                return _fn

            self._hooks.append(self.model.model.layers[idx].register_forward_hook(_make(name)))

    def detach(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, *_):
        self.detach()

    def _projection_bases(self, rank: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
        if self._reasoning_basis is None or self._semantic_basis is None:
            with torch.no_grad():
                weight = self.model.lm_head.weight.detach().float().cpu()
                gram = weight.T @ weight
                _, eigenvectors = torch.linalg.eigh(gram)
                self._reasoning_basis = eigenvectors[:, :rank].contiguous()
                self._semantic_basis = eigenvectors[:, -rank:].contiguous()
        return self._reasoning_basis, self._semantic_basis

    def compute_features(self, logits: torch.Tensor, input_ids: torch.Tensor, answer_start: int) -> np.ndarray:
        seq_len = input_ids.shape[1]
        answer_logits = logits[0, answer_start - 1 : seq_len - 1, :].float()
        answer_ids = input_ids[0, answer_start:seq_len]
        prompt_logits = logits[0, : max(answer_start - 1, 1), :].float()

        log_probs = torch.log_softmax(answer_logits, dim=-1)
        token_lp = log_probs.gather(1, answer_ids.unsqueeze(1)).squeeze(-1)
        probs = torch.softmax(answer_logits, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
        top1 = probs.max(dim=-1).values
        top5 = probs.topk(min(5, probs.shape[-1]), dim=-1).values.sum(dim=-1)

        prompt_probs = torch.softmax(prompt_logits, dim=-1)
        prompt_entropy = -(prompt_probs * torch.log(prompt_probs + 1e-10)).sum(dim=-1)
        prompt_top1 = prompt_probs.max(dim=-1).values

        uncertainty = np.array(
            [
                token_lp.mean().item(),
                token_lp.min().item(),
                token_lp.max().item(),
                token_lp.std().item() if token_lp.numel() > 1 else 0.0,
                entropy.mean().item(),
                entropy.max().item(),
                entropy.std().item() if entropy.numel() > 1 else 0.0,
                torch.exp(-token_lp.mean()).item(),
                float(answer_ids.numel()),
                token_lp[0].item(),
                top1.mean().item(),
                top5.mean().item(),
            ],
            dtype=np.float32,
        )
        prompt_risk = np.array(
            [
                prompt_entropy.mean().item(),
                prompt_entropy.max().item(),
                prompt_entropy.std().item() if prompt_entropy.numel() > 1 else 0.0,
                prompt_top1.mean().item(),
                prompt_top1.min().item(),
                float(answer_start),
            ],
            dtype=np.float32,
        )

        reasoning_basis, semantic_basis = self._projection_bases()
        internal: list[float] = []
        prompt_means: list[torch.Tensor] = []
        answer_means: list[torch.Tensor] = []
        layer_entropies: list[float] = []
        for idx in self.probe_layers:
            hidden = self._hidden[f"layer_{idx}"][0].float().cpu()
            prompt_hidden = hidden[:answer_start]
            answer_hidden = hidden[answer_start:seq_len]
            if answer_hidden.shape[0] == 0:
                answer_hidden = hidden[answer_start - 1 : answer_start]
            prompt_mean = prompt_hidden.mean(dim=0)
            answer_mean = answer_hidden.mean(dim=0)
            prompt_means.append(prompt_mean)
            answer_means.append(answer_mean)

            with torch.no_grad():
                normalized_hidden = self.model.model.norm(
                    answer_hidden.unsqueeze(0).to(device=self.model.device, dtype=self.model.dtype)
                )
                lens_logits = self.model.lm_head(normalized_hidden).float().cpu()
            lens_probs = torch.softmax(lens_logits[0], dim=-1)
            lens_entropy = -(lens_probs * torch.log(lens_probs + 1e-10)).sum(dim=-1).mean().item()
            layer_entropies.append(lens_entropy)

            prompt_reason = torch.matmul(prompt_mean, reasoning_basis).norm().item()
            prompt_semantic = torch.matmul(prompt_mean, semantic_basis).norm().item()
            answer_reason = torch.matmul(answer_mean, reasoning_basis).norm().item()
            answer_semantic = torch.matmul(answer_mean, semantic_basis).norm().item()

            internal.extend(
                [
                    prompt_mean.norm().item(),
                    answer_mean.norm().item(),
                    _cosine_torch(prompt_mean, answer_mean),
                    (answer_mean - prompt_mean).norm().item(),
                    _linear_hsic(prompt_hidden, answer_hidden),
                    lens_entropy,
                    prompt_reason,
                    prompt_semantic,
                    answer_reason,
                    answer_semantic,
                    answer_reason / (answer_semantic + 1e-6),
                ]
            )

        for prev, curr in zip(answer_means, answer_means[1:]):
            internal.append(_cosine_torch(prev, curr))
            internal.append((curr - prev).norm().item())
        for prev, curr in zip(prompt_means, prompt_means[1:]):
            internal.append(_cosine_torch(prev, curr))
            internal.append((curr - prev).norm().item())

        first_entropy = layer_entropies[0]
        last_entropy = layer_entropies[-1]
        internal.append(first_entropy - last_entropy)
        internal.append(last_entropy / (first_entropy + 1e-10))
        internal.append(_cosine_torch(prompt_means[-1], answer_means[-1]))
        internal.append((answer_means[-1] - prompt_means[-1]).norm().item())

        self._hidden.clear()
        return np.hstack([uncertainty, prompt_risk, np.asarray(internal, dtype=np.float32)]).astype(np.float32)


class RetrievalVerifier:
    def __init__(self, top_k: int = DEFAULT_RETRIEVAL_TOP_K) -> None:
        self.top_k = top_k
        self.prompt_bank: np.ndarray | None = None
        self.evidence_bank: np.ndarray | None = None
        self.correct_answers: list[str] = []
        self.types: list[str] = []
        self.scaler = StandardScaler()
        self.clf = _build_linear_clf(max_iter=3_000)

    def _features_for_queries(
        self,
        prompts: list[str],
        answers: list[str],
        type_names: list[str],
        prompt_emb: np.ndarray,
        answer_emb: np.ndarray,
        exclude_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.prompt_bank is None or self.evidence_bank is None:
            raise RuntimeError("Retrieval verifier is not fitted.")

        scores = prompt_emb @ self.prompt_bank.T
        if exclude_indices is not None:
            scores[np.arange(len(prompts)), exclude_indices] = -1e9

        rows: list[list[float]] = []
        for row_idx, (prompt, answer, type_name) in enumerate(zip(prompts, answers, type_names)):
            row_scores = scores[row_idx]
            k = min(self.top_k, row_scores.shape[0])
            top_idx = np.argpartition(-row_scores, kth=k - 1)[:k]
            top_idx = top_idx[np.argsort(-row_scores[top_idx])]
            top_prompt_scores = row_scores[top_idx]
            evidence_sim = self.evidence_bank[top_idx] @ answer_emb[row_idx]
            norm_answer = _normalize_match_text(answer)
            answer_tokens = _tokenize_match_text(answer)
            years_answer = _extract_years(answer)
            numbers_answer = _extract_numeric_tokens(answer)
            exact = []
            substr = []
            alias = []
            year_match = []
            year_mismatch = []
            num_match = []
            num_distance = []
            token_overlap = []
            same_type = []
            for bank_idx in top_idx:
                correct = self.correct_answers[bank_idx]
                norm_correct = _normalize_match_text(correct)
                correct_tokens = _tokenize_match_text(correct)
                years_correct = _extract_years(correct)
                numbers_correct = _extract_numeric_tokens(correct)
                exact.append(float(norm_answer == norm_correct and bool(norm_answer)))
                substr.append(float(norm_answer in norm_correct or norm_correct in norm_answer))
                alias.append(float(set(answer_tokens) == set(correct_tokens) and bool(answer_tokens)))
                token_overlap.append(_jaccard(answer_tokens, correct_tokens))
                same_type.append(float(type_name == self.types[bank_idx]))
                if years_answer and years_correct:
                    year_match.append(float(years_answer == years_correct))
                    year_mismatch.append(float(years_answer != years_correct))
                else:
                    year_match.append(0.0)
                    year_mismatch.append(0.0)
                if numbers_answer and numbers_correct:
                    num_match.append(float(numbers_answer == numbers_correct))
                    pair_distance = min(
                        _numeric_distance(num_a, num_b) for num_a in numbers_answer for num_b in numbers_correct
                    )
                    num_distance.append(pair_distance)
                else:
                    num_match.append(0.0)
                    num_distance.append(1.0)

            rows.append(
                [
                    float(top_prompt_scores[0]),
                    float(top_prompt_scores.mean()),
                    float(evidence_sim[0]),
                    float(evidence_sim.mean()),
                    float(max(exact)),
                    float(max(substr)),
                    float(max(alias)),
                    float(max(token_overlap)),
                    float(np.mean(token_overlap)),
                    float(max(year_match)),
                    float(max(year_mismatch)),
                    float(max(num_match)),
                    float(min(num_distance)),
                    float(np.mean(same_type)),
                ]
            )
        return np.asarray(rows, dtype=np.float32)

    def fit(
        self,
        df: pd.DataFrame,
        prompt_emb: np.ndarray,
        answer_emb: np.ndarray,
        evidence_emb: np.ndarray,
        type_names: list[str],
        negatives: pd.DataFrame | None = None,
        negative_answer_emb: np.ndarray | None = None,
    ) -> "RetrievalVerifier":
        prompts = _normalize_texts(df["prompt"])
        answers = _normalize_texts(df["model_answer"])
        labels = df["is_hallucination"].astype(int).to_numpy()
        self.prompt_bank = prompt_emb.astype(np.float32)
        self.evidence_bank = evidence_emb.astype(np.float32)
        self.correct_answers = _normalize_texts(df["correct_answer"])
        self.types = list(type_names)

        train_features = self._features_for_queries(
            prompts=prompts,
            answers=answers,
            type_names=type_names,
            prompt_emb=prompt_emb,
            answer_emb=answer_emb,
            exclude_indices=np.arange(len(df)),
        )
        if negatives is not None and len(negatives) > 0 and negative_answer_emb is not None:
            neg_prompts = _normalize_texts(negatives["prompt"])
            neg_answers = _normalize_texts(negatives["model_answer"])
            neg_types = _question_types(neg_prompts, _normalize_texts(negatives["correct_answer"]))
            neg_prompt_emb = prompt_emb[negatives["source_index"].to_numpy()]
            neg_features = self._features_for_queries(
                prompts=neg_prompts,
                answers=neg_answers,
                type_names=neg_types,
                prompt_emb=neg_prompt_emb,
                answer_emb=negative_answer_emb,
                exclude_indices=negatives["source_index"].to_numpy(),
            )
            X = np.vstack([train_features, neg_features]).astype(np.float32)
            y = np.concatenate([labels, np.ones(len(negatives), dtype=np.int32)])
        else:
            X = train_features
            y = labels
        X_scaled = self.scaler.fit_transform(X)
        self.clf.fit(X_scaled, y)
        return self

    def predict_proba(
        self,
        prompts: list[str],
        answers: list[str],
        type_names: list[str],
        prompt_emb: np.ndarray,
        answer_emb: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        features = self._features_for_queries(prompts, answers, type_names, prompt_emb, answer_emb)
        proba = self.clf.predict_proba(self.scaler.transform(features))[:, 1]
        return proba.astype(np.float32), features


def _generate_hard_negatives(df: pd.DataFrame) -> pd.DataFrame:
    prompts = _normalize_texts(df["prompt"])
    correct_answers = _normalize_texts(df["correct_answer"])
    type_names = _question_types(prompts, correct_answers)
    by_type: dict[str, list[tuple[int, str]]] = {name: [] for name in QUESTION_TYPES}
    for idx, (type_name, correct_answer) in enumerate(zip(type_names, correct_answers)):
        by_type[type_name].append((idx, correct_answer))

    rows: list[dict[str, object]] = []
    for idx, (prompt, correct_answer, type_name) in enumerate(zip(prompts, correct_answers, type_names)):
        generated: set[str] = set()
        years = _extract_years(correct_answer)
        numbers = _extract_numeric_tokens(correct_answer)
        if type_name == "year_date" and years:
            year = years[0]
            mutated_year = str(min(max(int(year) + 1, 1500), 2199))
            generated.add(re.sub(year, mutated_year, correct_answer, count=1))
        elif type_name == "number" and numbers:
            number = numbers[0]
            try:
                base = float(number.replace(",", "."))
                mutated = max(1.0, base * 0.27 if abs(base) > 5 else base + 2.0)
                if float(mutated).is_integer():
                    mutated_text = str(int(round(mutated)))
                else:
                    mutated_text = f"{mutated:.1f}".rstrip("0").rstrip(".")
                generated.add(re.sub(re.escape(number), mutated_text, correct_answer, count=1))
            except ValueError:
                pass

        pool = by_type.get(type_name, [])
        if pool:
            for offset in (3, 7):
                other_idx, other_answer = pool[(idx + offset) % len(pool)]
                if other_idx != idx and _normalize_match_text(other_answer) != _normalize_match_text(correct_answer):
                    if type_name in FACTOID_TYPES:
                        generated.add(other_answer)
                    else:
                        generated.add(f"{correct_answer}, а также {other_answer}")
                    break

        if len(correct_answer.split()) <= 8:
            generated.add(f"{correct_answer}, но обычно это связывают с другой версией события")

        for candidate in generated:
            norm_candidate = _normalize_match_text(candidate)
            if norm_candidate and norm_candidate != _normalize_match_text(correct_answer):
                rows.append(
                    {
                        "prompt": prompt,
                        "model_answer": candidate,
                        "correct_answer": correct_answer,
                        "source_index": idx,
                    }
                )
    return pd.DataFrame(rows)


def _build_prompt_risk_features(
    prompt_emb: np.ndarray,
    prompts: list[str],
    type_names: list[str],
) -> np.ndarray:
    return np.hstack([prompt_emb, _prompt_only_flags(prompts), _type_one_hot(type_names)]).astype(np.float32)


def _build_meta_features(
    lexical: np.ndarray,
    semantic: np.ndarray,
    qwen: np.ndarray,
    gigachat: np.ndarray,
    prompt_risk: np.ndarray,
    retrieval: np.ndarray,
    prompts: list[str],
    answers: list[str],
    type_names: list[str],
    lexical_weight: float,
    semantic_weight: float,
    qwen_weight: float,
    gigachat_weight: float,
) -> np.ndarray:
    weighted_base = (
        lexical_weight * lexical
        + semantic_weight * semantic
        + qwen_weight * qwen
        + gigachat_weight * gigachat
    )
    expert_stack = np.column_stack([lexical, semantic, qwen, gigachat, prompt_risk, retrieval]).astype(np.float32)
    expert_summary = np.column_stack(
        [
            weighted_base,
            expert_stack.max(axis=1),
            expert_stack.min(axis=1),
            expert_stack.mean(axis=1),
            expert_stack.std(axis=1),
            np.abs(lexical - semantic),
            np.abs(qwen - gigachat),
            np.abs(prompt_risk - retrieval),
            np.abs(weighted_base - retrieval),
        ]
    ).astype(np.float32)
    return np.hstack(
        [
            expert_stack,
            expert_summary,
            _basic_features(prompts, answers),
            _type_one_hot(type_names),
        ]
    ).astype(np.float32)


def _blend_gray_zone(
    specialist_proba: np.ndarray,
    retrieval_proba: np.ndarray,
    multisample_proba: np.ndarray | None,
    type_names: list[str],
    threshold: float,
    margin: float,
) -> np.ndarray:
    output = specialist_proba.copy()
    mask = np.abs(specialist_proba - threshold) <= margin
    if not mask.any():
        return output

    for row_idx in np.where(mask)[0]:
        if type_names[row_idx] not in FACTOID_TYPES:
            continue
        if abs(float(retrieval_proba[row_idx]) - 0.5) < 0.08:
            continue
        retrieval_weight = RETRIEVAL_BLEND_FACTOID if type_names[row_idx] in FACTOID_TYPES else RETRIEVAL_BLEND_OPEN
        blended = (1.0 - retrieval_weight) * specialist_proba[row_idx] + retrieval_weight * retrieval_proba[row_idx]
        if multisample_proba is not None:
            blended = 0.75 * blended + 0.25 * multisample_proba[row_idx]
        output[row_idx] = blended
    return output.astype(np.float32)


class GuardianEnsemble:
    def __init__(
        self,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
        semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
        qwen_weight: float = DEFAULT_QWEN_WEIGHT,
        qwen_model_name: str = DEFAULT_QWEN_MODEL,
        gigachat_weight: float = DEFAULT_GIGACHAT_WEIGHT,
        gigachat_model_dir: str = DEFAULT_GIGACHAT_MODEL_DIR,
        gray_zone_margin: float = DEFAULT_GRAY_ZONE_MARGIN,
        retrieval_top_k: int = DEFAULT_RETRIEVAL_TOP_K,
        multisample_samples: int = DEFAULT_MULTISAMPLE_SAMPLES,
        multisample_temperature: float = DEFAULT_MULTISAMPLE_TEMPERATURE,
        decision_mode: str = DEFAULT_DECISION_MODE,
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self.qwen_model_name = qwen_model_name
        self.gigachat_model_dir = gigachat_model_dir
        self.gray_zone_margin = float(gray_zone_margin)
        self.retrieval_top_k = int(retrieval_top_k)
        self.multisample_samples = int(multisample_samples)
        self.multisample_temperature = float(multisample_temperature)
        self.decision_mode = _validate_decision_mode(decision_mode)
        (
            self.lexical_weight,
            self.semantic_weight,
            self.qwen_weight,
            self.gigachat_weight,
        ) = _normalize_weights(lexical_weight, semantic_weight, qwen_weight, gigachat_weight)
        self.lexical_model: Pipeline | None = None
        self.semantic_scaler = StandardScaler()
        self.semantic_clf = _build_linear_clf(max_iter=5_000)
        self.prompt_risk_scaler = StandardScaler()
        self.prompt_risk_clf = _build_linear_clf(max_iter=4_000)
        self.threshold = 0.5
        self._embedder: SentenceTransformer | None = None
        self._qwen_tokenizer: AutoTokenizer | None = None
        self._qwen_model: AutoModelForCausalLM | None = None
        self._gigachat_tokenizer: AutoTokenizer | None = None
        self._gigachat_model: AutoModelForCausalLM | None = None
        self._gigachat_accumulator: FeatureAccumulator | None = None
        self.qwen_scaler = StandardScaler()
        self.qwen_clf = _build_linear_clf(max_iter=3_000)
        self.gigachat_scaler = StandardScaler()
        self.gigachat_clf = _build_linear_clf(max_iter=4_000)
        self.retrieval_verifier = RetrievalVerifier(top_k=self.retrieval_top_k)
        self.global_head: SpecialistHead | None = None
        self.type_heads: dict[str, SpecialistHead | None] = {name: None for name in QUESTION_TYPES}
        self.type_labels_: dict[str, set[int]] = {name: set() for name in QUESTION_TYPES}
        self.evidence_texts: list[str] = []

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder

    @property
    def uses_qwen(self) -> bool:
        return self.qwen_weight > 0.0

    @property
    def uses_gigachat(self) -> bool:
        return self.gigachat_weight > 0.0

    @property
    def qwen_tokenizer(self) -> AutoTokenizer:
        if self._qwen_tokenizer is None:
            self._qwen_tokenizer = AutoTokenizer.from_pretrained(self.qwen_model_name)
        return self._qwen_tokenizer

    @property
    def qwen_model(self) -> AutoModelForCausalLM:
        if self._qwen_model is None:
            self._qwen_model = AutoModelForCausalLM.from_pretrained(
                self.qwen_model_name,
                dtype=torch.bfloat16,
                device_map="cuda",
            )
            self._qwen_model.eval()
        return self._qwen_model

    @property
    def gigachat_tokenizer(self) -> AutoTokenizer:
        if self._gigachat_tokenizer is None:
            self._gigachat_tokenizer = AutoTokenizer.from_pretrained(
                self.gigachat_model_dir,
                trust_remote_code=True,
            )
        return self._gigachat_tokenizer

    @property
    def gigachat_model(self) -> AutoModelForCausalLM:
        if self._gigachat_model is None:
            self._gigachat_model = AutoModelForCausalLM.from_pretrained(
                self.gigachat_model_dir,
                device_map="cuda",
                dtype=torch.bfloat16,
                trust_remote_code=True,
            )
            self._gigachat_model.eval()
        return self._gigachat_model

    @property
    def gigachat_accumulator(self) -> FeatureAccumulator:
        if self._gigachat_accumulator is None:
            self._gigachat_accumulator = FeatureAccumulator(self.gigachat_model)
        return self._gigachat_accumulator

    def _encode_prompts(self, prompts: list[str]) -> np.ndarray:
        return self.embedder.encode(
            prompts,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

    def _encode_answers(self, answers: list[str]) -> np.ndarray:
        return self.embedder.encode(
            answers,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

    def _semantic_features(self, prompts: list[str], answers: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        prompt_emb = self._encode_prompts(prompts)
        answer_emb = self._encode_answers(answers)
        return _build_semantic_matrix(prompt_emb, answer_emb, prompts, answers), prompt_emb, answer_emb

    def _qwen_preprocess(self, prompt: str, answer: str) -> tuple[torch.Tensor, int]:
        prompt_messages = [{"role": "user", "content": prompt}]
        prompt_ids = self.qwen_tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        if isinstance(prompt_ids, dict):
            prompt_ids = prompt_ids["input_ids"]
        answer_start = len(prompt_ids)
        full_messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
        full_ids = self.qwen_tokenizer.apply_chat_template(full_messages, tokenize=True)
        if isinstance(full_ids, dict):
            full_ids = full_ids["input_ids"]
        return torch.tensor([full_ids], dtype=torch.long, device="cuda"), answer_start

    def _gigachat_preprocess(self, prompt: str, answer: str) -> tuple[torch.Tensor, int]:
        prompt_messages = [{"role": "user", "content": prompt}]
        prompt_ids = self.gigachat_tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        if isinstance(prompt_ids, dict):
            prompt_ids = prompt_ids["input_ids"]
        answer_start = len(prompt_ids)
        full_messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]
        full_ids = self.gigachat_tokenizer.apply_chat_template(full_messages, tokenize=True)
        if isinstance(full_ids, dict):
            full_ids = full_ids["input_ids"]
        return torch.tensor([full_ids], dtype=torch.long, device="cuda"), answer_start

    def _qwen_features(self, prompts: list[str], answers: list[str]) -> np.ndarray:
        rows: list[np.ndarray] = []
        available_layers = None
        for prompt, answer in zip(prompts, answers):
            token_ids, answer_start = self._qwen_preprocess(prompt, answer)
            with torch.no_grad():
                outputs = self.qwen_model(token_ids, output_hidden_states=True)

            logits = outputs.logits[0, answer_start - 1:-1].float()
            answer_ids = token_ids[0, answer_start:]
            log_probs = torch.log_softmax(logits, dim=-1)
            token_lp = log_probs.gather(1, answer_ids.unsqueeze(1)).squeeze(1)
            probs = torch.softmax(logits, dim=-1)
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
            top1 = probs.max(dim=-1).values
            prompt_logits = outputs.logits[0, : max(answer_start - 1, 1), :].float()
            prompt_probs = torch.softmax(prompt_logits, dim=-1)
            prompt_entropy = -(prompt_probs * torch.log(prompt_probs + 1e-10)).sum(dim=-1)
            prompt_top1 = prompt_probs.max(dim=-1).values

            if available_layers is None:
                available_layers = [idx for idx in PROBE_LAYERS if idx + 1 < len(outputs.hidden_states)]
            prompt_means: list[torch.Tensor] = []
            answer_means: list[torch.Tensor] = []
            structured: list[float] = []
            for idx in available_layers:
                hidden = outputs.hidden_states[idx + 1][0].float().cpu()
                prompt_hidden = hidden[:answer_start]
                answer_hidden = hidden[answer_start:]
                if answer_hidden.shape[0] == 0:
                    answer_hidden = hidden[answer_start - 1 : answer_start]
                prompt_mean = prompt_hidden.mean(dim=0)
                answer_mean = answer_hidden.mean(dim=0)
                prompt_means.append(prompt_mean)
                answer_means.append(answer_mean)
                structured.extend(
                    [
                        prompt_mean.norm().item(),
                        answer_mean.norm().item(),
                        _cosine_torch(prompt_mean, answer_mean),
                        (answer_mean - prompt_mean).norm().item(),
                        _linear_hsic(prompt_hidden, answer_hidden),
                    ]
                )
            for prev, curr in zip(answer_means, answer_means[1:]):
                structured.append(_cosine_torch(prev, curr))
                structured.append((curr - prev).norm().item())

            rows.append(
                np.hstack(
                    [
                        np.array(
                            [
                                token_lp.mean().item(),
                                token_lp.min().item(),
                                token_lp.max().item(),
                                token_lp.std().item() if token_lp.numel() > 1 else 0.0,
                                entropy.mean().item(),
                                entropy.max().item(),
                                entropy.std().item() if entropy.numel() > 1 else 0.0,
                                top1.mean().item(),
                                float(answer_ids.numel()),
                                prompt_entropy.mean().item(),
                                prompt_entropy.max().item(),
                                prompt_top1.mean().item(),
                                prompt_top1.min().item(),
                            ],
                            dtype=np.float32,
                        ),
                        np.asarray(structured, dtype=np.float32),
                    ]
                )
            )
            del outputs, token_ids, logits, answer_ids, log_probs, token_lp, probs, entropy, top1
            torch.cuda.empty_cache()
        return np.stack(rows).astype(np.float32)

    def _gigachat_features(self, prompts: list[str], answers: list[str]) -> np.ndarray:
        rows: list[np.ndarray] = []
        for prompt, answer in zip(prompts, answers):
            token_ids, answer_start = self._gigachat_preprocess(prompt, answer)
            with self.gigachat_accumulator:
                with torch.no_grad():
                    outputs = self.gigachat_model(token_ids)
            rows.append(self.gigachat_accumulator.compute_features(outputs.logits, token_ids, answer_start))
            del outputs, token_ids
            torch.cuda.empty_cache()
        return np.stack(rows).astype(np.float32)

    def _multisample_uncertainty(self, prompts: list[str], answers: list[str], type_names: list[str]) -> np.ndarray:
        if self.multisample_samples <= 0:
            return np.zeros(len(prompts), dtype=np.float32)
        if not prompts:
            return np.zeros(0, dtype=np.float32)

        tokenizer = self.qwen_tokenizer if self.uses_qwen else self.gigachat_tokenizer
        model = self.qwen_model if self.uses_qwen else self.gigachat_model
        results: list[float] = []
        for prompt, answer, type_name in zip(prompts, answers, type_names):
            samples: list[str] = []
            for _ in range(self.multisample_samples):
                messages = [{"role": "user", "content": f"{prompt}\nОтветь кратко, без объяснений."}]
                prompt_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
                if isinstance(prompt_ids, dict):
                    prompt_ids = prompt_ids["input_ids"]
                input_ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
                with torch.no_grad():
                    generated = model.generate(
                        input_ids=input_ids,
                        max_new_tokens=32,
                        do_sample=True,
                        temperature=self.multisample_temperature,
                        top_p=0.95,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                sample = tokenizer.decode(generated[0, input_ids.shape[1] :], skip_special_tokens=True).strip()
                if sample:
                    samples.append(sample)
                del input_ids, generated
                torch.cuda.empty_cache()

            if not samples:
                results.append(0.5)
                continue
            sample_emb = self._encode_answers(samples)
            answer_emb = self._encode_answers([answer])[0]
            sample_to_answer = float(np.mean(sample_emb @ answer_emb))
            pairwise = sample_emb @ sample_emb.T
            if len(samples) > 1:
                upper = pairwise[np.triu_indices(len(samples), k=1)]
                semantic_entropy = float(np.clip(1.0 - np.mean(upper), 0.0, 1.0))
            else:
                semantic_entropy = 0.0
            if type_name == "year_date":
                agreements = [float(_extract_years(sample) == _extract_years(answer) and bool(_extract_years(answer))) for sample in samples]
            elif type_name == "number":
                agreements = [
                    float(_extract_numeric_tokens(sample) == _extract_numeric_tokens(answer) and bool(_extract_numeric_tokens(answer)))
                    for sample in samples
                ]
            else:
                agreements = [float(_normalize_match_text(sample) == _normalize_match_text(answer)) for sample in samples]
            agreement = float(np.mean(agreements))
            results.append(float(np.clip(0.55 * semantic_entropy + 0.25 * (1.0 - sample_to_answer) + 0.20 * (1.0 - agreement), 0.0, 1.0)))
        return np.asarray(results, dtype=np.float32)

    def _fit_specialists(
        self,
        labels: np.ndarray,
        type_names: list[str],
        meta_X: np.ndarray,
    ) -> None:
        self.global_head = _fit_head(meta_X, labels)
        for type_name in QUESTION_TYPES:
            indices = np.array([idx for idx, current_type in enumerate(type_names) if current_type == type_name], dtype=np.int32)
            if len(indices) < 20:
                self.type_heads[type_name] = None
                self.type_labels_[type_name] = set()
                continue
            y = labels[indices]
            unique = set(int(v) for v in np.unique(y))
            self.type_labels_[type_name] = unique
            if len(unique) < 2:
                self.type_heads[type_name] = None
                continue
            self.type_heads[type_name] = _fit_head(meta_X[indices], y, max_iter=2_000)

    def _predict_specialists(self, meta_X: np.ndarray, type_names: list[str]) -> np.ndarray:
        if self.global_head is None:
            raise RuntimeError("Specialist heads are not fitted.")
        global_proba = _predict_head(self.global_head, meta_X)
        weighted_base = meta_X[:, 6]
        output = 0.45 * weighted_base + 0.55 * global_proba
        for type_name in QUESTION_TYPES:
            indices = np.where(np.asarray(type_names) == type_name)[0]
            if len(indices) == 0:
                continue
            head = self.type_heads.get(type_name)
            if head is None:
                continue
            output[indices] = 0.35 * weighted_base[indices] + 0.65 * _predict_head(head, meta_X[indices])
        return output.astype(np.float32)

    def fit(self, df: pd.DataFrame) -> "GuardianEnsemble":
        prompts = _normalize_texts(df["prompt"])
        answers = _normalize_texts(df["model_answer"])
        correct_answers = _normalize_texts(df["correct_answer"])
        labels = df["is_hallucination"].astype(int).to_numpy()
        type_names = _question_types(prompts, correct_answers)
        evidence_texts = [
            f"{answer}. {comment}" if not pd.isna(comment) and str(comment).strip() else answer
            for answer, comment in zip(correct_answers, df.get("comment", pd.Series([""] * len(df))))
        ]
        self.evidence_texts = evidence_texts

        self.lexical_model = _build_lexical_pipeline()
        self.lexical_model.fit(_combine_texts(prompts, answers), labels)
        lexical = self.lexical_model.predict_proba(_combine_texts(prompts, answers))[:, 1]

        semantic_X, prompt_emb, answer_emb = self._semantic_features(prompts, answers)
        semantic_X_scaled = self.semantic_scaler.fit_transform(semantic_X)
        self.semantic_clf.fit(semantic_X_scaled, labels)
        semantic = self.semantic_clf.predict_proba(semantic_X_scaled)[:, 1]

        prompt_risk_X = _build_prompt_risk_features(prompt_emb, prompts, type_names)
        prompt_risk_scaled = self.prompt_risk_scaler.fit_transform(prompt_risk_X)
        self.prompt_risk_clf.fit(prompt_risk_scaled, labels)
        prompt_risk = self.prompt_risk_clf.predict_proba(prompt_risk_scaled)[:, 1]

        if self.uses_qwen:
            qwen_X = self._qwen_features(prompts, answers)
            qwen_scaled = self.qwen_scaler.fit_transform(qwen_X)
            self.qwen_clf.fit(qwen_scaled, labels)
            qwen = self.qwen_clf.predict_proba(qwen_scaled)[:, 1]
        else:
            qwen = np.zeros_like(lexical)

        if self.uses_gigachat:
            gigachat_X = self._gigachat_features(prompts, answers)
            gigachat_scaled = self.gigachat_scaler.fit_transform(gigachat_X)
            self.gigachat_clf.fit(gigachat_scaled, labels)
            gigachat = self.gigachat_clf.predict_proba(gigachat_scaled)[:, 1]
        else:
            gigachat = np.zeros_like(lexical)

        evidence_emb = self._encode_answers(evidence_texts)
        negatives = _generate_hard_negatives(df)
        negative_answer_emb = self._encode_answers(_normalize_texts(negatives["model_answer"])) if len(negatives) > 0 else None
        self.retrieval_verifier.fit(
            df,
            prompt_emb,
            answer_emb,
            evidence_emb,
            type_names,
            negatives=negatives,
            negative_answer_emb=negative_answer_emb,
        )
        retrieval, _ = self.retrieval_verifier.predict_proba(prompts, answers, type_names, prompt_emb, answer_emb)
        weighted_base = (
            self.lexical_weight * lexical
            + self.semantic_weight * semantic
            + self.qwen_weight * qwen
            + self.gigachat_weight * gigachat
        ).astype(np.float32)

        meta_X = _build_meta_features(
            lexical=lexical,
            semantic=semantic,
            qwen=qwen,
            gigachat=gigachat,
            prompt_risk=prompt_risk,
            retrieval=retrieval,
            prompts=prompts,
            answers=answers,
            type_names=type_names,
            lexical_weight=self.lexical_weight,
            semantic_weight=self.semantic_weight,
            qwen_weight=self.qwen_weight,
            gigachat_weight=self.gigachat_weight,
        )
        self._fit_specialists(labels, type_names, meta_X)
        if self.decision_mode == "gigachat":
            if not self.uses_gigachat:
                raise ValueError("decision_mode='gigachat' requires gigachat_weight > 0.")
            train_proba = gigachat.astype(np.float32)
        elif self.decision_mode == "weighted_base":
            train_proba = weighted_base
        else:
            train_proba = self._predict_specialists(meta_X, type_names)
            train_proba = _blend_gray_zone(
                specialist_proba=train_proba,
                retrieval_proba=retrieval,
                multisample_proba=None,
                type_names=type_names,
                threshold=0.5,
                margin=self.gray_zone_margin,
            )
        self.threshold = _best_f1_threshold(labels, train_proba)
        return self

    def _predict_base_parts(self, prompts: list[str], answers: list[str]) -> dict[str, np.ndarray | list[str]]:
        if self.lexical_model is None:
            raise RuntimeError("Model is not fitted.")
        type_names = _question_types(prompts, answers)
        lexical = self.lexical_model.predict_proba(_combine_texts(prompts, answers))[:, 1].astype(np.float32)
        semantic_X, prompt_emb, answer_emb = self._semantic_features(prompts, answers)
        semantic = self.semantic_clf.predict_proba(self.semantic_scaler.transform(semantic_X))[:, 1].astype(np.float32)
        prompt_risk_X = _build_prompt_risk_features(prompt_emb, prompts, type_names)
        prompt_risk = self.prompt_risk_clf.predict_proba(self.prompt_risk_scaler.transform(prompt_risk_X))[:, 1].astype(np.float32)
        if self.uses_qwen:
            qwen_X = self._qwen_features(prompts, answers)
            qwen = self.qwen_clf.predict_proba(self.qwen_scaler.transform(qwen_X))[:, 1].astype(np.float32)
        else:
            qwen = np.zeros_like(lexical)
        if self.uses_gigachat:
            gigachat_X = self._gigachat_features(prompts, answers)
            gigachat = self.gigachat_clf.predict_proba(self.gigachat_scaler.transform(gigachat_X))[:, 1].astype(np.float32)
        else:
            gigachat = np.zeros_like(lexical)
        retrieval, _ = self.retrieval_verifier.predict_proba(prompts, answers, type_names, prompt_emb, answer_emb)
        meta_X = _build_meta_features(
            lexical=lexical,
            semantic=semantic,
            qwen=qwen,
            gigachat=gigachat,
            prompt_risk=prompt_risk,
            retrieval=retrieval,
            prompts=prompts,
            answers=answers,
            type_names=type_names,
            lexical_weight=self.lexical_weight,
            semantic_weight=self.semantic_weight,
            qwen_weight=self.qwen_weight,
            gigachat_weight=self.gigachat_weight,
        )
        return {
            "type_names": type_names,
            "lexical": lexical,
            "semantic": semantic,
            "qwen": qwen,
            "gigachat": gigachat,
            "prompt_risk": prompt_risk,
            "retrieval": retrieval,
            "meta_X": meta_X,
        }

    def predict_proba(self, prompts: list[str], answers: list[str]) -> np.ndarray:
        if self.decision_mode == "gigachat":
            if not self.uses_gigachat:
                raise ValueError("decision_mode='gigachat' requires gigachat_weight > 0.")
            gigachat_X = self._gigachat_features(prompts, answers)
            return self.gigachat_clf.predict_proba(self.gigachat_scaler.transform(gigachat_X))[:, 1].astype(np.float32)
        parts = self._predict_base_parts(prompts, answers)
        weighted_base = (
            self.lexical_weight * parts["lexical"]
            + self.semantic_weight * parts["semantic"]
            + self.qwen_weight * parts["qwen"]
            + self.gigachat_weight * parts["gigachat"]
        ).astype(np.float32)
        if self.decision_mode == "weighted_base":
            return weighted_base
        specialist = self._predict_specialists(parts["meta_X"], parts["type_names"])
        gray_mask = np.abs(specialist - self.threshold) <= self.gray_zone_margin
        multisample = None
        if self.multisample_samples > 0 and gray_mask.any() and (self.uses_qwen or self.uses_gigachat):
            multisample = np.zeros_like(specialist)
            selected_prompts = [prompts[idx] for idx in np.where(gray_mask)[0]]
            selected_answers = [answers[idx] for idx in np.where(gray_mask)[0]]
            selected_types = [parts["type_names"][idx] for idx in np.where(gray_mask)[0]]
            multisample[np.where(gray_mask)[0]] = self._multisample_uncertainty(selected_prompts, selected_answers, selected_types)
        final = _blend_gray_zone(
            specialist_proba=specialist,
            retrieval_proba=parts["retrieval"],
            multisample_proba=multisample,
            type_names=parts["type_names"],
            threshold=self.threshold,
            margin=self.gray_zone_margin,
        )
        return final.astype(np.float32)

    def score(self, prompt: str, answer: str) -> ScoreResult:
        proba = float(self.predict_proba([prompt], [answer])[0])
        return ScoreResult(
            is_hallucination=bool(proba >= self.threshold),
            is_hallucination_proba=proba,
        )

    def save(self, model_dir: str | Path) -> None:
        if self.lexical_model is None:
            raise RuntimeError("Model is not fitted.")
        model_path = Path(model_dir)
        model_path.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "embedding_model_name": self.embedding_model_name,
                "qwen_model_name": self.qwen_model_name,
                "gigachat_model_dir": self.gigachat_model_dir,
                "lexical_weight": self.lexical_weight,
                "semantic_weight": self.semantic_weight,
                "qwen_weight": self.qwen_weight,
                "gigachat_weight": self.gigachat_weight,
                "gray_zone_margin": self.gray_zone_margin,
                "retrieval_top_k": self.retrieval_top_k,
                "multisample_samples": self.multisample_samples,
                "multisample_temperature": self.multisample_temperature,
                "decision_mode": self.decision_mode,
                "threshold": self.threshold,
                "lexical_model": self.lexical_model,
                "semantic_scaler": self.semantic_scaler,
                "semantic_clf": self.semantic_clf,
                "prompt_risk_scaler": self.prompt_risk_scaler,
                "prompt_risk_clf": self.prompt_risk_clf,
                "qwen_scaler": self.qwen_scaler,
                "qwen_clf": self.qwen_clf,
                "gigachat_scaler": self.gigachat_scaler,
                "gigachat_clf": self.gigachat_clf,
                "retrieval_verifier": self.retrieval_verifier,
                "global_head": self.global_head,
                "type_heads": self.type_heads,
                "type_labels_": self.type_labels_,
                "evidence_texts": self.evidence_texts,
            },
            model_path / "guardian_model.joblib",
        )

    @classmethod
    def load(cls, model_dir: str | Path) -> "GuardianEnsemble":
        payload = joblib.load(Path(model_dir) / "guardian_model.joblib")
        detector = cls(
            embedding_model_name=payload["embedding_model_name"],
            lexical_weight=payload.get("lexical_weight", 1.0 - payload["semantic_weight"]),
            semantic_weight=payload["semantic_weight"],
            qwen_weight=payload.get("qwen_weight", 0.0),
            qwen_model_name=payload.get("qwen_model_name", DEFAULT_QWEN_MODEL),
            gigachat_weight=payload.get("gigachat_weight", 0.0),
            gigachat_model_dir=payload.get("gigachat_model_dir", DEFAULT_GIGACHAT_MODEL_DIR),
            gray_zone_margin=payload.get("gray_zone_margin", DEFAULT_GRAY_ZONE_MARGIN),
            retrieval_top_k=payload.get("retrieval_top_k", DEFAULT_RETRIEVAL_TOP_K),
            multisample_samples=payload.get("multisample_samples", DEFAULT_MULTISAMPLE_SAMPLES),
            multisample_temperature=payload.get("multisample_temperature", DEFAULT_MULTISAMPLE_TEMPERATURE),
            decision_mode=payload.get("decision_mode", DEFAULT_DECISION_MODE),
        )
        detector.threshold = float(payload["threshold"])
        detector.lexical_model = payload["lexical_model"]
        detector.semantic_scaler = payload["semantic_scaler"]
        detector.semantic_clf = payload["semantic_clf"]
        detector.prompt_risk_scaler = payload.get("prompt_risk_scaler", StandardScaler())
        detector.prompt_risk_clf = payload.get("prompt_risk_clf", _build_linear_clf(max_iter=4_000))
        detector.qwen_scaler = payload.get("qwen_scaler", StandardScaler())
        detector.qwen_clf = payload.get("qwen_clf", _build_linear_clf(max_iter=3_000))
        detector.gigachat_scaler = payload.get("gigachat_scaler", StandardScaler())
        detector.gigachat_clf = payload.get("gigachat_clf", _build_linear_clf(max_iter=4_000))
        detector.retrieval_verifier = payload["retrieval_verifier"]
        detector.global_head = payload.get("global_head")
        detector.type_heads = payload.get("type_heads", {name: None for name in QUESTION_TYPES})
        detector.type_labels_ = payload.get("type_labels_", {name: set() for name in QUESTION_TYPES})
        detector.evidence_texts = payload.get("evidence_texts", [])
        return detector


def cross_validate(
    df: pd.DataFrame,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
    lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
    semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
    qwen_weight: float = DEFAULT_QWEN_WEIGHT,
    qwen_model_name: str = DEFAULT_QWEN_MODEL,
    gigachat_weight: float = DEFAULT_GIGACHAT_WEIGHT,
    gigachat_model_dir: str = DEFAULT_GIGACHAT_MODEL_DIR,
    gray_zone_margin: float = DEFAULT_GRAY_ZONE_MARGIN,
    retrieval_top_k: int = DEFAULT_RETRIEVAL_TOP_K,
    multisample_samples: int = DEFAULT_MULTISAMPLE_SAMPLES,
    multisample_temperature: float = DEFAULT_MULTISAMPLE_TEMPERATURE,
    decision_mode: str = DEFAULT_DECISION_MODE,
) -> dict[str, float | list[float]]:
    prompts = _normalize_texts(df["prompt"])
    answers = _normalize_texts(df["model_answer"])
    correct_answers = _normalize_texts(df["correct_answer"])
    labels = df["is_hallucination"].astype(int).to_numpy()
    texts = _combine_texts(prompts, answers)
    type_names = _question_types(prompts, correct_answers)
    evidence_texts = [
        f"{answer}. {comment}" if not pd.isna(comment) and str(comment).strip() else answer
        for answer, comment in zip(correct_answers, df.get("comment", pd.Series([""] * len(df))))
    ]
    decision_mode = _validate_decision_mode(decision_mode)

    embedder = SentenceTransformer(embedding_model_name)
    prompt_emb = embedder.encode(prompts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    answer_emb = embedder.encode(answers, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    evidence_emb = embedder.encode(evidence_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    semantic_X = _build_semantic_matrix(prompt_emb, answer_emb, prompts, answers)
    prompt_risk_X = _build_prompt_risk_features(prompt_emb, prompts, type_names)
    lexical_weight, semantic_weight, qwen_weight, gigachat_weight = _normalize_weights(
        lexical_weight,
        semantic_weight,
        qwen_weight,
        gigachat_weight,
    )

    qwen_X: np.ndarray | None = None
    gigachat_X: np.ndarray | None = None
    detector: GuardianEnsemble | None = None
    if qwen_weight > 0.0 or gigachat_weight > 0.0:
        detector = GuardianEnsemble(
            embedding_model_name=embedding_model_name,
            lexical_weight=lexical_weight,
            semantic_weight=semantic_weight,
            qwen_weight=qwen_weight,
            qwen_model_name=qwen_model_name,
            gigachat_weight=gigachat_weight,
            gigachat_model_dir=gigachat_model_dir,
            gray_zone_margin=gray_zone_margin,
            retrieval_top_k=retrieval_top_k,
            multisample_samples=multisample_samples,
            multisample_temperature=multisample_temperature,
            decision_mode=decision_mode,
        )
    if qwen_weight > 0.0 and detector is not None:
        qwen_X = detector._qwen_features(prompts, answers)
    if gigachat_weight > 0.0 and detector is not None:
        gigachat_X = detector._gigachat_features(prompts, answers)

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=DEFAULT_RANDOM_STATE)
    lexical_scores: list[float] = []
    semantic_scores: list[float] = []
    qwen_scores: list[float] = []
    gigachat_scores: list[float] = []
    prompt_risk_scores: list[float] = []
    retrieval_scores: list[float] = []
    specialist_scores: list[float] = []
    ensemble_scores: list[float] = []

    for train_idx, test_idx in splitter.split(semantic_X, labels):
        train_prompts = [prompts[i] for i in train_idx]
        test_prompts = [prompts[i] for i in test_idx]
        train_answers = [answers[i] for i in train_idx]
        test_answers = [answers[i] for i in test_idx]
        train_types = [type_names[i] for i in train_idx]
        test_types = [type_names[i] for i in test_idx]

        lexical_model = _build_lexical_pipeline()
        lexical_model.fit([texts[i] for i in train_idx], labels[train_idx])
        lexical_train = lexical_model.predict_proba([texts[i] for i in train_idx])[:, 1]
        lexical_test = lexical_model.predict_proba([texts[i] for i in test_idx])[:, 1]

        semantic_scaler = StandardScaler()
        train_semantic = semantic_scaler.fit_transform(semantic_X[train_idx])
        test_semantic = semantic_scaler.transform(semantic_X[test_idx])
        semantic_clf = _build_linear_clf(max_iter=5_000)
        semantic_clf.fit(train_semantic, labels[train_idx])
        semantic_train = semantic_clf.predict_proba(train_semantic)[:, 1]
        semantic_test = semantic_clf.predict_proba(test_semantic)[:, 1]

        prompt_risk_scaler = StandardScaler()
        train_prompt_risk = prompt_risk_scaler.fit_transform(prompt_risk_X[train_idx])
        test_prompt_risk = prompt_risk_scaler.transform(prompt_risk_X[test_idx])
        prompt_risk_clf = _build_linear_clf(max_iter=4_000)
        prompt_risk_clf.fit(train_prompt_risk, labels[train_idx])
        prompt_risk_train = prompt_risk_clf.predict_proba(train_prompt_risk)[:, 1]
        prompt_risk_test = prompt_risk_clf.predict_proba(test_prompt_risk)[:, 1]

        if qwen_weight > 0.0 and qwen_X is not None:
            qwen_scaler = StandardScaler()
            train_qwen = qwen_scaler.fit_transform(qwen_X[train_idx])
            test_qwen = qwen_scaler.transform(qwen_X[test_idx])
            qwen_clf = _build_linear_clf(max_iter=3_000)
            qwen_clf.fit(train_qwen, labels[train_idx])
            qwen_train = qwen_clf.predict_proba(train_qwen)[:, 1]
            qwen_test = qwen_clf.predict_proba(test_qwen)[:, 1]
        else:
            qwen_train = np.zeros_like(lexical_train)
            qwen_test = np.zeros_like(lexical_test)

        if gigachat_weight > 0.0 and gigachat_X is not None:
            gigachat_scaler = StandardScaler()
            train_gigachat = gigachat_scaler.fit_transform(gigachat_X[train_idx])
            test_gigachat = gigachat_scaler.transform(gigachat_X[test_idx])
            gigachat_clf = _build_linear_clf(max_iter=4_000)
            gigachat_clf.fit(train_gigachat, labels[train_idx])
            gigachat_train = gigachat_clf.predict_proba(train_gigachat)[:, 1]
            gigachat_test = gigachat_clf.predict_proba(test_gigachat)[:, 1]
        else:
            gigachat_train = np.zeros_like(lexical_train)
            gigachat_test = np.zeros_like(lexical_test)

        train_df = df.iloc[train_idx].reset_index(drop=True)
        train_negatives = _generate_hard_negatives(train_df)
        negative_answer_emb = (
            embedder.encode(
                _normalize_texts(train_negatives["model_answer"]),
                batch_size=64,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            if len(train_negatives) > 0
            else None
        )
        verifier = RetrievalVerifier(top_k=retrieval_top_k).fit(
            train_df,
            prompt_emb=prompt_emb[train_idx],
            answer_emb=answer_emb[train_idx],
            evidence_emb=evidence_emb[train_idx],
            type_names=train_types,
            negatives=train_negatives,
            negative_answer_emb=negative_answer_emb,
        )
        retrieval_train, _ = verifier.predict_proba(
            train_prompts,
            train_answers,
            train_types,
            prompt_emb[train_idx],
            answer_emb[train_idx],
        )
        retrieval_test, _ = verifier.predict_proba(
            test_prompts,
            test_answers,
            test_types,
            prompt_emb[test_idx],
            answer_emb[test_idx],
        )

        meta_train = _build_meta_features(
            lexical=lexical_train,
            semantic=semantic_train,
            qwen=qwen_train,
            gigachat=gigachat_train,
            prompt_risk=prompt_risk_train,
            retrieval=retrieval_train,
            prompts=train_prompts,
            answers=train_answers,
            type_names=train_types,
            lexical_weight=lexical_weight,
            semantic_weight=semantic_weight,
            qwen_weight=qwen_weight,
            gigachat_weight=gigachat_weight,
        )
        meta_test = _build_meta_features(
            lexical=lexical_test,
            semantic=semantic_test,
            qwen=qwen_test,
            gigachat=gigachat_test,
            prompt_risk=prompt_risk_test,
            retrieval=retrieval_test,
            prompts=test_prompts,
            answers=test_answers,
            type_names=test_types,
            lexical_weight=lexical_weight,
            semantic_weight=semantic_weight,
            qwen_weight=qwen_weight,
            gigachat_weight=gigachat_weight,
        )

        global_head = _fit_head(meta_train, labels[train_idx])
        type_heads: dict[str, SpecialistHead | None] = {name: None for name in QUESTION_TYPES}
        for type_name in QUESTION_TYPES:
            type_train_idx = np.array([idx for idx, current_type in enumerate(train_types) if current_type == type_name], dtype=np.int32)
            if len(type_train_idx) < 20 or len(np.unique(labels[train_idx][type_train_idx])) < 2:
                continue
            type_heads[type_name] = _fit_head(meta_train[type_train_idx], labels[train_idx][type_train_idx], max_iter=2_000)

        weighted_base_test = meta_test[:, 6]
        specialist_test = 0.45 * weighted_base_test + 0.55 * _predict_head(global_head, meta_test)
        for type_name in QUESTION_TYPES:
            selected = np.where(np.asarray(test_types) == type_name)[0]
            head = type_heads.get(type_name)
            if len(selected) > 0 and head is not None:
                specialist_test[selected] = 0.35 * weighted_base_test[selected] + 0.65 * _predict_head(head, meta_test[selected])

        weighted_base_train = meta_train[:, 6]
        specialist_train = 0.45 * weighted_base_train + 0.55 * _predict_head(global_head, meta_train)
        for type_name in QUESTION_TYPES:
            selected = np.where(np.asarray(train_types) == type_name)[0]
            head = type_heads.get(type_name)
            if len(selected) > 0 and head is not None:
                specialist_train[selected] = 0.35 * weighted_base_train[selected] + 0.65 * _predict_head(head, meta_train[selected])
        weighted_base_test = (
            lexical_weight * lexical_test
            + semantic_weight * semantic_test
            + qwen_weight * qwen_test
            + gigachat_weight * gigachat_test
        ).astype(np.float32)
        if decision_mode == "gigachat":
            if gigachat_weight <= 0.0:
                raise ValueError("decision_mode='gigachat' requires gigachat_weight > 0.")
            ensemble_proba = gigachat_test.astype(np.float32)
        elif decision_mode == "weighted_base":
            ensemble_proba = weighted_base_test
        else:
            specialist_threshold = _best_f1_threshold(labels[train_idx], specialist_train)
            ensemble_proba = _blend_gray_zone(
                specialist_proba=specialist_test.astype(np.float32),
                retrieval_proba=retrieval_test.astype(np.float32),
                multisample_proba=None,
                type_names=test_types,
                threshold=specialist_threshold,
                margin=gray_zone_margin,
            )

        truth = labels[test_idx]
        lexical_scores.append(float(average_precision_score(truth, lexical_test)))
        semantic_scores.append(float(average_precision_score(truth, semantic_test)))
        prompt_risk_scores.append(float(average_precision_score(truth, prompt_risk_test)))
        retrieval_scores.append(float(average_precision_score(truth, retrieval_test)))
        specialist_scores.append(float(average_precision_score(truth, specialist_test)))
        if qwen_weight > 0.0:
            qwen_scores.append(float(average_precision_score(truth, qwen_test)))
        if gigachat_weight > 0.0:
            gigachat_scores.append(float(average_precision_score(truth, gigachat_test)))
        ensemble_scores.append(float(average_precision_score(truth, ensemble_proba)))

    report: dict[str, float | list[float]] = {
        "lexical_fold_ap": lexical_scores,
        "semantic_fold_ap": semantic_scores,
        "prompt_risk_fold_ap": prompt_risk_scores,
        "retrieval_fold_ap": retrieval_scores,
        "specialist_fold_ap": specialist_scores,
        "lexical_mean_ap": float(np.mean(lexical_scores)),
        "semantic_mean_ap": float(np.mean(semantic_scores)),
        "prompt_risk_mean_ap": float(np.mean(prompt_risk_scores)),
        "retrieval_mean_ap": float(np.mean(retrieval_scores)),
        "specialist_mean_ap": float(np.mean(specialist_scores)),
        "ensemble_fold_ap": ensemble_scores,
        "ensemble_mean_ap": float(np.mean(ensemble_scores)),
    }
    if qwen_weight > 0.0:
        report["qwen_fold_ap"] = qwen_scores
        report["qwen_mean_ap"] = float(np.mean(qwen_scores))
    if gigachat_weight > 0.0:
        report["gigachat_fold_ap"] = gigachat_scores
        report["gigachat_mean_ap"] = float(np.mean(gigachat_scores))
    return report


def _resolve_answer_column(df: pd.DataFrame) -> str:
    if "model_answer" in df.columns:
        return "model_answer"
    if "answer" in df.columns:
        return "answer"
    raise ValueError("Input must contain either 'model_answer' or 'answer'.")


def _command_crossval(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.data)
    report = cross_validate(
        df,
        embedding_model_name=args.embedding_model,
        lexical_weight=args.lexical_weight,
        semantic_weight=args.semantic_weight,
        qwen_weight=args.qwen_weight,
        qwen_model_name=args.qwen_model,
        gigachat_weight=args.gigachat_weight,
        gigachat_model_dir=args.gigachat_model_dir,
        gray_zone_margin=args.gray_zone_margin,
        retrieval_top_k=args.retrieval_top_k,
        multisample_samples=args.multisample_samples,
        multisample_temperature=args.multisample_temperature,
        decision_mode=args.decision_mode,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


def _command_train(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.data)
    detector = GuardianEnsemble(
        embedding_model_name=args.embedding_model,
        lexical_weight=args.lexical_weight,
        semantic_weight=args.semantic_weight,
        qwen_weight=args.qwen_weight,
        qwen_model_name=args.qwen_model,
        gigachat_weight=args.gigachat_weight,
        gigachat_model_dir=args.gigachat_model_dir,
        gray_zone_margin=args.gray_zone_margin,
        retrieval_top_k=args.retrieval_top_k,
        multisample_samples=args.multisample_samples,
        multisample_temperature=args.multisample_temperature,
        decision_mode=args.decision_mode,
    ).fit(df)
    detector.save(args.model_dir)
    summary = {
        "embedding_model_name": detector.embedding_model_name,
        "qwen_model_name": detector.qwen_model_name,
        "gigachat_model_dir": detector.gigachat_model_dir,
        "lexical_weight": detector.lexical_weight,
        "semantic_weight": detector.semantic_weight,
        "qwen_weight": detector.qwen_weight,
        "gigachat_weight": detector.gigachat_weight,
        "gray_zone_margin": detector.gray_zone_margin,
        "retrieval_top_k": detector.retrieval_top_k,
        "multisample_samples": detector.multisample_samples,
        "multisample_temperature": detector.multisample_temperature,
        "decision_mode": detector.decision_mode,
        "threshold": detector.threshold,
        "rows": int(len(df)),
    }
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.model_dir) / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _command_score(args: argparse.Namespace) -> None:
    detector = GuardianEnsemble.load(args.model_dir)
    df = pd.read_csv(args.input)
    answer_column = _resolve_answer_column(df)
    prompts = _normalize_texts(df["prompt"])
    answers = _normalize_texts(df[answer_column])
    proba = detector.predict_proba(prompts, answers)

    output = df.copy()
    output["question_type"] = _question_types(prompts, answers)
    output["is_hallucination_proba"] = proba
    output["is_hallucination"] = proba >= detector.threshold
    output.to_csv(args.output, index=False)
    print(f"scored_rows={len(output)} threshold={detector.threshold:.4f} output={args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Guardian of Truth solution")
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    common.add_argument("--qwen-model", default=DEFAULT_QWEN_MODEL)
    common.add_argument("--gigachat-model-dir", default=DEFAULT_GIGACHAT_MODEL_DIR)
    common.add_argument("--lexical-weight", type=float, default=DEFAULT_LEXICAL_WEIGHT)
    common.add_argument("--semantic-weight", type=float, default=DEFAULT_SEMANTIC_WEIGHT)
    common.add_argument("--qwen-weight", type=float, default=DEFAULT_QWEN_WEIGHT)
    common.add_argument("--gigachat-weight", type=float, default=DEFAULT_GIGACHAT_WEIGHT)
    common.add_argument("--gray-zone-margin", type=float, default=DEFAULT_GRAY_ZONE_MARGIN)
    common.add_argument("--retrieval-top-k", type=int, default=DEFAULT_RETRIEVAL_TOP_K)
    common.add_argument("--multisample-samples", type=int, default=DEFAULT_MULTISAMPLE_SAMPLES)
    common.add_argument("--multisample-temperature", type=float, default=DEFAULT_MULTISAMPLE_TEMPERATURE)
    common.add_argument("--decision-mode", choices=["meta", "weighted_base", "gigachat"], default=DEFAULT_DECISION_MODE)

    crossval_parser = subparsers.add_parser("crossval", parents=[common])
    crossval_parser.add_argument("--data", required=True)
    crossval_parser.set_defaults(func=_command_crossval)

    train_parser = subparsers.add_parser("train", parents=[common])
    train_parser.add_argument("--data", required=True)
    train_parser.add_argument("--model-dir", required=True)
    train_parser.set_defaults(func=_command_train)

    score_parser = subparsers.add_parser("score")
    score_parser.add_argument("--model-dir", required=True)
    score_parser.add_argument("--input", required=True)
    score_parser.add_argument("--output", required=True)
    score_parser.set_defaults(func=_command_score)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
