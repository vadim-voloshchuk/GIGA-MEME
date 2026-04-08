from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_DIR = Path("/media/h102/ssd-2/models/GigaChat3-10B-A1.8B-bf16")
PROBE_LAYERS = [0, 5, 10, 15, 20, 25]


class FeatureAccumulator:
    def __init__(self, model, probe_layers: list[int] = PROBE_LAYERS):
        self.model = model
        self.probe_layers = probe_layers
        self._hooks = []
        self._hidden = {}

    def attach(self):
        self._hidden.clear()
        for idx in self.probe_layers:
            name = f"layer_{idx}"

            def _make(layer_name: str):
                def _fn(_, __, out):
                    hidden = out[0] if isinstance(out, tuple) else out
                    self._hidden[layer_name] = hidden.detach()

                return _fn

            self._hooks.append(self.model.model.layers[idx].register_forward_hook(_make(name)))

    def detach(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, *_):
        self.detach()

    def compute_features(self, logits: torch.Tensor, input_ids: torch.Tensor, answer_start: int) -> np.ndarray:
        seq_len = input_ids.shape[1]
        answer_logits = logits[0, answer_start - 1 : seq_len - 1, :].float()
        answer_ids = input_ids[0, answer_start:seq_len]
        log_probs = torch.log_softmax(answer_logits, dim=-1)
        token_lp = log_probs.gather(1, answer_ids.unsqueeze(1)).squeeze(-1)
        probs = torch.softmax(answer_logits, dim=-1)
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
        top1 = probs.max(dim=-1).values
        top5 = probs.topk(min(5, probs.shape[-1]), dim=-1).values.sum(dim=-1)

        uncertainty = [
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
        ]

        last_hidden = self._hidden[f"layer_{self.probe_layers[-1]}"][0]
        probe_vector = last_hidden[answer_start - 1].cpu().float().numpy()

        internal = []
        for idx in self.probe_layers:
            hidden = self._hidden[f"layer_{idx}"][0]
            internal.append(hidden[answer_start - 1].norm().item())
            internal.append(hidden[answer_start:seq_len].norm(dim=-1).mean().item())
            answer_hidden = hidden[answer_start - 1 : seq_len - 1].unsqueeze(0)
            with torch.no_grad():
                lens = self.model.lm_head(self.model.model.norm(answer_hidden)).float()
            lens_probs = torch.softmax(lens[0], dim=-1)
            lens_entropy = -(lens_probs * torch.log(lens_probs + 1e-10)).sum(dim=-1)
            internal.append(lens_entropy.mean().item())

        first_entropy = internal[2]
        last_entropy = internal[-1]
        internal.append(first_entropy - last_entropy)
        internal.append(last_entropy / (first_entropy + 1e-10))

        self._hidden.clear()
        return np.hstack(
            [
                np.asarray(uncertainty, dtype=np.float32),
                np.asarray(internal, dtype=np.float32),
                probe_vector.astype(np.float32),
            ]
        )


def preprocess(tokenizer: AutoTokenizer, prompt: str, answer: str) -> tuple[torch.Tensor, int]:
    prompt_messages = [{"role": "user", "content": prompt}]
    prompt_enc = tokenizer.apply_chat_template(prompt_messages, add_generation_prompt=True, tokenize=True)
    prompt_ids = prompt_enc["input_ids"] if isinstance(prompt_enc, dict) else prompt_enc
    answer_start = len(prompt_ids)

    full_messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    full_enc = tokenizer.apply_chat_template(full_messages, tokenize=True)
    token_ids = full_enc["input_ids"] if isinstance(full_enc, dict) else full_enc
    return torch.tensor([token_ids], dtype=torch.long, device="cuda"), answer_start


def main() -> None:
    df = pd.read_csv("knowledge_bench_public.csv")
    labels = df["is_hallucination"].astype(int).to_numpy()

    print("loading gigachat...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        device_map="cuda",
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    model.eval()
    print("loaded in", round(time.time() - t0, 2), "sec")

    accumulator = FeatureAccumulator(model)
    feature_rows = []
    t1 = time.time()
    for _, row in df.iterrows():
        token_ids, answer_start = preprocess(tokenizer, str(row.prompt), str(row.model_answer))
        with accumulator:
            with torch.no_grad():
                outputs = model(token_ids)
        feature_rows.append(accumulator.compute_features(outputs.logits, token_ids, answer_start))
        del outputs, token_ids
        torch.cuda.empty_cache()
    X = np.stack(feature_rows).astype(np.float32)
    print("gigachat sec/sample", round((time.time() - t1) / len(df), 4), "shape", X.shape)

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, labels), 1):
        scaler = StandardScaler()
        train_X = scaler.fit_transform(X[train_idx])
        test_X = scaler.transform(X[test_idx])
        clf = LogisticRegression(max_iter=4000, class_weight="balanced", solver="liblinear", random_state=42)
        clf.fit(train_X, labels[train_idx])
        pred = clf.predict_proba(test_X)[:, 1]
        score = average_precision_score(labels[test_idx], pred)
        scores.append(score)
        print("fold", fold, round(float(score), 4))
    print("gigachat_mean_ap", round(float(np.mean(scores)), 4), [round(float(s), 4) for s in scores])
    np.savez("artifacts/gigachat_probe_features_public.npz", X_gigachat=X)
    print("saved artifacts/gigachat_probe_features_public.npz", X.shape)


if __name__ == "__main__":
    main()
