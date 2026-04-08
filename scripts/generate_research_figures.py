from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "results" / "benchmark_summary.json"
FIGURES_DIR = ROOT / "figures"


def load_results() -> dict:
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def plot_progress(data: dict) -> None:
    experiments = data["experiments"]
    labels = [item["label"] for item in experiments]
    values = [item["ensemble_mean_ap"] for item in experiments]

    plt.figure(figsize=(10, 5.6))
    bars = plt.bar(labels, values, color=["#b7c9e2", "#99b9d9", "#7da2cf", "#d7b87d", "#8f6db0"])
    plt.ylabel("PR-AUC")
    plt.ylim(0.55, 0.85)
    plt.title("Public Benchmark Progression")
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.xticks(rotation=16, ha="right")
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.006, f"{value:.3f}", ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "benchmark_progress.png", dpi=220)
    plt.close()


def plot_components(data: dict) -> None:
    v2 = next(item for item in data["experiments"] if item["id"] == "neuroflex_v2_meta")
    names = ["Prompt risk", "Retrieval", "Specialist", "Gigachat", "Final meta"]
    values = [
        v2["prompt_risk_mean_ap"],
        v2["retrieval_mean_ap"],
        v2["specialist_mean_ap"],
        v2["gigachat_mean_ap"],
        v2["ensemble_mean_ap"],
    ]

    plt.figure(figsize=(9.4, 5.4))
    bars = plt.barh(names, values, color=["#d8cbb8", "#c8d8c8", "#d9b8b8", "#8f6db0", "#b5895a"])
    plt.xlabel("PR-AUC")
    plt.xlim(0.5, 0.85)
    plt.title("NeuroFlex v2 Component Comparison")
    plt.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, value in zip(bars, values):
        plt.text(value + 0.006, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "benchmark_components.png", dpi=220)
    plt.close()


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    data = load_results()
    plot_progress(data)
    plot_components(data)
    print("generated", FIGURES_DIR / "benchmark_progress.png")
    print("generated", FIGURES_DIR / "benchmark_components.png")


if __name__ == "__main__":
    main()
