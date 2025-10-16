#!/usr/bin/env python3
"""
Justice & Legal Aid — Visualization of Evaluation Results
Author: Suyash Jha

Generates visual comparisons of ROUGE, BLEU, and Readability metrics
from the evaluation_results.json file.
"""

import json
import os
import matplotlib.pyplot as plt
import seaborn as sns


# -------------------------------
# 1️⃣ Load Evaluation Results
# -------------------------------
def load_results(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Results file not found at: {path}")
    with open(path, "r", encoding="utf-8") as f:
        results = json.load(f)
    return results


# -------------------------------
# 2️⃣ Plot ROUGE & BLEU Scores
# -------------------------------
def plot_rouge_bleu(results: dict, out_dir: str):
    rouge = results["ROUGE"]
    bleu = results["BLEU"]

    # Combine for visualization
    metrics = list(rouge.keys()) + ["BLEU"]
    scores = list(rouge.values()) + [bleu]

    plt.figure(figsize=(8, 5))
    sns.barplot(x=metrics, y=scores, palette="crest")
    plt.title("ROUGE & BLEU Scores for Summarization Model", fontsize=14, fontweight="bold")
    plt.ylabel("Score")
    plt.xlabel("Metric")
    plt.ylim(0, 1)
    plt.grid(axis="y", linestyle="--", alpha=0.6)

    os.makedirs(out_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "rouge_bleu_scores.png"))
    plt.close()
    print("[INFO] Saved: rouge_bleu_scores.png")


# -------------------------------
# 3️⃣ Plot Readability Comparison
# -------------------------------
def plot_readability(results: dict, out_dir: str):
    readability = results["Readability"]

    categories = ["Original Text", "Simplified Text"]
    values = [
        readability["avg_readability_original"],
        readability["avg_readability_simplified"]
    ]

    plt.figure(figsize=(6, 5))
    sns.barplot(x=categories, y=values, palette="flare")
    plt.title("Readability Comparison (Flesch Reading Ease)", fontsize=14, fontweight="bold")
    plt.ylabel("Readability Score (0-100)")
    plt.ylim(0, 100)
    plt.grid(axis="y", linestyle="--", alpha=0.6)

    # Add improvement text
    improvement = readability["improvement"]
    plt.text(0.5, 90, f"Improvement: +{improvement:.2f}", ha="center", fontsize=11, color="green")

    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, "readability_comparison.png"))
    plt.close()
    print("[INFO] Saved: readability_comparison.png")


# -------------------------------
# 4️⃣ Main Function
# -------------------------------
def visualize_all(input_path: str, out_dir: str):
    print(f"[INFO] Loading results from {input_path}")
    results = load_results(input_path)

    plot_rouge_bleu(results, out_dir)
    plot_readability(results, out_dir)

    print(f"\n✅ Visualization complete! Charts saved in: {out_dir}\n")


# -------------------------------
# 5️⃣ Run as Script
# -------------------------------
if __name__ == "__main__":
    INPUT_PATH = "../data/outputs/evaluation_results.json"
    OUTPUT_DIR = "../data/outputs/visuals"

    visualize_all(INPUT_PATH, OUTPUT_DIR)
