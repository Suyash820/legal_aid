#!/usr/bin/env python3
"""
Justice & Legal Aid — Evaluation Script
Evaluates Summarization & Simplification Models using ROUGE, BLEU, and Readability Metrics
Author: Suyash Jha
"""

import os
import json
import pandas as pd
from tqdm import tqdm
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import textstat


# -------------------------------
# 1️⃣ Load the Generated Dataset
# -------------------------------
def load_generated_dataset(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Generated file not found at: {path}")
    df = pd.read_csv(path)
    expected_cols = {"text", "summary", "simplified_text"}
    if not expected_cols.issubset(set(df.columns)):
        raise ValueError(f"Dataset must contain columns: {expected_cols}")
    return df


# -------------------------------
# 2️⃣ Compute ROUGE Scores
# -------------------------------
def compute_rouge(df: pd.DataFrame, ref_col="text", pred_col="summary"):
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = {"rouge1": [], "rouge2": [], "rougeL": []}

    tqdm.pandas(desc="Computing ROUGE")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        ref, pred = str(row[ref_col]), str(row[pred_col])
        result = scorer.score(ref, pred)
        for key in scores:
            scores[key].append(result[key].fmeasure)

    return {key: sum(vals)/len(vals) for key, vals in scores.items()}


# -------------------------------
# 3️⃣ Compute BLEU Score
# -------------------------------
def compute_bleu(df: pd.DataFrame, ref_col="text", pred_col="summary"):
    smoothie = SmoothingFunction().method4
    bleu_scores = []

    tqdm.pandas(desc="Computing BLEU")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        ref_tokens = str(row[ref_col]).split()
        pred_tokens = str(row[pred_col]).split()
        bleu = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smoothie)
        bleu_scores.append(bleu)

    return sum(bleu_scores) / len(bleu_scores)


# -------------------------------
# 4️⃣ Compute Readability Comparison
# -------------------------------
def compute_readability(df: pd.DataFrame):
    readability = {"original": [], "simplified": []}

    tqdm.pandas(desc="Computing Readability")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        orig = str(row["text"])
        simp = str(row["simplified_text"])

        readability["original"].append(textstat.flesch_reading_ease(orig))
        readability["simplified"].append(textstat.flesch_reading_ease(simp))

    avg_orig = sum(readability["original"]) / len(readability["original"])
    avg_simp = sum(readability["simplified"]) / len(readability["simplified"])

    return {
        "avg_readability_original": avg_orig,
        "avg_readability_simplified": avg_simp,
        "improvement": avg_simp - avg_orig,
    }


# -------------------------------
# 5️⃣ Main Evaluation Function
# -------------------------------
def evaluate_all(input_path: str, out_path: str):
    print(f"[INFO] Loading dataset from {input_path}")
    df = load_generated_dataset(input_path)

    print("[INFO] Computing metrics...")

    rouge_scores = compute_rouge(df)
    bleu_score = compute_bleu(df)
    readability = compute_readability(df)

    results = {
        "ROUGE": rouge_scores,
        "BLEU": bleu_score,
        "Readability": readability,
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Evaluation complete. Results saved to: {out_path}\n")
    print(json.dumps(results, indent=2))


# -------------------------------
# 6️⃣ Run as Script
# -------------------------------
if __name__ == "__main__":
    INPUT_PATH = "../src/data/processed/legal_simplified_summary.csv"
    OUTPUT_PATH = "../data/outputs/evaluation_results.json"

    evaluate_all(INPUT_PATH, OUTPUT_PATH)
