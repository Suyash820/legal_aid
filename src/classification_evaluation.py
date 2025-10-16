#!/usr/bin/env python3
"""
Classification Metrics Evaluation Script
Author: Suyash Jha

Loads predictions and true labels from CSV files and prints accuracy, precision, recall, and F1 score.
"""

import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# -------------------------------
# 1️⃣ Load Predictions & Labels
# -------------------------------
def load_preds_labels(preds_path: str, y_true_col: str, y_pred_col: str):
    df = pd.read_csv(preds_path)
    y_true = df[y_true_col]
    y_pred = df[y_pred_col]
    return y_true, y_pred

# -------------------------------
# 2️⃣ Print Metrics
# -------------------------------
def print_classification_metrics(y_true, y_pred):
    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, average='weighted'))
    print("Recall:", recall_score(y_true, y_pred, average='weighted'))
    print("F1 Score:", f1_score(y_true, y_pred, average='weighted'))

# -------------------------------
# 3️⃣ Main Function
# -------------------------------
if __name__ == "__main__":
    # Example: evaluate SVM predictions
    PREDS_PATH = "../src/data/outputs/svm_preds.csv"
    Y_TRUE_COL = "y_test"
    Y_PRED_COL = "y_pred_svm"

    y_true, y_pred = load_preds_labels(PREDS_PATH, Y_TRUE_COL, Y_PRED_COL)
    print_classification_metrics(y_true, y_pred)
