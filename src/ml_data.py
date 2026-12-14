import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE

def run_models(input_csv, out_dir):
    df = pd.read_csv(input_csv)

    # --- Add missing features if not present ---
    if "num_citations" not in df.columns:
        df["num_citations"] = df["citations"].apply(lambda x: len(str(x).split(";")) if pd.notnull(x) else 0) if "citations" in df.columns else 0
    if "num_words" not in df.columns:
        text_col = "judgment_text"
        if text_col in df.columns:
            df["num_words"] = df[text_col].apply(lambda x: len(str(x).split()))
        else:
            df["num_words"] = 0
    if "num_chars" not in df.columns:
        text_col = "judgment_text"
        if text_col in df.columns:
            df["num_chars"] = df[text_col].apply(lambda x: len(str(x)))
        else:
            df["num_chars"] = 0
    if "year" not in df.columns:
        date_col = "date" if "date" in df.columns else (df.columns[df.columns.str.contains("date")][0] if any(df.columns.str.contains("date")) else None)
        if date_col:
            df["year"] = pd.to_datetime(df[date_col], errors="coerce").dt.year
        else:
            df["year"] = 0
    # --- Add more features ---
    if "readability_score" in df.columns:
        df["readability"] = df["readability_score"]
    if "outcome" in df.columns:
        df["is_allowed"] = df["outcome"].apply(lambda x: 1 if str(x).lower() == "allowed" else 0)
    if "jurisdiction" in df.columns:
        df["is_supreme_court"] = df["jurisdiction"].apply(lambda x: 1 if "supreme" in str(x).lower() else 0)

    # ---------------- Linear Regression ----------------
    features_reg = ["num_citations", "num_chars", "year", "readability", "is_allowed", "is_supreme_court"]  # removed num_words to prevent leakage
    X = df[features_reg].fillna(0)
    y = df["num_words"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(X_train)
    X_train_sc = scaler.transform(X_train)
    X_test_sc = scaler.transform(X_test)

    lr = LinearRegression().fit(X_train_sc, y_train)
    y_pred_lr = lr.predict(X_test_sc)
    print("\n--- Linear Regression ---")
    print(f"MSE: {mean_squared_error(y_test, y_pred_lr):.2f}")
    print(f"R²: {r2_score(y_test, y_pred_lr):.3f}")

    # ---------------- Logistic Regression ----------------
    df["is_civil"] = df["judgment_text"].str.contains("Civil", case=False, na=False).astype(int)
    features_clf = ["num_citations", "num_words", "num_chars", "year", "readability", "is_allowed", "is_supreme_court"]
    Xc = df[features_clf].fillna(0)
    yc = df["is_civil"]

    Xc_train, Xc_test, yc_train, yc_test = train_test_split(Xc, yc, test_size=0.2, random_state=42, stratify=yc)
    scaler_c = StandardScaler().fit(Xc_train)
    Xc_train_sc = scaler_c.transform(Xc_train)
    Xc_test_sc = scaler_c.transform(Xc_test)

    logreg = LogisticRegression(max_iter=1000, class_weight='balanced').fit(Xc_train_sc, yc_train)
    y_pred_log = logreg.predict(Xc_test_sc)
    print("\n--- Logistic Regression ---")
    print(classification_report(yc_test, y_pred_log))
    print("Accuracy:", accuracy_score(yc_test, y_pred_log))

    # ---------------- SVM ----------------
    df["case_type"] = df["judgment_text"].apply(lambda t: "Criminal" if "IPC" in str(t) else "Civil")
    le = LabelEncoder()
    y_multi = le.fit_transform(df["case_type"])
    Xm = df[features_clf].fillna(0)

    Xm_train, Xm_test, ym_train, ym_test = train_test_split(Xm, y_multi, test_size=0.2, random_state=42, stratify=y_multi)
    scaler_m = StandardScaler().fit(Xm_train)
    Xm_train_sc = scaler_m.transform(Xm_train)
    Xm_test_sc = scaler_m.transform(Xm_test)

    # --- SMOTE oversampling for SVM ---
    smote = SMOTE()
    Xm_train_sc, ym_train = smote.fit_resample(Xm_train_sc, ym_train)
    svm = SVC(kernel="rbf", probability=True, class_weight='balanced').fit(Xm_train_sc, ym_train)
    y_pred_svm = svm.predict(Xm_test_sc)
    print("\n--- SVM ---")
    print(classification_report(ym_test, y_pred_svm, target_names=le.classes_))
    print("Accuracy:", accuracy_score(ym_test, y_pred_svm))
    print("Confusion Matrix:\n", confusion_matrix(ym_test, y_pred_svm))

    # --- Random Forest for feature importances ---
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf.fit(Xm_train_sc, ym_train)
    importances = rf.feature_importances_
    print("\n--- Feature Importances (Random Forest) ---")
    for feat, imp in zip(features_clf, importances):
        print(f"{feat}: {imp:.4f}")

    os.makedirs(out_dir, exist_ok=True)
    import joblib
    joblib.dump(svm, os.path.join(out_dir, "svm_model.pkl"))
    pd.DataFrame({"y_test": y_test, "y_pred_lr": y_pred_lr}).to_csv(os.path.join(out_dir, "linear_preds.csv"), index=False)
    pd.DataFrame({"y_test": yc_test, "y_pred_log": y_pred_log}).to_csv(os.path.join(out_dir, "logistic_preds.csv"), index=False)
    pd.DataFrame({"y_test": ym_test, "y_pred_svm": y_pred_svm}).to_csv(os.path.join(out_dir, "svm_preds.csv"), index=False)
    print(f"[INFO] Saved predictions and model to {out_dir}")

if __name__ == "__main__":
    run_models("../src/data/processed/legal_dataset_enriched.csv", "../src/data/outputs")
