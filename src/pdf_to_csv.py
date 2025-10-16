import os
import pdfplumber
import pandas as pd
from tqdm import tqdm

# Paths
RAW_DIR = "../archive/supreme_court_judgments/"
OUT_FILE = "data/processed/legal_dataset.csv"

def extract_text_from_pdfs(input_dir):
    records = []

    for root, _, files in os.walk(input_dir):
        for file in tqdm(files, desc=f"Processing PDFs in {input_dir}"):
            if file.lower().endswith(".pdf"):
                file_path = os.path.join(root, file)
                text = ""

                try:
                    with pdfplumber.open(file_path) as pdf:
                        for page in pdf.pages:
                            page_text = page.extract_text()
                            if page_text:
                                text += page_text + "\n"
                except Exception as e:
                    print(f"[ERROR] Could not process {file_path}: {e}")
                    continue

                records.append({
                    "file_name": file,
                    "file_path": file_path,
                    "judgment_text": text.strip()
                })

    return pd.DataFrame(records)

if __name__ == "__main__":
    df = extract_text_from_pdfs(RAW_DIR)
    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    df.to_csv(OUT_FILE, index=False, encoding="utf-8")
    print(f"[INFO] Saved extracted dataset to {OUT_FILE}")
    print(df.head())
