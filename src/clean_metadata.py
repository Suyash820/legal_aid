import re
import pandas as pd
import textstat

INPUT_FILE = "data/processed/legal_dataset.csv"
OUTPUT_FILE = "data/processed/legal_dataset_enriched.csv"

# ---------- Metadata Extraction Functions ----------

def extract_case_title(text):
    match = re.search(r"(.*?vs\.?.*?)\n", str(text), re.IGNORECASE)
    return match.group(1).strip() if match else None

def extract_date(text):
    match = re.search(r"(\d{1,2}\s+\w+\s+\d{4})", str(text))
    return match.group(1) if match else None

def extract_bench(text):
    match = re.search(r"Coram:?(.*)", str(text), re.IGNORECASE)
    return match.group(1).strip() if match else None

def extract_citations(text):
    matches = re.findall(r"\[\d{4}\].*?\)", str(text))  # e.g., [1973] AIR 1461 (SC)
    return "; ".join(matches) if matches else None

def extract_parties(title):
    if title and "vs" in title.lower():
        return [p.strip() for p in re.split(r"vs\.?", title, flags=re.IGNORECASE)]
    return None

def extract_case_type(text):
    text = str(text).lower()
    if "article 21" in text or "fundamental rights" in text:
        return "Constitutional Law"
    elif "ipc 302" in text or "murder" in text:
        return "Criminal Law"
    elif "contract" in text or "agreement" in text:
        return "Civil Law"
    elif "tax" in text:
        return "Tax Law"
    else:
        return "Other"

def extract_sections(text):
    return re.findall(r"(IPC\s*\d+|Section\s*\d+|Article\s*\d+)", str(text), re.IGNORECASE)

def extract_outcome(text):
    if re.search(r"appeal\s+allowed", str(text), re.IGNORECASE):
        return "Allowed"
    elif re.search(r"appeal\s+dismissed", str(text), re.IGNORECASE):
        return "Dismissed"
    elif re.search(r"appeal\s+partly\s+allowed", str(text), re.IGNORECASE):
        return "Partly Allowed"
    return None

def extract_key_clauses(text):
    return re.findall(r"\b(shall|must|may|entitled to)\b.*?[.;]", str(text), re.IGNORECASE)

def compute_readability(text):
    return textstat.flesch_kincaid_grade(text) if text else None

# ---------- Processing Pipeline ----------

def process_dataset(df):
    df["case_title"] = df["judgment_text"].apply(extract_case_title)
    df["date"] = df["judgment_text"].apply(extract_date)
    df["bench"] = df["judgment_text"].apply(extract_bench)
    df["citations"] = df["judgment_text"].apply(extract_citations)

    df["parties_involved"] = df["case_title"].apply(extract_parties)
    df["case_type"] = df["judgment_text"].apply(extract_case_type)
    df["sections_referred"] = df["judgment_text"].apply(extract_sections)
    df["outcome"] = df["judgment_text"].apply(extract_outcome)
    df["key_clauses"] = df["judgment_text"].apply(extract_key_clauses)
    df["readability_score"] = df["judgment_text"].apply(compute_readability)

    # Add doc type (for now everything is Judgment, later extend to Petitions/Contracts)
    df["doc_template"] = "Judgment"

    return df

# ---------- Main ----------

if __name__ == "__main__":
    df = pd.read_csv(INPUT_FILE)
    print(f"[INFO] Loaded dataset with {len(df)} rows")

    df = process_dataset(df)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(f"[INFO] Enriched dataset saved to {OUTPUT_FILE}")
    print(df.head(3))
