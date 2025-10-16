import re
import pandas as pd
import textstat
from langdetect import detect

INPUT_FILE = "../src/data/processed/legal_dataset.csv"
OUTPUT_FILE = "../src/data/processed/legal_dataset_enriched.csv"


def extract_case_title(text):
    match = re.search(r"(.*?vs\.?.*?)\n", str(text), re.IGNORECASE)
    return match.group(1).strip() if match else None

def extract_date(text):
    match = re.search(r"(\d{1,2}\s+\w+\s+\d{4})", str(text))
    return match.group(1) if match else None

def extract_jurisdiction(text):
    if "supreme court" in str(text).lower():
        return "Supreme Court, India"
    elif "delhi high court" in str(text).lower():
        return "Delhi High Court"
    return "Unknown"

def extract_parties(title):
    if title and "vs" in title.lower():
        return [p.strip() for p in re.split(r"vs\.?", title, flags=re.IGNORECASE)]
    return None

def extract_attorney(text):
    match = re.search(r"Advocate\s+for\s+the\s+petitioner:\s*(.*)", str(text), re.IGNORECASE)
    return match.group(1).strip() if match else None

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

def extract_citations(text):
    matches = re.findall(r"(AIR\s*\d{4}.*?\)|SCC\s*\d+|Section\s*\d+|Article\s*\d+)", str(text), re.IGNORECASE)
    return "; ".join(matches) if matches else None

def extract_outcome(text):
    if re.search(r"appeal\s+allowed", str(text), re.IGNORECASE):
        return "Allowed"
    elif re.search(r"appeal\s+dismissed", str(text), re.IGNORECASE):
        return "Dismissed"
    elif re.search(r"appeal\s+partly\s+allowed", str(text), re.IGNORECASE):
        return "Partly Allowed"
    return None

def extract_keywords(text, top_n=5):
    words = re.findall(r"\b[A-Za-z]{5,}\b", str(text))  # only longer words
    freq = {}
    for w in words:
        w = w.lower()
        freq[w] = freq.get(w, 0) + 1
    keywords = sorted(freq, key=freq.get, reverse=True)[:top_n]
    return keywords

def compute_readability(text):
    try:
        return textstat.flesch_kincaid_grade(text) if text else None
    except:
        return None

def detect_language(text):
    try:
        return detect(text)
    except:
        return "unknown"

def extract_structure(text):
    sections = []
    if "facts" in str(text).lower():
        sections.append("Facts")
    if "issues" in str(text).lower():
        sections.append("Issues")
    if "decision" in str(text).lower() or "order" in str(text).lower():
        sections.append("Decision/Order")
    if not sections:
        sections.append("General")
    return sections

# ---------- Processing Pipeline ----------

def process_dataset(df):
    df["case_id"] = df["file_name"]
    df["doc_type"] = "Judgment"  # for now, all are judgments
    df["case_title"] = df["judgment_text"].apply(extract_case_title)
    df["date"] = df["judgment_text"].apply(extract_date)
    df["jurisdiction"] = df["judgment_text"].apply(extract_jurisdiction)
    df["parties_involved"] = df["case_title"].apply(extract_parties)
    df["attorney"] = df["judgment_text"].apply(extract_attorney)
    df["case_type"] = df["judgment_text"].apply(extract_case_type)
    df["citations"] = df["judgment_text"].apply(extract_citations)
    df["outcome"] = df["judgment_text"].apply(extract_outcome)
    df["keywords"] = df["judgment_text"].apply(extract_keywords)
    df["readability_score"] = df["judgment_text"].apply(compute_readability)
    df["language"] = df["judgment_text"].apply(detect_language)
    df["structure"] = df["judgment_text"].apply(extract_structure)
    df["permissions"] = "Public Record"
    df["summary_text"] = None  # placeholder for now
    return df

# ---------- Main ----------

if __name__ == "__main__":
    df = pd.read_csv(INPUT_FILE)
    print(f"[INFO] Loaded dataset with {len(df)} rows")

    df = process_dataset(df)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(f"[INFO] Enriched dataset saved to {OUTPUT_FILE}")
    print(df.head(3))
