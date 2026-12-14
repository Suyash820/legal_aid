# regex_field_extractor.py
import re
import datetime

def extract_date(text: str):
    patterns = [
        r"(\d{4}-\d{2}-\d{2})",
        r"(\d{2}-\d{2}-\d{4})",
        r"(\d{1,2}\s+[A-Za-z]+\s+\d{4})"
    ]
    for p in patterns:
        m = re.search(p, text)
        if m:
            raw = m.group(1)
            for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d %B %Y"):
                try:
                    return str(datetime.datetime.strptime(raw, fmt).date())
                except:
                    pass
    return str(datetime.date.today())

# ✅ NEW
def extract_pair_from_and(text):
    m = re.search(
        r"([A-Za-z ]+)\s+from\s+([A-Za-z ]+)\s+(?:and|&)\s+([A-Za-z ]+)\s+from\s+([A-Za-z ]+)",
        text,
        re.IGNORECASE
    )
    if m:
        return {
            "party1_name": m.group(1).strip(),
            "party1_address": m.group(2).strip(),
            "party2_name": m.group(3).strip(),
            "party2_address": m.group(4).strip(),
        }
    return {}

def extract_between_names(text):
    m = re.search(r"between ([A-Za-z ]+) and ([A-Za-z ]+)", text, re.IGNORECASE)
    if m:
        return {
            "party1_name": m.group(1).strip(),
            "party2_name": m.group(2).strip(),
        }
    return {}

def extract_purpose(text):
    m = re.search(r"(purpose|regarding|about)[ :]+(.+)", text, re.IGNORECASE)
    if m:
        return {"purpose": m.group(2).strip()}
    first = text.split(".")[0]
    return {"purpose": first.strip()}

def extract_validity(text):
    m = re.search(r"valid\s+for\s+(\d+)\s*(years|months)?", text, re.IGNORECASE)
    if m:
        return {"validity_period": m.group(1)}
    return {}

def extract_fields_regex(text):
    fields = {}
    fields.update({"date": extract_date(text)})
    fields.update(extract_pair_from_and(text))
    fields.update(extract_between_names(text))
    fields.update(extract_validity(text))
    fields.update(extract_purpose(text))
    return {k: v for k, v in fields.items() if v}
