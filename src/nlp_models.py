#!/usr/bin/env python3


import os
import pandas as pd
from transformers import T5ForConditionalGeneration, T5Tokenizer, pipeline
from tqdm import tqdm



#  Load Dataset

def load_dataset(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    if "text" not in df.columns:
        # Adjust for your column names
        possible_text_cols = [c for c in df.columns if "doc" in c.lower() or "text" in c.lower()]
        if possible_text_cols:
            df = df.rename(columns={possible_text_cols[0]: "text"})
        else:
            raise ValueError("No text column found in dataset.")
    return df


# Initialize Models
def load_models(model_name="t5-small"):
    import torch
    device = 0 if torch.cuda.is_available() else -1  # 0 = first GPU, -1 = CPU
    device_name = "GPU" if device == 0 else "CPU"
    
    print(f"[INFO] Loading model: {model_name} on {device_name}")

    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)

    summarizer = pipeline("text-generation", model=model, tokenizer=tokenizer, device=device)
    
    if device == 0:
        model.to("cuda")  # explicitly move model to GPU memory

    return summarizer, tokenizer, model


#   Summarization Function
def truncate_text(text, max_tokens=512):
    # Truncate text to roughly max_tokens words (not exact tokens, but close)
    words = text.split()
    if len(words) > max_tokens:
        return ' '.join(words[:max_tokens])
    return text

def generate_summary(summarizer, text: str, max_len=200, min_len=60) -> str:
    try:
        short_text = truncate_text(text, 512)
        # T5 requires the prefix "summarize: " 
        short_text = "summarize: " + short_text
        result = summarizer(short_text, max_length=max_len, min_length=min_len, do_sample=False)
        # Using text-generation returns 'generated_text' instead of 'summary_text'
        return result[0]["generated_text"]
    except Exception as e:
        return f"[ERROR: {e}]"


# Simplification Function (Reusing T5)
def simplify_text(tokenizer, model, text: str, max_len=256) -> str:
    try:
        short_text = truncate_text(text, 512)
        input_text = "simplify: " + short_text
        input_ids = tokenizer.encode(input_text, return_tensors="pt", truncation=True, max_length=512)
        outputs = model.generate(input_ids, max_length=max_len, num_beams=4, early_stopping=True)
        return tokenizer.decode(outputs[0], skip_special_tokens=True)
    except Exception as e:
        return f"[ERROR: {e}]"


#   Process Dataset
def process_dataset(input_path: str, output_path: str, model_name="t5-small", limit=50):
    df = load_dataset(input_path)
    summarizer, tokenizer, model = load_models(model_name)

    print(f"[INFO] Generating summaries & simplifications for {len(df)} rows...")

    df = df.head(limit).copy()  # limit for testing
    tqdm.pandas()

    df["summary"] = df["text"].progress_apply(lambda x: generate_summary(summarizer, str(x)))
    df["simplified_text"] = df["text"].progress_apply(lambda x: simplify_text(tokenizer, model, str(x)))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[INFO] Processed dataset saved at: {output_path}")


#   Main Function
if __name__ == "__main__":
    INPUT_PATH = "data/processed/legal_dataset_enriched.csv"
    OUTPUT_PATH = "data/outputs/legal_simplified_summary.csv"

    process_dataset(
        input_path=INPUT_PATH,
        output_path=OUTPUT_PATH,
        model_name="t5-small",   # You can change to "t5-base" or "google/flan-t5-base"
        limit=30                 # limit to first 30 for quick run
    )
