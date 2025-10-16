# Legal Aid — Supreme Court Judgments Project

This repository contains tools to extract, enrich, summarize, and analyze Supreme Court judgments (India). It includes scripts to extract text from PDFs, enrich metadata, run NLP summarization, and build basic ML models.

## Structure

- `archive/` — raw PDF judgments (not checked into git)
- `data/` — processed datasets and outputs (not checked into git)
- `src/` — source scripts

## Quick start

1. Create and activate a Python virtual environment

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

2. Install dependencies

```powershell
pip install -r requirements.txt
```

3. Run the pipeline

```powershell
python src\pdf_to_csv.py
python src\enriched_metadata.py
python src\nlp_models.py
python src\ml_data.py
python src\classification_evaluation.py
python src\visualize_results.py
```

## Notes

- Large files and PDFs are excluded via `.gitignore`.
- For GPU usage, you will need a compatible GPU and drivers; some libraries (cuML) are Linux-only.

## License

MIT
