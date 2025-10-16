# Run the full data pipeline (PowerShell)
python .\pdf_to_csv.py
python .\enriched_metadata.py
python .\nlp_models.py
python .\ml_data.py
python .\classification_evaluation.py
python .\visualize_results.py
