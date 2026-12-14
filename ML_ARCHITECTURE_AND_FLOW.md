# Machine Learning, NLP & AI Architecture Guide

This document explains all **Machine Learning (ML)**, **Natural Language Processing (NLP)**, **Retrieval-Augmented Generation (RAG)**, and **Agentic AI** concepts used across the **Legal Aid** project, along with how data flows through both the **offline training/evaluation pipeline** and the **online real-time assistant**.

---

## 1. High-Level System & ML Flow

The project is split into two connected lifecycles:
1. **Offline Batch Pipeline** — Extracts raw Supreme Court judgment PDFs, engineers linguistic/structural features, runs Transformer summarization/simplification, trains classical ML classifiers/regressors, evaluates outputs, and indexes embeddings into ChromaDB.
2. **Online Inference & Agentic Flow** — Serves real-time user queries through FastAPI, routes intent via a LangGraph ReAct agent (Groq LLM), retrieves semantic precedents from ChromaDB, summarizes legal text, drafts templates, and serves classical ML predictions.

```mermaid
flowchart TD
    subgraph Offline["1. Offline Data, NLP & ML Pipeline"]
        A["Raw Judgment PDFs"] -->|pdfplumber| B["src/pdf_to_csv.py<br/>legal_dataset.csv"]
        B -->|Regex, TF Keywords, textstat, langdetect| C["src/enriched_metadata.py<br/>legal_dataset_enriched.csv"]
        C -->|T5-Small Encoder-Decoder| D["src/nlp_models.py<br/>legal_simplified_summary.csv"]
        C -->|StandardScaler, SMOTE, LR, LogReg, SVM, RF| E["src/ml_data.py<br/>svm_model.pkl & preds CSVs"]
        D -->|ROUGE, BLEU, Flesch Reading Ease| F["src/evaluation.py & visualize_results.py<br/>evaluation_results.json & PNGs"]
        E -->|Accuracy, Precision, Recall, F1| G["src/classification_evaluation.py"]
        D -->|all-MiniLM-L6-v2 ONNX Embeddings| H["scripts/init_chromadb.py<br/>data/chroma_db (HNSW Vector Store)"]
    end

    subgraph Online["2. Online Real-Time Inference & Agent Flow"]
        U["Next.js Frontend<br/>frontend/src/app/page.tsx"] -->|POST /api/chat| API["FastAPI Backend<br/>src/api/main.py"]
        API --> AG["LangGraph ReAct Agent<br/>src/api/services/agent.py"]
        AG <-->|MemorySaver thread_id| MEM["Session Conversation State"]
        AG <-->|ChatGroq qwen/qwen3.8-27b| LLM["Groq Cloud LLM"]
        AG -->|Tool: search_legal_cases| H
        AG -->|Tool: summarize_legal_text| SUM["Local T5-small OR Groq LLM Fallback"]
        AG -->|Tool: draft_legal_document| TPL["Template Engine<br/>src/generator_core.py"]
        U -->|POST /api/document/export-pdf| PDF["ReportLab PDF Export<br/>src/api/routers/document.py"]
        API -->|POST /api/ml/classify| MLAPI["Saved SVM Classifier<br/>src/api/routers/ml.py"]
    end
```

---

## 2. Stage-by-Stage ML & NLP Concepts

### Stage 1: Document Ingestion & Rule-Based NLP Feature Engineering
**Files:** [`src/pdf_to_csv.py`](src/pdf_to_csv.py), [`src/enriched_metadata.py`](src/enriched_metadata.py), [`src/clean_metadata.py`](src/clean_metadata.py)

Before statistical ML or neural models can run, unstructured Supreme Court PDFs are converted into structured tabular records and enriched using classical NLP heuristics:

1. **PDF Text Extraction (`pdfplumber`)**
   - Iterates page-by-page through raw PDF judgments and concatenates extracted text into `legal_dataset.csv`.
2. **Pattern-Based Named Entity & Metadata Extraction (Regular Expressions)**
   - Extracts structured legal attributes without needing a heavy NER model:
     - `case_title` (matching `"Party A vs Party B"` headers) and `parties_involved`
     - `date`, `attorney` (`Advocate for the petitioner: ...`), `bench` (`Coram: ...` in `clean_metadata.py`)
     - `citations` (`AIR`, `SCC`, `Section`, `Article`)
     - `outcome` (`Allowed`, `Dismissed`, `Partly Allowed`)
     - `case_type` via domain keyword rules (`Constitutional Law`, `Criminal Law`, `Civil Law`, `Tax Law`, `Other`)
3. **Term-Frequency (TF) Keyword Extraction**
   - `extract_keywords()` tokenizes words of length $\ge 5$ (`\b[A-Za-z]{5,}\b`), computes word counts across the judgment, and selects the top $N=5$ most frequent terms.
4. **Linguistic Readability Scoring (`textstat`)**
   - `compute_readability()` computes the **Flesch-Kincaid Grade Level** (`textstat.flesch_kincaid_grade`), quantifying the education level required to understand dense legal prose.
5. **Language Identification (`langdetect`)**
   - `detect_language()` infers the document language statistically using character n-gram profiles.
6. **Derived Tabular Features (`src/ml_data.py`)**
   - Engineers numeric features for downstream ML models:
     - `num_citations`, `num_words`, `num_chars`, `year`
     - Binary indicators: `is_allowed`, `is_supreme_court`, `is_civil`

---

### Stage 2: Sequence-to-Sequence Transformer NLP (`T5`)
**Files:** [`src/nlp_models.py`](src/nlp_models.py), [`src/document_generator.py`](src/document_generator.py)

To transform long, complex judgments into readable summaries and plain-language explanations, the pipeline uses **T5 (Text-To-Text Transfer Transformer)** (`t5-small` via HuggingFace `transformers` + PyTorch):

1. **Encoder-Decoder Architecture**
   - Unlike decoder-only LLMs, T5 uses a bidirectional encoder to build contextual representations of the source judgment and an autoregressive decoder to generate the target text.
   - Hardware-aware device placement automatically selects GPU (`cuda`, `device=0`) if available or falls back to CPU (`device=-1`).
2. **Task-Prefix Prompting (Multi-Task Text-to-Text)**
   - T5 treats every NLP task as text-to-text by prepending a task prefix:
     - `"summarize: <text>"` in `generate_summary()`
     - `"simplify: <text>"` in `simplify_text()`
     - `"improve legal language: <text>"` in `polish_with_ai()` (`src/document_generator.py`)
3. **Context Window Truncation**
   - Because standard `t5-small` has a 512-token input limit, `truncate_text(text, max_tokens=512)` slices long judgments to the first 512 words and sets `truncation=True, max_length=512` in the tokenizer.
4. **Decoding Strategies (Greedy vs. Beam Search)**
   - **Summarization (`generate_summary`)**: Uses deterministic greedy decoding (`do_sample=False`, `min_length=60`, `max_length=200`).
   - **Text Simplification & Polishing (`simplify_text`, `polish_with_ai`)**: Uses **Beam Search** (`num_beams=4`, `early_stopping=True`) to explore the top 4 candidate token sequences at each step and select the highest-probability sequence overall.

---

### Stage 3: Classical Supervised Machine Learning & Imbalanced Learning
**Files:** [`src/ml_data.py`](src/ml_data.py), [`src/api/routers/ml.py`](src/api/routers/ml.py)

`src/ml_data.py` builds predictive models over the engineered tabular features (`["num_citations", "num_words", "num_chars", "year", "readability", "is_allowed", "is_supreme_court"]`):

1. **Train/Test Splitting & Leakage Prevention**
   - Uses an 80/20 split (`train_test_split(..., test_size=0.2, random_state=42)`).
   - For classification tasks, **Stratified Splitting** (`stratify=yc` / `stratify=y_multi`) preserves class ratios across train and test sets.
   - **Data Leakage Prevention**: When predicting `num_words` in Linear Regression, `num_words` is explicitly excluded from `features_reg`.
2. **Feature Standardization (`StandardScaler`)**
   - Applies z-score normalization ($z = \frac{x - \mu}{\sigma}$).
   - Crucially, the scaler is **fit only on `X_train`** and then applied to `X_test`, preventing test-set statistics from leaking into training. This is essential for scale-sensitive algorithms like **SVM** and **Logistic Regression**.
3. **Label Encoding (`LabelEncoder`)**
   - Maps string class labels (`"Civil"`, `"Criminal"` derived from `"IPC"` presence) to integer targets (`0`, `1`).
4. **Handling Class Imbalance (`SMOTE` + Cost-Sensitive Weights)**
   - Legal datasets are often skewed toward one case category. Two complementary techniques are applied:
     - **SMOTE (Synthetic Minority Over-sampling Technique)** (`imblearn.over_sampling.SMOTE`): Generates synthetic minority-class samples in the scaled feature space *only on the training split* (`Xm_train_sc, ym_train`) by interpolating between k-nearest minority neighbors.
     - **Cost-Sensitive Learning (`class_weight='balanced'`)**: Scales the loss penalty inversely proportional to class frequency in Logistic Regression, SVM, and Random Forest.
5. **Supervised Algorithms Used**:
   - **Linear Regression (`LinearRegression`)**: Continuous regression predicting judgment length (`num_words`) from citation count, character count, year, readability, outcome, and court level.
   - **Logistic Regression (`LogisticRegression(max_iter=1000, class_weight='balanced')`)**: Linear binary classifier predicting `is_civil`.
   - **Support Vector Machine (`SVC(kernel="rbf", probability=True, class_weight='balanced')`)**:
     - Uses the **Radial Basis Function (RBF) kernel** to project tabular features into a higher-dimensional space, learning non-linear decision boundaries between `"Civil"` and `"Criminal"` cases.
     - Saved via `joblib.dump()` to `svm_model.pkl` and served in production via `POST /api/ml/classify` in [`src/api/routers/ml.py`](src/api/routers/ml.py).
   - **Random Forest (`RandomForestClassifier(n_estimators=100, class_weight='balanced')`)**:
     - Ensemble of 100 decision trees using bagging and random feature subsets. Used to compute **Gini-based Feature Importances** (`rf.feature_importances_`) to rank which metadata features best distinguish Civil vs. Criminal cases.

---

### Stage 4: Offline Model & NLG Evaluation
**Files:** [`src/evaluation.py`](src/evaluation.py), [`src/classification_evaluation.py`](src/classification_evaluation.py), [`src/visualize_results.py`](src/visualize_results.py), [`data/outputs/evaluation_results.json`](data/outputs/evaluation_results.json)

| Task | Metrics Implemented | Purpose |
| :--- | :--- | :--- |
| **Regression** (`ml_data.py`) | **MSE**, **$R^2$** | Measures squared prediction error and variance explained for `num_words`. |
| **Classification** (`ml_data.py`, `classification_evaluation.py`) | **Accuracy**, **Weighted Precision**, **Weighted Recall**, **Weighted F1-Score**, **Confusion Matrix** | Weighted averaging accounts for class imbalance when evaluating Civil/Criminal classification. |
| **Summarization / NLG** (`evaluation.py`) | **ROUGE-1**, **ROUGE-2**, **ROUGE-L** (with Porter stemming) | Measures unigram, bigram, and longest-common-subsequence F-measure overlap between original text and T5 summary. |
| **Translation / Overlap** (`evaluation.py`) | **BLEU** (`SmoothingFunction().method4`) | Evaluates n-gram precision with smoothing for short outputs. |
| **Simplification Quality** (`evaluation.py`) | **Flesch Reading Ease** (`textstat.flesch_reading_ease`) | Tracks readability improvement: in `data/outputs/evaluation_results.json`, average score improved from **51.15** (original) to **58.03** (simplified), a **+6.88** point gain. |

`src/visualize_results.py` plots these results into `rouge_bleu_scores.png` and `readability_comparison.png` using `matplotlib` and `seaborn`.

---

### Stage 5: Dense Vector Embeddings & Semantic Search (RAG)
**Files:** [`scripts/init_chromadb.py`](scripts/init_chromadb.py), [`src/api/scripts/init_chromadb.py`](src/api/scripts/init_chromadb.py), [`src/api/services/agent.py`](src/api/services/agent.py)

To ground LLM responses in real Supreme Court judgments (Retrieval-Augmented Generation), the project uses **semantic vector search**:

1. **Dense Text Embeddings (`all-MiniLM-L6-v2` via ONNX)**
   - Uses ChromaDB's `DefaultEmbeddingFunction()`, which runs a quantized **ONNX Runtime** version of `sentence-transformers/all-MiniLM-L6-v2` directly on CPU (no CUDA/GPU required).
   - Converts legal text (case title, date, case type, outcome, keywords, and summary/facts up to 3,000 chars) into **384-dimensional dense semantic vectors** that capture legal meaning rather than exact keyword overlap.
2. **Vector Indexing & HNSW Nearest Neighbor Search (`ChromaDB`)**
   - Persists vectors and structured metadata (`case_id`, `case_title`, `date`, `case_type`, `outcome`) in `data/chroma_db` under the `supreme_court_cases` collection using **HNSW (`chroma-hnswlib`)** for fast Approximate Nearest Neighbor (ANN) lookup.
3. **Top-$k$ Retrieval**
   - At query time, `search_legal_cases(query)` embeds the agent's search query into the same 384-dim space and runs `collection.query(query_texts=[query], n_results=3)` to return the top 3 matching precedents and metadata snippets.

---

### Stage 6: Agentic AI, Tool Calling & Conversational Memory
**Files:** [`src/api/services/agent.py`](src/api/services/agent.py), [`src/api/routers/chat.py`](src/api/routers/chat.py), [`src/regex_field_extractor.py`](src/regex_field_extractor.py), [`src/app_chat.py`](src/app_chat.py)

The conversational assistant upgrades static rule-based NLP into an autonomous **ReAct (Reasoning + Acting) Agent**:

1. **Cloud LLM Inference (`ChatGroq`)**
   - Uses Groq's LPU inference API with `qwen/qwen3.8-27b` (`temperature=0.2` for deterministic, legally grounded outputs; `openai/gpt-oss-120b` used in summarization fallback).
2. **LangGraph ReAct Loop (`create_react_agent`)**
   - Given a user prompt, the LLM iteratively **Reasons** about what information or actions are needed, **Acts** by emitting structured JSON tool calls, **Observes** tool outputs, and synthesizes the final response:
     - `search_legal_cases(query)` — Queries ChromaDB for Supreme Court precedents.
     - `summarize_legal_text(text)` — Lazy-loads local `t5-small` if `transformers` is installed; otherwise falls back seamlessly to Groq LLM summarization.
     - `draft_legal_document(...)` — Extracts structured entities (`document_type`, `party_1_name`, `party_1_address`, `party_2_name`, `party_2_address`, `date`, `purpose`) from unstructured natural language and fills Jinja-style placeholders in `src/generator_core.py`.
3. **Stateful Multi-Turn Memory (`MemorySaver`)**
   - `MemorySaver()` checkpoints conversation message history per `thread_id` (`session_id` from `ChatRequest`), enabling follow-up turns (e.g., refining clauses or asking questions about previously retrieved cases).
4. **Evolution from Rule-Based to LLM-Based NLU**
   - The earlier Streamlit prototype (`src/app_chat.py` + `src/regex_field_extractor.py`) used keyword heuristics (`get_intent()`) and regex slot-filling (`extract_pair_from_and`, `extract_between_names`).
   - The current FastAPI + LangGraph architecture replaces brittle regex slot-filling with LLM semantic entity extraction and tool routing.

---

## 3. End-to-End Request Flow Example

When a user sends a prompt in the Next.js chat UI:
> *"Draft an Employment Agreement between CloudMatrix and Rahul Verma, and check Supreme Court precedents on non-compete clauses."*

1. **Frontend (`frontend/src/app/page.tsx`)** sends `POST /api/chat` with `{ message, session_id }`.
2. **FastAPI (`src/api/routers/chat.py`)** invokes `get_agent_response(message, session_id)`.
3. **LangGraph Agent (`src/api/services/agent.py`)**:
   - Loads conversation history for `session_id` from `MemorySaver`.
   - Sends system instructions + user prompt + tool schemas to **Groq (`qwen/qwen3.8-27b`)**.
4. **Tool Execution (ReAct Loop)**:
   - Calls `draft_legal_document(document_type="employment agreement", ...)` $\rightarrow$ `generator_core.py` renders `src/templates/employment_agreement.txt`.
   - Calls `search_legal_cases(query="non-compete clauses employment")` $\rightarrow$ `ChromaDB` embeds the query with `all-MiniLM-L6-v2` (ONNX) and retrieves top 3 vector matches from `data/chroma_db`.
5. **Synthesis**: The LLM combines the drafted contract and precedent-grounded analysis into a single response and saves the turn to `MemorySaver`.
6. **PDF Export (Optional)**: Clicking **Download PDF** in the UI sends the text to `POST /api/document/export-pdf` (`src/api/routers/document.py`), which renders an A4 PDF stream via `reportlab`.

---

## 4. Quick Reference Mapping

| ML / AI Concept | Technique / Algorithm | File Location |
| :--- | :--- | :--- |
| Text Extraction | PDF parsing (`pdfplumber`, `PyPDF2`) | `src/pdf_to_csv.py`, `src/summarizer.py` |
| Information Extraction | Regex patterns & TF keyword frequency | `src/enriched_metadata.py`, `src/clean_metadata.py`, `src/regex_field_extractor.py` |
| Readability & Language | Flesch-Kincaid Grade, Flesch Reading Ease, `langdetect` | `src/enriched_metadata.py`, `src/evaluation.py` |
| Seq2Seq Summarization / Simplification | `T5-small` (`summarize:`, `simplify:`, Beam Search) | `src/nlp_models.py`, `src/document_generator.py` |
| Feature Preprocessing | `StandardScaler`, `LabelEncoder`, Stratified Split | `src/ml_data.py` |
| Imbalance Handling | `SMOTE` + `class_weight='balanced'` | `src/ml_data.py` |
| Regression | `LinearRegression` (predicting `num_words`) | `src/ml_data.py` |
| Classification & Feature Importance | `LogisticRegression`, RBF `SVC`, `RandomForestClassifier` | `src/ml_data.py`, `src/api/routers/ml.py` |
| Model & NLG Evaluation | MSE, $R^2$, Weighted F1, ROUGE-1/2/L, BLEU | `src/evaluation.py`, `src/classification_evaluation.py` |
| Dense Embeddings & Vector DB | ONNX `all-MiniLM-L6-v2` + `ChromaDB` (HNSW) | `scripts/init_chromadb.py`, `src/api/services/agent.py` |
| Agentic Orchestration & Memory | LangGraph ReAct (`create_react_agent`), `MemorySaver`, `ChatGroq` | `src/api/services/agent.py` |
