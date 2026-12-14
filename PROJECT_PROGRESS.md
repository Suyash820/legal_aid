# Project Progress & Roadmap: Legal Aid

**Status Date**: November 14, 2026  
**Primary Focus**: AI-powered Legal Assistant & Supreme Court Judgments Analyzer

---

## 1. What Has Been Completed

### Architecture & LLM Migration
- [x] **Switched from Local Ollama to Groq Cloud API**:
  - Eliminated the requirement for local CUDA, high VRAM, and multi-gigabyte model downloads.
  - Connected `openai/gpt-oss-120b` via `ChatGroq` for high-speed, zero-disk tool calling and chat reasoning.
- [x] **LangGraph ReAct Agent Implementation**:
  - Set up `src/api/services/agent.py` using `langgraph.prebuilt.create_react_agent` with in-memory checkpointer (`MemorySaver`).
  - Added fallback in `summarize_legal_text` tool to use the Groq LLM if local HuggingFace `transformers` are absent.
- [x] **Backend & Frontend Scaffolding**:
  - FastAPI service structure under `src/api/` with endpoints for chat and ML models.
  - Next.js (App Router, Tailwind CSS, Lucide Icons) frontend initialized under `frontend/`.
- [x] **Core Document Generation Logic**:
  - Basic Jinja2-based template generation in `src/generator_core.py` and PDF export helper in `src/export_pdf.py`.
  - Base templates for Affidavit, Contract, NDA, Notice, Petition, and Rental Agreement in `src/templates/`.
- [x] **ML & Data Pipeline**:
  - PDF text extraction, metadata enrichment, and scikit-learn models for case classification.
  - Processed judgment datasets stored under `src/data/processed/`.

---

## 2. Immediate Next Tasks

### Phase A: Initialize ChromaDB for Supreme Court Case Precedents
- [x] **ChromaDB Environment & Dependencies**: Installed `chromadb` with ONNX runtime (`all-MiniLM-L6-v2`) running efficiently on CPU with zero GPU/CUDA requirements.
- [x] **Data Ingestion Script (`scripts/init_chromadb.py`)**:
  - Implemented persistent database storage in `data/chroma_db/`.
  - Ingested case titles, outcomes, case types, keywords, and legal summaries from `src/data/processed/legal_simplified_summary.csv`.
- [x] **Connect & Verify Agent Tool**:
  - Connected `search_legal_cases` tool with Groq LangGraph agent.
  - Successfully retrieved and cited relevant case precedents (e.g., *Abdulla Ahmed vs Animendra Kissen Mitter*, 1950).

### Phase B: Enhance Document Drafting & Templates
- [x] **Template Expansion & Professional Formatting**:
  - Expanded `src/templates/` with detailed legal boilerplate:
    - Rental Agreement (`rental_agreement.txt`) with Indian lease clauses, rent schedules, and deposits.
    - Non-Disclosure Agreement (`nda.txt`) covering definitions, IP, exclusions, term, and remedies.
    - Employment Agreement (`employment_agreement.txt`) covering probation, CTC, IP assignment, and termination.
    - Legal Demand Notice (`notice.txt`) covering formal statutory requisitions and cause of action.
    - General Affidavit (`affidavit.txt`) with oath, verification, and deponent details.
- [x] **Refine Tool & Field Extraction**:
  - Updated `draft_legal_document` in `agent.py` to map various document synonyms and formats.

### Phase C: PDF Export & Chat UI Integration
- [x] **One-Click PDF Export API**:
  - Built endpoint `POST /api/document/export-pdf` in `src/api/routers/document.py` generating cleanly styled, downloadable A4 PDFs using `reportlab`.
  - Registered router in `src/api/main.py`.
- [x] **Chat UI Integration (`frontend/src/app/page.tsx`)**:
  - Integrated **"Download PDF"** button directly inside generated document bubbles with real-time download status.
  - Added suggestion pills for fast one-click prompts (*"Draft Rental Agreement"*, *"Draft Mutual NDA"*, *"Search SC Broker Precedents"*, *"Draft Legal Notice"*).

---

## 3. Backlog & Future Improvements
- [ ] Implement persistent database storage (SQLite / PostgreSQL) for user chat sessions instead of ephemeral in-memory checkpoints.
- [ ] Integrate user document upload in the frontend for instant legal summary extraction.
- [ ] Prepare clean git commit history for untracked services, frontend, and API code.

