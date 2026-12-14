import streamlit as st
import os
import sys
import json
import datetime
from typing import Optional
import re

# Add src to PYTHONPATH
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from generator_core import generate_from_template
from export_pdf import text_to_pdf
from summarizer import summarize_text_from_pdf
from regex_field_extractor import extract_fields_regex


# ---------------------------
# Template Mapping
# ---------------------------
DOC_TYPE_MAP = {
    "nda": "nda",
    "non disclosure": "nda",
    "non-disclosure": "nda",
    "non-disclosure": "nda",
    "rental agreement": "rental_agreement",
    "rent agreement": "rental_agreement",
    "lease agreement": "rental_agreement",
    "affidavit": "affidavit",
    "petition": "petition",
    "notice": "notice",
    "contract": "contract",
}


# ---------------------------
# Intent recognizer
# ---------------------------
def get_intent(message: str):
    msg = message.lower()

    if any(w in msg for w in ["summarize", "summary"]):
        return "summarize_document"

    if any(w in msg for w in ["create", "draft", "agreement", "contract", "prepare", "affidavit", "petition", "notice", "nda"]):
        return "generate_document"

    return "general"


# ---------------------------
# Simple doc type detector
# ---------------------------
def detect_doc_type(text: str):
    text = text.lower()

    for k, v in DOC_TYPE_MAP.items():
        if k in text:
            return v

    # fallback
    return "affidavit"


# ---------------------------
# STREAMLIT
# ---------------------------
st.set_page_config(page_title="AI Legal Assistant", layout="wide")
st.title("⚖️ AI Legal Assistant – Chat-based Legal Document Generator & Summarizer")

# Session memory
if "history" not in st.session_state:
    st.session_state.history = []

if "pending_doc_type" not in st.session_state:
    st.session_state.pending_doc_type = None

if "collected_fields" not in st.session_state:
    st.session_state.collected_fields = {}

if "awaiting_pdf" not in st.session_state:
    st.session_state.awaiting_pdf = False


# Display prior history
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])


# User input
user_message = st.chat_input("Ask me anything…")


# ===========================
# Handle summarization
# ===========================
if st.session_state.awaiting_pdf:
    uploaded = st.file_uploader("Upload PDF", type=["pdf"], key="summarizer_input")

    if uploaded:
        with st.spinner("Extracting text…"):
            extracted = summarize_text_from_pdf(uploaded)

        # Show summary (first 2000 chars for now)
        summary = extracted[:2000]

        with st.chat_message("assistant"):
            st.write(summary)

        st.session_state.history.append({"role": "assistant", "content": summary})
        st.session_state.awaiting_pdf = False

    st.stop()


# ===========================
# New input
# ===========================
if user_message:
    st.session_state.history.append({"role": "user", "content": user_message})
    with st.chat_message("user"):
        st.write(user_message)

    intent = get_intent(user_message)

    # ---------- Summarization mode ----------
    if intent == "summarize_document":
        st.session_state.awaiting_pdf = True
        msg = "📄 Please upload the PDF you want summarized."
        st.session_state.history.append({"role": "assistant", "content": msg})
        with st.chat_message("assistant"):
            st.write(msg)
        st.stop()

    # ---------- Document creation first stage ----------
    if intent == "generate_document" and st.session_state.pending_doc_type is None:
        doc_type = detect_doc_type(user_message)
        st.session_state.pending_doc_type = doc_type
        st.session_state.collected_fields = {}

        msg = f"Detected document type: {doc_type}. Auto-filling fields…"
        st.session_state.history.append({"role": "assistant", "content": msg})
        with st.chat_message("assistant"):
            st.write(msg)

        # continue to extraction
    elif intent == "general":
        reply = "I can help create legal documents or summarize them."
        with st.chat_message("assistant"):
            st.write(reply)
        st.session_state.history.append({"role": "assistant", "content": reply})
        st.stop()


# ===========================
# Document field extraction
# ===========================
if st.session_state.pending_doc_type:
    doc_type = st.session_state.pending_doc_type

    # regex extraction
    auto_fields = extract_fields_regex(str(user_message) if user_message else "")
    st.session_state.collected_fields.update(auto_fields)

    # required fields
    required = ["party1_name", "party1_address", "date", "purpose"]
    if "agreement" in doc_type or "contract" in doc_type or "nda" in doc_type:
        required += ["party2_name", "party2_address"]

    # check if we have all required fields
    if all(k in st.session_state.collected_fields for k in required):
        fields = st.session_state.collected_fields

        # generate doc
        doc = generate_from_template(doc_type, fields)

        # ✅ Display doc
        with st.chat_message("assistant"):
            st.write(doc)

        # ✅ PDF export
        output = os.path.join(BASE_DIR, "outputs")
        os.makedirs(output, exist_ok=True)

        pdf_name = f"{doc_type}_{int(datetime.datetime.now().timestamp())}.pdf"
        pdf_path = os.path.join(output, pdf_name)

        try:
            text_to_pdf(doc, pdf_path, title=doc_type.upper())
            with open(pdf_path, "rb") as f:
                st.download_button("⬇️ Download PDF", f, file_name=pdf_name, mime="application/pdf")
        except Exception as e:
            st.error(f"PDF export failed: {e}")

        # reset
        st.session_state.pending_doc_type = None
        st.session_state.collected_fields = {}

    else:
        missing = [k for k in required if k not in st.session_state.collected_fields]
        ask = "Please provide: " + ", ".join(missing)
        with st.chat_message("assistant"):
            st.write(ask)
        st.session_state.history.append({"role": "assistant", "content": ask})
