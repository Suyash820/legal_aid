import os
import streamlit as st
from jinja2 import Template
import json
import re
import openai  # or any LLM

openai.api_key = "YOUR_KEY"

# 1️⃣ Load template (resolve relative to src/templates)
def load_template(name):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # app/ is inside src/, templates are in src/templates
    template_path = os.path.normpath(os.path.join(base_dir, "..", "templates", f"{name}.txt"))
    if not os.path.exists(template_path):
        raise FileNotFoundError(f"Template not found: {template_path}")
    with open(template_path, "r", encoding="utf-8") as f:
        return f.read()

# 2️⃣ Generate document using AI
def generate_document(template_text, fields):
    prompt = f"""
You are a legal document drafting AI.
Fill the following template using the provided fields.

TEMPLATE:
{template_text}

FIELDS:
{json.dumps(fields, indent=2)}

STRICT RULES:
- Maintain all formatting.
- Use numbered sections.
- Output only the final document text.
"""

    response = openai.ChatCompletion.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response["choices"][0]["message"]["content"]


# STREAMLIT UI
def main():
    st.title("AI Legal Document Generator")

    templates = {
        "Rental Agreement": "rental_agreement",
        "NDA": "nda",
        "Employment Contract": "employment",
    }

    choice = st.selectbox("Select Document Type:", list(templates.keys()))

    st.subheader("Fill Required Fields")

    # universal fields
    fields = {}
    fields["date"] = st.date_input("Agreement Date").strftime("%Y-%m-%d")

    fields["party1_name"] = st.text_input("Party 1 Name")
    fields["party1_address"] = st.text_area("Party 1 Address")

    fields["party2_name"] = st.text_input("Party 2 Name")
    fields["party2_address"] = st.text_area("Party 2 Address")

    # extra fields if needed
    fields["purpose"] = st.text_area("Purpose / Property / Position")

    if st.button("Generate Document"):
        template_text = load_template(templates[choice])
        final_doc = generate_document(template_text, fields)

        st.success("✅ Document Generated Successfully!")
        st.text_area("Final Document:", final_doc, height=500)

        st.download_button("Download Document", final_doc, file_name="document.txt")

if __name__ == "__main__":
    main()
