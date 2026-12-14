import os
from transformers import T5ForConditionalGeneration, T5Tokenizer

def load_template(template_name):
    # Templates live in the src/templates directory relative to this file
    base_dir = os.path.dirname(os.path.abspath(__file__))
    template_path = os.path.join(base_dir, "templates", f"{template_name}.txt")
    if not os.path.exists(template_path):
        raise FileNotFoundError(f"Template not found: {template_path}")

    with open(template_path, "r", encoding="utf-8") as f:
        return f.read()

def fill_template(template: str, variables: dict):
    text = template
    for key, value in variables.items():
        placeholder = "{{" + key + "}}"
        text = text.replace(placeholder, value)
    return text

def polish_with_ai(text: str):
    model_name = "t5-small"
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)

    input_text = "improve legal language: " + text
    input_ids = tokenizer.encode(input_text, return_tensors="pt", truncation=True)

    output_ids = model.generate(
        input_ids,
        max_length=512,
        num_beams=4,
        early_stopping=True
    )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)

def generate_document(template_name, variables):
    template = load_template(template_name)
    raw_doc = fill_template(template, variables)
    final_doc = polish_with_ai(raw_doc)
    return final_doc
