# generator_core.py
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")

def generate_from_template(template_name, fields):
    path = os.path.join(TEMPLATE_DIR, template_name + ".txt")

    if not os.path.exists(path):
        raise FileNotFoundError(f"No template: {path}")

    txt = open(path, "r", encoding="utf-8").read()

    # Fill placeholders
    for k, v in fields.items():
        txt = txt.replace(f"{{{{ {k} }}}}", str(v))

    # Remove leftover {{ fields }}
    txt = re.sub(r"\{\{[^}]+\}\}", "--", txt)
    return txt
