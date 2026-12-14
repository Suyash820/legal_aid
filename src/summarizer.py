import PyPDF2

def summarize_text_from_pdf(file_obj):
    """
    Extracts raw text from a PDF file.
    Returns empty string if nothing extracted.
    """
    text = ""

    try:
        reader = PyPDF2.PdfReader(file_obj)
    except:
        return ""

    for page in reader.pages:
        try:
            content = page.extract_text()
            if content:
                text += content + "\n"
        except:
            continue

    return text.strip()
