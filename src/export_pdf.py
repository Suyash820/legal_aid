from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib import colors
import os

def text_to_pdf(text, pdf_path, title="Legal Document"):
    """
    Export plain text as a nicely formatted PDF (ReportLab).
    """

    # Ensure directory exists
    os.makedirs(os.path.dirname(pdf_path), exist_ok=True)

    # Create PDF
    doc = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        leftMargin=40,
        rightMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'TitleStyle',
        parent=styles['Heading1'],
        alignment=1,
        fontSize=16,
        spaceAfter=12
    )

    body_style = ParagraphStyle(
        'BodyStyle',
        parent=styles['BodyText'],
        alignment=TA_LEFT,
        fontSize=11,
        leading=16
    )

    flow = []

    # Title
    flow.append(Paragraph(title, title_style))
    flow.append(Spacer(1, 12))

    # Break into paragraphs
    for raw in text.split("\n"):
        if not raw.strip():
            flow.append(Spacer(1, 6))
            continue
        # escape HTML
        safe = raw.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        p = Paragraph(safe, body_style)
        flow.append(p)
        flow.append(Spacer(1, 5))

    doc.build(flow)
    return pdf_path
