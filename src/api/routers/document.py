import io
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT

router = APIRouter(
    prefix="/api/document",
    tags=["document"],
)

class ExportPdfRequest(BaseModel):
    text: str
    title: str = "Legal Document"

@router.post("/export-pdf")
async def export_pdf_endpoint(req: ExportPdfRequest):
    try:
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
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
            fontSize=15,
            leading=18,
            spaceAfter=14
        )
        body_style = ParagraphStyle(
            'BodyStyle',
            parent=styles['BodyText'],
            alignment=TA_LEFT,
            fontSize=10,
            leading=14
        )
        
        flow = []
        flow.append(Paragraph(req.title, title_style))
        flow.append(Spacer(1, 10))
        
        # Split into paragraphs and escape xml entities safely
        paragraphs = req.text.split("\n")
        for p in paragraphs:
            clean_p = p.strip()
            if clean_p:
                escaped_p = clean_p.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                flow.append(Paragraph(escaped_p, body_style))
                flow.append(Spacer(1, 4))
            else:
                flow.append(Spacer(1, 6))
                
        doc.build(flow)
        buffer.seek(0)
        pdf_bytes = buffer.getvalue()
        
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="{req.title.lower().replace(" ", "_")}.pdf"'
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF generation failed: {str(e)}")
