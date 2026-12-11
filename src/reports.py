from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from pathlib import Path
import tempfile

def create_pdf_report(output_path, original, annotated, detections, notes, inspection_id):
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(output_path), pagesize=A4)
    story = [Paragraph("ClaimHighlight AI – Visual Inspection Report", styles["Title"]),
             Paragraph(f"Inspection ID: {inspection_id}", styles["Normal"]), Spacer(1, 12),
             Paragraph("This report records AI-assisted visual annotations. It is not an insurance decision or repair estimate.", styles["BodyText"]), Spacer(1, 12)]
    with tempfile.TemporaryDirectory() as tmp:
        orig = Path(tmp) / "original.jpg"
        ann = Path(tmp) / "annotated.jpg"
        original.save(orig, quality=90)
        annotated.save(ann, quality=90)
        story += [Paragraph("Original image", styles["Heading2"]), RLImage(str(orig), width=5.7*inch, height=3.6*inch),
                  Spacer(1, 10), Paragraph("Annotated image", styles["Heading2"]),
                  RLImage(str(ann), width=5.7*inch, height=3.6*inch), Spacer(1, 10)]
        data = [["Label", "Confidence", "Box (x1,y1,x2,y2)"]]
        for d in detections:
            data.append([d["label"], str(d["confidence"]), f'{d["x1"]}, {d["y1"]}, {d["x2"]}, {d["y2"]}'])
        if len(data) == 1:
            data.append(["No detections", "-", "-"])
        table = Table(data, repeatRows=1)
        table.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), colors.lightgrey),
                                   ("GRID", (0,0), (-1,-1), 0.5, colors.grey),
                                   ("VALIGN", (0,0), (-1,-1), "TOP")]))
        story += [Paragraph("Detection summary", styles["Heading2"]), table, Spacer(1, 10),
                  Paragraph("Inspector notes", styles["Heading2"]),
                  Paragraph((notes or "No notes provided.").replace("&","&amp;").replace("<","&lt;").replace(">","&gt;"), styles["BodyText"])]
        doc.build(story)
