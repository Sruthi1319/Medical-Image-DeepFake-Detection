
import os

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as ReportImage,
    Table,
    TableStyle
)


def generate_report(
    path,
    prediction,
    confidence,
    score,
    risk,
    image_path=None,
    heatmap_path=None
):

    os.makedirs(
        os.path.dirname(os.path.abspath(path)),
        exist_ok=True
    )

    doc = SimpleDocTemplate(
        path,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        textColor=colors.HexColor("#17365D"),
        fontSize=20,
        spaceAfter=20
    )

    normal_style = styles["BodyText"]

    story = []

    story.append(
        Paragraph(
            "Medical Image Analysis Report",
            title_style
        )
    )

    story.append(
        Paragraph(
            "ResNet-50 + DWT + Attention Framework",
            normal_style
        )
    )

    story.append(Spacer(1, 20))

    # Prediction details
    data = [
        ["Analysis Parameter", "Result"],
        ["Prediction", str(prediction)],
        ["Model Confidence", f"{float(confidence):.2f}%"],
        ["Indicative Authenticity Score", f"{float(score):.2f}%"],
        ["Risk Indicator", str(risk)]
    ]

    table = Table(
        data,
        colWidths=[230, 230]
    )

    table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0),
             colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("PADDING", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ])
    )

    story.append(table)

    story.append(Spacer(1, 20))

    # Original image
    if image_path and os.path.isfile(image_path):

        story.append(
            Paragraph("Original Medical Image", styles["Heading2"])
        )

        story.append(
            ReportImage(
                image_path,
                width=3.5 * inch,
                height=3.5 * inch,
                kind="proportional"
            )
        )

        story.append(Spacer(1, 15))

    # Grad-CAM visualization
    if heatmap_path and os.path.isfile(heatmap_path):

        story.append(
            Paragraph("Grad-CAM Visualization", styles["Heading2"])
        )

        story.append(
            ReportImage(
                heatmap_path,
                width=3.5 * inch,
                height=3.5 * inch,
                kind="proportional"
            )
        )

    story.append(Spacer(1, 15))

    story.append(
        Paragraph(
            "<b>Disclaimer:</b> This report contains an AI model "
            "classification result. Model confidence and the "
            "indicative score are not proof of image authenticity. "
            "Grad-CAM highlights regions influencing the prediction "
            "and does not establish exact manipulated pixels. "
            "Clinical and forensic verification requires expert review.",
            normal_style
        )
    )

    doc.build(story)

    return path
