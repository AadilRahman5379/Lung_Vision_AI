"""Downloadable PDF report generation for LungVision AI (Module 7)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from modules.prediction import ACADEMIC_MEDICAL_DISCLAIMER, get_condition_info


class _ReportPDF(FPDF):
    def header(self) -> None:
        self.set_font("Helvetica", "B", 15)
        self.set_text_color(15, 45, 75)
        self.cell(
            0,
            9,
            "LungVision AI - Preliminary Chest X-Ray Analysis Report",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_draw_color(30, 100, 160)
        self.set_line_width(0.6)
        self.line(10, self.get_y() + 1, 200, self.get_y() + 1)
        self.ln(5)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 110, 120)
        self.cell(
            0,
            8,
            f"LungVision AI (Educational Prototype) | Page {self.page_no()}/{{nb}}",
            align="C",
        )


def _latin1_safe(text: str) -> str:
    """Replace characters unsupported by built-in PDF core fonts safely."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def generate_analysis_pdf(
    analysis: dict[str, Any],
    user: dict[str, Any],
    static_root: str | Path,
) -> bytes:
    """Compile an analysis record, images, and disclaimer into PDF bytes."""
    pdf = _ReportPDF()
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    # Disclaimer banner
    pdf.set_fill_color(255, 244, 229)
    pdf.set_draw_color(217, 130, 43)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(130, 65, 10)
    pdf.multi_cell(0, 5, _latin1_safe(ACADEMIC_MEDICAL_DISCLAIMER), border=1, fill=True)
    pdf.ln(4)

    # Metadata block
    pdf.set_text_color(25, 30, 35)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "1. Analysis Summary", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)

    rows = [
        ("Report ID", f"#{analysis['id']}"),
        ("Account Holder", f"{user['full_name']} (@{user['username']})"),
        ("Analyzed At", str(analysis["created_at"])),
        ("Source Filename", str(analysis["original_filename"])),
        ("Model Architecture", str(analysis["model_architecture"])),
        ("Predicted Category", str(analysis["predicted_class"])),
        ("Model Confidence Score", f"{float(analysis['confidence_score']):.2f}%"),
    ]
    for label, value in rows:
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(52, 6.5, _latin1_safe(f"{label}:"), border=0)
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6.5, _latin1_safe(value), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    pdf.ln(2)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(
        0,
        6.5,
        "Supported Class Scores (Softmax %):",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "", 9.5)
    for cls_name, pct in analysis.get("class_probabilities", {}).items():
        pdf.cell(
            0,
            5.5,
            _latin1_safe(f"  - {cls_name}: {float(pct):.2f}%"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    # Condition info
    title, description = get_condition_info(str(analysis["predicted_class"]))
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(
        0,
        7,
        "2. Educational Condition Overview",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 6, _latin1_safe(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(0, 5.5, _latin1_safe(description))

    # Images section
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(
        0,
        7,
        "3. Chest X-Ray & Grad-CAM Explainability",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    static_dir = Path(static_root)
    orig_path = static_dir / str(analysis["image_rel_path"])
    heatmap_rel = analysis.get("heatmap_rel_path")
    heatmap_path = static_dir / str(heatmap_rel) if heatmap_rel else None

    y_img = pdf.get_y() + 2
    img_width = 86
    img_height = 86

    if orig_path.is_file():
        pdf.set_font("Helvetica", "B", 9)
        pdf.text(12, y_img, "Original Chest X-Ray")
        pdf.image(str(orig_path), x=12, y=y_img + 3, w=img_width, h=img_height)

    if heatmap_path is not None and heatmap_path.is_file():
        pdf.set_font("Helvetica", "B", 9)
        pdf.text(110, y_img, "Grad-CAM Overlay (Influential Regions)")
        pdf.image(str(heatmap_path), x=110, y=y_img + 3, w=img_width, h=img_height)
    else:
        pdf.set_font("Helvetica", "I", 9)
        pdf.text(110, y_img + 10, "Grad-CAM heatmap unavailable for this record.")

    pdf.set_y(y_img + img_height + 8)
    output = pdf.output()
    return bytes(output)
