"""Format the completed project report as a Word document."""

import re
from datetime import datetime, timezone
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent


def add_inline(paragraph, text):
    for piece in re.split(r"(\*\*.*?\*\*|`[^`]+`)", text):
        if piece.startswith("**") and piece.endswith("**"):
            paragraph.add_run(piece[2:-2]).bold = True
        elif piece.startswith("`") and piece.endswith("`"):
            paragraph.add_run(piece[1:-1]).italic = True
        else:
            paragraph.add_run(piece)


def page_field(paragraph):
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    paragraph._p.append(field)


def shade(cell, color):
    properties = cell._tc.get_or_add_tcPr()
    element = OxmlElement("w:shd")
    element.set(qn("w:fill"), color)
    properties.append(element)


def set_style_font(style, size):
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    fonts = style.element.get_or_add_rPr().rFonts
    for attribute in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme", "csTheme"):
        fonts.attrib.pop(qn("w:" + attribute), None)
    for attribute in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn("w:" + attribute), "Times New Roman")


def add_table(document, lines):
    rows = [[v.strip() for v in line.strip().strip("|").split("|")] for line in lines]
    rows = [rows[0]] + rows[2:]
    original_headers = rows[0]
    aliases = {"model": "Model", "accuracy": "Acc.", "precision_not_placed": "NP prec.",
               "recall_not_placed": "NP recall", "f1_not_placed": "NP F1", "precision_placed": "P prec.",
               "recall_placed": "P recall", "f1_placed": "P F1", "macro_f1": "Macro F1",
               "placed_rate": "Placed rate", "confidence_band": "Confidence band"}
    rows[0] = [aliases.get(v, v.replace("_", " ").title()) for v in original_headers]
    columns = len(rows[0])
    table = document.add_table(rows=0, cols=columns)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    if columns >= 8:
        widths = [1.58] + [(6.5 - 1.58) / (columns - 1)] * (columns - 1)
    elif columns == 4:
        widths = [2.25, 1.65, 1.2, 1.4]
    elif columns == 3:
        widths = [3.2, 1.65, 1.65]
    else:
        widths = [4.1, 2.4] if columns == 2 else [6.5 / columns] * columns
    for column, width in zip(table.columns, widths):
        column.width = Inches(width)
    for index, row in enumerate(rows):
        cells = table.add_row().cells
        row_properties = cells[0]._tc.getparent().get_or_add_trPr()
        row_properties.append(OxmlElement("w:cantSplit"))
        if index == 0:
            row_properties.append(OxmlElement("w:tblHeader"))
        for col, (cell, value) in enumerate(zip(cells, row)):
            cell.width = Inches(widths[col])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.space_after = Pt(1 if columns < 8 else 2)
            paragraph.paragraph_format.space_before = Pt(1 if columns < 8 else 2)
            paragraph.paragraph_format.keep_with_next = index < len(rows) - 1 and (
                index == 0 or index == len(rows) - 2 or columns >= 8
            )
            run = paragraph.add_run(value.replace("`", ""))
            run.font.size = Pt(9 if columns >= 8 else 10)
            if index == 0:
                shade(cell, "DCE9ED")
                run.bold = True
            elif index % 2 == 0:
                shade(cell, "F4F7F8")
    if columns >= 8:
        p = document.add_paragraph("NP means Not Placed and P means Placed.")
        p.style = "Caption"


def build():
    document = Document()
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = section.bottom_margin = Inches(1)
    section.left_margin = section.right_margin = Inches(1)
    normal = document.styles["Normal"]
    set_style_font(normal, 12)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.1
    title = document.styles["Title"]
    set_style_font(title, 18)
    title.font.color.rgb = RGBColor.from_string("000000")
    for border in title.element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    for level in range(1, 4):
        style = document.styles[f"Heading {level}"]
        set_style_font(style, 15 if level == 1 else 13)
        style.font.color.rgb = RGBColor.from_string("000000")
        style.paragraph_format.space_before = Pt(12)
        style.paragraph_format.space_after = Pt(6)
    caption = document.styles["Caption"]
    set_style_font(caption, 10)
    caption.font.color.rgb = RGBColor.from_string("444444")
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    page_field(footer)
    properties = document.core_properties
    properties.title = "Student Placement Prediction System"
    properties.subject = "Machine learning project report"
    properties.author = ""
    properties.last_modified_by = ""
    properties.comments = ""
    properties.created = datetime.now(timezone.utc)
    properties.modified = datetime.now(timezone.utc)

    lines = (ROOT / "Project Report.md").read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("# "):
            document.add_paragraph(line[2:], style="Title")
        elif line.startswith("## "):
            document.add_heading(line[3:], level=1)
        elif line.startswith("### "):
            document.add_heading(line[4:], level=2)
        elif line.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            add_table(document, table_lines)
            continue
        elif line.startswith("!["):
            match = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line)
            if not match:
                raise ValueError(f"Invalid figure reference {line}")
            label, filename = match.groups()
            if filename.endswith("10_numeric_relationships.png"):
                images = [(f"results/figures/{n:02}_relationships.png", caption_text) for n, caption_text in
                          [(12, "Academic and experience features"), (13, "Skill and interview scores"),
                           (14, "Other student characteristics")]]
            else:
                images = [(filename, label)]
            for image_path, image_label in images:
                p = document.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.keep_with_next = True
                width = 5.1 if image_path.endswith("08_confusion_matrix.png") else 6.1
                p.add_run().add_picture(str(ROOT / image_path), width=Inches(width))
                p = document.add_paragraph(image_label, style="Caption")
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif line.startswith("- "):
            add_inline(document.add_paragraph(style="List Bullet"), line[2:])
        else:
            add_inline(document.add_paragraph(), line)
        i += 1
    output = ROOT / "Student Placement Project Report.docx"
    document.save(output)
    print(f"Word report saved: {output.name}")


if __name__ == "__main__":
    build()
