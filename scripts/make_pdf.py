"""Render a Markdown document to a typeset PDF.

    python scripts/make_pdf.py docs/LEARNING_GUIDE.md --out report.pdf

Deliberately a small, dependency-light converter rather than a full
Markdown engine: it handles exactly the subset this project's docs use
(headings, paragraphs, tables, fenced code, lists, blockquotes, rules) and
nothing else. A general converter would be more code and less predictable
typography.

Never emits Unicode subscript/superscript characters — ReportLab's built-in
fonts lack those glyphs and render them as solid black boxes.
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    CondPageBreak,
    Frame,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)

INK = colors.HexColor("#1A1A1A")
MUTED = colors.HexColor("#5A5A5A")
RULE = colors.HexColor("#D8D8D8")
ACCENT = colors.HexColor("#1F4E79")
CODE_BG = colors.HexColor("#F4F5F7")
TABLE_HEAD = colors.HexColor("#EDF1F5")

BODY_FONT = "Helvetica"
MONO_FONT = "Courier"


def styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    s: dict[str, ParagraphStyle] = {}

    s["body"] = ParagraphStyle(
        "body", parent=base["Normal"], fontName=BODY_FONT, fontSize=9.5,
        leading=14.5, textColor=INK, spaceAfter=7, alignment=TA_LEFT,
    )
    s["h1"] = ParagraphStyle(
        "h1", parent=s["body"], fontName="Helvetica-Bold", fontSize=19,
        leading=23, textColor=ACCENT, spaceBefore=0, spaceAfter=12,
    )
    s["h2"] = ParagraphStyle(
        "h2", parent=s["body"], fontName="Helvetica-Bold", fontSize=13.5,
        leading=17, textColor=ACCENT, spaceBefore=16, spaceAfter=7,
    )
    s["h3"] = ParagraphStyle(
        "h3", parent=s["body"], fontName="Helvetica-Bold", fontSize=11,
        leading=14, textColor=INK, spaceBefore=12, spaceAfter=5,
    )
    s["quote"] = ParagraphStyle(
        "quote", parent=s["body"], leftIndent=10, rightIndent=6,
        borderPadding=(6, 6, 6, 8), textColor=colors.HexColor("#25405C"),
        fontName="Helvetica-Oblique", backColor=colors.HexColor("#F0F5FA"),
        spaceBefore=6, spaceAfter=9,
    )
    s["bullet"] = ParagraphStyle(
        "bullet", parent=s["body"], leftIndent=14, bulletIndent=4, spaceAfter=3
    )
    s["cell"] = ParagraphStyle(
        "cell", parent=s["body"], fontSize=8.4, leading=11.5, spaceAfter=0
    )
    s["cellhead"] = ParagraphStyle(
        "cellhead", parent=s["cell"], fontName="Helvetica-Bold", textColor=ACCENT
    )
    s["code"] = ParagraphStyle(
        "code", parent=s["body"], fontName=MONO_FONT, fontSize=7.8,
        leading=10.4, textColor=colors.HexColor("#20303F"),
    )
    s["title"] = ParagraphStyle(
        "title", parent=s["body"], fontName="Helvetica-Bold", fontSize=27,
        leading=32, textColor=ACCENT, alignment=TA_CENTER, spaceAfter=10,
    )
    s["subtitle"] = ParagraphStyle(
        "subtitle", parent=s["body"], fontSize=12, leading=17,
        textColor=MUTED, alignment=TA_CENTER, spaceAfter=6,
    )
    s["toc1"] = ParagraphStyle(
        "toc1", parent=s["body"], fontName="Helvetica-Bold", fontSize=10,
        spaceBefore=7, spaceAfter=1, textColor=ACCENT,
    )
    s["toc2"] = ParagraphStyle(
        "toc2", parent=s["body"], fontSize=9, leftIndent=12,
        spaceAfter=0.5, textColor=MUTED,
    )
    return s


# --------------------------------------------------------------------------
# Inline markup
# --------------------------------------------------------------------------

_CODE = re.compile(r"`([^`]+)`")
_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_ITALIC = re.compile(r"(?<![\*\w])\*([^*\n]+)\*(?!\*)")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def inline(text: str) -> str:
    """Markdown inline syntax to ReportLab's mini-HTML.

    Code spans are extracted first and restored last, so markup *inside*
    backticks is never interpreted — otherwise `**kwargs` in a code span
    would silently turn bold.
    """
    spans: list[str] = []

    def stash(match: re.Match) -> str:
        spans.append(match.group(1))
        return f"\x00{len(spans) - 1}\x00"

    text = _CODE.sub(stash, text)
    text = html.escape(text, quote=False)
    text = _LINK.sub(r"\1", text)
    text = _BOLD.sub(r"<b>\1</b>", text)
    text = _ITALIC.sub(r"<i>\1</i>", text)

    for index, code in enumerate(spans):
        rendered = (
            f'<font face="{MONO_FONT}" size="8.6" '
            f'color="#1A3A5A">{html.escape(code, quote=False)}</font>'
        )
        text = text.replace(f"\x00{index}\x00", rendered)
    return text


# --------------------------------------------------------------------------
# Block parsing
# --------------------------------------------------------------------------


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def build_table(rows: list[list[str]], st: dict, width: float) -> Table:
    header, *body = rows
    columns = len(header)
    data = [[Paragraph(inline(c), st["cellhead"]) for c in header]]
    for row in body:
        padded = (row + [""] * columns)[:columns]
        data.append([Paragraph(inline(c), st["cell"]) for c in padded])

    # Weight columns by content length so a wide prose column does not get
    # the same width as a two-word one.
    weights = []
    for index in range(columns):
        longest = max(len(r[index]) if index < len(r) else 0 for r in rows)
        weights.append(max(6, min(longest, 60)))
    total = sum(weights)
    widths = [width * w / total for w in weights]

    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), TABLE_HEAD),
                ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT),
                ("GRID", (0, 0), (-1, -1), 0.3, RULE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#FAFBFC")]),
            ]
        )
    )
    return table


def parse(md: str, st: dict, width: float) -> tuple[list, list[tuple[int, str]]]:
    """Markdown to flowables, plus a (level, text) outline for the TOC."""
    flow: list = []
    outline: list[tuple[int, str]] = []
    lines = md.split("\n")
    i = 0
    first_h1 = True

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # fenced code
        if stripped.startswith("```"):
            i += 1
            block: list[str] = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1
            body = "\n".join(block) or " "
            code = Preformatted(body, st["code"])
            table = Table([[code]], colWidths=[width], hAlign="LEFT")
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), CODE_BG),
                        ("BOX", (0, 0), (-1, -1), 0.4, RULE),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ]
                )
            )
            flow += [Spacer(1, 4), table, Spacer(1, 9)]
            continue

        # tables
        if (
            stripped.startswith("|")
            and i + 1 < len(lines)
            and set(lines[i + 1].strip()) <= set("|-: ")
            and "-" in lines[i + 1]
        ):
            rows = [split_row(stripped)]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            flow += [Spacer(1, 3), build_table(rows, st, width), Spacer(1, 11)]
            continue

        # headings
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            if level == 1:
                if not first_h1:
                    flow.append(PageBreak())
                first_h1 = False
                outline.append((1, text))
                flow.append(Paragraph(inline(text), st["h1"]))
                flow.append(_hr(width, ACCENT, 1.1))
                flow.append(Spacer(1, 8))
            elif level == 2:
                outline.append((2, text))
                flow.append(CondPageBreak(48))
                flow.append(Paragraph(inline(text), st["h2"]))
            else:
                flow.append(CondPageBreak(34))
                flow.append(Paragraph(inline(text), st["h3"]))
            i += 1
            continue

        # horizontal rule
        if stripped in ("---", "***", "___"):
            flow += [Spacer(1, 5), _hr(width, RULE, 0.5), Spacer(1, 9)]
            i += 1
            continue

        # blockquote
        if stripped.startswith(">"):
            block = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                block.append(lines[i].strip().lstrip(">").strip())
                i += 1
            flow.append(Paragraph(inline(" ".join(block)), st["quote"]))
            continue

        # lists
        if re.match(r"^[-*+]\s+", stripped) or re.match(r"^\d+[.)]\s+", stripped):
            items = []
            while i < len(lines):
                current = lines[i].strip()
                bullet_match = re.match(r"^[-*+]\s+(.*)", current)
                number_match = re.match(r"^(\d+)[.)]\s+(.*)", current)
                if bullet_match:
                    items.append(("•", bullet_match.group(1)))
                elif number_match:
                    items.append((f"{number_match.group(1)}.", number_match.group(2)))
                elif current and items and not current.startswith("|"):
                    marker, previous = items[-1]
                    items[-1] = (marker, f"{previous} {current}")
                else:
                    break
                i += 1
            for marker, text in items:
                flow.append(
                    Paragraph(inline(text), st["bullet"], bulletText=marker)
                )
            flow.append(Spacer(1, 5))
            continue

        if not stripped:
            i += 1
            continue

        # paragraph
        block = []
        while i < len(lines) and lines[i].strip() and not _starts_block(lines[i]):
            block.append(lines[i].strip())
            i += 1
        if block:
            flow.append(Paragraph(inline(" ".join(block)), st["body"]))

    return flow, outline


def _starts_block(line: str) -> bool:
    s = line.strip()
    return (
        s.startswith(("#", ">", "|", "```"))
        or s in ("---", "***", "___")
        or bool(re.match(r"^[-*+]\s+", s))
        or bool(re.match(r"^\d+[.)]\s+", s))
    )


def _hr(width: float, colour, thickness: float) -> Table:
    table = Table([[""]], colWidths=[width], rowHeights=[thickness])
    table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colour)]))
    return table


# --------------------------------------------------------------------------
# Document
# --------------------------------------------------------------------------


def build(md_path: Path, out_path: Path, title: str, subtitle: str) -> Path:
    st = styles()
    margin = 17 * mm
    frame_width = A4[0] - 2 * margin

    def decorate(canvas, doc):
        canvas.saveState()
        if doc.page > 1:
            canvas.setFont(BODY_FONT, 7.5)
            canvas.setFillColor(MUTED)
            canvas.drawString(margin, A4[1] - 11 * mm, title)
            canvas.drawRightString(A4[0] - margin, 11 * mm, str(doc.page))
            canvas.setStrokeColor(RULE)
            canvas.setLineWidth(0.4)
            canvas.line(margin, A4[1] - 13 * mm, A4[0] - margin, A4[1] - 13 * mm)
        canvas.restoreState()

    doc = BaseDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=19 * mm,
        bottomMargin=17 * mm,
        title=title,
        author="sagar2907",
        subject=subtitle,
    )
    frame = Frame(
        margin, 17 * mm, frame_width, A4[1] - 36 * mm, id="main",
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
    )
    doc.addPageTemplates(
        [PageTemplate(id="body", frames=[frame], onPage=decorate)]
    )

    markdown = md_path.read_text(encoding="utf-8")
    # Strip the source title/subtitle; the cover page carries them.
    markdown = re.sub(r"\A#\s+.*?\n", "", markdown, count=1)
    markdown = re.sub(r"\A\s*\*.*?\*\s*\n", "", markdown, count=1)

    flow, outline = parse(markdown, st, frame_width)

    story: list = [
        Spacer(1, 58 * mm),
        Paragraph(title, st["title"]),
        Paragraph(subtitle, st["subtitle"]),
        Spacer(1, 8),
        _hr(frame_width, ACCENT, 1.2),
        Spacer(1, 10),
        Paragraph(
            "A ground-up explanation of what this project is, why every "
            "piece of it exists, and what building it taught.",
            st["subtitle"],
        ),
        PageBreak(),
        Paragraph("Contents", st["h1"]),
        _hr(frame_width, ACCENT, 1.1),
        Spacer(1, 10),
    ]
    for level, text in outline:
        story.append(Paragraph(text, st["toc1"] if level == 1 else st["toc2"]))
    story.append(PageBreak())
    story += flow

    doc.build(story)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("markdown")
    parser.add_argument("--out", default=None)
    parser.add_argument("--title", default="Agent Eval Harness")
    parser.add_argument(
        "--subtitle", default="Complete Learning Guide"
    )
    args = parser.parse_args()

    md_path = Path(args.markdown)
    out_path = Path(args.out) if args.out else md_path.with_suffix(".pdf")
    result = build(md_path, out_path, args.title, args.subtitle)
    size_kb = result.stat().st_size / 1024
    print(f"wrote {result}  ({size_kb:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
