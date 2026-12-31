"""Export report/final_report.md (with embedded PNG charts) to report/final_report.pdf using fpdf2."""

from __future__ import annotations

import re
from pathlib import Path

from fpdf import FPDF


def _clean_text(s: str) -> str:
    """Replace Unicode punctuation/symbols unsupported by Helvetica Latin-1."""
    replacements = {
        "—": "--",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "•": "*",
        "→": "->",
        "←": "<-",
        "≥": ">=",
        "≤": "<=",
        "×": "x",
        "₹": "INR ",
        "−": "-",
        "≈": "~",
        "…": "...",
        "\u00a0": " ",
        "Δ": "delta ",
        "σ": "sigma",
        "μ": "mu",
        "ρ": "rho",
    }
    for k, v in replacements.items():
        s = s.replace(k, v)
    # Strip markdown bold/italic/code inline markers cleanly
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"\*(.*?)\*", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    s = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", s)
    return s.encode("latin-1", "replace").decode("latin-1")


class ReportPDF(FPDF):
    def header(self) -> None:
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(100, 116, 139)
            self.cell(0, 6, "AlphaAudit | Honest Backtesting on NSE Equities | Educational Research Only", align="R")
            self.ln(7)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Page {self.page_no()} | Not investment advice", align="C")


def export_markdown_to_pdf(md_path: Path, pdf_path: Path) -> Path:
    pdf = ReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(14, 14, 14)
    pdf.add_page()

    usable_w = pdf.w - 28
    lines = md_path.read_text(encoding="utf-8").splitlines()
    base_dir = md_path.parent

    i = 0
    in_table = False
    table_rows: list[list[str]] = []
    in_code = False

    def flush_table() -> None:
        nonlocal table_rows
        if not table_rows:
            return
        # Remove separator row (|---|---|)
        cleaned_rows = [
            r for r in table_rows
            if not all(re.match(r"^:?-{2,}:?$", c.strip()) for c in r if c.strip())
        ]
        if not cleaned_rows:
            table_rows = []
            return
        n_cols = max(len(r) for r in cleaned_rows)
        # Heuristic widths proportional to max content length
        col_max = [4] * n_cols
        for r in cleaned_rows:
            for j in range(min(n_cols, len(r))):
                col_max[j] = max(col_max[j], min(len(_clean_text(r[j].strip())), 28))
        total_m = sum(col_max) or 1
        col_w = [usable_w * (m / total_m) for m in col_max]

        font_sz = 7.0 if n_cols >= 9 else 7.8 if n_cols >= 6 else 8.5
        row_h = 5.0 if n_cols >= 9 else 5.5

        for r_idx, r in enumerate(cleaned_rows):
            # Page break safety
            if pdf.get_y() + row_h > pdf.h - 16:
                pdf.add_page()
            pdf.set_x(pdf.l_margin)
            if r_idx == 0:
                pdf.set_font("Helvetica", "B", font_sz)
                pdf.set_fill_color(226, 232, 240)
                pdf.set_text_color(15, 23, 42)
                fill = True
            else:
                pdf.set_font("Helvetica", "", font_sz)
                pdf.set_fill_color(248, 250, 252) if r_idx % 2 == 0 else pdf.set_fill_color(255, 255, 255)
                pdf.set_text_color(30, 41, 59)
                fill = True
            for j in range(n_cols):
                txt = _clean_text(r[j].strip()) if j < len(r) else ""
                max_chars = max(int(col_w[j] / (font_sz * 0.24)), 6)
                if len(txt) > max_chars:
                    txt = txt[: max_chars - 1] + "."
                align = "L" if j == 0 else "R"
                pdf.cell(col_w[j], row_h, txt, border=1, align=align, fill=fill)
            pdf.ln(row_h)
        pdf.ln(2.5)
        table_rows = []

    while i < len(lines):
        raw_line = lines[i]
        stripped = raw_line.strip()

        if stripped.startswith("```"):
            if in_table:
                flush_table()
                in_table = False
            in_code = not in_code
            i += 1
            continue

        if in_code:
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Courier", "", 7.8)
            pdf.set_text_color(30, 41, 59)
            pdf.multi_cell(usable_w, 4.0, _clean_text(raw_line))
            i += 1
            continue

        # Markdown table
        if stripped.startswith("|") and stripped.endswith("|"):
            in_table = True
            cells = [c for c in stripped.strip("|").split("|")]
            table_rows.append(cells)
            i += 1
            continue
        elif in_table:
            flush_table()
            pdf.set_x(pdf.l_margin)
            in_table = False

        if not stripped:
            pdf.ln(2.2)
            pdf.set_x(pdf.l_margin)
            i += 1
            continue

        if stripped == "---":
            pdf.ln(1.5)
            y = pdf.get_y()
            pdf.set_draw_color(203, 213, 225)
            pdf.line(14, y, pdf.w - 14, y)
            pdf.ln(3.0)
            pdf.set_x(pdf.l_margin)
            i += 1
            continue

        # Image line: ![caption](path)
        img_match = re.match(r"!\[([^\]]*)\]\(([^\)]+)\)", stripped)
        if img_match:
            caption, rel = img_match.group(1), img_match.group(2)
            img_path = (base_dir / rel).resolve()
            if img_path.exists():
                if pdf.get_y() > pdf.h - 90:
                    pdf.add_page()
                pdf.image(str(img_path), x=14, w=usable_w)
                pdf.ln(1.5)
                if caption:
                    pdf.set_x(pdf.l_margin)
                    pdf.set_font("Helvetica", "I", 7.8)
                    pdf.set_text_color(71, 85, 105)
                    pdf.multi_cell(usable_w, 3.8, _clean_text(caption), align="C")
                pdf.ln(2.5)
                pdf.set_x(pdf.l_margin)
            i += 1
            continue

        # Headings
        pdf.set_x(pdf.l_margin)
        if stripped.startswith("# "):
            pdf.set_font("Helvetica", "B", 16.5)
            pdf.set_text_color(15, 23, 42)
            pdf.multi_cell(usable_w, 7.2, _clean_text(stripped[2:]))
            pdf.set_draw_color(37, 99, 235)
            pdf.set_line_width(0.6)
            y = pdf.get_y() + 1
            pdf.line(14, y, pdf.w - 14, y)
            pdf.set_line_width(0.2)
            pdf.ln(4.0)
        elif stripped.startswith("## "):
            if pdf.get_y() > pdf.h - 32:
                pdf.add_page()
            pdf.ln(2.5)
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 12.2)
            pdf.set_text_color(30, 58, 138)
            pdf.multi_cell(usable_w, 6.0, _clean_text(stripped[3:]))
            pdf.ln(1.0)
        elif stripped.startswith("### "):
            if pdf.get_y() > pdf.h - 24:
                pdf.add_page()
            pdf.ln(1.2)
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "B", 10.2)
            pdf.set_text_color(15, 23, 42)
            pdf.multi_cell(usable_w, 5.2, _clean_text(stripped[4:]))
        elif stripped.startswith("> "):
            pdf.set_x(pdf.l_margin)
            pdf.set_fill_color(241, 245, 249)
            pdf.set_font("Helvetica", "I", 8.8)
            pdf.set_text_color(51, 65, 85)
            pdf.multi_cell(usable_w, 4.6, _clean_text(stripped[2:]), fill=True)
            pdf.ln(1.2)
        elif re.match(r"^[-*]\s+", stripped):
            pdf.set_font("Helvetica", "", 8.8)
            pdf.set_text_color(30, 41, 59)
            txt = "- " + _clean_text(re.sub(r"^[-*]\s+", "", stripped))
            pdf.set_x(16)
            pdf.multi_cell(usable_w - 2, 4.4, txt)
        elif re.match(r"^\d+\.\s+", stripped):
            pdf.set_font("Helvetica", "", 8.8)
            pdf.set_text_color(30, 41, 59)
            pdf.set_x(16)
            pdf.multi_cell(usable_w - 2, 4.4, _clean_text(stripped))
        else:
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "", 8.9)
            pdf.set_text_color(30, 41, 59)
            pdf.multi_cell(usable_w, 4.5, _clean_text(stripped))

        i += 1

    if in_table:
        flush_table()

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(pdf_path))
    return pdf_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out = export_markdown_to_pdf(root / "report" / "final_report.md", root / "report" / "final_report.pdf")
    print(f"Exported PDF: {out}")
