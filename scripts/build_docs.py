"""Render the running markdown records (LOG, protocol, REPORT, notes) into .docx under docs/.
Minimal markdown: headings, bullets, numbered lists, tables, code blocks, bold/inline code."""
import re, sys, pathlib, datetime
from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ["LOG.md", "notes/protocol.md", "REPORT.md", "notes/research_robofollow_fastwam.md",
       "notes/research_metrics_tools.md"]

def add_runs(par, text):
    for tok in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
        if not tok: continue
        if tok.startswith("**"):
            par.add_run(tok[2:-2]).bold = True
        elif tok.startswith("`"):
            r = par.add_run(tok[1:-1]); r.font.name = "Consolas"
        else:
            par.add_run(tok)

def convert(md_path, out):
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Malgun Gothic"; st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Malgun Gothic")
    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            j = i + 1; buf = []
            while j < len(lines) and not lines[j].startswith("```"):
                buf.append(lines[j]); j += 1
            p = doc.add_paragraph(); r = p.add_run("\n".join(buf)); r.font.name = "Consolas"; r.font.size = Pt(8.5)
            i = j + 1; continue
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            rows = [ln]; j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                rows.append(lines[j]); j += 1
            cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
            ncol = max(len(c) for c in cells)
            t = doc.add_table(rows=len(cells), cols=ncol); t.style = "Table Grid"
            for a, row in enumerate(cells):
                for b, c in enumerate(row):
                    par = t.cell(a, b).paragraphs[0]; add_runs(par, c)
                    if a == 0:
                        for r in par.runs: r.bold = True
            i = j; continue
        m = re.match(r"^(#{1,4})\s+(.*)", ln)
        if m:
            doc.add_heading(m.group(2), level=len(m.group(1)))
        elif re.match(r"^\s*[-*]\s+", ln):
            lvl = (len(ln) - len(ln.lstrip())) // 2
            p = doc.add_paragraph(style="List Bullet 2" if lvl else "List Bullet")
            add_runs(p, re.sub(r"^\s*[-*]\s+(\[[ x]\]\s*)?", lambda mm: ("☑ " if "x" in (mm.group(1) or "") else ("☐ " if mm.group(1) else "")), ln))
        elif re.match(r"^\s*\d+\.\s+", ln):
            p = doc.add_paragraph(style="List Number"); add_runs(p, re.sub(r"^\s*\d+\.\s+", "", ln))
        elif ln.strip():
            add_runs(doc.add_paragraph(), ln)
        i += 1
    doc.add_paragraph(f"(generated {datetime.datetime.now():%Y-%m-%d %H:%M} from {md_path.relative_to(ROOT)})")
    doc.save(out)

if __name__ == "__main__":
    (ROOT / "docs").mkdir(exist_ok=True)
    for s in SRC:
        p = ROOT / s
        if p.exists():
            out = ROOT / "docs" / (p.stem + ".docx"); convert(p, out); print("wrote", out)
