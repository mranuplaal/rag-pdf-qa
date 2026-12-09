"""Generate the two sample PDFs in docs/ from their .txt sources (reportlab)."""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

DOCS = Path(__file__).resolve().parents[1] / "docs"


def make_pdf(txt_path: Path) -> Path:
    lines = txt_path.read_text(encoding="utf-8").splitlines()
    out = txt_path.with_suffix(".pdf")
    c = canvas.Canvas(str(out), pagesize=A4)
    y = A4[1] - 50
    c.setFont("Helvetica", 11)
    for line in lines:
        if y < 50:
            c.showPage()
            y = A4[1] - 50
            c.setFont("Helvetica", 11)
        c.drawString(50, y, line[:110])
        y -= 15
    c.save()
    return out


if __name__ == "__main__":
    for txt in sorted(DOCS.glob("*.txt")):
        print("wrote", make_pdf(txt))
