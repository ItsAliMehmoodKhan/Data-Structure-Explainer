"""Build docs/REPORT.pdf from docs/REPORT.md, locally: Markdown -> HTML -> headless Edge print-to-PDF.

Needs the `markdown` package (not in requirements.txt; install it in any venv) and Microsoft Edge.
Run from the project root:  python docs/build_pdf.py
"""
import subprocess
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parent
EDGE_PATHS = [Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
              Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")]

CSS = """
@page { size: A4; margin: 20mm 18mm 20mm 18mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #111; }
h1 { font-size: 26pt; margin: 0 0 6pt; }
h2 { font-size: 15pt; margin: 18pt 0 6pt; border-bottom: 1px solid #bbb; padding-bottom: 2pt;
     page-break-after: avoid; }
h3 { font-size: 12pt; margin: 12pt 0 4pt; page-break-after: avoid; }
p, li { text-align: justify; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f3f3f3; padding: 0 2px; }
table { border-collapse: collapse; margin: 6pt 0; page-break-inside: avoid; }
th, td { border: 1px solid #999; padding: 3pt 8pt; text-align: left; }
th { background: #eee; }
img { display: block; width: 86%; margin: 4pt auto; page-break-inside: avoid; }
.title-page { text-align: center; padding-top: 70mm; page-break-after: always; }
.title-page h2 { border: none; font-weight: 400; color: #444; margin-bottom: 40pt; }
.title-page p { text-align: center; font-size: 12pt; }
"""


def main() -> None:
    body = markdown.markdown((DOCS / "REPORT.md").read_text(encoding="utf-8"),
                             extensions=["tables", "md_in_html", "sane_lists"])
    html = DOCS / "REPORT.html"
    html.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>DSX Report</title>"
                    f"<style>{CSS}</style></head><body>{body}</body></html>", encoding="utf-8")
    edge = next(p for p in EDGE_PATHS if p.exists())
    pdf = DOCS / "REPORT.pdf"
    subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True)
    html.unlink()
    print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
