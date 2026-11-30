"""Render a notes Markdown file to PDF (weasyprint).  python scripts/notes_to_pdf.py notes/<file>.md"""

import re
import sys
from pathlib import Path

import markdown
import weasyprint

CSS = """
@page { size: Letter; margin: 0.8in 0.75in; @bottom-center { content: counter(page); font-size: 9pt; color: #666; } }
body { font-family: 'DejaVu Sans', sans-serif; font-size: 10pt; line-height: 1.45; color: #191919; }
h1 { font-size: 20pt; margin: 0 0 6pt; }
h2 { font-size: 14pt; margin: 18pt 0 6pt; padding-bottom: 3pt; border-bottom: 1px solid #c2c2c2; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; page-break-after: avoid; }
p { margin: 4pt 0; }
ul, ol { margin: 3pt 0 6pt; padding-left: 18pt; }
li { margin: 1.5pt 0; }
li > ul, li > ol { margin: 1pt 0 2pt; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.6pt; background: #f2f2f2; padding: 0 2pt; border-radius: 2pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 8.8pt; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #d0d0d0; padding: 3pt 5pt; vertical-align: top; text-align: left; }
th { background: #eef5fd; }
hr { border: none; border-top: 1px solid #e0e0e0; margin: 12pt 0; }
"""
ITEM = re.compile(r"^(\s*)([-*]|\d+\.)\s")


def normalize(src: str) -> str:
    """GitHub-style lists -> Python-Markdown: blank line before a list, 4-space nesting."""
    out, prev = [], ""
    for line in src.splitlines():
        m = ITEM.match(line)
        if line.startswith(" ") and line.strip():
            indent = len(line) - len(line.lstrip(" "))
            line = " " * (indent * 2) + line.lstrip(" ")
        if m and not m.group(1) and prev.strip() and not ITEM.match(prev) and not prev.startswith(" "):
            out.append("")
        out.append(line)
        prev = line
    return "\n".join(out)


def main() -> int:
    md = Path(sys.argv[1])
    body = markdown.markdown(normalize(md.read_text()), extensions=["tables", "fenced_code", "sane_lists"])
    html = f"<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    out = md.with_suffix(".pdf")
    weasyprint.HTML(string=html).write_pdf(out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
