"""Build SLM_Compression_Reliability_Technical_Note.pdf from README.md headlessly.

Converts README.md via Python-Markdown, inlines figures/*.png as base64 data URIs,
and renders an A4 publication-style PDF via Headless Chrome without touching any
existing browser profile or opening any window.
"""
from __future__ import annotations

import base64
import html as html_lib
import re
import subprocess
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
README_PATH = ROOT / "README.md"
OUT_PDF = ROOT / "SLM_Compression_Reliability_Technical_Note.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page {
  size: A4;
  margin: 15mm 15mm 17mm 15mm;
  @bottom-left {
    content: "Empirical Technical Note — SLM Quantisation & Distillation";
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.5pt;
    color: #64748B;
  }
  @bottom-right {
    content: "Page " counter(page) " of " counter(pages);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.5pt;
    color: #64748B;
  }
}

* {
  box-sizing: border-box;
}

body {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 9.0pt;
  line-height: 1.44;
  color: #1E293B;
  margin: 0;
  padding: 0;
}

h1 {
  font-size: 16.5pt;
  line-height: 1.24;
  color: #0F172A;
  margin: 0 0 8pt 0;
  padding-bottom: 6pt;
  border-bottom: 2px solid #1F4E79;
  font-weight: 700;
  break-after: avoid;
  page-break-after: avoid;
}

h2 {
  font-size: 11.8pt;
  line-height: 1.3;
  color: #1F4E79;
  margin: 13pt 0 5pt 0;
  padding-bottom: 2.5pt;
  border-bottom: 1px solid #CBD5E1;
  font-weight: 700;
  break-after: avoid;
  page-break-after: avoid;
}

h3 {
  font-size: 9.8pt;
  line-height: 1.3;
  color: #0F172A;
  margin: 9pt 0 3.5pt 0;
  font-weight: 700;
  break-after: avoid;
  page-break-after: avoid;
}

p {
  margin: 0 0 5.5pt 0;
  text-align: left;
  orphans: 3;
  widows: 3;
}

ul, ol {
  margin: 0 0 6pt 0;
  padding-left: 16pt;
}

li {
  margin: 0 0 3pt 0;
}

a {
  color: #1F4E79;
  text-decoration: none;
}

hr {
  border: 0;
  border-top: 1px solid #E2E8F0;
  margin: 9pt 0;
}

blockquote {
  background: #F8FAFC;
  border-left: 3px solid #1F4E79;
  margin: 6pt 0 8pt 0;
  padding: 6pt 9pt;
  font-size: 8.5pt;
  color: #334155;
  break-inside: avoid;
  page-break-inside: avoid;
}

blockquote p:last-child {
  margin-bottom: 0;
}

code {
  font-family: "SF Mono", Menlo, Consolas, monospace;
  font-size: 8.0pt;
  background: #F1F5F9;
  padding: 0.5pt 2.5pt;
  border-radius: 2pt;
  color: #0F172A;
}

pre {
  background: #F8FAFC;
  border: 1px solid #E2E8F0;
  border-radius: 3pt;
  padding: 6pt 8pt;
  font-size: 7.9pt;
  line-height: 1.4;
  margin: 5pt 0 7pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
  white-space: pre-wrap;
}

pre code {
  background: transparent;
  padding: 0;
  font-size: 7.9pt;
}

table {
  width: 100%;
  border-collapse: collapse;
  margin: 6pt 0 8pt 0;
  font-size: 7.7pt;
  line-height: 1.32;
  break-inside: avoid;
  page-break-inside: avoid;
}

thead {
  display: table-header-group;
}

th {
  background: #F1F5F9;
  color: #0F172A;
  font-weight: 700;
  border-top: 1.2pt solid #1F4E79;
  border-bottom: 1pt solid #94A3B8;
  padding: 4pt 5pt;
  text-align: left;
  vertical-align: bottom;
}

td {
  border-bottom: 0.6pt solid #E2E8F0;
  padding: 3.4pt 5pt;
  vertical-align: top;
}

tbody tr:nth-child(even) td {
  background: #FAFBFD;
}

tbody tr:last-child td {
  border-bottom: 1pt solid #94A3B8;
}

th[style*="text-align: right"], td[style*="text-align: right"] {
  text-align: right;
  font-variant-numeric: tabular-nums;
}

figure {
  margin: 8pt 0 9pt 0;
  padding: 5pt 6pt 4pt 6pt;
  border: 0.6pt solid #E2E8F0;
  border-radius: 3pt;
  background: #FFFFFF;
  break-inside: avoid;
  page-break-inside: avoid;
}

figure img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 0 auto 3pt auto;
}

figcaption {
  font-size: 7.7pt;
  color: #475569;
  text-align: center;
  line-height: 1.3;
  font-style: italic;
}

em {
  color: #334155;
}
"""


def _inline_images(html: str) -> str:
    """Replace relative figure PNG references with base64 data URIs and wrap in <figure>."""

    def replace_p_img(match: re.Match[str]) -> str:
        alt = html_lib.unescape(match.group(1))
        src = match.group(2)
        img_path = ROOT / src
        if img_path.exists() and img_path.suffix.lower() == ".png":
            b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            src_uri = f"data:image/png;base64,{b64}"
        else:
            src_uri = src
        return (
            f'<figure><img src="{src_uri}" alt="{html_lib.escape(alt)}">'
            f"<figcaption>{html_lib.escape(alt)}</figcaption></figure>"
        )

    return re.sub(
        r'<p><img\s+alt="([^"]*)"\s+src="([^"]+)"\s*/?></p>',
        replace_p_img,
        html,
    )


def build_pdf() -> None:
    md_text = README_PATH.read_text(encoding="utf-8")
    # Remove self-referential PDF link from the rendered PDF copy
    md_text = md_text.replace("[PDF version](SLM_Compression_Reliability_Technical_Note.pdf) · ", "")
    # Make section divider rules subtle (keep header/metadata tidy)
    body_html = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists"],
        output_format="html5",
    )
    body_html = _inline_images(body_html)
    # Keep Section 6 heading together with its numbered limitations on the final page
    body_html = body_html.replace(
        "<h2>6. Methodological Limitations and Open Computer Science Questions</h2>",
        '<h2 style="break-before: page; page-break-before: always; margin-top: 0;">6. Methodological Limitations and Open Computer Science Questions</h2>',
    )

    full_html = f"""<!DOCTYPE html>
<html lang="en-GB">
<head>
  <meta charset="utf-8">
  <title>Empirical Technical Note — SLM Quantisation &amp; Distillation</title>
  <style>{CSS}</style>
</head>
<body>
{body_html}
</body>
</html>
"""

    if not Path(CHROME).exists():
        raise FileNotFoundError(f"Google Chrome not found at {CHROME}")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        html_path = tmp_path / "note.html"
        profile_dir = tmp_path / "chrome_profile"
        profile_dir.mkdir(exist_ok=True)
        html_path.write_text(full_html, encoding="utf-8")

        cmd = [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            f"--user-data-dir={profile_dir}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={OUT_PDF}",
            html_path.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0 or not OUT_PDF.exists():
            raise RuntimeError(
                f"Headless Chrome PDF build failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}"
            )

    print(f"wrote {OUT_PDF.name}: {OUT_PDF.stat().st_size:,} bytes")


if __name__ == "__main__":
    build_pdf()
