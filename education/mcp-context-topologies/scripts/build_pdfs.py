#!/usr/bin/env python3
"""Render the teaching materials to PDF for offline reading and submission.

Produces, in pdf/:
  01..05_*.pdf          the five executed notebooks, outputs included
  slides.pdf            the 50-slide deck, one slide per page, landscape
  lecture_notes.pdf     the instructor notes
  teaching_materials.pdf  all of the above concatenated, with a cover page

Uses nbconvert to HTML, then Chromium's headless print-to-PDF via Playwright.
That path keeps notebook output formatting (tables, the matplotlib figure)
intact, which a LaTeX route tends to mangle.

    python scripts/build_pdfs.py
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "pdf"
TMP = ROOT / ".pdfbuild"

# Print CSS shared by the notebook and notes renderings.
PAGE_CSS = """
@page { size: A4; margin: 15mm 13mm; }
body { font-size: 10.5pt; }
/* Let long code and output flow across pages. Forcing them to stay whole
   leaves large blank gaps, which is worse than a split listing. */
.jp-Notebook, .jp-Cell, .jp-CodeCell, pre, .highlight,
.jp-OutputArea, .jp-OutputArea-output { break-inside: auto !important; }
pre, .highlight { font-size: 8.6pt; line-height: 1.35; }
.jp-OutputArea-output pre { font-size: 8.4pt; }
/* Keep a figure or a table intact. */
img, svg, table { break-inside: avoid; max-width: 100%; }
h1, h2, h3, h4 { break-after: avoid; }
.jp-InputPrompt, .jp-OutputPrompt { display: none !important; }
.jp-Cell { padding-top: 0 !important; padding-bottom: 0 !important; }
"""


def sh(cmd: list[str], **kw) -> None:
    subprocess.run(cmd, check=True, **kw)


async def html_to_pdf(html_path: Path, pdf_path: Path, landscape: bool = False,
                      width: str | None = None, height: str | None = None,
                      extra_css: str = PAGE_CSS) -> None:
    from playwright.async_api import async_playwright

    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        page = await browser.new_page()
        await page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
        if extra_css:
            await page.add_style_tag(content=extra_css)
        await page.emulate_media(media="print")
        opts: dict = {"path": str(pdf_path), "print_background": True}
        if width and height:
            opts.update(width=width, height=height)
        else:
            opts.update(format="A4", landscape=landscape)
        await page.pdf(**opts)
        await browser.close()


async def render_slides(src: Path, pdf_path: Path) -> None:
    """One slide per page. The deck hides inactive slides, so we unhide all
    of them and let each become its own printed page."""
    from playwright.async_api import async_playwright

    css = """
    @page { size: 1280px 720px; margin: 0; }
    html, body {
        margin: 0 !important; padding: 0 !important;
        width: 1280px !important; height: auto !important;
        overflow: visible !important; background: #fff !important;
    }
    /* The deck centres #stage with an absolute position and a JS transform.
       For print we flatten it into a normal block so each slide is one page. */
    #stage {
        position: static !important;
        left: auto !important; top: auto !important;
        transform: none !important;
        width: 1280px !important; height: auto !important;
        box-shadow: none !important;
    }
    .slide {
        position: relative !important;
        inset: auto !important;
        display: flex !important;
        width: 1280px !important; height: 720px !important;
        overflow: hidden !important;
        break-after: page; page-break-after: always;
    }
    .slide:last-child { break-after: auto; page-break-after: auto; }
    /* On-screen affordances that should not print. */
    #help, #counter, #bar, #prog, .notes { display: none !important; }
    """
    async with async_playwright() as pw:
        browser = await pw.chromium.launch()
        page = await browser.new_page(viewport={"width": 1280, "height": 720})
        await page.goto(src.resolve().as_uri(), wait_until="networkidle")
        await page.add_style_tag(content=css)
        await page.emulate_media(media="screen")
        await page.pdf(path=str(pdf_path), width="1280px", height="720px",
                       print_background=True, margin={"top": "0", "bottom": "0",
                                                      "left": "0", "right": "0"})
        await browser.close()


def cover_page(dest: Path) -> None:
    """A title page so the concatenated bundle identifies itself."""
    html = TMP / "cover.html"
    html.write_text("""
<style>
 @page { size: A4; margin: 0; }
 body { margin:0; font-family: Georgia, 'Times New Roman', serif; color:#111;
        height:100vh; display:flex; flex-direction:column; justify-content:center;
        padding: 0 26mm; }
 h1 { font-size: 30pt; line-height:1.15; margin:0 0 6mm; }
 h2 { font-size: 15pt; font-weight:normal; color:#444; margin:0 0 14mm; }
 .a { font-size: 11.5pt; line-height:1.7; margin-bottom: 12mm; }
 .m { font-size: 10.5pt; color:#333; line-height:1.8; border-top:1px solid #ccc; padding-top:6mm; }
 code { font-family: 'DejaVu Sans Mono', monospace; font-size: 10pt; }
</style>
<h1>Where Did My Context Go?</h1>
<h2>Tool-routing topologies for MCP-based coding agents</h2>
<div class="a">
  Dhaval Patel<sup>1</sup> &nbsp; Chathurangi Shyalika<sup>2</sup> &nbsp;
  Shuxin Lin<sup>1</sup> &nbsp; Miaomiao Feng<sup>3</sup><br>
  <sup>1</sup>IBM T.&thinsp;J. Watson Research Center &nbsp;
  <sup>2</sup>University of South Carolina &nbsp;
  <sup>3</sup>Rensselaer Polytechnic Institute
</div>
<div class="m">
  Teaching materials, NeurIPS 2026 Education Track.<br>
  This bundle contains the five notebooks as executed, the lecture deck, and the
  instructor notes.<br>
  Runnable sources, the 85-tool corpus and the extractor:
  <code>github.com/IBM/AssetOpsBench/tree/mcp-context-topologies/education/mcp-context-topologies</code><br>
  Apache-2.0 (code), CC&nbsp;BY&nbsp;4.0 (text).
</div>
""")
    asyncio.run(html_to_pdf(html, dest, extra_css=""))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    TMP.mkdir(exist_ok=True)

    parts: list[Path] = []

    cov = TMP / "00_cover.pdf"
    cover_page(cov)
    parts.append(cov)
    print("built cover")

    # notebooks
    for nb in sorted((ROOT / "notebooks").glob("0*.ipynb")):
        html = TMP / f"{nb.stem}.html"
        sh([sys.executable, "-m", "nbconvert", "--to", "html", "--template", "lab",
            "--output", html.stem, "--output-dir", str(TMP), str(nb)],
           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pdf = OUT / f"{nb.stem}.pdf"
        asyncio.run(html_to_pdf(html, pdf))
        parts.append(pdf)
        print("built", pdf.name)

    # slides
    slides_pdf = OUT / "slides.pdf"
    asyncio.run(render_slides(ROOT / "slides" / "slides.html", slides_pdf))
    parts.append(slides_pdf)
    print("built", slides_pdf.name)

    # lecture notes
    notes_html = TMP / "lecture_notes.html"
    sh(["pandoc", str(ROOT / "slides" / "lecture_notes.md"), "-s",
        "--metadata", "title=Instructor Notes",
        "-V", "fontsize=11pt", "-o", str(notes_html)])
    notes_pdf = OUT / "lecture_notes.pdf"
    asyncio.run(html_to_pdf(notes_html, notes_pdf))
    parts.append(notes_pdf)
    print("built", notes_pdf.name)

    # concatenate
    bundle = OUT / "teaching_materials.pdf"
    try:
        from pypdf import PdfWriter
        w = PdfWriter()
        for p in parts:
            w.append(str(p))
        with open(bundle, "wb") as fh:
            w.write(fh)
        print("built", bundle.name)
    except ImportError:
        print("pypdf not installed; skipping the concatenated bundle")

    shutil.rmtree(TMP, ignore_errors=True)
    for p in sorted(OUT.glob("*.pdf")):
        print(f"  {p.name:28} {p.stat().st_size/1024:7.0f} KB")


if __name__ == "__main__":
    main()
