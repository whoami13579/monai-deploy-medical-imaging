"""Render the Traditional Chinese Markdown report to A4 with an embedded CJK font."""

import argparse
import io
import re
from pathlib import Path

import pymupdf as pdf
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from markdown_it import MarkdownIt

STYLE = """
@font-face { font-family: Traditional; src: url('report-cjk.ttf'); }
body { font-family: Traditional, sans-serif; font-size: 10pt; color: #182437; line-height: 1.42; }
h1 { font-size: 25pt; line-height: 1.2; margin: 0 0 14pt; color: #15283c; }
h2 { font-size: 15pt; line-height: 1.25; margin: 15pt 0 6pt; color: #1b5473; }
p { margin: 0 0 8pt; }
a { color: #1b5473; }
code { font-family: Traditional, monospace; font-size: 8.8pt; color: #243f55; }
pre { font-size: 8.4pt; background: #edf4f7; padding: 7pt; margin: 7pt 0 9pt; }
table { font-size: 9pt; border-collapse: collapse; margin: 7pt 0 12pt; }
th, td { padding: 4pt 6pt; border: 0.5pt solid #cddce4; }
th { background: #edf4f7; }
img { max-width: 100%; }
"""


def font_for_report(path: Path, text: str) -> bytes:
    font = TTFont(path)
    if "fvar" in font:
        weights = {
            axis.axisTag: min(max(400, axis.minValue), axis.maxValue) if axis.axisTag == "wght" else axis.defaultValue
            for axis in font["fvar"].axes
        }
        instantiateVariableFont(font, weights, inplace=True)
    options = subset.Options()
    options.layout_features = []
    subsetter = subset.Subsetter(options=options)
    subsetter.populate(text=text + "•" + "".join(chr(i) for i in range(32, 127)))
    subsetter.subset(font)
    output = io.BytesIO()
    font.save(output)
    return output.getvalue()


def render(source: Path, output: Path, font: Path) -> None:
    source_text = source.read_text(encoding="utf-8")
    archive = pdf.Archive()
    archive.add(font_for_report(font, source_text), "report-cjk.ttf")
    markdown = MarkdownIt("commonmark", {"html": True}).enable("table")
    def embed_image(match):
        path = source.parent / match[1]
        archive.add(path.read_bytes(), path.name)
        return f'src="{path.name}"'

    page_size = pdf.paper_rect("a4")
    content = pdf.Rect(48, 47, page_size.width - 48, page_size.height - 48)
    rendered = io.BytesIO()
    writer = pdf.DocumentWriter(rendered)
    # Start major topics on new pages so the report tables fit without splitting.
    chapters = re.split(r"(?=^## (?:4|6|7|9|10|12)\. )", source_text, flags=re.MULTILINE)
    for chapter in chapters:
        html = re.sub(r'src="([^"]+)"', embed_image, markdown.render(chapter))
        story = pdf.Story(html, user_css=STYLE, archive=archive)
        more = True
        while more:
            device = writer.begin_page(page_size)
            more, _ = story.place(content)
            story.draw(device)
            writer.end_page()
    writer.close()

    with pdf.open(stream=rendered.getvalue()) as report:
        for page in report:
            page.draw_line((48, 804), (page_size.width - 48, 804), color=(0.77, 0.82, 0.86), width=0.5)
            page.insert_text((48, 818), "MONAI DEPLOY MEDICAL IMAGING", fontname="helv", fontsize=8, color=(0.25, 0.34, 0.43))
            page.insert_text((page_size.width - 65, 818), f"{page.number + 1:02d}", fontname="helv", fontsize=8)
        report.save(output, garbage=4, deflate=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("font", type=Path, help="Traditional Chinese TTF, for example NotoSansTC-VF.ttf")
    parser.add_argument("--source", type=Path, default=Path("docs/homework-report.md"))
    parser.add_argument("--output", type=Path, default=Path("docs/homework-report.pdf"))
    args = parser.parse_args()
    render(args.source, args.output, args.font)
