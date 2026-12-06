"""Render the Traditional Chinese homework report for GitHub or private submission."""

import argparse
import json
import re
from html import escape
from pathlib import Path
from urllib.parse import urlsplit

from fontTools.ttLib import TTFont
from markdown_it import MarkdownIt
from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION = ROOT / "submission"
REPOSITORY = "https://github.com/whoami13579/monai-deploy-medical-imaging"

STYLE = """
@page {
    size: A4;
    margin: 16mm 17mm 18mm;
    @bottom-left {
        content: "MONAI Deploy 醫學影像部署作業";
        width: 50%;
        font: 8pt Report, sans-serif;
        color: #53677c;
        border-top: .55pt solid #bacbd8;
        vertical-align: top;
        padding-top: 6pt;
    }
    @bottom-right {
        content: counter(page) " / " counter(pages);
        width: 50%;
        text-align: right;
        font: 8pt Report, sans-serif;
        color: #53677c;
        border-top: .55pt solid #bacbd8;
        vertical-align: top;
        padding-top: 6pt;
    }
}
html { color: #172d43; font: 10.2pt/1.5 Report, sans-serif; }
body { margin: 0; }
p { margin: 0 0 6pt; orphans: 2; widows: 2; }
a { color: #205d85; text-decoration: underline; overflow-wrap: anywhere; }
header { border-top: 2.2pt solid #265776; border-bottom: .7pt solid #bacbd8;
         padding: 12pt 0 8pt; margin: 0 0 11pt; break-inside: avoid; }
header p { margin: 0 0 3pt; }
header p:nth-of-type(1) { font-size: 13pt; color: #435d73; }
header p:nth-of-type(2) { font-size: 9.2pt; }
header .student { margin: 5pt 0 0; }
.student span { display: inline-block; margin-right: 1.65em; }
h1 { font-size: 24pt; line-height: 1.23; margin: 0 0 4pt; }
h2 { font-size: 14.1pt; line-height: 1.32; color: #1e516d; margin: 13pt 0 6pt;
     break-after: avoid; }
h2.page-start { break-before: page; margin-top: 0; }
h3 { font-size: 11pt; color: #1e516d; margin: 6pt 0 3pt; break-after: avoid; }
ul { margin: 3pt 0 9pt; padding-left: 15pt; break-inside: avoid; }
li { margin: 2pt 0; break-inside: avoid; }
code { font: 8.8pt "DejaVu Sans Mono", Report, monospace; color: #1b4660; }
pre { font: 8.45pt/1.45 "DejaVu Sans Mono", Report, monospace;
      padding: 6pt 8pt; margin: 3pt 0 8pt; background: #edf3f7;
      border-left: 2pt solid #9cb8cb; break-inside: avoid;
      white-space: pre-wrap; overflow-wrap: anywhere; }
pre code { font: inherit; }
pre:has(.language-json) { font-size: 8pt; }
pre:has(.language-python) { break-after: avoid; }
table { width: 100%; border-collapse: collapse; font-size: 9.4pt; line-height: 1.45;
        margin: 4pt 0 10pt; break-inside: avoid; }
caption { text-align: left; color: #1e516d; font-weight: bold; padding: 0 0 4pt;
          break-after: avoid; }
thead { background: #e6eff5; }
th, td { border: .55pt solid #bbcdda; padding: 3pt 6pt; text-align: left; }
tbody tr:nth-child(even) { background: #f5f8fa; }
figure { margin: 7pt 0 10pt; break-inside: avoid; }
figure img { display: block; width: 100%; height: auto; margin: 0 auto; }
figure img[src$="/lab1-pipelines.svg"] { width: 90%; }
figure img[src$="/comparison.png"] { width: 88%; }
figcaption { color: #435d73; margin-top: 4pt; font-size: 9pt; text-align: center; }
"""


def public_evidence_links(tokens, source: Path) -> None:
    """Point relative Markdown links at the repository when read in the PDF."""
    for token in tokens:
        if token.children:
            public_evidence_links(token.children, source)
        if token.type != "link_open":
            continue
        href = token.attrGet("href")
        parsed = urlsplit(href)
        if parsed.scheme or parsed.netloc or not parsed.path:
            continue
        target = (source.parent / parsed.path).resolve()
        if target.is_relative_to(ROOT):
            path = target.relative_to(ROOT).as_posix()
            anchor = f"#{parsed.fragment}" if parsed.fragment else ""
            token.attrSet("href", f"{REPOSITORY}/blob/main/{path}{anchor}")


def render(source: Path, output: Path, font: Path, student: dict | None = None) -> None:
    if student:
        with TTFont(font) as typeface:
            cmap = typeface.getBestCmap()
        if any(ord(character) not in cmap for character in student["name"]):
            raise ValueError("The report font does not cover every character in the student name.")

    markdown = MarkdownIt("commonmark").enable("table")
    tokens = markdown.parse(source.read_text(encoding="utf-8"))
    title = tokens[1].content
    public_evidence_links(tokens, source)
    body = markdown.renderer.render(tokens, markdown.options, {})
    body = re.sub(
        r"<p>(<img [^>]+>)</p>\n<p><em>(圖 [^<]+)</em></p>",
        r"<figure>\1<figcaption>\2</figcaption></figure>",
        body,
    )
    body = re.sub(
        r"<p><strong>(表 [^<]+)</strong></p>\n<table>",
        r"<table><caption>\1</caption>",
        body,
    )
    header, separator, report = body.partition("<h2>")
    report = re.sub(
        r"<h2>(?=(?:4|7|12)\. )",
        '<h2 class="page-start">',
        report,
    )
    if student:
        name = escape(student["name"])
        student_id = escape(student["student_id"])
        header += f'<p class="student"><span>姓名：{name}</span><span>學號：{student_id}</span></p>'
    html = f"""<!DOCTYPE html>
<html lang="zh-Hant-TW">
<head>
<meta charset="utf-8">
<title>{escape(title)}</title>
<style>
@font-face {{ font-family: Report; src: url("{font.resolve().as_uri()}"); }}
{STYLE}
</style>
</head>
<body><header>{header}</header><main>{separator}{report}</main></body>
</html>"""
    HTML(string=html, base_url=str(source.resolve().parent)).write_pdf(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("font", type=Path, help="Complete Traditional Chinese OTF or TTF")
    parser.add_argument("--source", type=Path, default=ROOT / "docs/homework-report.md")
    parser.add_argument("--output", type=Path, help="Public PDF output path")
    parser.add_argument(
        "--student-info", type=Path, metavar="JSON",
        help="Read name and student_id from JSON in submission/ and render the private PDF there",
    )
    args = parser.parse_args()

    if args.student_info:
        output = SUBMISSION / "MONAI_Deploy_Homework.pdf"
        if (
            args.output
            or SUBMISSION.resolve() != SUBMISSION
            or not args.student_info.resolve().is_relative_to(SUBMISSION)
            or output.resolve() != output
        ):
            parser.error("Private configuration and output must stay in submission/. Omit --output.")
        student = json.loads(args.student_info.read_text(encoding="utf-8"))
        if not isinstance(student, dict) or not all(
            isinstance(student.get(field), str) and student[field].strip()
            for field in ("name", "student_id")
        ):
            parser.error("Student configuration must supply nonempty name and student_id strings.")
    else:
        output = args.output or ROOT / "docs/homework-report.pdf"
        student = None

    render(args.source.resolve(), output, args.font, student)


if __name__ == "__main__":
    main()
