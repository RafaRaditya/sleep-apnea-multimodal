"""Bangun laporan hasil pengujian HTML dari narasi Markdown.

Sumber tunggal: reports/HASIL_PENGUJIAN.md
Keluaran: reports/hasil_pengujian.html (mandiri, grafik tertanam base64)

Parser sengaja kecil dan hanya mendukung sintaks yang dipakai di narasi:
heading, paragraf, daftar, tabel GFM, blockquote, gambar, dan garis pemisah.
"""

from __future__ import annotations

import base64
import html
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "reports" / "HASIL_PENGUJIAN.md"
OUT_PATH = ROOT / "reports" / "hasil_pengujian.html"


def esc(value: str) -> str:
    return html.escape(value, quote=False)


def slug(text: str) -> str:
    plain = re.sub(r"<[^>]+>", "", text)
    plain = plain.lower()
    plain = re.sub(r"[^a-z0-9]+", "-", plain)
    return plain.strip("-") or "bagian"


def inline(text: str) -> str:
    placeholders: list[str] = []

    def stash(match: re.Match[str]) -> str:
        placeholders.append(f"<code>{esc(match.group(1))}</code>")
        return f"\x00{len(placeholders) - 1}\x00"

    text = esc(text)
    text = re.sub(r"`([^`]+)`", stash, text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", text)
    text = re.sub(
        r"\[([^\]]+)\]\(([^)\s]+)\)",
        r'<a href="\2">\1</a>',
        text,
    )
    for index, fragment in enumerate(placeholders):
        text = text.replace(f"\x00{index}\x00", fragment)
    return text


def png_size(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    if len(header) >= 24 and header[:8] == b"\x89PNG\r\n\x1a\n":
        width, height = struct.unpack(">II", header[16:24])
        return int(width), int(height)
    return 1200, 600


def image_block(alt: str, src: str, number: int) -> str:
    path = (MD_PATH.parent / src).resolve()
    caption = f"Gambar {number}. {esc(alt)}"
    if not path.exists():
        return (
            '<figure class="missing"><div class="missing-box">'
            f"Grafik belum tersedia: <code>{esc(src)}</code>"
            f"</div><figcaption>{caption}</figcaption></figure>"
        )
    width, height = png_size(path)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        "<figure>"
        f'<img src="data:image/png;base64,{encoded}" width="{width}" height="{height}" '
        f'alt="{esc(alt)}" loading="lazy" decoding="async">'
        f"<figcaption>{caption}</figcaption>"
        "</figure>"
    )


def is_table_start(lines: list[str], index: int) -> bool:
    if index + 1 >= len(lines):
        return False
    if not lines[index].lstrip().startswith("|"):
        return False
    separator = lines[index + 1].strip().strip("|")
    return bool(re.fullmatch(r"\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?", separator))


def split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def table_block(lines: list[str], index: int) -> tuple[str, int]:
    header = split_row(lines[index])
    aligns: list[str] = []
    for cell in split_row(lines[index + 1]):
        left = cell.startswith(":")
        right = cell.endswith(":")
        if left and right:
            aligns.append("center")
        elif right:
            aligns.append("right")
        else:
            aligns.append("left")

    body: list[list[str]] = []
    cursor = index + 2
    while cursor < len(lines) and lines[cursor].lstrip().startswith("|"):
        body.append(split_row(lines[cursor]))
        cursor += 1

    head_html = "".join(
        f'<th scope="col" style="text-align:{align}">{inline(cell)}</th>'
        for cell, align in zip(header, aligns)
    )
    rows_html = []
    for row in body:
        cells = []
        for position, cell in enumerate(row):
            align = aligns[position] if position < len(aligns) else "left"
            cells.append(f'<td style="text-align:{align}">{inline(cell)}</td>')
        rows_html.append("<tr>" + "".join(cells) + "</tr>")

    table = (
        '<div class="table-wrap"><table><thead><tr>'
        f"{head_html}</tr></thead><tbody>{''.join(rows_html)}</tbody></table></div>"
    )
    return table, cursor


def list_block(lines: list[str], index: int, ordered: bool) -> tuple[str, int]:
    pattern = re.compile(r"^\s*\d+\.\s+") if ordered else re.compile(r"^\s*[-*]\s+")
    items: list[str] = []
    cursor = index
    while cursor < len(lines):
        match = pattern.match(lines[cursor])
        if not match:
            break
        items.append(inline(lines[cursor][match.end():].strip()))
        cursor += 1
    tag = "ol" if ordered else "ul"
    body = "".join(f"<li>{item}</li>" for item in items)
    return f"<{tag}>{body}</{tag}>", cursor


def quote_block(lines: list[str], index: int) -> tuple[str, int]:
    collected: list[str] = []
    cursor = index
    while cursor < len(lines) and lines[cursor].lstrip().startswith(">"):
        collected.append(lines[cursor].lstrip()[1:].strip())
        cursor += 1
    paragraphs = [inline(part) for part in collected if part]
    body = "".join(f"<p>{part}</p>" for part in paragraphs)
    return f"<blockquote>{body}</blockquote>", cursor


def parse(markdown: str) -> tuple[str, list[tuple[int, str, str]]]:
    lines = markdown.splitlines()
    blocks: list[str] = []
    toc: list[tuple[int, str, str]] = []
    figure_number = 0
    cursor = 0

    while cursor < len(lines):
        line = lines[cursor]
        stripped = line.strip()

        if not stripped:
            cursor += 1
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            anchor = slug(text)
            if level == 2:
                toc.append((level, text, anchor))
            elif level == 3:
                toc.append((level, text, anchor))
            blocks.append(f'<h{level} id="{anchor}">{inline(text)}</h{level}>')
            cursor += 1
            continue

        if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", stripped):
            blocks.append("<hr>")
            cursor += 1
            continue

        if is_table_start(lines, cursor):
            table, cursor = table_block(lines, cursor)
            blocks.append(table)
            continue

        image = re.fullmatch(r"!\[([^\]]*)\]\(([^)\s]+)\)", stripped)
        if image:
            figure_number += 1
            blocks.append(image_block(image.group(1), image.group(2), figure_number))
            cursor += 1
            continue

        if stripped.startswith(">"):
            quote, cursor = quote_block(lines, cursor)
            blocks.append(quote)
            continue

        if re.match(r"^\s*[-*]\s+", line):
            listing, cursor = list_block(lines, cursor, ordered=False)
            blocks.append(listing)
            continue

        if re.match(r"^\s*\d+\.\s+", line):
            listing, cursor = list_block(lines, cursor, ordered=True)
            blocks.append(listing)
            continue

        paragraph: list[str] = []
        while cursor < len(lines):
            current = lines[cursor]
            if not current.strip():
                break
            if current.strip().startswith(("#", ">", "|")):
                break
            if re.match(r"^\s*([-*]|\d+\.)\s+", current):
                break
            if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", current.strip()):
                break
            if re.fullmatch(r"!\[[^\]]*\]\([^)\s]+\)", current.strip()):
                break
            paragraph.append(current.strip())
            cursor += 1
        if paragraph:
            blocks.append(f"<p>{inline(' '.join(paragraph))}</p>")
        else:
            cursor += 1

    return "\n".join(blocks), toc


def toc_html(toc: list[tuple[int, str, str]]) -> str:
    if not toc:
        return ""
    items = []
    for level, text, anchor in toc:
        css = "toc-h3" if level == 3 else "toc-h2"
        items.append(f'<li class="{css}"><a href="#{anchor}">{inline(text)}</a></li>')
    return (
        '<nav class="toc" aria-label="Daftar isi">'
        '<p class="toc-title">Daftar isi</p>'
        f'<ul>{"".join(items)}</ul></nav>'
    )


CSS = """
:root {
  --paper: #fbfaf7;
  --ink: #1e2422;
  --muted: #5f6b66;
  --rule: #ddd7cb;
  --accent: #2f5d50;
  --accent-soft: #eef3f0;
  --code-bg: #f1eee7;
  --max: 54rem;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font-family: "Iowan Old Style", "Palatino Linotype", Palatino, Georgia, serif;
  font-size: 18px;
  line-height: 1.68;
  text-rendering: optimizeLegibility;
}
main {
  max-width: var(--max);
  margin: 0 auto;
  padding: 4rem 1.5rem 6rem;
}
h1, h2, h3, h4 {
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  line-height: 1.22;
  color: #16201d;
  letter-spacing: -0.011em;
}
h1 {
  font-size: 2.35rem;
  margin: 0 0 0.4rem;
  font-weight: 700;
}
h2 {
  font-size: 1.5rem;
  margin: 3.4rem 0 1rem;
  padding-top: 1.4rem;
  border-top: 1px solid var(--rule);
  font-weight: 650;
}
h3 {
  font-size: 1.12rem;
  margin: 2rem 0 0.6rem;
  font-weight: 650;
}
p { margin: 0 0 1.05rem; }
strong { font-weight: 700; }
a { color: var(--accent); text-underline-offset: 2px; }
hr {
  border: 0;
  border-top: 1px solid var(--rule);
  margin: 2.6rem 0;
}
code {
  font-family: "Cascadia Mono", "SFMono-Regular", Consolas, monospace;
  font-size: 0.84em;
  background: var(--code-bg);
  border-radius: 3px;
  padding: 0.12em 0.34em;
}
blockquote {
  margin: 1.6rem 0;
  padding: 1.05rem 1.3rem;
  background: var(--accent-soft);
  border-left: 3px solid var(--accent);
  border-radius: 0 4px 4px 0;
}
blockquote p { margin: 0 0 0.6rem; }
blockquote p:last-child { margin-bottom: 0; }
ul, ol { margin: 0 0 1.1rem; padding-left: 1.4rem; }
li { margin-bottom: 0.45rem; }
li > strong { color: #16201d; }
.table-wrap {
  overflow-x: auto;
  margin: 1.6rem 0 1.9rem;
  border: 1px solid var(--rule);
  border-radius: 5px;
  background: #fff;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 0.82rem;
  line-height: 1.45;
}
thead th {
  background: #f4f1ea;
  font-weight: 650;
  color: #25302c;
  padding: 0.62rem 0.6rem;
  border-bottom: 1px solid var(--rule);
  white-space: nowrap;
}
tbody td {
  padding: 0.55rem 0.6rem;
  border-bottom: 1px solid #eee9df;
  vertical-align: top;
  font-variant-numeric: tabular-nums;
}
tbody tr:nth-child(even) { background: #fcfbf8; }
tbody tr:last-child td { border-bottom: 0; }
figure {
  margin: 2rem 0 2.2rem;
  padding: 0;
}
figure img {
  display: block;
  width: 100%;
  height: auto;
  background: #fff;
  border: 1px solid var(--rule);
  border-radius: 5px;
}
figcaption {
  margin-top: 0.7rem;
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  font-size: 0.8rem;
  line-height: 1.5;
  color: var(--muted);
}
.missing-box {
  padding: 1.2rem;
  border: 1px dashed var(--rule);
  border-radius: 5px;
  color: var(--muted);
  font-family: "Segoe UI", sans-serif;
  font-size: 0.85rem;
}
.toc {
  margin: 2rem 0 2.6rem;
  padding: 1.2rem 1.5rem;
  border: 1px solid var(--rule);
  border-radius: 5px;
  background: #fff;
}
.toc-title {
  margin: 0 0 0.6rem;
  font-family: "Segoe UI", sans-serif;
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--muted);
}
.toc ul {
  columns: 2;
  column-gap: 2.2rem;
  margin: 0;
  padding-left: 0;
  list-style: none;
  font-family: "Segoe UI", sans-serif;
  font-size: 0.85rem;
  line-height: 1.55;
}
.toc li { margin-bottom: 0.25rem; break-inside: avoid; }
.toc a { text-decoration: none; }
.toc a:hover { text-decoration: underline; }
.toc .toc-h3 { display: none; }
.doc-meta {
  font-family: "Segoe UI", sans-serif;
  font-size: 0.88rem;
  color: var(--muted);
  line-height: 1.6;
  margin-bottom: 0.2rem;
}
footer {
  margin-top: 4rem;
  padding-top: 1.2rem;
  border-top: 1px solid var(--rule);
  font-family: "Segoe UI", sans-serif;
  font-size: 0.78rem;
  color: var(--muted);
}
@media (max-width: 640px) {
  body { font-size: 16.5px; }
  main { padding: 2.4rem 1.1rem 4rem; }
  h1 { font-size: 1.85rem; }
  h2 { font-size: 1.32rem; margin-top: 2.6rem; }
  .toc ul { columns: 1; }
  table { font-size: 0.76rem; }
}
@media print {
  :root { --paper: #fff; }
  body { font-size: 10.5pt; }
  main { max-width: none; padding: 0; }
  .toc { break-inside: avoid; }
  h2 { break-after: avoid; page-break-after: avoid; }
  figure, table, blockquote { break-inside: avoid; page-break-inside: avoid; }
  a { color: inherit; text-decoration: none; }
}
"""


def build() -> Path:
    markdown = MD_PATH.read_text(encoding="utf-8")
    body, toc = parse(markdown)

    if "<h2" in body:
        body = body.replace("<h2", toc_html(toc) + "<h2", 1)

    document = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hasil Pengujian — Deteksi Henti Napas Saat Tidur</title>
<style>{CSS}</style>
</head>
<body>
<main>
{body}
<footer>
Dokumen ini dibangun dari <code>reports/HASIL_PENGUJIAN.md</code> melalui
<code>scripts/10d_report_hasil.py</code>. Seluruh angka berasal dari artefak
eksperimen v2 yang telah lolos skrip verifikasi.
</footer>
</main>
</body>
</html>
"""
    OUT_PATH.write_text(document, encoding="utf-8")
    return OUT_PATH


if __name__ == "__main__":
    path = build()
    print(f"Laporan HTML ditulis ke {path.relative_to(ROOT)}")
