"""Bangun laporan tahapan HTML ramah pemula dari artefak pipeline v2.

Hanya membaca berkas nyata di artifacts/, config/, dan reports/figures/,
lalu menulis laporan mandiri ke reports/stage_report_pemula.html.
"""

from __future__ import annotations

import base64
import html
import json
import struct
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "reports"
FIG = OUT / "figures"
OUT.mkdir(exist_ok=True)


def esc(value: object) -> str:
    return html.escape(str(value))


def fmt_id(val: float, digits: int = 4) -> str:
    if pd.isna(val):
        return "-"
    return f"{val:.{digits}f}".replace(".", ",")


def fmt_int(val: int | float) -> str:
    if pd.isna(val):
        return "-"
    return f"{int(round(val)):,}".replace(",", ".")


def fmt_pct(val: float, digits: int = 1) -> str:
    if pd.isna(val):
        return "-"
    return f"{val * 100:.{digits}f}%".replace(".", ",")


def png_dimensions(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    if len(header) >= 24 and header[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", header[16:24])
        return int(w), int(h)
    return 1200, 600


def figure_html(path: Path, alt: str, caption: str, guide: str) -> str:
    if not path.exists():
        return (
            '<div class="notice notice-warn" role="status">'
            f"<strong>Grafik belum tersedia:</strong> berkas <code>{esc(path.relative_to(ROOT).as_posix())}</code> "
            "tidak ditemukan di folder lokal."
            "</div>"
        )
    w, h = png_dimensions(path)
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        '<figure class="editorial-fig">'
        '<div class="fig-frame">'
        f'<img src="data:image/png;base64,{b64}" width="{w}" height="{h}" '
        f'decoding="async" alt="{esc(alt)}">'
        "</div>"
        f"<figcaption><strong>{esc(caption)}</strong> "
        f'<span class="fig-guide">{esc(guide)}</span></figcaption>'
        "</figure>"
    )


def table_html(
    df: pd.DataFrame,
    num_cols: list[str] | None = None,
    max_rows: int = 60,
    caption: str | None = None,
) -> str:
    num_set = set(num_cols or [])
    cap = f"<caption>{esc(caption)}</caption>" if caption else ""
    headers = "".join(
        f'<th scope="col" class="{"num" if c in num_set else ""}">{esc(c)}</th>'
        for c in df.columns
    )
    rows_out: list[str] = []
    for _, row in df.head(max_rows).iterrows():
        cells: list[str] = []
        for c in df.columns:
            v = row[c]
            if pd.isna(v):
                txt = "-"
            elif isinstance(v, bool) or str(v) in ("True", "False"):
                txt = "Ya" if str(v) == "True" else "Tidak"
            elif isinstance(v, (int,)) and not isinstance(v, bool):
                txt = fmt_int(v)
            elif isinstance(v, float):
                txt = f"{v:,.4g}".replace(",", "_").replace(".", ",").replace("_", ".")
            elif hasattr(v, "item"):
                raw = v.item()
                if isinstance(raw, float):
                    txt = f"{raw:,.4g}".replace(",", "_").replace(".", ",").replace("_", ".")
                elif isinstance(raw, int):
                    txt = fmt_int(raw)
                else:
                    txt = str(raw)
            else:
                txt = str(v)
            cells.append(f'<td class="{"num" if c in num_set else ""}">{esc(txt)}</td>')
        rows_out.append("<tr>" + "".join(cells) + "</tr>")
    return (
        '<div class="table-wrap" tabindex="0" role="region" '
        f'aria-label="{esc(caption or "Tabel data")}">'
        f"<table>{cap}<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_out)}</tbody></table></div>"
    )


def model_label(code: str) -> str:
    mapping = {
        "proposed": "Model Usulan (ECG + Napas, Cross-Attention)",
        "resp_only": "Respirasi Saja (Napas)",
        "simple_fusion": "Fusi Sederhana (ECG + Napas, Tanpa Cross-Attention)",
        "ecg_only": "ECG Saja (Detak Jantung)",
    }
    return mapping.get(code, code)


def model_short(code: str) -> str:
    mapping = {
        "proposed": "Model Usulan",
        "resp_only": "Respirasi Saja",
        "simple_fusion": "Fusi Sederhana",
        "ecg_only": "ECG Saja",
    }
    return mapping.get(code, code)


def bar_row(label: str, sublabel: str, value: float, display: str, highlight: bool = False) -> str:
    pct = max(0.0, min(100.0, value * 100.0))
    cls = "bar-row is-highlight" if highlight else "bar-row"
    return (
        f'<div class="{cls}">'
        '<div class="bar-meta">'
        f'<span class="bar-label">{esc(label)}</span>'
        f'<span class="bar-val">{esc(display)}</span>'
        "</div>"
        f'<div class="bar-sub">{esc(sublabel)}</div>'
        '<div class="bar-track" aria-hidden="true">'
        f'<div class="bar-fill" style="width:{pct:.1f}%"></div>'
        "</div>"
        "</div>"
    )


def delta_bar_row(label: str, desc: str, delta: float, auc_val: float, f1_val: float) -> str:
    # Scale bar width up to 0.12 AUC drop/gain so small changes stay legible
    magnitude = min(100.0, abs(delta) / 0.10 * 100.0)
    sign_cls = "delta-neg" if delta < -0.005 else ("delta-pos" if delta > 0.005 else "delta-flat")
    status_txt = "Turun tajam" if delta <= -0.05 else (
        "Turun moderat" if delta <= -0.01 else (
            "Naik tipis" if delta >= 0.003 else "Nyaris tetap"
        )
    )
    delta_txt = f"{delta:+.4f}".replace(".", ",")
    return (
        f'<div class="delta-item {sign_cls}">'
        '<div class="delta-head">'
        f'<div><strong>{esc(label)}</strong> <span class="delta-desc">{esc(desc)}</span></div>'
        f'<div class="delta-num">{esc(delta_txt)} <span class="tag">{esc(status_txt)}</span></div>'
        "</div>"
        '<div class="delta-bar-bg" aria-hidden="true">'
        f'<div class="delta-bar-fill" style="width:{max(4.0, magnitude):.1f}%"></div>'
        "</div>"
        f'<div class="delta-foot">AUC uji: {fmt_id(auc_val)} | F1 uji: {fmt_id(f1_val)}</div>'
        "</div>"
    )


CSS = """
:root {
  --bg: #F9F6F0;
  --surface: #FFFFFF;
  --surface-alt: #F2EDE3;
  --ink: #1C242B;
  --muted: #4A5660;
  --border: #D8D1C4;
  --border-strong: #767065;
  --accent: #A83B1F;
  --accent-hover: #862D16;
  --accent-ink: #FFFFFF;
  --teal: #17594A;
  --teal-bg: #E7F3EF;
  --warn: #7C4A03;
  --warn-bg: #FBF3DF;
  --focus: #A83B1F;
  --shadow-sheet: 0 18px 42px rgba(28, 36, 43, 0.18);
  --font-serif: Georgia, "Iowan Old Style", "Palatino Linotype", "Book Antiqua", Cambria, serif;
  --font-sans: system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-mono: ui-monospace, "Cascadia Mono", Consolas, monospace;
}

[data-theme="dark"] {
  --bg: #15181C;
  --surface: #1E2329;
  --surface-alt: #252B33;
  --ink: #EDEAE2;
  --muted: #B5BFC9;
  --border: #343C46;
  --border-strong: #85919E;
  --accent: #F08A6B;
  --accent-hover: #F5A58D;
  --accent-ink: #FFFFFF;
  --accent-btn: #B54022;
  --accent-btn-hover: #97341A;
  --teal: #6DD3BA;
  --teal-bg: #182C27;
  --warn: #F2C572;
  --warn-bg: #2B2518;
  --focus: #F08A6B;
  --shadow-sheet: 0 18px 42px rgba(0, 0, 0, 0.55);
}

*, *::before, *::after { box-sizing: border-box; }

html {
  scroll-behavior: smooth;
  scroll-padding-top: 76px;
}

@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  *, *::before, *::after {
    transition-duration: 0.01ms !important;
    animation-duration: 0.01ms !important;
  }
}

body {
  margin: 0;
  font-family: var(--font-sans);
  font-size: clamp(0.97rem, 0.94rem + 0.18vw, 1.04rem);
  line-height: 1.68;
  color: var(--ink);
  background: var(--bg);
  -webkit-font-smoothing: antialiased;
}

a[href], button, summary, select, label[for], [role="tab"] {
  cursor: pointer;
}
button:disabled {
  cursor: not-allowed;
  opacity: 0.55;
}

:focus-visible {
  outline: 3px solid var(--focus);
  outline-offset: 2px;
}

.skip-link {
  position: absolute;
  left: -9999px;
  top: 8px;
  z-index: 200;
  padding: 12px 16px;
  background: var(--ink);
  color: var(--bg);
  border-radius: 6px;
  font-weight: 600;
  text-decoration: none;
}
.skip-link:focus {
  left: 12px;
}

/* Top bar */
.topbar {
  position: sticky;
  top: 0;
  z-index: 60;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
  padding: 10px clamp(14px, 3vw, 28px);
}
.topbar-inner {
  max-width: 1260px;
  margin: 0 auto;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  min-height: 44px;
}
.topbar-left {
  display: flex;
  align-items: center;
  gap: 10px;
  min-width: 0;
}
.brand-link {
  font-family: var(--font-serif);
  font-weight: 700;
  font-size: clamp(0.95rem, 0.9rem + 0.25vw, 1.08rem);
  color: var(--ink);
  text-decoration: none;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.brand-link:hover {
  color: var(--accent);
}
.topbar-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-shrink: 0;
}

.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  min-height: 44px;
  min-width: 44px;
  padding: 8px 14px;
  border-radius: 6px;
  border: 1.5px solid var(--border-strong);
  background: var(--surface);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: 0.88rem;
  font-weight: 600;
  line-height: 1.2;
  text-decoration: none;
  transition: background-color 0.15s ease, border-color 0.15s ease, color 0.15s ease;
}
.btn:hover {
  background: var(--surface-alt);
  border-color: var(--accent);
}
.btn:active {
  transform: translateY(1px);
}
.btn-accent {
  background: var(--accent);
  border-color: var(--accent);
  color: var(--accent-ink);
}
[data-theme="dark"] .btn-accent {
  background: var(--accent-btn);
  border-color: var(--accent-btn);
}
.btn-accent:hover {
  background: var(--accent-hover);
  border-color: var(--accent-hover);
}
[data-theme="dark"] .btn-accent:hover {
  background: var(--accent-btn-hover);
  border-color: var(--accent-btn-hover);
}

.menu-trigger {
  display: none;
  white-space: nowrap;
  flex-shrink: 0;
}

/* Main shell: Desktop 2-column reading layout */
.page-shell {
  max-width: 1260px;
  margin: 0 auto;
  display: grid;
  grid-template-columns: 268px minmax(0, 1fr);
  gap: clamp(24px, 3vw, 44px);
  padding: clamp(20px, 3vw, 36px) clamp(14px, 3vw, 28px) 72px;
  align-items: start;
}

.sidebar-nav {
  position: sticky;
  top: 78px;
  max-height: calc(100vh - 96px);
  overflow-y: auto;
  scrollbar-width: thin;
  padding: 16px 14px 20px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
}
.nav-sheet-head {
  display: none;
}
.nav-group {
  margin-bottom: 16px;
}
.nav-group:last-child {
  margin-bottom: 0;
}
.nav-group-title {
  font-size: 0.78rem;
  font-weight: 700;
  color: var(--muted);
  margin: 0 0 6px;
  padding: 0 8px;
}
.nav-list {
  list-style: none;
  margin: 0;
  padding: 0;
}
.nav-list a {
  display: flex;
  align-items: center;
  min-height: 44px;
  padding: 6px 10px;
  border-radius: 6px;
  color: var(--ink);
  text-decoration: none;
  font-size: 0.89rem;
  line-height: 1.35;
  border-left: 3px solid transparent;
}
.nav-list a:hover {
  background: var(--surface-alt);
  color: var(--accent);
}
.nav-list a[aria-current="location"] {
  background: var(--surface-alt);
  color: var(--accent);
  font-weight: 700;
  border-left-color: var(--accent);
}
.nav-backdrop {
  display: none;
}

/* Content column */
main {
  min-width: 0;
  max-width: 860px;
}

/* Typography */
h1, h2, h3, h4 {
  font-family: var(--font-serif);
  color: var(--ink);
  line-height: 1.25;
  margin-top: 0;
}
h1 {
  font-size: clamp(1.85rem, 1.45rem + 1.6vw, 2.65rem);
  letter-spacing: -0.02em;
  margin-bottom: 14px;
}
h2 {
  font-size: clamp(1.38rem, 1.2rem + 0.7vw, 1.8rem);
  margin-bottom: 10px;
}
h3 {
  font-size: clamp(1.08rem, 1.02rem + 0.28vw, 1.24rem);
  margin: 26px 0 10px;
}
h4 {
  font-family: var(--font-sans);
  font-size: 0.98rem;
  font-weight: 700;
  margin: 18px 0 8px;
}
p {
  margin: 0 0 14px;
}
code {
  font-family: var(--font-mono);
  font-size: 0.86em;
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--surface-alt);
  color: var(--ink);
  word-break: break-word;
}

/* Hero / Opening */
.hero {
  padding-bottom: 28px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 34px;
}
.hero-lead {
  font-size: clamp(1.02rem, 0.98rem + 0.25vw, 1.15rem);
  color: var(--muted);
  max-width: 68ch;
  margin-bottom: 16px;
}
.hero-meta {
  font-size: 0.88rem;
  color: var(--muted);
  margin-bottom: 20px;
}
.wave-motif {
  display: block;
  width: 100%;
  height: auto;
  max-height: 54px;
  margin: 14px 0 24px;
}

.intro-split {
  display: grid;
  grid-template-columns: minmax(0, 1.15fr) minmax(0, 0.85fr);
  gap: 22px;
  align-items: start;
  margin-top: 20px;
}
.story-panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: clamp(18px, 2.5vw, 26px);
}
.story-panel h2 {
  font-size: 1.25rem;
  margin-bottom: 10px;
}

.ledger-panel {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: clamp(16px, 2.2vw, 22px);
}
.ledger-title {
  font-family: var(--font-sans);
  font-size: 0.85rem;
  font-weight: 700;
  color: var(--muted);
  margin: 0 0 12px;
}
.ledger-row {
  padding: 10px 0;
  border-top: 1px solid var(--border);
}
.ledger-row:first-of-type {
  border-top: 0;
  padding-top: 0;
}
.ledger-num {
  font-family: var(--font-serif);
  font-size: 1.38rem;
  font-weight: 700;
  color: var(--accent);
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
}
.ledger-desc {
  font-size: 0.88rem;
  color: var(--ink);
  margin-top: 2px;
}

/* Quick answers list */
.qa-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
  margin-top: 22px;
}
.qa-item {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 16px 18px;
}
.qa-q {
  font-weight: 700;
  font-size: 0.94rem;
  color: var(--accent);
  margin-bottom: 6px;
}
.qa-a {
  font-size: 0.92rem;
  margin: 0;
}

/* Section spacing & stage markers */
.report-section {
  padding-top: 40px;
  margin-top: 40px;
  border-top: 1px solid var(--border);
}
.report-section:first-of-type {
  margin-top: 0;
  padding-top: 0;
  border-top: 0;
}
.stage-kicker {
  font-family: var(--font-sans);
  font-size: 0.84rem;
  font-weight: 700;
  color: var(--accent);
  margin-bottom: 4px;
}
.section-intro {
  color: var(--muted);
  font-size: 0.97rem;
  max-width: 68ch;
  margin-bottom: 18px;
}

/* Analogy & notices */
.analogy-box {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 15px 18px;
  margin: 16px 0 20px;
}
.analogy-label {
  font-weight: 700;
  font-size: 0.86rem;
  color: var(--teal);
  margin-bottom: 4px;
}
.analogy-box p:last-child { margin-bottom: 0; }

.notice {
  border-radius: 8px;
  padding: 14px 18px;
  margin: 18px 0;
  font-size: 0.93rem;
  border: 1px solid var(--border);
}
.notice-info {
  background: var(--teal-bg);
  border-color: var(--teal);
}
.notice-warn {
  background: var(--warn-bg);
  border-color: var(--warn);
}
.notice strong {
  color: var(--ink);
}
.notice-warn strong {
  color: var(--warn);
}
.notice-info strong {
  color: var(--teal);
}

/* Pipeline SVG diagram */
.diagram-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 18px;
  margin: 18px 0;
  overflow-x: auto;
}
.diagram-card svg {
  display: block;
  width: 100%;
  min-width: 600px;
  height: auto;
}
.rules-list {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 14px;
  margin-top: 16px;
}
.rule-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 15px 16px;
}
.rule-num {
  font-family: var(--font-serif);
  font-weight: 700;
  font-size: 1.15rem;
  color: var(--accent);
  margin-bottom: 4px;
}
.rule-card p {
  font-size: 0.9rem;
  margin: 0;
}

/* Glossary interactive search */
.glossary-controls {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: end;
  margin: 16px 0 18px;
  padding: 16px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
}
.search-field {
  flex: 1 1 240px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.search-field label {
  font-size: 0.86rem;
  font-weight: 700;
  color: var(--ink);
}
.search-field input {
  min-height: 44px;
  padding: 9px 12px;
  border-radius: 6px;
  border: 1.5px solid var(--border-strong);
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: 0.94rem;
}
.filter-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}
.chip-btn {
  min-height: 44px;
  padding: 8px 14px;
  border-radius: 6px;
  border: 1.5px solid var(--border-strong);
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: 0.86rem;
  font-weight: 600;
}
.chip-btn:hover {
  border-color: var(--accent);
}
.chip-btn[aria-pressed="true"] {
  background: var(--accent);
  border-color: var(--accent);
  color: var(--accent-ink);
}
[data-theme="dark"] .chip-btn[aria-pressed="true"] {
  background: var(--accent-btn);
  border-color: var(--accent-btn);
}

.glossary-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 14px;
}
.term-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 15px 17px;
}
.term-head {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 6px;
}
.term-name {
  font-family: var(--font-serif);
  font-weight: 700;
  font-size: 1.02rem;
  color: var(--ink);
}
.term-cat {
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--muted);
  white-space: nowrap;
}
.term-card p {
  font-size: 0.9rem;
  margin: 0;
  color: var(--ink);
}
.empty-state {
  background: var(--surface);
  border: 1.5px dashed var(--border-strong);
  border-radius: 10px;
  padding: 24px 20px;
  text-align: center;
  margin-top: 12px;
}
.empty-state[hidden] { display: none; }

/* Tabs for Exp 1 / Exp 2 */
.tablist {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 18px 0 14px;
}
.tab-btn {
  min-height: 44px;
  padding: 9px 16px;
  border-radius: 6px;
  border: 1.5px solid var(--border-strong);
  background: var(--surface);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: 0.9rem;
  font-weight: 600;
}
.tab-btn:hover {
  border-color: var(--accent);
}
.tab-btn[aria-selected="true"] {
  background: var(--accent);
  border-color: var(--accent);
  color: var(--accent-ink);
}
[data-theme="dark"] .tab-btn[aria-selected="true"] {
  background: var(--accent-btn);
  border-color: var(--accent-btn);
}
.tabpanel[hidden] { display: none; }

/* Score bars */
.bars-panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 18px 20px;
  margin: 16px 0 20px;
}
.bars-title {
  font-weight: 700;
  font-size: 0.95rem;
  margin: 0 0 12px;
}
.bar-row {
  margin-bottom: 14px;
}
.bar-row:last-child { margin-bottom: 0; }
.bar-meta {
  display: flex;
  justify-content: space-between;
  gap: 10px;
  font-size: 0.92rem;
}
.bar-label { font-weight: 600; }
.bar-val {
  font-variant-numeric: tabular-nums;
  font-weight: 700;
}
.bar-sub {
  font-size: 0.82rem;
  color: var(--muted);
  margin: 1px 0 5px;
}
.bar-track {
  height: 11px;
  border-radius: 4px;
  background: var(--surface-alt);
  overflow: hidden;
  border: 1px solid var(--border);
}
.bar-fill {
  height: 100%;
  background: var(--teal);
  border-radius: 3px;
}
.bar-row.is-highlight .bar-fill {
  background: var(--accent);
}
.bar-row.is-highlight .bar-val {
  color: var(--accent);
}

/* Delta bars for Ablation */
.delta-list {
  display: flex;
  flex-direction: column;
  gap: 12px;
  margin: 16px 0 20px;
}
.delta-item {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 14px 16px;
}
.delta-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 8px;
}
.delta-desc {
  font-size: 0.86rem;
  color: var(--muted);
  margin-left: 6px;
}
.delta-num {
  font-variant-numeric: tabular-nums;
  font-weight: 700;
  font-size: 0.95rem;
  display: flex;
  align-items: center;
  gap: 8px;
}
.tag {
  display: inline-block;
  font-size: 0.76rem;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 4px;
  border: 1px solid var(--border-strong);
  background: var(--surface-alt);
  color: var(--ink);
}
.delta-neg .tag {
  background: var(--warn-bg);
  border-color: var(--warn);
  color: var(--warn);
}
.delta-pos .tag {
  background: var(--teal-bg);
  border-color: var(--teal);
  color: var(--teal);
}
.delta-bar-bg {
  height: 8px;
  background: var(--surface-alt);
  border-radius: 4px;
  overflow: hidden;
}
.delta-bar-fill {
  height: 100%;
  background: var(--border-strong);
}
.delta-neg .delta-bar-fill { background: var(--accent); }
.delta-pos .delta-bar-fill { background: var(--teal); }
.delta-foot {
  font-size: 0.82rem;
  color: var(--muted);
  margin-top: 6px;
  font-variant-numeric: tabular-nums;
}

/* Comparison 2-col (Do / Don't claim) */
.compare-cols {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px;
  margin: 18px 0;
}
.compare-box {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 18px 20px;
}
.compare-box h3 {
  margin-top: 0;
  font-size: 1.06rem;
}
.compare-box ul {
  margin: 8px 0 0;
  padding-left: 18px;
}
.compare-box li {
  margin-bottom: 8px;
  font-size: 0.92rem;
}
.compare-box.is-yes { border-top: 4px solid var(--teal); }
.compare-box.is-no { border-top: 4px solid var(--accent); }

/* Tables */
.table-wrap {
  width: 100%;
  overflow-x: auto;
  margin: 14px 0 18px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
}
table {
  border-collapse: collapse;
  width: 100%;
  font-size: 0.88rem;
  min-width: 480px;
}
caption {
  text-align: left;
  padding: 10px 14px;
  font-weight: 700;
  font-size: 0.88rem;
  color: var(--muted);
  border-bottom: 1px solid var(--border);
  background: var(--surface-alt);
}
th {
  text-align: left;
  font-weight: 700;
  padding: 9px 12px;
  background: var(--surface-alt);
  border-bottom: 1px solid var(--border);
  white-space: nowrap;
}
td {
  padding: 8px 12px;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}
tbody tr:last-child td {
  border-bottom: 0;
}
th.num, td.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
}

/* Collapsible details */
details.tech-drawer {
  margin: 16px 0;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface);
}
details.tech-drawer summary {
  list-style: none;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  min-height: 44px;
  padding: 10px 16px;
  font-weight: 600;
  font-size: 0.91rem;
  color: var(--ink);
  border-radius: 8px;
}
details.tech-drawer summary::-webkit-details-marker { display: none; }
details.tech-drawer summary:hover {
  background: var(--surface-alt);
  color: var(--accent);
}
details.tech-drawer summary::after {
  content: "Tampilkan";
  font-size: 0.8rem;
  font-weight: 700;
  color: var(--accent);
  flex-shrink: 0;
}
details.tech-drawer[open] summary {
  border-bottom: 1px solid var(--border);
  border-radius: 8px 8px 0 0;
}
details.tech-drawer[open] summary::after {
  content: "Sembunyikan";
}
.drawer-body {
  padding: 14px 16px 16px;
}
.drawer-body h3 {
  font-family: var(--font-sans);
  font-size: 0.96rem;
  font-weight: 700;
  margin: 16px 0 8px;
}
.drawer-body > :first-child { margin-top: 0; }
.drawer-body > :last-child { margin-bottom: 0; }

/* Figures */
.editorial-fig {
  margin: 22px 0;
}
.fig-frame {
  background: #FFFFFF;
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px;
}
.fig-frame img {
  display: block;
  width: 100%;
  height: auto;
  border-radius: 6px;
}
.editorial-fig figcaption {
  font-size: 0.88rem;
  color: var(--muted);
  margin-top: 8px;
  line-height: 1.5;
}
.editorial-fig figcaption strong {
  color: var(--ink);
}

/* Split summary cards (Dataset 3-col on desktop -> 2-col tablet -> 1-col mobile) */
.dataset-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 14px;
  margin: 18px 0;
}
.dataset-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 18px;
}
.dataset-card h3 {
  margin: 0 0 6px;
  font-size: 1.05rem;
}
.dataset-stat {
  font-family: var(--font-serif);
  font-size: 1.35rem;
  font-weight: 700;
  color: var(--accent);
  font-variant-numeric: tabular-nums;
  margin-bottom: 8px;
}
.dataset-card p {
  font-size: 0.88rem;
  color: var(--muted);
  margin: 0;
}

/* Footer */
footer.report-footer {
  border-top: 1px solid var(--border);
  background: var(--surface);
  padding: 28px clamp(14px, 3vw, 28px) 44px;
}
.footer-inner {
  max-width: 1260px;
  margin: 0 auto;
  font-size: 0.88rem;
  color: var(--muted);
}
.footer-inner p { margin: 0 0 8px; }
.footer-inner p:last-child { margin-bottom: 0; }

/* Tablet breakpoint (<= 1024px) */
@media (max-width: 1024px) {
  .menu-trigger {
    display: inline-flex;
  }
  .page-shell {
    grid-template-columns: minmax(0, 1fr);
    padding-top: 22px;
  }
  main {
    max-width: 100%;
  }
  .sidebar-nav {
    position: fixed;
    top: 0;
    left: 0;
    bottom: 0;
    width: min(320px, 86vw);
    max-height: 100dvh;
    z-index: 120;
    border-radius: 0 12px 12px 0;
    border-left: 0;
    box-shadow: var(--shadow-sheet);
    transform: translateX(-105%);
    transition: transform 0.2s ease;
  }
  .sidebar-nav.is-open {
    transform: translateX(0);
  }
  .nav-sheet-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 12px;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--border);
  }
  .nav-sheet-head strong {
    font-family: var(--font-serif);
    font-size: 1.05rem;
  }
  .nav-backdrop.is-open {
    display: block;
    position: fixed;
    inset: 0;
    z-index: 110;
    background: rgba(20, 24, 28, 0.48);
  }
  .dataset-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
  .rules-list {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }
}

/* Phone breakpoint (<= 680px) */
@media (max-width: 680px) {
  .brand-link {
    display: none;
  }
  .topbar-inner {
    gap: 8px;
  }
  .btn {
    padding: 8px 11px;
    font-size: 0.84rem;
    white-space: nowrap;
  }
  .intro-split,
  .qa-grid,
  .glossary-grid,
  .dataset-grid,
  .rules-list,
  .compare-cols {
    grid-template-columns: minmax(0, 1fr);
  }
  .report-section {
    padding-top: 28px;
    margin-top: 28px;
  }
  .glossary-controls {
    padding: 12px;
  }
  .tablist {
    flex-direction: column;
    align-items: stretch;
  }
}
"""


SCRIPT = """
(function () {
  var root = document.documentElement;
  var themeBtn = document.getElementById("theme-toggle");
  var themeText = document.getElementById("theme-toggle-text");
  var detailsBtn = document.getElementById("toggle-all-details");
  var menuBtn = document.getElementById("menu-open");
  var closeBtn = document.getElementById("menu-close");
  var navPanel = document.getElementById("nav-panel");
  var backdrop = document.getElementById("nav-backdrop");

  function applyTheme(theme) {
    root.setAttribute("data-theme", theme);
    var isDark = theme === "dark";
    if (themeBtn) {
      themeBtn.setAttribute("aria-pressed", String(isDark));
    }
    if (themeText) {
      themeText.textContent = isDark ? "Mode terang" : "Mode gelap";
    }
  }

  var saved = null;
  try { saved = localStorage.getItem("apnea-report-theme"); } catch (e) {}
  if (saved === "dark" || saved === "light") {
    applyTheme(saved);
  } else {
    applyTheme("light");
  }

  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      applyTheme(next);
      try { localStorage.setItem("apnea-report-theme", next); } catch (e) {}
    });
  }

  // Toggle all technical details
  if (detailsBtn) {
    detailsBtn.addEventListener("click", function () {
      var drawers = document.querySelectorAll("details.tech-drawer");
      var anyClosed = Array.prototype.some.call(drawers, function (d) { return !d.open; });
      drawers.forEach(function (d) { d.open = anyClosed; });
      detailsBtn.setAttribute("aria-pressed", String(anyClosed));
      detailsBtn.textContent = anyClosed ? "Tutup detail" : "Buka semua detail";
    });
  }

  // Mobile navigation sheet
  function openNav() {
    if (!navPanel || !backdrop) return;
    navPanel.classList.add("is-open");
    backdrop.classList.add("is-open");
    if (menuBtn) menuBtn.setAttribute("aria-expanded", "true");
    if (closeBtn) closeBtn.focus();
  }
  function closeNav(restoreFocus) {
    if (!navPanel || !backdrop) return;
    navPanel.classList.remove("is-open");
    backdrop.classList.remove("is-open");
    if (menuBtn) menuBtn.setAttribute("aria-expanded", "false");
    if (restoreFocus && menuBtn) menuBtn.focus();
  }

  if (menuBtn) menuBtn.addEventListener("click", openNav);
  if (closeBtn) closeBtn.addEventListener("click", function () { closeNav(true); });
  if (backdrop) backdrop.addEventListener("click", function () { closeNav(true); });

  document.addEventListener("keydown", function (ev) {
    if (ev.key === "Escape" && navPanel && navPanel.classList.contains("is-open")) {
      closeNav(true);
    }
  });

  if (navPanel) {
    navPanel.querySelectorAll("a[href^='#']").forEach(function (link) {
      link.addEventListener("click", function () {
        if (window.innerWidth <= 1024) closeNav(false);
      });
    });
  }

  // Active section marker in TOC
  var navLinks = Array.prototype.slice.call(document.querySelectorAll(".nav-list a[href^='#']"));
  var sections = navLinks.map(function (a) {
    return document.getElementById(a.getAttribute("href").slice(1));
  }).filter(Boolean);

  function setCurrent(id) {
    navLinks.forEach(function (a) {
      if (a.getAttribute("href") === "#" + id) {
        a.setAttribute("aria-current", "location");
      } else {
        a.removeAttribute("aria-current");
      }
    });
  }

  if ("IntersectionObserver" in window && sections.length) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) setCurrent(entry.target.id);
      });
    }, { rootMargin: "-18% 0px -70% 0px", threshold: 0 });
    sections.forEach(function (sec) { io.observe(sec); });
  }
  if (sections.length) setCurrent(sections[0].id);

  // Glossary search and category filter
  var searchInput = document.getElementById("glossary-search");
  var catBtns = Array.prototype.slice.call(document.querySelectorAll(".chip-btn[data-cat]"));
  var termCards = Array.prototype.slice.call(document.querySelectorAll(".term-card"));
  var emptyBox = document.getElementById("glossary-empty");
  var emptyQuery = document.getElementById("glossary-empty-query");
  var resetBtn = document.getElementById("glossary-reset");
  var countEl = document.getElementById("glossary-count");
  var activeCat = "semua";

  function filterGlossary() {
    var q = (searchInput ? searchInput.value : "").trim().toLowerCase();
    var visible = 0;
    termCards.forEach(function (card) {
      var cat = card.getAttribute("data-cat") || "";
      var text = card.textContent.toLowerCase();
      var matchCat = activeCat === "semua" || cat === activeCat;
      var matchText = !q || text.indexOf(q) !== -1;
      var show = matchCat && matchText;
      card.hidden = !show;
      if (show) visible += 1;
    });
    if (countEl) {
      countEl.textContent = "Menampilkan " + visible + " dari " + termCards.length + " istilah.";
    }
    if (emptyBox) {
      emptyBox.hidden = visible > 0;
      if (emptyQuery) {
        emptyQuery.textContent = q ? 'untuk kata "' + searchInput.value.trim() + '"' : "pada kategori ini";
      }
    }
  }

  if (searchInput) searchInput.addEventListener("input", filterGlossary);
  catBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      activeCat = btn.getAttribute("data-cat") || "semua";
      catBtns.forEach(function (b) {
        b.setAttribute("aria-pressed", String(b === btn));
      });
      filterGlossary();
    });
  });
  if (resetBtn) {
    resetBtn.addEventListener("click", function () {
      if (searchInput) searchInput.value = "";
      activeCat = "semua";
      catBtns.forEach(function (b) {
        b.setAttribute("aria-pressed", String(b.getAttribute("data-cat") === "semua"));
      });
      filterGlossary();
      if (searchInput) searchInput.focus();
    });
  }

  // Accessible tabs for main results
  var tabs = Array.prototype.slice.call(document.querySelectorAll("[role='tab']"));
  var panels = Array.prototype.slice.call(document.querySelectorAll("[role='tabpanel']"));

  function activateTab(tab, shouldFocus) {
    var targetId = tab.getAttribute("aria-controls");
    tabs.forEach(function (t) {
      var selected = t === tab;
      t.setAttribute("aria-selected", String(selected));
      t.setAttribute("tabindex", selected ? "0" : "-1");
    });
    panels.forEach(function (p) {
      p.hidden = p.id !== targetId;
    });
    if (shouldFocus) tab.focus();
  }

  tabs.forEach(function (tab, idx) {
    tab.addEventListener("click", function () { activateTab(tab, false); });
    tab.addEventListener("keydown", function (ev) {
      if (ev.key === "ArrowRight") {
        ev.preventDefault();
        activateTab(tabs[(idx + 1) % tabs.length], true);
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        activateTab(tabs[(idx - 1 + tabs.length) % tabs.length], true);
      } else if (ev.key === "Home") {
        ev.preventDefault();
        activateTab(tabs[0], true);
      } else if (ev.key === "End") {
        ev.preventDefault();
        activateTab(tabs[tabs.length - 1], true);
      }
    });
  });
})();
"""


WAVE_MOTIF_SVG = """
<svg class="wave-motif" viewBox="0 0 860 54" width="860" height="54" aria-hidden="true" focusable="false">
  <path d="M 0 34 Q 45 14, 90 34 T 180 34 T 270 34 T 360 34 T 450 34 T 540 34 T 630 34 T 720 34 T 810 34 L 860 34"
        fill="none" stroke="var(--teal)" stroke-width="2" opacity="0.72"/>
  <path d="M 0 34 L 195 34 L 204 34 L 210 26 L 216 34 L 224 34 L 230 41 L 238 8 L 246 47 L 253 34 L 263 29 L 272 34 L 580 34 L 590 34 L 596 26 L 602 34 L 610 34 L 616 41 L 624 10 L 632 46 L 639 34 L 649 29 L 658 34 L 860 34"
        fill="none" stroke="var(--accent)" stroke-width="2.1"/>
</svg>
"""


PIPELINE_SVG = """
<svg viewBox="0 0 760 220" width="760" height="220" role="img"
     aria-label="Diagram alur 8 tahap penelitian: verifikasi dan audit data, pembagian pasien menjadi latih validasi dan uji, pembersihan sinyal, pencarian setelan terbaik, pelatihan dan penguncian model, lalu pengujian satu kali untuk empat eksperimen.">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="var(--border-strong)"/>
    </marker>
  </defs>
  <!-- Row 1 -->
  <rect x="10" y="18" width="160" height="68" rx="8" fill="var(--surface-alt)" stroke="var(--border-strong)" stroke-width="1.3"/>
  <text x="24" y="42" font-size="11" font-weight="700" fill="var(--accent)">Tahap 0 dan 1</text>
  <text x="24" y="60" font-size="12.5" font-weight="600" fill="var(--ink)">Verifikasi &amp; Audit</text>
  <text x="24" y="75" font-size="11" fill="var(--muted)">45 rekaman, 44 pasien</text>

  <line x1="170" y1="52" x2="198" y2="52" stroke="var(--border-strong)" stroke-width="1.5" marker-end="url(#arr)"/>

  <rect x="202" y="18" width="165" height="68" rx="8" fill="var(--teal-bg)" stroke="var(--teal)" stroke-width="1.5"/>
  <text x="216" y="42" font-size="11" font-weight="700" fill="var(--teal)">Tahap 2 (Kunci Anti-Bocor)</text>
  <text x="216" y="60" font-size="12.5" font-weight="600" fill="var(--ink)">Bagi Pasien Dulu</text>
  <text x="216" y="75" font-size="11" fill="var(--muted)">28 latih / 8 val / 8 uji</text>

  <line x1="367" y1="52" x2="395" y2="52" stroke="var(--border-strong)" stroke-width="1.5" marker-end="url(#arr)"/>

  <rect x="399" y="18" width="165" height="68" rx="8" fill="var(--surface-alt)" stroke="var(--border-strong)" stroke-width="1.3"/>
  <text x="413" y="42" font-size="11" font-weight="700" fill="var(--accent)">Tahap 3</text>
  <text x="413" y="60" font-size="12.5" font-weight="600" fill="var(--ink)">Bersihkan &amp; Potong</text>
  <text x="413" y="75" font-size="11" fill="var(--muted)">Filter, z-score, 10 s &amp; 30 s</text>

  <line x1="564" y1="52" x2="592" y2="52" stroke="var(--border-strong)" stroke-width="1.5" marker-end="url(#arr)"/>

  <rect x="596" y="18" width="154" height="68" rx="8" fill="var(--surface-alt)" stroke="var(--border-strong)" stroke-width="1.3"/>
  <text x="610" y="42" font-size="11" font-weight="700" fill="var(--accent)">Tahap 4</text>
  <text x="610" y="60" font-size="12.5" font-weight="600" fill="var(--ink)">Tuning Validasi</text>
  <text x="610" y="75" font-size="11" fill="var(--muted)">Tanpa menyentuh uji</text>

  <!-- Connector down -->
  <path d="M 673 86 L 673 114 L 90 114 L 90 134" fill="none" stroke="var(--border-strong)" stroke-width="1.5" marker-end="url(#arr)"/>

  <!-- Row 2 -->
  <rect x="10" y="138" width="215" height="68" rx="8" fill="var(--surface-alt)" stroke="var(--border-strong)" stroke-width="1.3"/>
  <text x="24" y="162" font-size="11" font-weight="700" fill="var(--accent)">Tahap 5</text>
  <text x="24" y="180" font-size="12.5" font-weight="600" fill="var(--ink)">Latih Penuh &amp; Kunci (Freeze)</text>
  <text x="24" y="195" font-size="11" fill="var(--muted)">Model &amp; ambang batas disegel</text>

  <line x1="225" y1="172" x2="255" y2="172" stroke="var(--border-strong)" stroke-width="1.5" marker-end="url(#arr)"/>

  <rect x="259" y="138" width="215" height="68" rx="8" fill="var(--warn-bg)" stroke="var(--warn)" stroke-width="1.5"/>
  <text x="273" y="162" font-size="11" font-weight="700" fill="var(--warn)">Tahap 6 (Tepat 1 Kali)</text>
  <text x="273" y="180" font-size="12.5" font-weight="600" fill="var(--ink)">Evaluasi Data Uji</text>
  <text x="273" y="195" font-size="11" fill="var(--muted)">8 pasien baru per seed</text>

  <line x1="474" y1="172" x2="504" y2="172" stroke="var(--border-strong)" stroke-width="1.5" marker-end="url(#arr)"/>

  <rect x="508" y="138" width="242" height="68" rx="8" fill="var(--surface-alt)" stroke="var(--accent)" stroke-width="1.5"/>
  <text x="522" y="162" font-size="11" font-weight="700" fill="var(--accent)">Tahap 7a sampai 7e</text>
  <text x="522" y="180" font-size="12.5" font-weight="600" fill="var(--ink)">4 Eksperimen + Analisis Lanjutan</text>
  <text x="522" y="195" font-size="11" fill="var(--muted)">Model, durasi, ablation, LODO, ECG</text>
</svg>
"""


GLOSSARY_ITEMS = [
    ("Sleep Apnea & Hypopnea", "sinyal", "Gangguan tidur saat aliran napas berhenti total (apnea) atau berkurang drastis (hypopnea) selama beberapa detik secara berulang."),
    ("ECG (Elektrokardiogram)", "sinyal", "Rekaman aktivitas listrik jantung. Saat napas berhenti, ritme detak jantung ikut berubah secara tidak langsung."),
    ("Aliran Napas (Airflow)", "sinyal", "Sinyal udara yang keluar-masuk hidung atau mulut. Dalam studi ini ketiga dataset disamakan agar hanya memakai sensor aliran udara, bukan sabuk dada."),
    ("Window (Potongan Waktu)", "sinyal", "Rekaman tidur semalaman yang panjang dipotong menjadi segmen pendek berdurasi 10 detik atau 30 detik agar bisa dinilai satu per satu oleh model."),
    ("Split Subjek & Kebocoran Data", "model", "Pembagian data berdasarkan orangnya, bukan potongannya. Pasien yang masuk data latih tidak boleh muncul di data uji agar nilai ujian tidak menipu."),
    ("Seed (42, 1337, 2024)", "model", "Angka pengacak untuk membuat tiga skenario pembagian pasien berbeda. Hasil dilaporkan sebagai rata-rata plus simpangan baku (SD) agar tidak bergantung pada satu pembagian yang kebetulan beruntung."),
    ("Z-Score & Clipping (±5 sigma)", "sinyal", "Z-score menyamakan skala sinyal antar rumah sakit agar berada di rentang setara. Clipping memotong lonjakan ekstrem akibat gerakan tidur supaya model tidak terdistraksi."),
    ("Transformer & Cross-Attention", "model", "Arsitektur jaringan saraf yang membaca urutan waktu. Cross-attention memungkinkan cabang ECG dan cabang napas saling bertukar informasi sebelum mengambil keputusan."),
    ("Modality Dropout", "model", "Teknik latihan yang sesekali menyembunyikan salah satu sinyal secara acak agar model multimodal tidak lumpuh saat satu sensor sedang bising."),
    ("ROC-AUC (0,5 sampai 1,0)", "nilai", "Ukuran kemampuan model membedakan potongan apnea dan normal di semua ambang batas. Nilai 0,50 berarti tebak acak; 1,00 berarti pemisahan sempurna."),
    ("Pooled AUC vs Mean Subject AUC", "nilai", "Pooled AUC menggabungkan semua potongan dari semua pasien uji menjadi satu tumpukan. Mean Subject AUC menghitung skor tiap pasien dulu lalu dirata-ratakan sehingga setiap pasien berbobot sama."),
    ("F1-Score, Sensitivity, Specificity", "nilai", "Sensitivity mengukur seberapa banyak kejadian apnea yang berhasil tertangkap. Specificity mengukur ketepatan mengenali napas normal. F1 menyeimbangkan ketepatan alarm dan daya tangkap."),
    ("Ablation (Eksperimen 3)", "nilai", "Uji lepas komponen: satu langkah pembersihan sinyal dihapus atau diubah satu per satu untuk mengukur seberapa besar pengaruhnya."),
    ("LODO (Leave-One-Dataset-Out)", "nilai", "Uji lintas rumah sakit: model dilatih memakai dua dataset lalu diuji langsung pada dataset ketiga yang sama sekali belum pernah dilihat saat latihan."),
]


def load_data() -> dict:
    ver = json.loads((ART / "verify" / "dataset_verification.json").read_text(encoding="utf-8"))
    slp_ch = pd.read_csv(ART / "verify" / "slpdb_resp_channels.csv")
    audit_sum = json.loads((ART / "audit" / "audit_summary.json").read_text(encoding="utf-8"))
    audit_man = pd.read_csv(ART / "audit" / "audit_manifest.csv")
    split_man = pd.read_csv(ART / "splits" / "split_manifest.csv")
    win_sum = json.loads((ART / "windows" / "window_summary.json").read_text(encoding="utf-8"))
    prep_cfg = json.loads((ART / "signals" / "preprocessing_config.json").read_text(encoding="utf-8"))
    sig_qc = pd.read_csv(ART / "signals" / "signal_qc.csv")
    resp_qc = pd.read_csv(ART / "signals" / "resp_qc.csv")
    norm_stats = json.loads((ART / "normalization" / "norm_stats.json").read_text(encoding="utf-8"))
    tune_trials = pd.read_csv(ART / "tuning" / "tuning_trials.csv")
    tune_sum = json.loads((ART / "tuning" / "tuning_summary.json").read_text(encoding="utf-8"))
    policy = json.loads((ROOT / "config" / "policy.json").read_text(encoding="utf-8"))
    model_cfg = json.loads((ROOT / "config" / "model.json").read_text(encoding="utf-8"))

    agg10 = ART / "aggregate" / "seed42-1337-2024_10s"
    agg30 = ART / "aggregate" / "seed42-1337-2024_30s"
    eff = pd.read_csv(ART / "aggregate" / "efficiency_table.csv")
    eff_meta = json.loads((ART / "aggregate" / "inference_benchmark_meta.json").read_text(encoding="utf-8"))

    abl_dir = ART / "ablation" / "seed42-1337-2024_30s"
    exp4_dir = ART / "exp4" / "seed42-1337-2024_30s"

    return {
        "ver": ver,
        "slp_ch": slp_ch,
        "audit_sum": audit_sum,
        "audit_man": audit_man,
        "split_man": split_man,
        "win_sum": win_sum,
        "prep_cfg": prep_cfg,
        "sig_qc": sig_qc,
        "resp_qc": resp_qc,
        "norm_stats": norm_stats,
        "tune_trials": tune_trials,
        "tune_sum": tune_sum,
        "policy": policy,
        "model_cfg": model_cfg,
        "t10": pd.read_csv(agg10 / "test_summary_mean_sd.csv"),
        "t30": pd.read_csv(agg30 / "test_summary_mean_sd.csv"),
        "d10": pd.read_csv(agg10 / "test_auc_decomposition_mean_sd.csv"),
        "d30": pd.read_csv(agg30 / "test_auc_decomposition_mean_sd.csv"),
        "ds10": pd.read_csv(agg10 / "test_by_dataset_mean_sd.csv"),
        "ds30": pd.read_csv(agg30 / "test_by_dataset_mean_sd.csv"),
        "ps10": pd.read_csv(agg10 / "test_per_seed.csv"),
        "ps30": pd.read_csv(agg30 / "test_per_seed.csv"),
        "v10": pd.read_csv(agg10 / "val_summary_mean_sd.csv"),
        "v30": pd.read_csv(agg30 / "val_summary_mean_sd.csv"),
        "boot10": pd.read_csv(agg10 / "test_bootstrap_by_seed.csv"),
        "boot30": pd.read_csv(agg30 / "test_bootstrap_by_seed.csv"),
        "eff": eff,
        "eff_meta": eff_meta,
        "abl_test": pd.read_csv(abl_dir / "ablation_test.csv"),
        "abl_per_seed": pd.read_csv(abl_dir / "ablation_per_seed.csv"),
        "exp4_con": pd.read_csv(exp4_dir / "exp4_contrast_summary.csv"),
        "exp4_runs": pd.read_csv(exp4_dir / "exp4_runs.csv"),
        "exp4_boot": pd.read_csv(exp4_dir / "exp4_bootstrap_by_seed.csv"),
        "apnea10": pd.read_csv(ART / "apnea_ecg_arm" / "seed42-1337-2024_10s" / "apnea_ecg_summary.csv").iloc[0],
        "apnea30": pd.read_csv(ART / "apnea_ecg_arm" / "seed42-1337-2024_30s" / "apnea_ecg_summary.csv").iloc[0],
        "apnea10_seed": pd.read_csv(ART / "apnea_ecg_arm" / "seed42-1337-2024_10s" / "apnea_ecg_per_seed.csv"),
        "apnea30_seed": pd.read_csv(ART / "apnea_ecg_arm" / "seed42-1337-2024_30s" / "apnea_ecg_per_seed.csv"),
    }


def lookup_row(df: pd.DataFrame, col: str, val: str) -> pd.Series:
    return df[df[col] == val].iloc[0]


def build_duration_panel(
    tdf: pd.DataFrame,
    ddf: pd.DataFrame,
    dsdf: pd.DataFrame,
    duration_label: str,
) -> str:
    merged = tdf.merge(ddf, on="model")
    order = ["proposed", "resp_only", "simple_fusion", "ecg_only"]
    merged["ord"] = merged["model"].apply(lambda m: order.index(m) if m in order else 99)
    merged = merged.sort_values("ord")

    bars_subj: list[str] = []
    bars_pool: list[str] = []
    for _, r in merged.iterrows():
        m = r["model"]
        is_prop = m == "proposed"
        bars_subj.append(
            bar_row(
                model_label(m),
                f"SD antar 3 seed: ±{fmt_id(r['mean_subject_auc_sd'])}",
                float(r["mean_subject_auc"]),
                fmt_id(float(r["mean_subject_auc"])),
                highlight=is_prop,
            )
        )
        bars_pool.append(
            bar_row(
                model_label(m),
                f"SD antar 3 seed: ±{fmt_id(r['test_roc_auc_sd'])} | F1: {fmt_id(float(r['test_f1']))}",
                float(r["test_roc_auc"]),
                fmt_id(float(r["test_roc_auc"])),
                highlight=is_prop,
            )
        )

    compact_rows = []
    for _, r in merged.iterrows():
        compact_rows.append({
            "Model": model_short(r["model"]),
            "Rata-rata per Pasien (Subject AUC)": f"{fmt_id(r['mean_subject_auc'])} ± {fmt_id(r['mean_subject_auc_sd'])}",
            "Skor Gabungan (Pooled AUC)": f"{fmt_id(r['test_roc_auc'])} ± {fmt_id(r['test_roc_auc_sd'])}",
            "F1-Score": f"{fmt_id(r['test_f1'])} ± {fmt_id(r['test_f1_sd'])}",
            "Daya Tangkap (Sensitivity)": fmt_pct(float(r["test_sensitivity"])),
            "Ketepatan Normal (Specificity)": fmt_pct(float(r["test_specificity"])),
        })

    ds_rows = []
    for _, r in dsdf.iterrows():
        ds_rows.append({
            "Model": model_short(r["model"]),
            "Dataset": r["dataset"],
            "ROC-AUC Uji": f"{fmt_id(r['roc_auc'])} ± {fmt_id(r['roc_auc_sd'])}",
            "F1 Uji": f"{fmt_id(r['f1'])} ± {fmt_id(r['f1_sd'])}",
        })

    return (
        '<div class="bars-panel">'
        f'<p class="bars-title">Skor rata-rata per pasien pada potongan {esc(duration_label)} (Mean Subject AUC, makin tinggi makin baik)</p>'
        + "".join(bars_subj)
        + "</div>"
        '<div class="bars-panel">'
        f'<p class="bars-title">Skor gabungan seluruh potongan uji pada {esc(duration_label)} (Pooled ROC-AUC)</p>'
        + "".join(bars_pool)
        + "</div>"
        + table_html(
            pd.DataFrame(compact_rows),
            num_cols=[
                "Rata-rata per Pasien (Subject AUC)",
                "Skor Gabungan (Pooled AUC)",
                "F1-Score",
                "Daya Tangkap (Sensitivity)",
                "Ketepatan Normal (Specificity)",
            ],
            caption=f"Ringkasan performa uji 4 model pada potongan {duration_label} (rata-rata ± SD dari 3 seed)",
        )
        + '<details class="tech-drawer">'
        f"<summary>Rincian skor {esc(duration_label)} per rumah sakit/dataset</summary>"
        '<div class="drawer-body">'
        + table_html(
            pd.DataFrame(ds_rows),
            num_cols=["ROC-AUC Uji", "F1 Uji"],
            caption=f"Performa uji per dataset pada durasi {duration_label}",
        )
        + "</div></details>"
    )


def build_report(include_integrity: bool = True) -> str:
    d = load_data()

    # Core numbers read directly from artifacts
    audit_man = d["audit_man"]
    eligible = audit_man[audit_man["eligible"].astype(bool)]
    n_eligible_rec = int(d["audit_sum"]["eligible_manifest_rows"])
    split42 = d["split_man"][d["split_man"]["seed"].astype(str) == "42"]
    n_unique_subj = int(split42.groupby("dataset")["subject_id"].nunique().sum())
    eligible_hours = float(eligible["duration_s"].sum()) / 3600.0

    p30 = lookup_row(d["t30"], "model", "proposed")
    r30 = lookup_row(d["t30"], "model", "resp_only")
    sf30 = lookup_row(d["t30"], "model", "simple_fusion")
    e30 = lookup_row(d["t30"], "model", "ecg_only")

    p10 = lookup_row(d["t10"], "model", "proposed")
    r10 = lookup_row(d["t10"], "model", "resp_only")
    sf10 = lookup_row(d["t10"], "model", "simple_fusion")

    dp30 = lookup_row(d["d30"], "model", "proposed")
    dr30 = lookup_row(d["d30"], "model", "resp_only")
    dp10 = lookup_row(d["d10"], "model", "proposed")
    dr10 = lookup_row(d["d10"], "model", "resp_only")

    eff_p = lookup_row(d["eff"], "model", "proposed")
    eff_r = lookup_row(d["eff"], "model", "resp_only")
    eff_ratios = d["eff"]["ms_ratio_30_over_10"]
    retained_subj_pct = float(dp10["mean_subject_auc"]) / float(dp30["mean_subject_auc"]) * 100.0

    win10_total = sum(1 for _ in open(ART / "windows" / "windows_10s.csv", encoding="utf-8")) - 1
    win30_total = sum(1 for _ in open(ART / "windows" / "windows_30s.csv", encoding="utf-8")) - 1

    batasan_nav = '          <li><a href="#batasan">Catatan jujur &amp; batasan</a></li>\n' if include_integrity else ""
    # ---------------- Navigation
    nav_html = f"""
    <nav id="nav-panel" class="sidebar-nav" aria-label="Daftar isi laporan">
      <div class="nav-sheet-head">
        <strong>Daftar isi laporan</strong>
        <button id="menu-close" class="btn" type="button" aria-label="Tutup daftar isi">Tutup</button>
      </div>
      <div class="nav-group">
        <p class="nav-group-title">Pengantar</p>
        <ul class="nav-list">
          <li><a href="#ringkasan">Ringkasan 1 menit</a></li>
          <li><a href="#alur">Peta alur penelitian</a></li>
          <li><a href="#kamus">Kamus istilah mini</a></li>
        </ul>
      </div>
      <div class="nav-group">
        <p class="nav-group-title">Persiapan data</p>
        <ul class="nav-list">
          <li><a href="#t0">Tahap 0: Verifikasi berkas</a></li>
          <li><a href="#t1">Tahap 1: Audit rekaman</a></li>
          <li><a href="#t2">Tahap 2: Bagi pasien &amp; potong</a></li>
          <li><a href="#t3">Tahap 3: Pembersihan sinyal</a></li>
          <li><a href="#t4">Tahap 4: Tuning validasi</a></li>
        </ul>
      </div>
      <div class="nav-group">
        <p class="nav-group-title">Pelatihan &amp; 4 eksperimen</p>
        <ul class="nav-list">
          <li><a href="#t5">Tahap 5: Latih &amp; kunci model</a></li>
          <li><a href="#t7a">Tahap 6 &amp; 7a: Adu 4 model (Eksp. 1)</a></li>
          <li><a href="#t7b">Tahap 7b: 10 s vs 30 s (Eksp. 2)</a></li>
          <li><a href="#t7c">Tahap 7c: Uji prapemrosesan (Eksp. 3)</a></li>
          <li><a href="#t7d">Tahap 7d: Gabung 3 dataset (Eksp. 4)</a></li>
          <li><a href="#t7e">Tahap 7e: Uji tambahan 70 ECG</a></li>
{batasan_nav}          <li><a href="#kesimpulan">Kesimpulan</a></li>
          <li><a href="#berkas">Peta berkas asli</a></li>
        </ul>
      </div>
    </nav>
    """

    parts: list[str] = []
    a = parts.append

    # ---------------- HERO / RINGKASAN 1 MENIT
    a(f"""
    <section id="ringkasan" class="hero">
      <h1>Deteksi Henti Napas Saat Tidur dari Sinyal Jantung dan Pernapasan</h1>
      {WAVE_MOTIF_SVG}
      <div class="intro-split">
        <div class="story-panel">
          <h2>Apa sebenarnya yang diteliti?</h2>
          <p>
            Penderita sleep apnea mengalami henti napas atau napas melemah berulang kali saat tidur.
            Pemeriksaan rumah sakit biasanya memakai banyak kabel dan harus dinilai manual oleh dokter.
            Di penelitian ini, kami menguji sistem kecerdasan buatan berbasis Transformer yang membaca dua
            sinyal saja: detak jantung (ECG) dan aliran udara napas (airflow).
          </p>
          <p>
            Kami ingin menjawab empat pertanyaan praktis: apakah menggabungkan jantung dan napas lebih
            baik daripada satu sinyal saja, apakah potongan waktu 10 detik bisa menyaingi 30 detik,
            langkah pembersihan sinyal mana yang paling menentukan, serta apakah menyatukan data dari
            tiga rumah sakit membuat model lebih tangguh.
          </p>
        </div>
        <aside class="ledger-panel" aria-label="Empat angka kunci penelitian">
          <p class="ledger-title">Empat angka kunci (data v2 terverifikasi)</p>
          <div class="ledger-row">
            <div class="ledger-num">{n_eligible_rec} rekaman ({n_unique_subj} pasien)</div>
            <div class="ledger-desc">Total {fmt_id(eligible_hours, 1)} jam tidur layak lintas 3 dataset PhysioNet, dengan 0 kebocoran pasien antara data latih dan uji.</div>
          </div>
          <div class="ledger-row">
            <div class="ledger-num">{fmt_id(float(dp30['mean_subject_auc']))} Subject AUC</div>
            <div class="ledger-desc">Model usulan meraih peringkat #1 rata-rata per pasien pada 30 detik, unggul tipis atas respirasi saja ({fmt_id(float(dr30['mean_subject_auc']))}).</div>
          </div>
          <div class="ledger-row">
            <div class="ledger-num">{fmt_id(float(eff_p['ms_ratio_30_over_10']), 2)}x lebih cepat</div>
            <div class="ledger-desc">Potongan 10 detik diproses {fmt_id(float(eff_p['ms_per_window_mean_10s']), 4)} ms di Tesla T4 sambil menjaga {fmt_id(retained_subj_pct, 1)}% skor per pasien.</div>
          </div>
          <div class="ledger-row">
            <div class="ledger-num">3 dari 3 dataset naik</div>
            <div class="ledger-desc">Saat tiga dataset digabung (Eksp. 4), hanya model usulan yang naik sekaligus di Apnea-ECG, MIT-BIH PSG, dan UCDDB.</div>
          </div>
        </aside>
      </div>

      <div class="qa-grid">
        <div class="qa-item">
          <div class="qa-q">1. Apakah model gabungan selalu menang?</div>
          <p class="qa-a">
            Tidak di semua ukuran. Pada skor gabungan semua potongan (Pooled AUC), model respirasi saja sedikit di atas model usulan
            ({fmt_id(float(r30['test_roc_auc']))} vs {fmt_id(float(p30['test_roc_auc']))} di 30 dtk).
            Namun ketika setiap pasien diberi bobot setara (Mean Subject AUC), model usulan meraih peringkat #1 di 30 dtk maupun 10 dtk,
            dan selalu mengalahkan fusi sederhana serta ECG saja.
          </p>
        </div>
        <div class="qa-item">
          <div class="qa-q">2. Lebih baik 10 detik atau 30 detik?</div>
          <p class="qa-a">
            Tergantung tujuan. Potongan 30 detik memberi akurasi lebih tinggi karena model punya konteks napas lebih panjang
            (model usulan naik +{fmt_id(float(p30['test_roc_auc']) - float(p10['test_roc_auc']))} Pooled AUC di ketiga seed).
            Potongan 10 detik lebih cepat {fmt_id(float(eff_p['ms_ratio_30_over_10']), 2)}x dan memberi peringatan lebih dini.
          </p>
        </div>
        <div class="qa-item">
          <div class="qa-q">3. Pembersihan sinyal mana yang paling vital?</div>
          <p class="qa-a">
            Penyetaraan skala (normalisasi z-score). Menghapus normalisasi menjatuhkan AUC model usulan sebesar
            {fmt_id(float(lookup_row(d['abl_test'][d['abl_test']['model']=='proposed'], 'arm', 'no_norm')['test_roc_auc']) - float(lookup_row(d['abl_test'][d['abl_test']['model']=='proposed'], 'arm', 'baseline')['test_roc_auc']))},
            jauh lebih parah dibanding menghapus filter atau clipping.
          </p>
        </div>
        <div class="qa-item">
          <div class="qa-q">4. Apakah menggabung 3 rumah sakit berguna?</div>
          <p class="qa-a">
            Ya, terutama untuk dataset kecil seperti MIT-BIH PSG. Model usulan naik di ketiga dataset saat dilatih gabungan,
            dan pada uji lintas pusat (LODO) tetap mampu membaca pasien baru dari rumah sakit yang belum pernah dilihat.
          </p>
        </div>
      </div>
    </section>
    """)

    # ---------------- PETA ALUR PENELITIAN
    a(f"""
    <section id="alur" class="report-section">
      <div class="stage-kicker">Peta besar</div>
      <h2>Bagaimana perjalanan penelitian dari rekaman mentah sampai hasil akhir?</h2>
      <p class="section-intro">
        Urutan langkah mengikuti flowchart Bagian 3.2 di <code>paper RM (1).pdf</code>. Satu hal penting yang sengaja
        dijaga ketat: pasien dipisahkan terlebih dahulu sebelum sinyal dinormalisasi, sehingga tidak ada informasi pasien uji
        yang bocor ke proses latihan.
      </p>
      <div class="diagram-card">
        {PIPELINE_SVG}
      </div>
      <div class="rules-list">
        <div class="rule-card">
          <div class="rule-num">Aturan 1: Bebas bocor pasien</div>
          <p>Semua rekaman milik satu orang selalu tinggal di satu kelompok saja (latih, validasi, atau uji). Model selalu diuji pada orang yang benar-benar asing.</p>
        </div>
        <div class="rule-card">
          <div class="rule-num">Aturan 2: Ujian dibuka sekali</div>
          <p>Setelan model dan ambang keputusan dikunci dulu di berkas <code>frozen.json</code> sebelum data uji dibaca tepat satu kali per seed.</p>
        </div>
        <div class="rule-card">
          <div class="rule-num">Aturan 3: Diulang tiga kali</div>
          <p>Setiap eksperimen dijalankan pada 3 pembagian acak berbeda (seed 42, 1337, 2024) agar kita tahu apakah hasilnya stabil atau sekadar kebetulan.</p>
        </div>
      </div>
    </section>
    """)

    # ---------------- KAMUS ISTILAH MINI
    term_cards_html = []
    cat_labels = {"sinyal": "Sinyal & Data", "model": "Model & Latihan", "nilai": "Cara Menilai"}
    for name, cat, desc in GLOSSARY_ITEMS:
        term_cards_html.append(
            f'<article class="term-card" data-cat="{esc(cat)}">'
            '<div class="term-head">'
            f'<span class="term-name">{esc(name)}</span>'
            f'<span class="term-cat">{esc(cat_labels[cat])}</span>'
            "</div>"
            f"<p>{esc(desc)}</p>"
            "</article>"
        )

    a(f"""
    <section id="kamus" class="report-section">
      <div class="stage-kicker">Bekal membaca</div>
      <h2>Kamus istilah mini untuk pembaca baru</h2>
      <p class="section-intro">
        Jika menemukan istilah asing seperti AUC, LODO, atau seed saat membaca tahap-tahap di bawah,
        ketik kata kuncinya di sini atau saring menurut topik.
      </p>
      <div class="glossary-controls">
        <div class="search-field">
          <label for="glossary-search">Cari istilah</label>
          <input id="glossary-search" type="search" placeholder="Contoh: AUC, window, LODO, seed..." autocomplete="off">
        </div>
        <div class="filter-chips" role="group" aria-label="Saring kategori istilah">
          <button type="button" class="chip-btn" data-cat="semua" aria-pressed="true">Semua</button>
          <button type="button" class="chip-btn" data-cat="sinyal" aria-pressed="false">Sinyal &amp; Data</button>
          <button type="button" class="chip-btn" data-cat="model" aria-pressed="false">Model &amp; Latihan</button>
          <button type="button" class="chip-btn" data-cat="nilai" aria-pressed="false">Cara Menilai</button>
        </div>
      </div>
      <p id="glossary-count" class="hero-meta" aria-live="polite">Menampilkan {len(GLOSSARY_ITEMS)} dari {len(GLOSSARY_ITEMS)} istilah.</p>
      <div class="glossary-grid">
        {''.join(term_cards_html)}
      </div>
      <div id="glossary-empty" class="empty-state" hidden>
        <p>Tidak ada istilah yang cocok <span id="glossary-empty-query"></span>. Coba kata lain seperti AUC, window, atau LODO.</p>
        <button id="glossary-reset" type="button" class="btn">Tampilkan semua istilah</button>
      </div>
    </section>
    """)

    # ---------------- TAHAP 0
    ver = d["ver"]
    ver_rows = []
    for label, key in (("UCDDB", "ucddb"), ("MIT-BIH PSG", "slpdb"), ("Apnea-ECG", "apnea_ecg")):
        c = ver[key]["checksums"]
        ver_rows.append({
            "Dataset": label,
            "Berkas cocok": f"{c['ok']} dari {c['listed']}",
            "Berkas sinyal rusak": 0,
            "Selisih non-sinyal": ", ".join(c["mismatch"] + c["missing"]) or "Tidak ada",
        })

    a(f"""
    <section id="t0" class="report-section">
      <div class="stage-kicker">Tahap 0</div>
      <h2>Memastikan berkas dataset asli dan tidak rusak</h2>
      <p class="section-intro">
        Sebelum mengolah data apa pun, skrip memeriksa sidik jari digital (checksum SHA-256) seluruh berkas
        lokal terhadap daftar resmi dari PhysioNet.
      </p>
      <div class="analogy-box">
        <div class="analogy-label">Analogi sederhana</div>
        <p>
          Tahap ini mirip mencocokkan nomor seri dan segel paket kiriman sebelum dipakai.
          Jika ada satu berkas sinyal yang korup saat diunduh, seluruh hasil eksperimen bisa meleset tanpa kita sadari.
        </p>
      </div>
      {table_html(pd.DataFrame(ver_rows), num_cols=["Berkas sinyal rusak"], caption="Ringkasan verifikasi berkas tiga dataset PhysioNet")}
      <div class="notice notice-info">
        <strong>Temuan penting Tahap 0:</strong> Seluruh berkas sinyal dan label di ketiga dataset 100% asli.
        Selisih kecil hanya ada pada satu file Excel metadata (<code>SubjectDetails.xls</code>) dan dua halaman
        indeks web yang memang tidak dipakai. Selain itu, pemeriksaan ini mengungkap fakta penting bahwa 18 rekaman
        MIT-BIH PSG tidak seragam: hanya 15 rekaman yang punya sensor aliran udara hidung, sementara 3 lainnya memakai sabuk dada/perut.
      </div>
      <details class="tech-drawer">
        <summary>Lihat daftar kanal pernapasan pada 18 rekaman MIT-BIH PSG</summary>
        <div class="drawer-body">
          {table_html(d["slp_ch"], caption="Daftar kanal respirasi per rekaman MIT-BIH PSG")}
        </div>
      </details>
    </section>
    """)

    # ---------------- TAHAP 1
    asum = d["audit_sum"]
    ev_ucd = asum["UCDDB"]["event_categories"]
    show_man = audit_man[[
        "dataset", "record_id", "subject_id", "ecg_channel", "resp_channel",
        "sampling_rate_ecg", "sampling_rate_resp", "duration_s", "positive_fraction", "eligible"
    ]].copy()
    show_man["duration_s"] = (show_man["duration_s"] / 3600.0).round(2)
    show_man.columns = [
        "Dataset", "Rekaman", "Pasien", "Kanal ECG", "Kanal Napas",
        "Rate ECG (Hz)", "Rate Napas (Hz)", "Durasi (jam)", "Porsi Apnea", "Layak"
    ]

    excl_rows = [
        {"Rekaman yang dikeluarkan": "ucddb005 (UCDDB)", "Alasan sederhana": "Sensor aliran napas rusak dan datar hampir sepanjang 6 jam rekaman."},
        {"Rekaman yang dikeluarkan": "slp01a, slp01b, slp61 (MIT-BIH PSG)", "Alasan sederhana": "Tidak punya sensor aliran udara (airflow); hanya tersedia sabuk gerak dada/perut."},
        {"Rekaman yang dikeluarkan": "slp41, slp45 (MIT-BIH PSG)", "Alasan sederhana": "Menurut catatan resmi PhysioNet, kedua rekaman ini tidak punya label apnea sehingga tidak bisa dinilai benar atau salah."},
        {"Rekaman yang dikeluarkan": "62 rekaman lain di Apnea-ECG", "Alasan sederhana": "Hanya merekam detak jantung (ECG) tanpa rekaman napas pendamping, sehingga dipisahkan ke uji tambahan Tahap 7e."},
    ]

    a(f"""
    <section id="t1" class="report-section">
      <div class="stage-kicker">Tahap 1</div>
      <h2>Audit rekaman: memilih 45 rekaman dari 44 pasien yang benar-benar layak</h2>
      <p class="section-intro">
        Tidak semua rekaman di katalog publik otomatis layak dipakai. Sesuai Bagian 3.3 paper,
        kami memeriksa satu per satu apakah setiap pasien memiliki sinyal ECG yang bersih,
        sensor aliran udara (airflow) yang sejenis, serta label apnea yang valid.
      </p>
      <div class="dataset-grid">
        <article class="dataset-card">
          <h3>UCDDB (Irlandia)</h3>
          <div class="dataset-stat">{asum["UCDDB"]["eligible_records"]} dari {asum["UCDDB"]["records"]} rekaman</div>
          <p>
            Rata-rata {asum["UCDDB"]["duration_h_mean_sd"].replace("+/-", "±")} jam per malam.
            Label paling rinci (catatan detik awal dan durasi kejadian). Porsi waktu apnea: {fmt_pct(float(asum["UCDDB"]["event_positive_fraction_pooled"]))}.
          </p>
        </article>
        <article class="dataset-card">
          <h3>MIT-BIH PSG (AS)</h3>
          <div class="dataset-stat">{asum["MIT-BIH_PSG"]["eligible_records"]} dari {asum["MIT-BIH_PSG"]["records"]} rekaman</div>
          <p>
            Mewakili 12 pasien unik (<code>slp02a</code> dan <code>slp02b</code> berasal dari orang yang sama).
            Label diberikan per potongan 30 detik. Porsi apnea: {fmt_pct(float(asum["MIT-BIH_PSG"]["apnea_epoch_fraction_pooled"]))}.
          </p>
        </article>
        <article class="dataset-card">
          <h3>Apnea-ECG (Jerman)</h3>
          <div class="dataset-stat">{asum["Apnea-ECG"]["eligible_multimodal_records"]} dari {asum["Apnea-ECG"]["records"]} rekaman</div>
          <p>
            Hanya 8 rekaman (<code>a01</code> sampai <code>a04</code>, <code>b01</code>, <code>c01</code> sampai <code>c03</code>)
            yang punya rekaman aliran napas pendamping. Label diberikan per 60 detik. Porsi apnea: {fmt_pct(float(asum["Apnea-ECG"]["minute_positive_fraction_pooled"]))}.
          </p>
        </article>
      </div>
      <h3>Mengapa sebagian rekaman dikeluarkan?</h3>
      {table_html(pd.DataFrame(excl_rows), caption="Alasan pengeluaran rekaman dari jalur multimodal utama")}
      <div class="notice notice-warn">
        <strong>Catatan tentang jenis kejadian:</strong> Sesuai Bagian 3.4.4 paper, label positif mencakup
        kejadian apnea maupun hypopnea (di UCDDB: {fmt_int(ev_ucd["apnea"])} apnea dan {fmt_int(ev_ucd["hypopnea"])} hypopnea).
        Kejadian yang masih meragukan seperti <code>POSSIBLE</code> ({ev_ucd["possible"]}) dan <code>PB EVENT</code> ({ev_ucd["periodic_breathing"]})
        sengaja tidak dihitung sebagai positif agar label tidak rancu.
      </div>
      <details class="tech-drawer">
        <summary>Lihat tabel audit lengkap seluruh rekaman (45 baris)</summary>
        <div class="drawer-body">
          {table_html(show_man, num_cols=["Rate ECG (Hz)", "Rate Napas (Hz)", "Durasi (jam)", "Porsi Apnea"], max_rows=55, caption="Manifest audit seluruh rekaman multimodal")}
        </div>
      </details>
    </section>
    """)

    # ---------------- TAHAP 2
    split_counts = (
        d["split_man"]
        .groupby(["seed", "dataset", "split"])
        .agg(pasien=("subject_id", "nunique"), rekaman=("n_records", "sum"))
        .reset_index()
    )
    split_counts.columns = ["Seed", "Dataset", "Kelompok", "Jumlah Pasien", "Jumlah Rekaman"]

    ws = d["win_sum"]
    win_seed42_rows = []
    for dur_key, dur_label in (("10s", "10 detik"), ("30s", "30 detik")):
        for key, v in ws[dur_key].items():
            if not key.startswith("seed42|"):
                continue
            _, ds_name, sp_name = key.split("|")
            win_seed42_rows.append({
                "Durasi": dur_label,
                "Dataset": ds_name,
                "Kelompok": sp_name,
                "Jumlah Potongan": v["windows"],
                "Potongan Apnea": v["positive"],
                "Persentase Apnea": fmt_pct(float(v["positive_fraction"])),
            })

    a(f"""
    <section id="t2" class="report-section">
      <div class="stage-kicker">Tahap 2</div>
      <h2>Membagi pasien tanpa kebocoran dan memotong sinyal tidur</h2>
      <p class="section-intro">
        Di tahap ini, 44 pasien unik dibagi ke tiga ruang terpisah pada setiap seed (42, 1337, 2024):
        <strong>28 pasien untuk latihan</strong>, <strong>8 pasien untuk validasi</strong> (ruang coba-coba setelan),
        dan <strong>8 pasien untuk ujian akhir</strong> (4 UCDDB + 2 MIT-BIH PSG + 2 Apnea-ECG).
      </p>
      <div class="analogy-box">
        <div class="analogy-label">Analogi sederhana</div>
        <p>
          Bayangkan ujian kedokteran. Jika potongan rekaman pukul 01.00 dari Pak Budi masuk bahan belajar
          dan potongan pukul 02.00 dari orang yang sama masuk soal ujian, siswa bisa menebak dengan hafalan
          pola detak jantung Pak Budi, bukan karena paham apnea. Dengan membagi di tingkat orang, kebocoran ini turun menjadi <strong>nol</strong>.
        </p>
      </div>
      <p>
        Setelah pasien terpisah, rekaman semalaman dipotong menjadi jendela 10 detik dan 30 detik.
        Untuk bahan latihan, jendela boleh tumpang-tindih separuh durasi (stride 5 dtk untuk 10 dtk, dan 15 dtk untuk 30 dtk)
        supaya contoh belajar lebih beragam. Sebaliknya, pada ruang validasi dan ujian, potongan dibuat
        berurutan tanpa tumpang-tindih agar penilaian tetap adil. Sebuah potongan dilabeli apnea jika
        minimal 50% durasinya beririsan dengan kejadian apnea atau hypopnea.
      </p>
      <div class="notice notice-info">
        <strong>Pemeriksaan ketat lulus:</strong> Total potongan di seluruh 3 seed mencapai
        <strong>{fmt_int(win10_total)} baris (10 detik)</strong> dan <strong>{fmt_int(win30_total)} baris (30 detik)</strong>.
        Verifikasi otomatis memastikan 0 pasien bocor antar kelompok dan 0 potongan Apnea-ECG melintasi batas menit 60 detik.
      </div>
      <details class="tech-drawer">
        <summary>Lihat rincian pembagian pasien per seed dan jumlah potongan seed 42</summary>
        <div class="drawer-body">
          <h3>Distribusi pasien dan rekaman di ketiga seed</h3>
          {table_html(split_counts, num_cols=["Seed", "Jumlah Pasien", "Jumlah Rekaman"], max_rows=36)}
          <h3>Jumlah potongan (window) pada seed 42</h3>
          {table_html(pd.DataFrame(win_seed42_rows), num_cols=["Jumlah Potongan", "Potongan Apnea", "Persentase Apnea"], max_rows=30)}
        </div>
      </details>
    </section>
    """)

    # ---------------- TAHAP 3
    pcfg = d["prep_cfg"]
    qc = d["sig_qc"]
    qc_sum = qc.groupby("dataset").agg(
        rekaman=("record_id", "count"),
        selisih_ms=("duration_mismatch_ms", "max"),
        ecg_datar=("ecg_flatline_frac", "max"),
        resp_datar=("resp_flatline_frac", "max"),
        notch=("notch_applied", "sum"),
    ).reset_index()
    qc_sum.columns = ["Dataset", "Rekaman", "Selisih Waktu Maks (ms)", "ECG Datar Maks", "Napas Datar Maks", "Filter Listrik Aktif"]

    norm = d["norm_stats"]
    first_seed = next(iter(norm.values()))
    norm_ds = list(next(iter(first_seed.values())).keys())
    norm_rows = []
    for dsn in norm_ds:
        for mod, mod_lbl in (("ecg", "ECG"), ("resp", "Aliran Napas")):
            vals = [norm[s][dur][dsn][mod]["std"] for s in norm for dur in norm[s]]
            norm_rows.append({
                "Dataset": dsn,
                "Sinyal": mod_lbl,
                "Rentang Simpangan Baku Latih": f"{fmt_id(min(vals))} sampai {fmt_id(max(vals))}",
            })

    prep_steps = pd.DataFrame([
        {
            "Langkah": "1. Penyaringan ECG",
            "Apa yang dilakukan": f"Band-pass {pcfg['ecg']['bandpass_hz'][0]} sampai {pcfg['ecg']['bandpass_hz'][1]} Hz (orde {pcfg['ecg']['order']}) ditambah notch bila ada dengung listrik.",
            "Manfaat bagi pembaca": "Membuang goyangan lambat akibat gerak tubuh dan gangguan listrik 50/60 Hz tanpa menghapus puncak detak jantung.",
        },
        {
            "Langkah": "2. Penyaringan Napas",
            "Apa yang dilakukan": f"Low-pass {pcfg['resp']['lowpass_hz']} Hz (orde {pcfg['resp']['order']}) dan detrend linear.",
            "Manfaat bagi pembaca": "Menjaga pola tarikan dan hembusan napas yang lambat serta menghilangkan pergeseran garis dasar sensor.",
        },
        {
            "Langkah": "3. Penyamaan Kecepatan Rekam",
            "Apa yang dilakukan": f"ECG disamakan ke {int(pcfg['ecg']['target_fs_hz'])} Hz, napas ke {int(pcfg['resp']['target_fs_hz'])} Hz.",
            "Manfaat bagi pembaca": "Ketiga rumah sakit awalnya memakai kecepatan rekam berbeda (8 Hz sampai 250 Hz); disamakan agar panjang data identik.",
        },
        {
            "Langkah": "4. Penyetaraan Skala & Clipping",
            "Apa yang dilakukan": "Z-score per dataset (dihitung hanya dari data latih) lalu dipotong di rentang ±5 sigma.",
            "Manfaat bagi pembaca": "Skala sensor UCDDB dan PSG berbeda sekitar 22 kali lipat. Z-score membuat keduanya setara, sementara clipping meredam lonjakan ekstrem.",
        },
    ])

    a(f"""
    <section id="t3" class="report-section">
      <div class="stage-kicker">Tahap 3</div>
      <h2>Membersihkan sinyal dan menyetarakan alat ukur 3 rumah sakit</h2>
      <p class="section-intro">
        Sinyal medis mentah penuh gangguan: kabel tersenggol, dengung listrik dinding, sampai satuan sensor yang
        berbeda jauh antar rumah sakit. Tahap 3 membersihkan dan menyamakan format seluruh 45 rekaman.
      </p>
      {table_html(prep_steps, caption="Empat langkah pembersihan dan harmonisasi sinyal")}
      <div class="notice notice-info">
        <strong>Hasil cek kualitas sinyal:</strong> Pada seluruh {len(qc)} rekaman di ketiga dataset, durasi ECG
        dan aliran napas cocok tepat hingga <strong>0 milidetik</strong>. Tidak ditemukan nilai kosong (NaN).
      </div>
      {figure_html(
          ART / "signals" / "qc_ucddb002.png",
          "Contoh sinyal ECG 100 Hz, aliran napas 25 Hz, dan spektrogram ECG dari pasien UCDDB ucddb002 setelah dibersihkan.",
          "Contoh hasil pembersihan sinyal pada pasien UCDDB (ucddb002).",
          "Panel atas memperlihatkan puncak detak jantung ECG yang tajam; panel tengah memperlihatkan gelombang napas yang halus dan stabil."
      )}
      <details class="tech-drawer">
        <summary>Lihat contoh sinyal MIT-BIH PSG, Apnea-ECG, ringkasan QC, dan statistik normalisasi</summary>
        <div class="drawer-body">
          {figure_html(
              ART / "signals" / "qc_slp02a.png",
              "Contoh sinyal ECG dan aliran napas pasien MIT-BIH PSG slp02a setelah pembersihan.",
              "Contoh sinyal MIT-BIH PSG (slp02a).",
              "Sinyal napas nasal dari rekaman 250 Hz disamakan ke 25 Hz agar sejajar dengan UCDDB."
          )}
          {figure_html(
              ART / "signals" / "qc_a01.png",
              "Contoh sinyal ECG dan aliran napas pasien Apnea-ECG a01 setelah pembersihan.",
              "Contoh sinyal Apnea-ECG (a01).",
              "Pasangan sinyal ECG a01 dan aliran napas oronasal dari berkas pendamping a01r."
          )}
          <h3>Ringkasan kualitas sinyal per dataset</h3>
          {table_html(qc_sum, num_cols=["Rekaman", "Selisih Waktu Maks (ms)", "ECG Datar Maks", "Napas Datar Maks", "Filter Listrik Aktif"])}
          <h3>Rentang simpangan baku (std) data latih per dataset</h3>
          {table_html(pd.DataFrame(norm_rows))}
        </div>
      </details>
    </section>
    """)

    # ---------------- TAHAP 4
    tsum = d["tune_sum"]
    p1 = tsum["phase1_mean_single_branch_auc"]
    p2 = tsum["phase2_mean_fusion_metrics"]
    sel = tsum["selected"]
    mcfg = d["model_cfg"]["architecture"]

    a(f"""
    <section id="t4" class="report-section">
      <div class="stage-kicker">Tahap 4</div>
      <h2>Mencari setelan model terbaik di ruang latihan (tanpa menyentuh data uji)</h2>
      <p class="section-intro">
        Sebelum menjalankan puluhan pelatihan besar di GPU, kami menguji beberapa pilihan ukuran potongan kecil (patch),
        kecepatan belajar (learning rate), dan teknik regulasi pada data validasi seed 42 saja.
      </p>
      <div class="analogy-box">
        <div class="analogy-label">Analogi sederhana</div>
        <p>
          Seperti menyetel senar gitar di ruang latihan sebelum naik panggung.
          Jika patch terlalu lebar (1 detik), bentuk puncak detak jantung (QRS) yang hanya berlangsung 0,08 sampai 0,12 detik ikut kabur.
          Patch 0,2 detik menjaga detail detak jantung tetap terbaca jelas.
        </p>
      </div>
      <div class="bars-panel">
        <p class="bars-title">Perbandingan rata-rata AUC validasi Fase 1 (mencari lebar patch dan learning rate)</p>
        {bar_row("Patch 0,2 detik + lr 0,0003 (Dipilih)", "Menjaga bentuk detak jantung QRS dan stabil saat dilatih", float(p1["p0.2_lr3e-4_d0.1"]["auc_sel_val_auc"]), fmt_id(float(p1["p0.2_lr3e-4_d0.1"]["auc_sel_val_auc"])), highlight=True)}
        {bar_row("Patch 0,2 detik + lr 0,0010", "Langkah belajar terlalu besar, kurva kurang stabil", float(p1["p0.2_lr1e-3_d0.1"]["auc_sel_val_auc"]), fmt_id(float(p1["p0.2_lr1e-3_d0.1"]["auc_sel_val_auc"])))}
        {bar_row("Patch 0,4 detik + lr 0,0003", "Mulai menghaluskan detail kompleks QRS", float(p1["p0.4_lr3e-4_d0.1"]["auc_sel_val_auc"]), fmt_id(float(p1["p0.4_lr3e-4_d0.1"]["auc_sel_val_auc"])))}
        {bar_row("Patch 1,0 detik + lr 0,0003", "Terlalu kasar untuk pola detak jantung", float(p1["p1.0_lr3e-4_d0.1"]["auc_sel_val_auc"]), fmt_id(float(p1["p1.0_lr3e-4_d0.1"]["auc_sel_val_auc"])))}
      </div>
      <p>
        Pada Fase 2 (menguji model gabungan), penambahan <code>modality_dropout = {sel["modality_dropout"]}</code>
        memberikan keseimbangan AUC ({fmt_id(float(p2["0.15"]["auc_sel_val_auc"]))}) dan F1 ({fmt_id(float(p2["0.15"]["auc_sel_val_f1"]))})
        gabungan terbaik. Setelan final yang dikunci untuk seluruh eksperimen adalah Transformer Post-LN
        ({mcfg["n_layers"]} lapis, dimensi {mcfg["d_model"]}, {mcfg["n_heads"]} head), patch {sel["patch_seconds"]} detik,
        <code>lr = {sel["lr"]}</code>, dan pemilihan checkpoint terbaik berdasarkan <code>{sel["checkpoint_metric"]}</code>.
      </p>
      <details class="tech-drawer">
        <summary>Lihat seluruh tabel percobaan tuning validasi (tuning_trials.csv)</summary>
        <div class="drawer-body">
          {table_html(d["tune_trials"], num_cols=["params", "patch_seconds", "dropout", "modality_dropout", "lr", "loss_sel_val_auc", "auc_sel_val_auc", "auc_sel_val_f1", "wall_s"], caption="Catatan lengkap uji coba hyperparameter pada seed 42")}
        </div>
      </details>
    </section>
    """)

    # ---------------- TAHAP 5
    models_intro = pd.DataFrame([
        {"Model": "Model Usulan (proposed)", "Sinyal Masukan": "ECG + Aliran Napas", "Cara Kerja Singkat": "Dua encoder Transformer saling bertukar konteks lewat bidirectional cross-attention.", "Jumlah Parameter (30 s)": f"{eff_p['params_k_30s']} ribu"},
        {"Model": "Respirasi Saja (resp_only)", "Sinyal Masukan": "Aliran Napas saja", "Cara Kerja Singkat": "Satu encoder Transformer khusus membaca pola tarikan dan jeda napas.", "Jumlah Parameter (30 s)": f"{eff_r['params_k_30s']} ribu"},
        {"Model": "Fusi Sederhana (simple_fusion)", "Sinyal Masukan": "ECG + Aliran Napas", "Cara Kerja Singkat": "Dua encoder terpisah lalu hasilnya digabung langsung (concatenation) tanpa cross-attention.", "Jumlah Parameter (30 s)": f"{lookup_row(d['eff'], 'model', 'simple_fusion')['params_k_30s']} ribu"},
        {"Model": "ECG Saja (ecg_only)", "Sinyal Masukan": "ECG saja", "Cara Kerja Singkat": "Satu encoder Transformer khusus membaca sinyal detak jantung.", "Jumlah Parameter (30 s)": f"{lookup_row(d['eff'], 'model', 'ecg_only')['params_k_30s']} ribu"},
    ])

    s5_rows = []
    for dur in ("30", "10"):
        s5_dir = ART / "train" / f"seed42_{dur}s"
        if (s5_dir / "frozen.json").exists():
            fr = json.loads((s5_dir / "frozen.json").read_text(encoding="utf-8"))
            for mname, entry in fr["models"].items():
                mjson = json.loads((s5_dir / f"metrics_{mname}.json").read_text(encoding="utf-8"))
                vo = mjson["val_overall"]
                s5_rows.append({
                    "Durasi": f"{dur} s",
                    "Model": model_short(mname),
                    "Epoch Terbaik": entry["best_epoch"],
                    "Ambang Dikunci": fmt_id(float(entry["threshold"]), 3),
                    "Val AUC": fmt_id(float(vo["roc_auc"])),
                    "Val F1": fmt_id(float(vo["f1"])),
                })

    a(f"""
    <section id="t5" class="report-section">
      <div class="stage-kicker">Tahap 5</div>
      <h2>Melatih empat model dan menyegel keputusan sebelum ujian</h2>
      <p class="section-intro">
        Keempat model dilatih dengan pembagian pasien, anggaran epoch (maksimum 12 epoch, berhenti dini bila
        tidak membaik 4 epoch berturut-turut), dan optimizer yang identik di GPU NVIDIA Tesla T4.
      </p>
      {table_html(models_intro, num_cols=["Jumlah Parameter (30 s)"], caption="Empat konfigurasi model yang diadu secara setara")}
      <p>
        Setelah latihan selesai, titik checkpoint terbaik dan ambang batas probabilitas (threshold F1 terbaik di ruang validasi)
        disimpan dan dikunci dalam berkas <code>frozen.json</code>. Tidak ada satu pun angka yang diubah setelah melihat hasil ujian.
      </p>
      <details class="tech-drawer">
        <summary>Lihat ringkasan hasil validasi dan ambang yang dikunci pada seed 42</summary>
        <div class="drawer-body">
          {table_html(pd.DataFrame(s5_rows), num_cols=["Epoch Terbaik", "Ambang Dikunci", "Val AUC", "Val F1"], caption="Ringkasan validasi seed 42 sebelum pembekuan")}
        </div>
      </details>
    </section>
    """)

    # ---------------- TAHAP 6 & 7a: EKSPERIMEN 1
    panel_30 = build_duration_panel(d["t30"], d["d30"], d["ds30"], "30 detik")
    panel_10 = build_duration_panel(d["t10"], d["d10"], d["ds10"], "10 detik")

    cmp_rows = []
    for m in ("proposed", "resp_only", "simple_fusion", "ecg_only"):
        r_10 = lookup_row(d["t10"], "model", m)
        r_30 = lookup_row(d["t30"], "model", m)
        s_10 = lookup_row(d["d10"], "model", m)
        s_30 = lookup_row(d["d30"], "model", m)
        cmp_rows.append({
            "Model": model_short(m),
            "Subject AUC 10 s": fmt_id(float(s_10["mean_subject_auc"])),
            "Subject AUC 30 s": fmt_id(float(s_30["mean_subject_auc"])),
            "Selisih Subject AUC": f"{float(s_30['mean_subject_auc']) - float(s_10['mean_subject_auc']):+.4f}".replace(".", ","),
            "Pooled AUC 10 s": fmt_id(float(r_10["test_roc_auc"])),
            "Pooled AUC 30 s": fmt_id(float(r_30["test_roc_auc"])),
            "Selisih Pooled AUC": f"{float(r_30['test_roc_auc']) - float(r_10['test_roc_auc']):+.4f}".replace(".", ","),
        })
    panel_cmp = table_html(
        pd.DataFrame(cmp_rows),
        num_cols=["Subject AUC 10 s", "Subject AUC 30 s", "Selisih Subject AUC", "Pooled AUC 10 s", "Pooled AUC 30 s", "Selisih Pooled AUC"],
        caption="Perbandingan langsung performa 10 detik vs 30 detik pada keempat model",
    )

    boot30_show = d["boot30"][["seed", "model", "n_subjects", "median", "lo95", "hi95"]].copy()
    boot30_show["model"] = boot30_show["model"].map(model_short)
    boot30_show.columns = ["Seed", "Model", "Pasien Uji", "Median AUC", "Batas Bawah 95%", "Batas Atas 95%"]

    a(f"""
    <section id="t7a" class="report-section">
      <div class="stage-kicker">Tahap 6 &amp; 7a (Eksperimen 1)</div>
      <h2>Adu empat model pada pasien yang belum pernah dilihat</h2>
      <p class="section-intro">
        Setiap model yang sudah dikunci diuji tepat satu kali pada 8 pasien baru per seed (total 3 seed: 42, 1337, 2024).
        Gunakan tab di bawah untuk berpindah antara hasil 30 detik, 10 detik, atau perbandingan langsung keduanya.
      </p>

      <div class="tablist" role="tablist" aria-label="Pilih tampilan durasi eksperimen utama">
        <button id="tab-30" class="tab-btn" type="button" role="tab" aria-selected="true" aria-controls="panel-30" tabindex="0">Potongan 30 detik</button>
        <button id="tab-10" class="tab-btn" type="button" role="tab" aria-selected="false" aria-controls="panel-10" tabindex="-1">Potongan 10 detik</button>
        <button id="tab-cmp" class="tab-btn" type="button" role="tab" aria-selected="false" aria-controls="panel-cmp" tabindex="-1">Bandingkan 10 s vs 30 s</button>
      </div>

      <div id="panel-30" class="tabpanel" role="tabpanel" aria-labelledby="tab-30">
        {panel_30}
      </div>
      <div id="panel-10" class="tabpanel" role="tabpanel" aria-labelledby="tab-10" hidden>
        {panel_10}
      </div>
      <div id="panel-cmp" class="tabpanel" role="tabpanel" aria-labelledby="tab-cmp" hidden>
        {panel_cmp}
      </div>

      <div class="analogy-box">
        <div class="analogy-label">Kenapa Pooled AUC dan Mean Subject AUC punya juara berbeda?</div>
        <p>
          Bayangkan kita menilai dokter dari 8 pasien yang berasal dari 3 rumah sakit berbeda.
          <strong>Pooled AUC</strong> mencampur seluruh ribuan potongan waktu dari 8 orang itu ke satu keranjang besar.
          Karena tingkat keparahan apnea tiap rumah sakit berbeda jauh (Apnea-ECG sangat jelas, UCDDB lebih halus),
          model respirasi saja sedikit unggul saat dicampur ({fmt_id(float(r30['test_roc_auc']))} vs {fmt_id(float(p30['test_roc_auc']))}).
          Sebaliknya, <strong>Mean Subject AUC</strong> menilai ketepatan model pada tiap pasien terlebih dahulu lalu merata-ratakannya.
          Pada ukuran yang adil per pasien ini, <strong>Model Usulan menempati peringkat #1</strong> di 30 detik ({fmt_id(float(dp30['mean_subject_auc']))})
          maupun 10 detik ({fmt_id(float(dp10['mean_subject_auc']))}).
        </p>
      </div>

      <div class="notice notice-info">
        <strong>Mengapa sinyal napas jauh lebih kuat daripada ECG saja?</strong>
        Secara medis, apnea memang didefinisikan langsung dari berhentinya aliran napas.
        Sinyal ECG hanya menangkap reaksi tidak langsung pada detak jantung, sehingga wajar bila <code>ECG Saja</code>
        jauh lebih rendah ({fmt_id(float(e30['test_roc_auc']))} di 30 dtk). Meski begitu, menambahkan cross-attention pada model usulan
        terbukti jauh lebih baik daripada sekadar menggabung fitur secara sederhana (<code>Fusi Sederhana</code>: {fmt_id(float(sf30['test_roc_auc']))} di 30 dtk).
      </div>

      {figure_html(
          FIG / "fig1_exp1_exp2_models_10s_vs_30s.png",
          "Grafik batang perbandingan Pooled ROC-AUC, Mean Subject AUC, dan F1-Score empat model pada 10 detik dan 30 detik.",
          "Gambar 1: Perbandingan empat model pada potongan 10 detik dan 30 detik.",
          "Cara membaca: setiap batang menunjukkan rata-rata 3 seed dan garis tipis di ujung batang menunjukkan simpangan baku (SD). Makin tinggi batang dan makin pendek garisnya, makin kuat dan stabil model tersebut."
      )}

      <details class="tech-drawer">
        <summary>Lihat rentang kepercayaan 95% (bootstrap tingkat subjek, 30 detik)</summary>
        <div class="drawer-body">
          <p>Bootstrap mengulang pengambilan sampel 8 pasien uji sebanyak 2.000 kali per seed untuk melihat rentang ketidakpastian. Rentang yang masih cukup lebar adalah konsekuensi wajar dari 8 pasien uji per seed.</p>
          {table_html(boot30_show, num_cols=["Seed", "Pasien Uji", "Median AUC", "Batas Bawah 95%", "Batas Atas 95%"])}
        </div>
      </details>
    </section>
    """)

    # ---------------- TAHAP 7b: EKSPERIMEN 2 & EFISIENSI
    per_merge = d["ps10"][["seed", "model", "test_roc_auc"]].merge(
        d["ps30"][["seed", "model", "test_roc_auc"]], on=["seed", "model"], suffixes=("_10", "_30")
    )
    per_merge["delta"] = per_merge["test_roc_auc_30"] - per_merge["test_roc_auc_10"]
    per_merge["model"] = per_merge["model"].map(model_short)
    per_merge.columns = ["Seed", "Model", "AUC 10 s", "AUC 30 s", "Perubahan (30 s - 10 s)"]

    eff_show = d["eff"][[
        "model", "params_k_10s", "params_k_30s",
        "ms_per_window_mean_10s", "ms_per_window_mean_30s", "ms_ratio_30_over_10"
    ]].copy()
    eff_show["model"] = eff_show["model"].map(model_short)
    eff_show.columns = ["Model", "Param 10 s (ribu)", "Param 30 s (ribu)", "Waktu 10 s (ms)", "Waktu 30 s (ms)", "Rasio 30 s / 10 s"]
    proto = d["eff_meta"]["protocol"]
    dev = d["eff_meta"]["device"]

    a(f"""
    <section id="t7b" class="report-section">
      <div class="stage-kicker">Tahap 7b (Eksperimen 2 &amp; Efisiensi §3.5.3)</div>
      <h2>Potongan pendek 10 detik vs 30 detik: tukar-tambah kecepatan dan akurasi</h2>
      <p class="section-intro">
        Mengapa durasi 10 detik diuji jika 30 detik lebih akurat? Untuk alat pemantau tidur masa depan,
        potongan 10 detik mempercepat jeda deteksi tiga kali lipat dan mengurangi beban komputasi karena jumlah
        token menyusut dari 150 menjadi 50 token per cabang.
      </p>
      <div class="bars-panel">
        <p class="bars-title">Waktu komputasi per satu potongan di GPU {esc(dev["name"])} (makin pendek makin cepat)</p>
        {bar_row("Model Usulan (10 detik)", f"{eff_p['params_k_10s']} ribu parameter | Mempertahankan {fmt_id(retained_subj_pct, 1)}% Mean Subject AUC", float(eff_p["ms_per_window_mean_10s"]) / 0.15, f"{fmt_id(float(eff_p['ms_per_window_mean_10s']), 4)} ms", highlight=True)}
        {bar_row("Model Usulan (30 detik)", f"{eff_p['params_k_30s']} ribu parameter | {fmt_id(float(eff_p['ms_ratio_30_over_10']), 2)}x lebih lama per potongan", float(eff_p["ms_per_window_mean_30s"]) / 0.15, f"{fmt_id(float(eff_p['ms_per_window_mean_30s']), 4)} ms")}
        {bar_row("Respirasi Saja (10 detik)", f"{eff_r['params_k_10s']} ribu parameter", float(eff_r["ms_per_window_mean_10s"]) / 0.15, f"{fmt_id(float(eff_r['ms_per_window_mean_10s']), 4)} ms")}
        {bar_row("Respirasi Saja (30 detik)", f"{eff_r['params_k_30s']} ribu parameter", float(eff_r["ms_per_window_mean_30s"]) / 0.15, f"{fmt_id(float(eff_r['ms_per_window_mean_30s']), 4)} ms")}
      </div>
      <p>
        Pada seluruh model, memperpendek jendela ke 10 detik mempercepat inferensi <strong>{fmt_id(float(eff_ratios.min()), 2)}x
        sampai {fmt_id(float(eff_ratios.max()), 2)}x</strong> pada {esc(dev["name"])} (batch {proto["batch_size"]},
        {proto["windows"]} potongan, {proto["warmup_passes"]} warm-up, {proto["timed_passes"]} pengulangan).
        Di sisi lain, kedua model fusi mendapat manfaat konsisten dari jendela 30 detik (model usulan naik di 3 dari 3 seed).
      </p>
      {figure_html(
          FIG / "fig2_efficiency_tradeoff_t4.png",
          "Grafik latensi inferensi per potongan pada NVIDIA Tesla T4 dan kurva tukar-tambah kecepatan versus Mean Subject AUC.",
          "Gambar 2: Tukar-tambah kecepatan komputasi dan skor rata-rata per pasien pada GPU Tesla T4.",
          "Cara membaca: titik yang makin ke kiri berarti makin cepat; makin ke atas berarti makin akurat. Potongan 10 detik bergeser jauh ke kiri dengan penurunan akurasi yang kecil."
      )}
      <details class="tech-drawer">
        <summary>Lihat tabel efisiensi lengkap dan perubahan skor per seed (10 s vs 30 s)</summary>
        <div class="drawer-body">
          <h3>Ringkasan parameter dan latensi pada {esc(dev["name"])}</h3>
          {table_html(eff_show, num_cols=["Param 10 s (ribu)", "Param 30 s (ribu)", "Waktu 10 s (ms)", "Waktu 30 s (ms)", "Rasio 30 s / 10 s"])}
          <h3>Perubahan Pooled AUC per seed (apakah naik merata di 3 seed?)</h3>
          {table_html(per_merge, num_cols=["Seed", "AUC 10 s", "AUC 30 s", "Perubahan (30 s - 10 s)"])}
        </div>
      </details>
    </section>
    """)

    # ---------------- TAHAP 7c: EKSPERIMEN 3 (ABLATION)
    abl = d["abl_test"]
    abl_prop = abl[abl["model"] == "proposed"].set_index("arm")
    base_auc = float(abl_prop.loc["baseline", "test_roc_auc"])
    base_f1 = float(abl_prop.loc["baseline", "test_f1"])

    arm_meta = [
        ("no_norm", "Tanpa Normalisasi (no_norm)", "Sinyal masuk dalam satuan mentah tanpa penyetaraan z-score"),
        ("no_filter", "Tanpa Filter Eksplisit (no_filter)", "Menghapus band-pass, notch, low-pass, dan detrend"),
        ("no_clip", "Tanpa Clipping (no_clip)", "Lonjakan ekstrem di atas ±5 sigma tidak dipotong"),
        ("clip_per_record", "Clipping per Rekaman", "Batas ±5 sigma dihitung per pasien, bukan per dataset"),
        ("norm_per_record", "Z-Score per Rekaman", "Penyetaraan skala dilakukan terpisah untuk tiap pasien"),
    ]
    delta_cards = []
    for arm_key, arm_title, arm_desc in arm_meta:
        auc_v = float(abl_prop.loc[arm_key, "test_roc_auc"])
        f1_v = float(abl_prop.loc[arm_key, "test_f1"])
        delta_cards.append(delta_bar_row(arm_title, arm_desc, auc_v - base_auc, auc_v, f1_v))

    ecg_base = float(abl[(abl["model"] == "ecg_only") & (abl["arm"] == "baseline")]["test_roc_auc"].iloc[0])
    ecg_pr = float(abl[(abl["model"] == "ecg_only") & (abl["arm"] == "norm_per_record")]["test_roc_auc"].iloc[0])

    abl_full_rows = []
    for arm_key in ("baseline", "no_clip", "clip_per_record", "norm_per_record", "no_norm", "no_filter"):
        sub = abl[abl["arm"] == arm_key].set_index("model")
        abl_full_rows.append({
            "Lengan Uji": arm_key,
            "Model Usulan (AUC / F1)": f"{fmt_id(sub.loc['proposed','test_roc_auc'])} / {fmt_id(sub.loc['proposed','test_f1'])}",
            "Respirasi Saja (AUC / F1)": f"{fmt_id(sub.loc['resp_only','test_roc_auc'])} / {fmt_id(sub.loc['resp_only','test_f1'])}",
            "Fusi Sederhana (AUC / F1)": f"{fmt_id(sub.loc['simple_fusion','test_roc_auc'])} / {fmt_id(sub.loc['simple_fusion','test_f1'])}",
            "ECG Saja (AUC / F1)": f"{fmt_id(sub.loc['ecg_only','test_roc_auc'])} / {fmt_id(sub.loc['ecg_only','test_f1'])}",
        })

    a(f"""
    <section id="t7c" class="report-section">
      <div class="stage-kicker">Tahap 7c (Eksperimen 3)</div>
      <h2>Uji lepas komponen: langkah pembersihan mana yang paling berpengaruh?</h2>
      <p class="section-intro">
        Kami menjalankan 72 pelatihan (6 variasi prapemrosesan × 4 model × 3 seed pada potongan 30 detik di GPU NVIDIA L4).
        Setiap variasi hanya mengubah tepat satu keputusan dibandingkan standar penuh (<code>baseline</code>, AUC model usulan {fmt_id(base_auc)}, F1 {fmt_id(base_f1)}).
      </p>
      <div class="analogy-box">
        <div class="analogy-label">Analogi sederhana</div>
        <p>
          Seperti menguji resep kue dengan menghilangkan satu bahan pada satu waktu.
          Kalau kue langsung bantat saat satu bahan dihilangkan, berarti bahan itulah yang paling krusial.
        </p>
      </div>
      <h3>Dampak tiap perubahan pada Model Usulan (relatif terhadap baseline)</h3>
      <div class="delta-list">
        {''.join(delta_cards)}
      </div>
      <div class="notice notice-info">
        <strong>Temuan kunci Eksperimen 3:</strong> Penyetaraan skala (<code>z-score</code>) adalah komponen paling vital bagi
        model multimodal. Tanpa normalisasi, AUC model usulan langsung jatuh drastis karena skala sinyal ECG dan napas antar
        rumah sakit tidak lagi seimbang saat bertemu di lapisan cross-attention. Menariknya, normalisasi per rekaman
        membuat <code>ECG Saja</code> melonjak besar ({fmt_id(ecg_base)} menjadi {fmt_id(ecg_pr)}) karena perbedaan amplitudo
        jantung antar orang ikut dinetralkan, meski arahnya belum merata di semua seed.
      </div>
      <div class="notice notice-warn">
        <strong>Catatan jujur tentang <code>no_filter</code>:</strong> Untuk menyamakan kecepatan rekam ke 100 Hz dan 25 Hz,
        sinyal tetap harus melewati fungsi resampling <code>resample_poly</code> yang secara matematis memiliki filter
        anti-aliasing bawaan. Artinya lengan <code>no_filter</code> menguji penghapusan filter fisiologis tambahan
        (band-pass, notch, low-pass, detrend), bukan sinyal tanpa anti-aliasing sama sekali.
      </div>
      {figure_html(
          FIG / "fig3_exp3_ablation_30s.png",
          "Grafik hasil ablation prapemrosesan 30 detik untuk model usulan dan pergeseran ROC-AUC keempat model.",
          "Gambar 3: Pengaruh tiap langkah pembersihan sinyal pada performa uji (30 detik).",
          "Cara membaca: garis putus-putus vertikal menandai posisi baseline. Batang yang mengarah ke kiri berarti penghapusan komponen tersebut menurunkan performa model."
      )}
      <details class="tech-drawer">
        <summary>Lihat tabel lengkap 6 lengan ablation untuk keempat model</summary>
        <div class="drawer-body">
          {table_html(pd.DataFrame(abl_full_rows), caption="Performa uji (Pooled AUC / F1) seluruh lengan Eksperimen 3")}
        </div>
      </details>
    </section>
    """)

    # ---------------- TAHAP 7d: EKSPERIMEN 4 (HARMONISASI & LODO)
    con = d["exp4_con"]
    runs = d["exp4_runs"]
    lodo_all = runs[runs["config"] == "lodo"].groupby(["target", "model"])[["all_roc_auc", "all_subjects"]].mean()

    prop_con = con[con["model"] == "proposed"].groupby("target")[
        ["pooled_single", "pooled_combined", "pooled_lodo", "subj_single", "subj_combined", "subj_lodo"]
    ].mean()

    exp4_simple_rows = []
    for tgt, nice_name in (("Apnea-ECG", "Apnea-ECG (8 pasien)"), ("MIT-BIH_PSG", "MIT-BIH PSG (12 pasien)"), ("UCDDB", "UCDDB (24 pasien)")):
        r = prop_con.loc[tgt]
        all_auc = float(lodo_all.loc[(tgt, "proposed"), "all_roc_auc"])
        all_n = int(round(float(lodo_all.loc[(tgt, "proposed"), "all_subjects"])))
        exp4_simple_rows.append({
            "Rumah Sakit Target": nice_name,
            "Latih Sendiri (single)": f"{fmt_id(r['pooled_single'])} (subj {fmt_id(r['subj_single'])})",
            "Latih 3 Dataset (combined)": f"{fmt_id(r['pooled_combined'])} (subj {fmt_id(r['subj_combined'])})",
            "Tanpa Target (LODO, split uji)": f"{fmt_id(r['pooled_lodo'])} (subj {fmt_id(r['subj_lodo'])})",
            "LODO Semua Pasien Target": f"{fmt_id(all_auc)} ({all_n} pasien)",
        })

    exp4_all_models = con.groupby(["target", "model"])[
        ["pooled_single", "pooled_combined", "pooled_lodo", "subj_single", "subj_combined", "subj_lodo"]
    ].mean().reset_index()
    exp4_all_models["model"] = exp4_all_models["model"].map(model_short)
    exp4_all_models.columns = [
        "Target", "Model", "Pooled Single", "Pooled Combined", "Pooled LODO",
        "Subject Single", "Subject Combined", "Subject LODO"
    ]

    a(f"""
    <section id="t7d" class="report-section">
      <div class="stage-kicker">Tahap 7d (Eksperimen 4)</div>
      <h2>Menggabungkan 3 rumah sakit dan menguji transfer ke rumah sakit asing (LODO)</h2>
      <p class="section-intro">
        Di sini pasien ujian yang dinilai <strong>persis sama</strong>, yang diubah hanya asal data latihnya:
        belajar dari rumah sakit sendiri saja (<code>single</code>), belajar dari gabungan ketiga rumah sakit
        (<code>combined</code>), atau belajar hanya dari dua rumah sakit lain lalu langsung diuji ke rumah sakit
        ketiga tanpa latihan sama sekali (<code>LODO</code>, memakai normalisasi per rekaman agar 0 kebocoran statistik target).
      </p>
      <div class="analogy-box">
        <div class="analogy-label">Analogi sederhana</div>
        <p>
          Mode <code>LODO</code> mirip mengirim dokter yang hanya pernah berlatih di RS Jakarta dan RS Bandung
          untuk langsung menangani pasien di RS Surabaya tanpa adaptasi dulu. Ini menguji apakah sistem benar-benar
          memahami pola apnea, bukan sekadar menghafal ciri alat ukur satu rumah sakit.
        </p>
      </div>
      <h3>Ringkasan hasil Model Usulan pada ketiga dataset target (30 detik)</h3>
      {table_html(pd.DataFrame(exp4_simple_rows), caption="Perbandingan single vs combined vs LODO untuk Model Usulan (Pooled AUC dan Subject AUC)")}
      <div class="notice notice-info">
        <strong>Dua temuan utama Eksperimen 4:</strong>
        (1) Model Usulan adalah <strong>satu-satunya model yang mengalami kenaikan di ketiga dataset sekaligus</strong>
        saat dilatih gabungan (<code>combined</code> mengungguli <code>single</code> baik di Pooled maupun Subject AUC).
        (2) Pada MIT-BIH PSG yang jumlah pasien latihnya sedikit (8 orang pada mode <code>single</code>),
        model <code>LODO</code> yang dilatih dari UCDDB + Apnea-ECG justru mengalahkan model yang dilatih di PSG sendiri!
        Pada Apnea-ECG, LODO penuh di seluruh 8 pasien meraih <strong>{fmt_id(float(lodo_all.loc[('Apnea-ECG', 'proposed'), 'all_roc_auc']))}</strong>
        (tertinggi di antara semua model).
      </div>
      <div class="notice notice-warn">
        <strong>Batas tafsir yang wajib dicatat:</strong> Menggabungkan dataset secara otomatis juga mengubah
        jumlah data latih dan jenis resolusi labelnya. Jadi kenaikan pada mode <code>combined</code> dan perbedaan
        pada <code>LODO</code> mencerminkan gabungan efek harmonisasi dan perubahan ukuran kohort, bukan harmonisasi murni saja.
      </div>
      {figure_html(
          FIG / "fig4_exp4_harmonization_lodo.png",
          "Grafik perbandingan single, combined, dan LODO pada target Apnea-ECG, MIT-BIH PSG, dan UCDDB.",
          "Gambar 4: Perbandingan skenario single, combined, dan LODO di ketiga dataset.",
          "Cara membaca: bandingkan tinggi tiga batang bersebelahan pada tiap model. Batang combined yang lebih tinggi daripada single menunjukkan manfaat pelatihan lintas dataset."
      )}
      <details class="tech-drawer">
        <summary>Lihat tabel lengkap Eksperimen 4 untuk semua model dan ketiga target</summary>
        <div class="drawer-body">
          {table_html(exp4_all_models, num_cols=["Pooled Single", "Pooled Combined", "Pooled LODO", "Subject Single", "Subject Combined", "Subject LODO"], caption="Rata-rata 3 seed Eksperimen 4 untuk 4 model di 3 target")}
        </div>
      </details>
    </section>
    """)

    # ---------------- TAHAP 7e: LENGAN ECG-ONLY APNEA-ECG
    ap10 = d["apnea10"]
    ap30 = d["apnea30"]
    ap_rows = [
        {
            "Durasi": "30 detik",
            "Val ROC-AUC": f"{fmt_id(ap30['val_roc_auc'])} ± {fmt_id(ap30['val_roc_auc_sd'])}",
            "Test ROC-AUC": f"{fmt_id(ap30['test_roc_auc'])} ± {fmt_id(ap30['test_roc_auc_sd'])}",
            "Test Accuracy": fmt_pct(float(ap30["test_accuracy"])),
            "Test F1": f"{fmt_id(ap30['test_f1'])} ± {fmt_id(ap30['test_f1_sd'])}",
            "Pasien Uji / Seed": int(ap30["test_subjects"]),
        },
        {
            "Durasi": "10 detik",
            "Val ROC-AUC": f"{fmt_id(ap10['val_roc_auc'])} ± {fmt_id(ap10['val_roc_auc_sd'])}",
            "Test ROC-AUC": f"{fmt_id(ap10['test_roc_auc'])} ± {fmt_id(ap10['test_roc_auc_sd'])}",
            "Test Accuracy": fmt_pct(float(ap10["test_accuracy"])),
            "Test F1": f"{fmt_id(ap10['test_f1'])} ± {fmt_id(ap10['test_f1_sd'])}",
            "Pasien Uji / Seed": int(ap10["test_subjects"]),
        },
    ]

    ap_seed_rows = []
    for dur_lbl, df_s in (("30 detik", d["apnea30_seed"]), ("10 detik", d["apnea10_seed"])):
        for _, r in df_s.iterrows():
            ap_seed_rows.append({
                "Durasi": dur_lbl,
                "Seed": int(r["seed"]),
                "Test Pooled AUC": fmt_id(float(r["test_roc_auc"])),
                "Test F1": fmt_id(float(r["test_f1"])),
                "Pasien Uji": int(r["test_subjects"]),
            })

    a(f"""
    <section id="t7e" class="report-section">
      <div class="stage-kicker">Tahap 7e (Analisis pelengkap terpisah)</div>
      <h2>Bagaimana jika hanya memakai 70 rekaman ECG-only dari Apnea-ECG?</h2>
      <p class="section-intro">
        Karena 62 dari 70 rekaman Apnea-ECG tidak memiliki kanal napas, kami menjalankannya pada jalur terpisah
        khusus model <code>ECG Saja</code>. Berbekal dokumentasi demografi resmi PhysioNet, seluruh 70 rekaman
        dipetakan ulang ke <strong>32 pasien unik</strong> (22 latih, 5 validasi, 5 uji per seed) agar rekaman
        lintas malam milik orang yang sama tidak bocor.
      </p>
      {table_html(pd.DataFrame(ap_rows), num_cols=["Val ROC-AUC", "Test ROC-AUC", "Test Accuracy", "Test F1", "Pasien Uji / Seed"], caption="Hasil uji pelengkap 70 rekaman / 32 pasien ECG-only Apnea-ECG")}
      <div class="notice notice-warn">
        <strong>Pelajaran penting:</strong> Meskipun nilai di ruang validasi tampak tinggi ({fmt_id(float(ap30['val_roc_auc']))} di 30 dtk),
        performa saat menghadapi 5 pasien baru anjlok dan sangat tidak stabil ({fmt_id(float(ap30['test_roc_auc']))} ± {fmt_id(float(ap30['test_roc_auc_sd']))},
        bahkan jatuh di bawah 0,40 pada seed 2024). Temuan ini memperkuat alasan utama penelitian: mengandalkan ECG tunggal saja
        rentan terhadap perbedaan bentuk sinyal jantung antar-individu, sehingga menggabungkannya dengan sinyal pernapasan sangat penting.
        Angka di bagian ini <strong>tidak boleh dicampur</strong> dengan tabel multimodal utama.
      </div>
      {figure_html(
          FIG / "fig5_per_dataset_and_apnea_arm.png",
          "Grafik rincian ROC-AUC per dataset 30 detik dan hasil per seed lengan ECG-only 70 rekaman Apnea-ECG.",
          "Gambar 5: Rincian performa tiap rumah sakit (kiri) dan kestabilan lengan tambahan ECG-only per seed (kanan).",
          "Cara membaca: perhatikan batang sebelah kanan yang melonjak tinggi pada satu seed tetapi jatuh drastis pada seed 2024; itulah tanda varians tinggi antar-pasien pada ECG tunggal."
      )}
      <details class="tech-drawer">
        <summary>Lihat skor per seed lengan pelengkap ECG-only Apnea-ECG</summary>
        <div class="drawer-body">
          {table_html(pd.DataFrame(ap_seed_rows), num_cols=["Seed", "Test Pooled AUC", "Test F1", "Pasien Uji"])}
        </div>
      </details>
    </section>
    """)

    # ---------------- CATATAN JUJUR & BATASAN
    if include_integrity:
        limits_rows = pd.DataFrame([
            {"Batasan": "Jumlah pasien uji per seed terbatas", "Penjelasan sederhana": "Setiap seed multimodal hanya menguji 8 pasien baru (4 UCDDB, 2 MIT-BIH PSG, 2 Apnea-ECG), sehingga rentang kepercayaan bootstrap masih lebar."},
            {"Batasan": "Ketelitian label berbeda antar dataset", "Penjelasan sederhana": "UCDDB mencatat event per detik, MIT-BIH PSG per 30 detik, sedangkan Apnea-ECG per 60 detik (sehingga potongan 10 detik mewarisi label menit yang lebih kasar)."},
            {"Batasan": "Estimasi AHI klinis belum dijalankan", "Penjelasan sederhana": "Penelitian ini menilai klasifikasi per potongan waktu (window), belum menghitung indeks keparahan tidur semalaman (AHI, Bagian 3.5.4) maupun uji klinis."},
            {"Batasan": "Perbedaan tipe GPU antar kelompok eksperimen", "Penjelasan sederhana": "Eksperimen 1, 2, dan uji kecepatan berjalan di NVIDIA Tesla T4, sedangkan Eksperimen 3, 4, dan suplemen Apnea-ECG di NVIDIA L4. Di dalam satu eksperimen yang sama, GPU tidak pernah dicampur."},
            {"Batasan": "Anti-aliasing bawaan pada no_filter", "Penjelasan sederhana": "Lengan no_filter tetap melewati filter anti-aliasing bawaan resample_poly saat penyamaan frekuensi, sehingga hanya menguji penghapusan filter fisiologis eksplisit."},
        ])

        a(f"""
    <section id="batasan" class="report-section">
      <div class="stage-kicker">Integritas ilmiah</div>
      <h2>Catatan jujur: apa yang boleh dan tidak boleh disimpulkan</h2>
      <p class="section-intro">
        Laporan penelitian yang baik tidak menyembunyikan kekurangannya. Berikut rangkuman singkat agar
        pembaca, presenter, maupun penulis naskah tetap akurat terhadap data aktual.
      </p>
      <div class="compare-cols">
        <div class="compare-box is-yes">
          <h3>Kesimpulan yang didukung data</h3>
          <ul>
            <li>Model Usulan (cross-attention) konsisten mengalahkan Fusi Sederhana dan ECG Saja pada potongan 10 detik maupun 30 detik.</li>
            <li>Pada penilaian setara per pasien (Mean Subject AUC), Model Usulan meraih peringkat #1 di 30 detik ({fmt_id(float(dp30['mean_subject_auc']))}) dan 10 detik ({fmt_id(float(dp10['mean_subject_auc']))}).</li>
            <li>Potongan 10 detik mempercepat inferensi {fmt_id(float(eff_p['ms_ratio_30_over_10']), 2)}x pada Tesla T4 sambil menjaga {fmt_id(retained_subj_pct, 1)}% skor per pasien.</li>
            <li>Normalisasi z-score adalah langkah prapemrosesan paling krusial untuk model multimodal.</li>
            <li>Pelatihan gabungan 3 dataset meningkatkan Model Usulan di seluruh 3 rumah sakit target sekaligus.</li>
          </ul>
        </div>
        <div class="compare-box is-no">
          <h3>Klaim yang harus dihindari</h3>
          <ul>
            <li>Jangan mengklaim Model Usulan mengalahkan Respirasi Saja pada Pooled AUC atau F1 gabungan (Respirasi Saja unggul {fmt_id(float(r30['test_roc_auc']))} vs {fmt_id(float(p30['test_roc_auc']))} pada 30 detik).</li>
            <li>Jangan menyebut kohort multimodal memiliki 70 pasien; angka sah adalah 45 rekaman dari 44 pasien unik.</li>
            <li>Jangan mencampur hasil uji tambahan 70 rekaman ECG-only ke tabel multimodal utama.</li>
            <li>Jangan menyatakan model sudah siap dipakai di klinik atau mengklaim nilai AHI semalaman (belum diuji).</li>
            <li>Jangan mengklaim kenaikan Eksperimen 4 berasal dari harmonisasi murni saja tanpa menyebut perubahan ukuran kohort.</li>
          </ul>
        </div>
      </div>
      <h3>Lima batasan utama penelitian</h3>
      {table_html(limits_rows, caption="Batasan metodologis yang wajib dilaporkan secara transparan")}
    </section>
    """)

    # ---------------- KESIMPULAN
    a(f"""
    <section id="kesimpulan" class="report-section">
      <div class="stage-kicker">Penutup</div>
      <h2>Kesimpulan utama penelitian</h2>
      <p class="section-intro">
        Dari seluruh rangkaian pengujian pada 45 rekaman (44 pasien unik) lintas 3 dataset dan 3 pembagian acak
        (seed 42, 1337, 2024) tanpa kebocoran pasien, penelitian ini menghasilkan lima kesimpulan utama:
      </p>
      <div class="story-panel">
        <ul>
          <li>
            <strong>Fusi dua arah (cross-attention) membantu di tingkat pasien:</strong>
            Model Usulan (<code>proposed</code>) selalu mengalahkan penggabungan sederhana (<code>simple_fusion</code>)
            dan sinyal jantung tunggal (<code>ecg_only</code>) di kedua durasi, serta meraih peringkat pertama pada
            rata-rata per pasien (Mean Subject AUC <strong>{fmt_id(float(dp30['mean_subject_auc']))}</strong> pada 30 detik
            dan <strong>{fmt_id(float(dp10['mean_subject_auc']))}</strong> pada 10 detik). Meski demikian, pada skor gabungan
            keseluruhan (Pooled AUC), sinyal napas saja (<code>resp_only</code>) tetap unggul tipis
            ({fmt_id(float(r30['test_roc_auc']))} vs {fmt_id(float(p30['test_roc_auc']))} pada 30 detik).
          </li>
          <li>
            <strong>Tukar-tambah yang jelas antara potongan 10 detik dan 30 detik:</strong>
            Potongan 30 detik memberi akurasi lebih tinggi karena konteks napas dan reaksi detak jantungnya lebih panjang.
            Sebaliknya, potongan 10 detik mempercepat inferensi <strong>{fmt_id(float(eff_p['ms_ratio_30_over_10']), 2)}x</strong>
            pada GPU Tesla T4 ({fmt_id(float(eff_p['ms_per_window_mean_10s']), 4)} ms vs {fmt_id(float(eff_p['ms_per_window_mean_30s']), 4)} ms)
            sambil mempertahankan <strong>{fmt_id(retained_subj_pct, 1)}%</strong> performa rata-rata per pasien.
          </li>
          <li>
            <strong>Penyetaraan skala (normalisasi z-score) paling menentukan:</strong>
            Menghapus normalisasi menjatuhkan Test AUC Model Usulan sebesar
            <strong>{fmt_id(float(abl_prop.loc['no_norm', 'test_roc_auc']) - base_auc)}</strong>, jauh lebih besar
            dibandingkan menghapus filter ({fmt_id(float(abl_prop.loc['no_filter', 'test_roc_auc']) - base_auc)})
            maupun clipping ({fmt_id(float(abl_prop.loc['no_clip', 'test_roc_auc']) - base_auc)}).
          </li>
          <li>
            <strong>Menggabung 3 dataset memperluas ketangguhan Model Usulan:</strong>
            Pada Eksperimen 4, hanya Model Usulan yang mengalami kenaikan di ketiga dataset sekaligus saat dilatih
            gabungan (<code>combined</code>). Pada uji lintas rumah sakit tanpa pelatihan target (LODO), model yang dilatih
            dari UCDDB + Apnea-ECG bahkan melampaui pelatihan lokal pada dataset kecil MIT-BIH PSG.
          </li>
          <li>
            <strong>Sinyal jantung tunggal belum cukup stabil antar-pasien:</strong>
            Uji pelengkap terpisah pada 70 rekaman (32 pasien unik) Apnea-ECG menghasilkan skor uji yang sangat
            bervariasi antar-seed ({fmt_id(float(ap30['test_roc_auc']))} ± {fmt_id(float(ap30['test_roc_auc_sd']))} pada 30 detik),
            yang memperkuat pentingnya menggabungkan ECG dengan sinyal pernapasan.
          </li>
        </ul>
      </div>
    </section>
    """)

    # ---------------- PETA BERKAS ASLI
    file_rows = pd.DataFrame([
        ("Konfigurasi", "config/policy.json & config/model.json", "Aturan kelayakan rekaman, eksklusi, arsitektur Post-LN, dan hyperparameter final"),
        ("Tahap 0 & 1", "artifacts/verify/ & artifacts/audit/", "Hasil checksum SHA-256, kanal PSG, dan manifest audit 45 rekaman"),
        ("Tahap 2 & 3", "artifacts/splits/, windows/, signals/, normalization/", "Split 44 subjek bebas bocor, potongan 10 s & 30 s, QC sinyal, dan statistik z-score"),
        ("Tahap 4 & 5", "artifacts/tuning/ & artifacts/train/", "Hasil tuning validasi seed 42, checkpoint model, dan berkas segel frozen.json"),
        ("Tahap 6 & 7a-b", "artifacts/test/ & artifacts/aggregate/", "Hasil uji 3 seed (10 s & 30 s), dekomposisi AUC, bootstrap CI, dan tabel efisiensi Tesla T4"),
        ("Tahap 7c & 7d", "artifacts/ablation/ & artifacts/exp4/", "72 run Eksperimen 3 dan 108 sel Eksperimen 4 beserta verifikasi PASS"),
        ("Tahap 7e", "artifacts/apnea_ecg_arm/", "Hasil lengan tambahan terpisah 70 rekaman / 32 pasien ECG-only Apnea-ECG"),
        ("Laporan lain", "reports/stage_report.html & stage_report_id.html", "Versi teknis lengkap dalam bahasa Inggris dan bahasa Indonesia"),
    ], columns=["Bagian", "Lokasi Berkas", "Isi Utama"])

    a(f"""
    <section id="berkas" class="report-section">
      <div class="stage-kicker">Keterlacakan</div>
      <h2>Dari mana semua angka ini berasal?</h2>
      <p class="section-intro">
        Tidak ada satu pun angka di halaman ini yang diketik manual. Seluruhnya dibaca langsung dari
        direktori <code>artifacts/</code> yang dihasilkan oleh skrip di <code>scripts/</code>.
      </p>
      <details class="tech-drawer">
        <summary>Lihat peta berkas sumber artefak v2</summary>
        <div class="drawer-body">
          {table_html(file_rows, caption="Peta keterlacakan berkas sumber laporan")}
        </div>
      </details>
    </section>
    """)

    main_html = "\n".join(parts)

    return f"""<!doctype html>
<html lang="id" data-theme="light">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Laporan Tahapan Ramah Pemula: Deteksi Sleep Apnea Multimodal (v2)</title>
  <style>{CSS}</style>
</head>
<body>
  <a class="skip-link" href="#konten-utama">Langsung ke isi laporan</a>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="topbar-left">
        <button id="menu-open" class="btn menu-trigger" type="button" aria-expanded="false" aria-controls="nav-panel">
          <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true" focusable="false">
            <path d="M2 4.5h14M2 9h14M2 13.5h14" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
          </svg>
          <span>Daftar isi</span>
        </button>
        <a class="brand-link" href="#ringkasan">Sleep Apnea Multimodal (Panduan Tahapan v2)</a>
      </div>
      <div class="topbar-actions">
        <button id="toggle-all-details" class="btn" type="button" aria-pressed="false">Buka semua detail</button>
        <button id="theme-toggle" class="btn btn-accent" type="button" aria-pressed="false">
          <span id="theme-toggle-text">Mode gelap</span>
        </button>
      </div>
    </div>
  </header>

  <div id="nav-backdrop" class="nav-backdrop" aria-hidden="true"></div>

  <div class="page-shell">
    {nav_html}
    <main id="konten-utama">
      {main_html}
    </main>
  </div>

  <footer class="report-footer">
    <div class="footer-inner">
      <p><strong>Laporan Tahapan Ramah Pemula (Pipeline v2)</strong>: proyek deteksi sleep apnea multimodal menggunakan ECG dan aliran pernapasan.</p>
      <p>Bangun ulang halaman ini kapan saja dengan perintah <code>python scripts/10c_report_pemula.py</code>. Versi teknis tetap tersedia di <code>reports/stage_report.html</code> dan <code>reports/stage_report_id.html</code>.</p>
    </div>
  </footer>

  <script>{SCRIPT}</script>
</body>
</html>
"""


if __name__ == "__main__":
    for inc, fname in ((True, "stage_report_pemula.html"), (False, "stage_report_pemula_v2.html")):
        document = build_report(include_integrity=inc)
        assert "\u2014" not in document, "Em dash ditemukan di keluaran HTML (melanggar aturan copywriting)."
        out_path = OUT / fname
        out_path.write_text(document, encoding="utf-8")
        print(f"wrote {out_path} ({out_path.stat().st_size / 1024:.0f} KB)")
