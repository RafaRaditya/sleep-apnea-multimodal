"""Siapkan versi web dari laporan hasil pengujian untuk deploy statis.

Mengubah grafik base64 pada reports/hasil_pengujian.html menjadi berkas
gambar terpisah di reports/web/figures/, sehingga halaman utama tetap ringan.

Keluaran: reports/web/index.html + reports/web/figures/*.png
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "hasil_pengujian.html"
FIGURES = ROOT / "reports" / "figures"
OUT = ROOT / "reports" / "web"


def main() -> None:
    document = SOURCE.read_text(encoding="utf-8")
    figure_names = sorted(path.name for path in FIGURES.glob("*.png"))

    counter = {"index": 0}

    def replace(match: re.Match[str]) -> str:
        position = counter["index"]
        if position >= len(figure_names):
            return match.group(0)
        counter["index"] += 1
        return f'src="figures/{figure_names[position]}"'

    web_document, replaced = re.subn(
        r'src="data:image/png;base64,[^"]+"',
        replace,
        document,
    )

    if replaced != len(figure_names):
        raise SystemExit(
            f"Jumlah grafik tidak cocok: {replaced} diganti, "
            f"{len(figure_names)} berkas ditemukan."
        )

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    (OUT / "index.html").write_text(web_document, encoding="utf-8")

    for name in figure_names:
        shutil.copy2(FIGURES / name, OUT / "figures" / name)

    shutil.copy2(ROOT / "reports" / "HASIL_PENGUJIAN.md", OUT / "HASIL_PENGUJIAN.md")

    size_kb = (OUT / "index.html").stat().st_size / 1024
    print(f"Versi web ditulis ke {OUT.relative_to(ROOT)} (index {size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
