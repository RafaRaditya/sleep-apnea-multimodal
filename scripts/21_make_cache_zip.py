"""Stage 7c: bundle the files Colab needs into one zip.

The raw PhysioNet datasets are not included: the signal cache is already filtered and
resampled, so Colab never needs pyedflib or wfdb.

Run:
    python scripts/21_make_cache_zip.py
    python scripts/21_make_cache_zip.py --out D:\\research_cache.zip

Output: research_cache.zip at the repo root (about 200 MB compressed).
Upload it to Google Drive as MyDrive/research/research_cache.zip.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"

INCLUDE_DIRS = [
    ("scripts", "scripts", "*.py"),
    ("config", "config", "*.json"),
    ("artifacts/verify", "artifacts/verify", "*.json"),
    ("artifacts/verify", "artifacts/verify", "*.csv"),
    ("artifacts/audit", "artifacts/audit", "*.csv"),
    ("artifacts/audit", "artifacts/audit", "*.json"),
    ("artifacts/splits", "artifacts/splits", "*.csv"),
    ("artifacts/signals", "artifacts/signals", "*.npy"),
    ("artifacts/signals", "artifacts/signals", "*.csv"),
    ("artifacts/signals", "artifacts/signals", "*.json"),
    ("artifacts/windows", "artifacts/windows", "*.csv"),
    ("artifacts/windows", "artifacts/windows", "*.json"),
    ("artifacts/normalization", "artifacts/normalization", "*.json"),
]

# Unfiltered cache is included automatically for Experiment 3 (`no_filter`).
# Apnea-ECG ECG-only arm caches and manifests are kept separate from multimodal directories.
OPTIONAL_DIRS = [
    ("artifacts/signals_unfiltered", "artifacts/signals_unfiltered", "*.npy"),
    ("artifacts/signals_unfiltered", "artifacts/signals_unfiltered", "*.csv"),
    ("artifacts/signals_unfiltered", "artifacts/signals_unfiltered", "*.json"),
    ("artifacts/signals_apnea_ecg", "artifacts/signals_apnea_ecg", "*.npy"),
    ("artifacts/apnea_ecg", "artifacts/apnea_ecg", "*.csv"),
    ("artifacts/apnea_ecg", "artifacts/apnea_ecg", "*.json"),
    ("artifacts/windows_apnea_ecg", "artifacts/windows_apnea_ecg", "*.csv"),
    ("artifacts/windows_apnea_ecg", "artifacts/windows_apnea_ecg", "*.json"),
]

SKIP_PARTS = {"__pycache__"}


def collect(scripts_only: bool = False,
            apnea_only: bool = False) -> list[tuple[Path, str]]:
    dirs = INCLUDE_DIRS[:2] if (scripts_only or apnea_only) else INCLUDE_DIRS
    optional = [] if scripts_only else OPTIONAL_DIRS
    items: list[tuple[Path, str]] = []
    seen: set[str] = set()
    for src_rel, arc_root, pattern in dirs:
        src = ROOT / src_rel
        if not src.exists():
            raise SystemExit(f"missing directory: {src}")
        for path in sorted(src.glob(pattern)):
            if SKIP_PARTS & set(path.parts):
                continue
            arc = f"{arc_root}/{path.name}"
            if arc not in seen:
                items.append((path, arc))
                seen.add(arc)
    for src_rel, arc_root, pattern in optional:
        if apnea_only and "apnea_ecg" not in src_rel:
            continue
        src = ROOT / src_rel
        if not src.exists():
            print(f"note: {src_rel} absent, skipping (only needed for optional arms)")
            continue
        for path in sorted(src.glob(pattern)):
            if SKIP_PARTS & set(path.parts):
                continue
            arc = f"{arc_root}/{path.name}"
            if arc not in seen:
                items.append((path, arc))
                seen.add(arc)
    if apnea_only and (ROOT / "artifacts" / "apnea_ecg" / "records.csv").exists():
        import csv
        with (ROOT / "artifacts" / "apnea_ecg" / "records.csv").open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                rel = row["ecg_path"].replace("\\", "/")
                p = ROOT / rel
                if p.exists() and rel not in seen:
                    items.append((p, rel))
                    seen.add(rel)
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "research_cache.zip"))
    ap.add_argument("--scripts-only", action="store_true",
                    help="bundle just scripts/ and config/ (about 150 KB) so a code-only "
                         "change does not require re-uploading the 1.5 GB cache")
    ap.add_argument("--apnea-only", action="store_true",
                    help="bundle only the Apnea-ECG arm's cache plus scripts and config "
                         "(about 800 MB). Use this instead of the full zip when you only need "
                         "the optional ECG-only arm")
    args = ap.parse_args()

    items = collect(scripts_only=args.scripts_only, apnea_only=args.apnea_only)
    total = sum(p.stat().st_size for p, _ in items)
    print(f"{len(items)} files, {total / 1e6:.1f} MB uncompressed")

    manifest = []
    out = Path(args.out)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path, arcname in items:
            z.write(path, arcname)
            manifest.append({"arcname": arcname, "bytes": path.stat().st_size})

    size = out.stat().st_size / 1e6
    print(f"wrote {out} ({size:.1f} MB compressed)")

    (out.with_suffix(".manifest.json")).write_text(json.dumps({
        "created_from": str(ROOT),
        "file_count": len(items),
        "uncompressed_mb": round(total / 1e6, 1),
        "compressed_mb": round(size, 1),
        "files": manifest,
        "excluded": "raw datasets (apnea-ecg, slpdb, ucddb, dataset-rm), checkpoints, "
                    "train/test outputs",
    }, indent=2), encoding="utf-8")
    print(f"wrote {out.with_suffix('.manifest.json')}")
    if args.scripts_only:
        print("\nNext: upload this to MyDrive/research/research_scripts.zip and run the "
              "'refresh code only' cell in the Colab notebook. The signal caches are unchanged, "
              "so they do not need re-uploading.")
    elif args.apnea_only:
        print("\nNext: upload this as MyDrive/research/research_cache_apnea.zip and point the "
              "Apnea-ECG notebook's ZIP constant at it. Use it instead of the full 1.5 GB zip "
              "when you only need the optional ECG-only arm.")
    else:
        print("\nNext: upload the zip to Google Drive at MyDrive/research/research_cache.zip, "
              "then open the Colab notebook you need. This bundle carries every cache, so it is "
              "about 1.5 GB; --apnea-only gives a 736 MB bundle for just the ECG-only arm.")


if __name__ == "__main__":
    main()
