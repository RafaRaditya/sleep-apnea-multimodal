"""Stage 7f-1: Apnea-ECG signal cache for the optional ECG-only arm.

Apnea-ECG is an ECG-only database: 70 records, one 100 Hz ECG channel, no respiratory channel.
It was excluded from the multimodal experiments for that reason (audit), but the supervisor
approved it as a separate ECG-only arm, so it gets its own cache and its own split rather than
joining the multimodal window manifest.

Why a separate cache: the multimodal pipeline slices ECG from `artifacts/signals/`, whose record
ids come from UCDDB and MIT-BIH PSG. Mixing Apnea-ECG into that directory would make it
indistinguishable from eligible multimodal records and risk it leaking into a combined run.

Preprocessing is identical to Stage 3a so the arm is comparable: band-pass 0.5-40 Hz (order 4,
zero phase), mains notch if present, resample to 100 Hz. No normalization here -- that is fitted
on training windows only, exactly as for the multimodal path.

Labels: per-minute `A` (apnea) / `N` (normal) annotations in the `.apn` file. A minute is
positive when it carries `A`. The label is inherited by windows inside that minute, which is the
same weak-label situation as the PSG epoch labels and is recorded as such.

Derived records are excluded. `RECORDS` lists 86 ids, of which 16 match [abc]NN(r|er); those are
re-annotations or resampled variants of a parent record, not independent subjects. Training on a
parent and testing on its derived record would leak the subject.

Run:
    python scripts/28_apnea_ecg_cache.py
    python scripts/28_apnea_ecg_cache.py --limit 3   # quick check

Outputs:
    artifacts/signals_apnea_ecg/{record}_ecg100.npy
    artifacts/apnea_ecg/records.csv   (per record: duration, annotation coverage, positive rate)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "apnea-ecg" / "DESTINATION"
OUT_SIG = ROOT / "artifacts" / "signals_apnea_ecg"
OUT_META = ROOT / "artifacts" / "apnea_ecg"

POLICY = json.loads((ROOT / "config" / "policy.json").read_text(encoding="utf-8"))
ECG_FS_OUT = POLICY["preprocessing"]["ecg"]["target_fs_hz"]
ECG_BAND = (POLICY["preprocessing"]["ecg"]["bandpass_hz"][0],
            POLICY["preprocessing"]["ecg"]["bandpass_hz"][1])
FILTER_ORDER = POLICY["preprocessing"]["ecg"]["order"]
MINUTE_S = 60
DERIVED = re.compile(r"[abc]\d{2}(r|er)")


def bandpass(x: np.ndarray, fs: float, low: float, high: float) -> np.ndarray:
    sos = signal.butter(FILTER_ORDER, [low, high], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x)


def notch(x: np.ndarray, fs: float, f0: float) -> np.ndarray:
    b, a = signal.iirnotch(f0, 30.0, fs=fs)
    return signal.filtfilt(b, a, x)


def detect_mains(x: np.ndarray, fs: float) -> tuple[float | None, float]:
    """Return (mains_hz, prominence) for the stronger of 50/60 Hz."""
    freqs, psd = signal.welch(x, fs=fs, nperseg=min(len(x), int(fs) * 8))
    band = freqs > 1.0
    floor = np.median(psd[band])
    best, best_ratio = None, 1.0
    for f0 in (50.0, 60.0):
        if f0 >= fs / 2:
            continue
        idx = np.argmin(np.abs(freqs - f0))
        ratio = psd[idx] / floor if floor > 0 else 1.0
        if ratio > best_ratio:
            best, best_ratio = f0, ratio
    return best, float(best_ratio)


def process(rec_id: str) -> tuple[np.ndarray, dict]:
    rec = wfdb.rdrecord(str(SRC / rec_id), physical=True)
    if rec.p_signal.shape[1] != 1:
        raise ValueError(f"{rec_id}: expected 1 channel, got {rec.p_signal.shape[1]}")
    fs_in = float(rec.fs)
    x = rec.p_signal[:, 0].astype(np.float64)
    n_orig = x.size
    if not np.isfinite(x).all():
        bad = int((~np.isfinite(x)).sum())
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        bad = 0

    nyq = fs_in / 2
    low, high = ECG_BAND[0], min(ECG_BAND[1], nyq * 0.95)
    x = bandpass(x, fs_in, low, high)
    mains, ratio = detect_mains(x, fs_in)
    notched = bool(mains and ratio > 10.0)
    if notched:
        x = notch(x, fs_in, mains)

    if abs(fs_in - ECG_FS_OUT) > 1e-9:
        g = np.gcd(int(round(fs_in)), int(round(ECG_FS_OUT)))
        x = signal.resample_poly(x, int(ECG_FS_OUT) // g, int(round(fs_in)) // g)
    x = x.astype(np.float32)

    ann = wfdb.rdann(str(SRC / rec_id), "apn")
    labels = np.full(len(ann.symbol), -1, dtype=np.int8)
    for i, s in enumerate(ann.symbol):
        labels[i] = 1 if s == "A" else (0 if s == "N" else -1)

    meta = {
        "record_id": rec_id, "subject_id": rec_id,
        "fs_in": fs_in, "fs_out": ECG_FS_OUT,
        "samples": int(x.size), "duration_s": round(x.size / ECG_FS_OUT, 1),
        "source_samples": int(n_orig),
        "annotated_minutes": int(len(labels)),
        "annotated_s": int(len(labels) * MINUTE_S),
        "labelled_minutes": int((labels >= 0).sum()),
        "positive_minutes": int((labels == 1).sum()),
        "positive_fraction": round(float((labels == 1).mean()), 4) if len(labels) else None,
        "unannotated_tail_s": round(n_orig / fs_in - len(labels) * MINUTE_S, 1),
        "mains_hz": mains, "mains_ratio": round(ratio, 2), "notched": notched,
        "nonfinite_samples": bad,
        "ecg_std": round(float(np.std(x)), 6),
        "ecg_min": round(float(np.min(x)), 6), "ecg_max": round(float(np.max(x)), 6),
    }
    np.save(OUT_SIG / f"{rec_id}_ecg100.npy", x)
    np.save(OUT_SIG / f"{rec_id}_labels_apn.npy", labels)
    return labels, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="process only the first N records (smoke check)")
    args = ap.parse_args()

    OUT_SIG.mkdir(parents=True, exist_ok=True)
    OUT_META.mkdir(parents=True, exist_ok=True)

    listed = (SRC / "RECORDS").read_text(encoding="utf-8").split()
    derived = [r for r in listed if DERIVED.fullmatch(r)]
    records = [r for r in listed if not DERIVED.fullmatch(r)]
    if args.limit:
        records = records[:args.limit]
    print(f"{len(listed)} ids listed, {len(derived)} derived excluded, "
          f"{len(records)} processed\n", flush=True)

    rows = []
    for rec_id in records:
        labels, meta = process(rec_id)
        rows.append(meta)
        print(f"{rec_id}: {meta['duration_s']:.0f}s, {meta['labelled_minutes']} labelled min, "
              f"pos={meta['positive_fraction']:.3f}, mains={meta['mains_hz']} "
              f"({meta['mains_ratio']})", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_META / "records.csv", index=False)

    # Annotation coverage matters: a record whose labels stop early would otherwise let the
    # window builder score an unlabelled tail as normal.
    df["coverage"] = df.annotated_s / df.duration_s
    short = df[df.coverage < 0.99]
    summary = {
        "stage": "7f-1",
        "records_listed": len(listed),
        "derived_records_excluded": sorted(derived),
        "records_processed": len(df),
        "total_hours": round(float(df.duration_s.sum()) / 3600, 1),
        "labelled_minutes": int(df.labelled_minutes.sum()),
        "positive_minutes": int(df.positive_minutes.sum()),
        "pooled_positive_fraction": round(
            float(df.positive_minutes.sum() / max(df.labelled_minutes.sum(), 1)), 4),
        "records_with_coverage_below_0_99": sorted(short.record_id),
        "preprocessing": {
            "bandpass_hz": list(ECG_BAND), "order": FILTER_ORDER, "zero_phase": True,
            "notch": "50/60 Hz if prominence > 10", "target_fs_hz": ECG_FS_OUT,
        },
        "label_rule": "per-minute A/N annotation; A -> positive. Windows inherit the label of "
                      "the minute they fall in, which is a weak label like the PSG epoch rule.",
        "normalization": "not applied here; training-only statistics at window materialisation",
    }
    (OUT_META / "cache_summary.json").write_text(json.dumps(summary, indent=2),
                                                encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))
    if len(short):
        print(f"\nWARNING: {len(short)} records have annotation coverage < 99%: "
              f"{sorted(short.record_id)[:10]}")


if __name__ == "__main__":
    main()
