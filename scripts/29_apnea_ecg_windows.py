"""Stage 7f-2: subject split and windows for the optional Apnea-ECG ECG-only arm.

Kept separate from the multimodal manifest on purpose. Apnea-ECG has no respiratory channel, so
it cannot enter the multimodal path, and mixing its rows into `artifacts/windows/` would risk it
leaking into a combined run. This script writes `artifacts/windows_apnea_ecg/` instead.

What is mirrored from Stage 2, so the arm is comparable:
  - 70/15/15 subject split, stratified by severity, same three seeds
  - same window durations (10 s and 30 s)
  - overlapping windows in train (stride = half the window), non-overlapping in val/test
  - windows only inside the annotated range
  - only the split's own subjects appear in that split

What necessarily differs, and must be reported with any result:
  - labels are per MINUTE, not per 30 s epoch. A 10 s or 30 s window inherits the label of the
    minute it starts in. This is coarser than the PSG epoch rule and is a weak label.
  - severity is the record's positive-minute fraction, not an AHI. Apnea-ECG ships no AHI.
  - the clinical groups (a/b/c/x) are not balanced across subjects and a full 15% val/test slice
    can land entirely in one group. Group counts per split are printed and stored so this is
    visible rather than discovered later.

Run:
    python scripts/29_apnea_ecg_windows.py

Outputs:
    artifacts/windows_apnea_ecg/windows_{10,30}s.csv
    artifacts/windows_apnea_ecg/split_manifest.csv
    artifacts/windows_apnea_ecg/window_summary.json
"""

from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module  # noqa: E402

POLICY = json.loads((ROOT / "config" / "policy.json").read_text(encoding="utf-8"))
SIG = ROOT / "artifacts" / "signals_apnea_ecg"
META = ROOT / "artifacts" / "apnea_ecg"
OUT = ROOT / "artifacts" / "windows_apnea_ecg"

ECG_FS = POLICY["preprocessing"]["ecg"]["target_fs_hz"]
SEEDS = POLICY["splits"]["seeds"]
MINUTE_S = 60

# Reuse the multimodal subject-level splitter so the 70/15/15 allocation and its integer
# rounding are identical, not a re-implementation that could drift.
split_mod = import_module("02_split_windows")
stratified_split = split_mod.stratified_split
DURATIONS = split_mod.DURATIONS
TRAIN_STRIDE_FRACTION = split_mod.TRAIN_STRIDE_FRACTION


def severity_from_meta(record_meta: pd.DataFrame) -> dict[str, float]:
    """Mean AHI per unique demographic patient from additional-information.txt."""
    if "ahi" in record_meta.columns:
        return record_meta.groupby("subject_id")["ahi"].mean().astype(float).to_dict()
    by_subj: dict[str, list[float]] = collections.defaultdict(list)
    for r in record_meta.itertuples():
        by_subj[r.subject_id].append(float(r.positive_minutes) / max(int(r.labelled_minutes), 1))
    return {s: float(np.mean(v)) for s, v in by_subj.items()}


def build_windows(record_id: str, labels: np.ndarray, duration: int,
                  stride_s: float) -> list[dict]:
    """Windows strictly inside a single annotated minute, inheriting its A/N label."""
    fs = int(round(ECG_FS))
    n_samples = int(len(np.load(SIG / f"{record_id}_ecg100.npy", mmap_mode="r")))
    annotated_end_s = len(labels) * MINUTE_S
    usable_end_s = min(annotated_end_s, n_samples / fs)

    rows = []
    start = 0.0
    while start + duration <= usable_end_s + 1e-9:
        end = start + duration
        m_start = int(start // MINUTE_S)
        m_end = int((end - 1e-9) // MINUTE_S)
        if m_start != m_end or m_start >= len(labels) or labels[m_start] < 0:
            start += stride_s
            continue
        rows.append({"record_id": record_id, "window_start_s": round(start, 1),
                     "window_end_s": round(end, 1),
                     "label": int(labels[m_start]), "minute_index": m_start})
        start += stride_s
    return rows


def main() -> None:
    records_meta = pd.read_csv(META / "records.csv")
    severity = severity_from_meta(records_meta)
    subjects = sorted(records_meta.subject_id.unique())
    rec_to_subj = dict(zip(records_meta.record_id, records_meta.subject_id))
    records = records_meta.record_id.tolist()

    OUT.mkdir(parents=True, exist_ok=True)
    split_rows = []
    assignments: dict[tuple[int, str], str] = {}
    for seed in SEEDS:
        assign = stratified_split(subjects, severity, seed)
        for subj, split in sorted(assign.items()):
            assignments[(seed, subj)] = split
            subj_recs = sorted(records_meta.loc[records_meta.subject_id == subj, "record_id"])
            groups = "".join(sorted({r[0] for r in subj_recs}))
            split_rows.append({"seed": seed, "dataset": "Apnea-ECG", "subject_id": subj,
                               "split": split, "n_records": len(subj_recs),
                               "records": ";".join(subj_recs),
                               "severity": round(severity[subj], 4),
                               "clinical_group": groups})

    split_df = pd.DataFrame(split_rows)
    split_df.to_csv(OUT / "split_manifest.csv", index=False)

    summary = {"stage": "7f-2", "seeds": list(SEEDS), "durations_s": list(DURATIONS),
               "unique_subjects": len(subjects), "total_records": len(records),
               "split": {}, "windows": {}, "notes": {
                   "label_source": "per-minute A/N annotation; window must lie strictly inside "
                                   "one annotated minute and inherits its label",
                   "severity": "mean patient AHI from additional-information.txt",
                   "subject_grouping": "32 unique patients grouped by (sex, age, height, weight)",
                   "separation": "kept out of artifacts/windows/ so the 62 ECG-only records "
                                 "cannot enter a multimodal run"}}

    print("=== clinical group composition per split (seed 42, by record) ===")
    rec_split42 = pd.DataFrame([
        {"split": assignments[(42, rec_to_subj[r])], "clinical_group": r[0]} for r in records
    ])
    g = rec_split42.groupby(["split", "clinical_group"]).size().unstack(fill_value=0)
    print(g.to_string())
    summary["clinical_groups_seed42"] = {k: {kk: int(vv) for kk, vv in v.items()}
                                         for k, v in g.to_dict("index").items()}

    for duration in DURATIONS:
        train_stride = duration * TRAIN_STRIDE_FRACTION
        frames = []
        for seed in SEEDS:
            for rec in records:
                subj = rec_to_subj[rec]
                split = assignments[(seed, subj)]
                labels = np.load(SIG / f"{rec}_labels_apn.npy")
                rows = build_windows(rec, labels, duration,
                                     train_stride if split == "train" else float(duration))
                for r in rows:
                    r.update({"seed": seed, "dataset": "Apnea-ECG",
                              "subject_id": subj, "split": split})
                frames.append(pd.DataFrame(rows))

            df = pd.concat(frames[-len(records):], ignore_index=True)
            per = df.groupby("split").agg(windows=("label", "size"),
                                          subjects=("subject_id", "nunique"),
                                          records=("record_id", "nunique"),
                                          positive=("label", "mean"))
            print(f"\n--- seed {seed}, {duration}s ---")
            print(per.round(4).to_string())
            for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
                overlap = set(df[df.split == a].subject_id) & set(df[df.split == b].subject_id)
                if overlap:
                    raise RuntimeError(f"seed {seed} {duration}s: subjects in {a} and {b}: "
                                       f"{sorted(overlap)}")
            summary["split"][f"seed{seed}_{duration}s"] = {
                k: {"windows": int(v.windows), "subjects": int(v.subjects),
                    "records": int(v.records), "positive_rate": round(float(v.positive), 4)}
                for k, v in per.iterrows()}

        full = pd.concat(frames, ignore_index=True)
        full = full[["seed", "dataset", "split", "record_id", "subject_id",
                     "window_start_s", "window_end_s", "label", "minute_index"]]
        path = OUT / f"windows_{duration}s.csv"
        full.to_csv(path, index=False)
        summary["windows"][f"{duration}s"] = {
            "rows": int(len(full)),
            "positive_rate": round(float(full.label.mean()), 4),
            "subjects": int(full.subject_id.nunique()),
            "records": int(full.record_id.nunique()),
        }
        print(f"\nwrote {path} ({len(full):,} rows)")

    (OUT / "window_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT / 'window_summary.json'}")


if __name__ == "__main__":
    main()
