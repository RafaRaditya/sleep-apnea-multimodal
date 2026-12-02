"""Stage 7f-3: the optional Apnea-ECG ECG-only arm.

Apnea-ECG has no respiratory channel, so it cannot join the multimodal experiments. The
supervisor approved it as a separate ECG-only arm, and this script runs it under its own split
from `artifacts/windows_apnea_ecg/`.

Which model: `ecg_only` is the arm's own model. `proposed` and `simple_fusion` need a respiratory
input, so running them here would require inventing one. They are refused rather than silently
fed a duplicate ECG channel, which would produce a number that looks comparable to the
multimodal tables but is not.

Normalisation: fitted on THIS dataset's training windows only, per seed and duration, then stored
in `artifacts/windows_apnea_ecg/norm_stats.json`. Reusing the multimodal statistics would be
wrong for two reasons -- different cohort, and the manuscript rule is training-only statistics.
Apnea-ECG records are also single-channel 100 Hz, so the ECG amplitude distribution is its own.

Protocol carried over unchanged: early stopping and threshold selection on validation only, test
read once per seed with that frozen threshold, six metrics plus per-subject detail.

Run:
    # smoke
    python scripts/30_run_apnea_ecg_arm.py --seeds 42 --duration 30 --max-epochs 1 --train-cap 400

    # full
    python scripts/30_run_apnea_ecg_arm.py --device cuda --workers 2

Outputs (artifacts/apnea_ecg_arm/seed<list>_<duration>s/):
    apnea_ecg_runs.csv, apnea_ecg_per_seed.csv, apnea_ecg_summary.csv, run.json,
    runs/<model>_seed<seed>/...
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build, n_params  # noqa: E402

train_mod = import_module("15_train")
dataset_mod = import_module("08_dataset")

ROOT = Path(__file__).resolve().parents[1]
WIN = ROOT / "artifacts" / "windows_apnea_ecg"
SIG = ROOT / "artifacts" / "signals_apnea_ecg"
NORM_PATH = WIN / "norm_stats.json"
ECG_FS = dataset_mod.ECG_FS

# The arm is ECG-only by definition. Anything needing a respiratory branch is refused.
ALLOWED = ("ecg_only",)
REFUSED = {"proposed": "requires a respiratory branch; Apnea-ECG has no respiratory channel",
           "simple_fusion": "requires two branches; would need a fabricated second input",
           "resp_only": "Apnea-ECG has no respiratory channel"}
METRIC_KEYS = ("accuracy", "sensitivity", "specificity", "precision", "f1", "roc_auc")


class ApneaEcgDataset(dataset_mod.WindowDataset):
    """Windows from the Apnea-ECG cache.

    WindowDataset looks in artifacts/signals/, which holds the multimodal records only. Pointing
    _signal at this arm's cache keeps the slicing, clipping, and label handling identical to the
    multimodal path instead of duplicating it.
    """

    def _signal(self, record_id: str, dataset: str, modality: str) -> np.ndarray:
        # WindowDataset.__getitem__ always asks for both modalities. `ecg_only` never reads the
        # respiratory tensor, so a zero array of the correct length keeps the shared slicing
        # code intact without pretending a respiratory channel exists. It is a placeholder for
        # an unused slot, not data: nothing is resampled, filtered, or measured from it.
        if modality != "ecg":
            return np.zeros(int(round(self.duration * dataset_mod.RESP_FS)),
                            dtype=np.float32)
        key = (record_id, modality)
        arr = self._cache.get(key)
        if arr is None:
            arr = np.load(SIG / f"{record_id}_ecg100.npy")
            self._cache[key] = arr
            self._order.append(key)
            if len(self._order) > self.cache_size:
                self._cache.pop(self._order.pop(0), None)
        return arr


def fit_norm(train_rows: pd.DataFrame, duration: int) -> dict:
    """Training-only per-dataset z-score statistics for this arm."""
    values = []
    width = int(round(duration * ECG_FS))
    for rec, grp in train_rows.groupby("record_id"):
        x = np.load(SIG / f"{rec}_ecg100.npy").astype(np.float64)
        starts = grp.window_start_s.to_numpy()
        idx = (starts[:, None] * ECG_FS).astype(np.int64) + np.arange(width)[None, :]
        idx = idx[idx.max(axis=1) < len(x)]
        values.append(x[idx])
    allv = np.concatenate([v.ravel() for v in values])
    # The shared WindowDataset normalises both modalities, so a `resp` entry has to exist. It is
    # an identity transform for the zero placeholder: mean 0, std 1. Nothing reads the result.
    return {"Apnea-ECG": {"ecg": {"mean": round(float(allv.mean()), 6),
                                 "std": round(float(allv.std()), 6),
                                 "n_values": int(allv.size)},
                          "resp": {"mean": 0.0, "std": 1.0, "n_values": 0,
                                   "note": "placeholder; this dataset has no respiratory "
                                           "channel and ecg_only never reads this input"}}}


def load_norm(seed: int, duration: int) -> dict:
    raw = json.loads(NORM_PATH.read_text(encoding="utf-8"))
    return raw[str(seed)][f"{duration}s"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="ecg_only")
    ap.add_argument("--seeds", default="42,1337,2024")
    ap.add_argument("--duration", type=int, default=30)
    ap.add_argument("--max-epochs", type=int, default=train_mod.TRAIN_CFG.get("max_epochs", 12))
    ap.add_argument("--patience", type=int, default=train_mod.TRAIN_CFG.get("patience", 3))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--train-cap", type=int, default=None,
                    help="smoke testing only: cap training windows")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m in REFUSED:
            raise SystemExit(f"{m}: {REFUSED[m]}. Use --models {','.join(ALLOWED)}.")
        if m not in ALLOWED:
            raise SystemExit(f"unknown model {m}; this arm supports {ALLOWED}")

    manifest = pd.read_csv(WIN / f"windows_{args.duration}s.csv", low_memory=False)
    device = train_mod.pick_device(args.device)
    out_dir = (Path(args.out) if args.out
               else ROOT / "artifacts" / "apnea_ecg_arm"
               / f"seed{'-'.join(str(s) for s in seeds)}_{args.duration}s").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Apnea-ECG ECG-only arm -> {out_dir}", flush=True)
    print(f"device={device} workers={args.workers} seeds={seeds} models={models} "
          f"duration={args.duration}s\n", flush=True)

    # Norm statistics are rebuilt for exactly the seeds asked for, from training rows only.
    # Written into the run directory as well, because a shared location under
    # artifacts/windows_apnea_ecg/ is not downloaded with the results: the provenance of the
    # transform that produced these numbers has to travel with them.
    norm_run = {}
    norm_shared = json.loads(NORM_PATH.read_text(encoding="utf-8")) if NORM_PATH.exists() else {}
    for seed in seeds:
        train_rows = manifest[(manifest.seed == seed) & (manifest.split == "train")]
        fitted = fit_norm(train_rows, args.duration)
        norm_run[str(seed)] = {f"{args.duration}s": fitted}
        norm_shared.setdefault(str(seed), {})[f"{args.duration}s"] = fitted
        st = fitted["Apnea-ECG"]["ecg"]
        print(f"seed {seed} norm: mean={st['mean']:.4f} std={st['std']:.4f} "
              f"from {st['n_values']:,} training samples", flush=True)
    NORM_PATH.write_text(json.dumps(norm_shared, indent=2), encoding="utf-8")
    (out_dir / "norm_stats.json").write_text(json.dumps(norm_run, indent=2), encoding="utf-8")

    rows = []
    for seed in seeds:
        train_mod.TRAIN_CFG["seed"] = seed
        train_mod.TRAIN_CFG["duration_s"] = args.duration
        norm = load_norm(seed, args.duration)

        val_rows = manifest[(manifest.seed == seed)
                            & (manifest.split == "val")].reset_index(drop=True)
        val_ds = ApneaEcgDataset(val_rows, norm, args.duration, cache_size=64)
        val_loader = DataLoader(val_ds, batch_size=train_mod.TRAIN_CFG["batch_size"],
                                shuffle=False, num_workers=args.workers, drop_last=False,
                                pin_memory=(device.type == "cuda"),
                                persistent_workers=args.workers > 0)

        for model_name in models:
            t0 = time.perf_counter()
            run_dir = out_dir / "runs" / f"{model_name}_seed{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            print(f"[seed {seed}] {model_name} ...", flush=True)

            result = train_mod.train_one(
                model_name, manifest, norm, args.duration, val_loader, val_rows, run_dir,
                args.max_epochs, args.patience, args.train_cap,
                device=device, num_workers=args.workers,
                train_ds_factory=lambda r: ApneaEcgDataset(r, norm, args.duration,
                                                           cache_size=64))
            if result.get("stopped_after"):
                continue

            row = {"model": model_name, "seed": seed, "duration_s": args.duration,
                   "params": result["params"], "best_epoch": result["best_epoch"],
                   "epochs_run": result["epochs_run"], "threshold": result["threshold"],
                   "train_windows": result["train_windows"],
                   "train_subjects": result["train_subjects"],
                   "val_subjects": result["val_subjects"]}
            for k in METRIC_KEYS:
                row[f"val_{k}"] = result["val_overall"][k]

            # Test read once, with the threshold frozen on validation.
            test_rows = manifest[(manifest.seed == seed)
                                 & (manifest.split == "test")].reset_index(drop=True)
            test_ds = ApneaEcgDataset(test_rows, norm, args.duration, cache_size=64)
            test_loader = DataLoader(test_ds, batch_size=train_mod.TRAIN_CFG["batch_size"],
                                     shuffle=False, num_workers=args.workers,
                                     drop_last=False, pin_memory=(device.type == "cuda"),
                                     persistent_workers=args.workers > 0)
            ckpt = torch.load(train_mod.resolve_recorded(result["checkpoint"]),
                              map_location=device, weights_only=False)
            net = build(model_name, args.duration).to(device)
            net.load_state_dict(ckpt["state_dict"])
            score, y, sec = train_mod.score_batches(net, test_loader, device)
            if not np.array_equal(y, test_rows.label.to_numpy()):
                raise RuntimeError(f"[seed {seed}] label order mismatch on test")
            m = train_mod.metrics_from_scores(y, score, result["threshold"])
            for k in METRIC_KEYS:
                row[f"test_{k}"] = m[k]
            row["test_subjects"] = int(test_rows.subject_id.nunique())
            row["test_windows"] = int(len(y))
            row["test_positive_rate"] = round(float(y.mean()), 4)
            row["inference_ms_per_window"] = round(sec * 1000, 3)
            row["wall_minutes"] = round((time.perf_counter() - t0) / 60, 2)

            pred = pd.DataFrame({"subject_id": test_rows.subject_id.to_numpy(),
                                 "label": y, "score": score,
                                 "pred": (score >= result["threshold"]).astype(int)})
            pred.to_csv(run_dir / f"test_predictions_{model_name}.csv", index=False)

            # Per-subject AUC, because a 10-subject test split can be carried by one record.
            per_sub = []
            for sub, grp in pred.groupby("subject_id"):
                sm = train_mod.metrics_from_scores(grp.label.to_numpy(),
                                                   grp.score.to_numpy(), result["threshold"])
                per_sub.append({"subject_id": sub, "windows": len(grp),
                                "positive_rate": round(float(grp.label.mean()), 4),
                                "roc_auc": sm["roc_auc"], "f1": sm["f1"]})
            pd.DataFrame(per_sub).to_csv(run_dir / f"test_by_subject_{model_name}.csv",
                                        index=False)

            rows.append(row)
            pd.DataFrame(rows).to_csv(out_dir / "apnea_ecg_runs.csv", index=False)
            print(f"[seed {seed}] {model_name} val_auc={row['val_roc_auc']:.4f} "
                  f"test_auc={row['test_roc_auc']:.4f} ({row['wall_minutes']:.1f} min)",
                  flush=True)

    if not rows:
        raise SystemExit("no completed runs")

    df = pd.DataFrame(rows)
    cols = [c for c in df.columns if c.startswith(("val_", "test_"))]
    agg = df.groupby("model")[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    for c in cols:
        if f"{c}_mean" in agg:
            agg[c] = agg[f"{c}_mean"].round(4)
            agg[f"{c}_sd"] = agg[f"{c}_std"].round(4)
            agg = agg.drop(columns=[f"{c}_mean", f"{c}_std"])
    agg.to_csv(out_dir / "apnea_ecg_summary.csv", index=False)
    df.to_csv(out_dir / "apnea_ecg_per_seed.csv", index=False)

    (out_dir / "run.json").write_text(json.dumps({
        "stage": "7f-3",
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seeds": seeds, "models": models, "duration_s": args.duration,
        "device": str(device), "workers": args.workers, "train_cap": args.train_cap,
        "dataset": "Apnea-ECG",
        "why_separate": "Full 70-record ECG-only arm (32 unique patients); the 62 records "
                        "without companion *r airflow cannot enter the multimodal path.",
        "label_rule": "per-minute A/N annotation; windows lie strictly inside a single "
                      "annotated minute and inherit its label.",
        "severity": "mean patient AHI from additional-information.txt across 32 unique patients",
        "normalisation": "fitted on this dataset's training windows only, per seed and "
                         "duration (artifacts/windows_apnea_ecg/norm_stats.json)",
        "models_allowed": list(ALLOWED),
        "models_refused": REFUSED,
        "comparability": "supplementary ECG-only benchmark; not directly comparable to the "
                         "44-subject multimodal cohort",
    }, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\n=== Apnea-ECG ECG-only arm, mean +/- SD across seeds ===")
    keep = ["model", "val_roc_auc", "val_roc_auc_sd", "test_roc_auc", "test_roc_auc_sd",
            "test_f1", "test_f1_sd"]
    print(agg[[c for c in keep if c in agg]].to_string(index=False))
    print(f"\nwrote -> {train_mod.rel_or_abs(out_dir)}")


if __name__ == "__main__":
    main()
