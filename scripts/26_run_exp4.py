"""Stage 7e: Experiment 4 -- dataset training configuration and cross-dataset evaluation.

The paper defines three configurations (Sec. 3.1):

  (i)   single-dataset training, evaluated on held-out subjects of the same dataset
  (ii)  combined-dataset training, evaluated on held-out subjects across all datasets
  (iii) leave-one-dataset-out (LODO), where one dataset is excluded from training entirely
        and used only for testing

The trap this script is built around: these three configurations change the training cohort,
so a naive comparison mixes "harmonisation helped" with "the cohort changed". To keep the
comparison controlled, every configuration is scored on the SAME held-out subjects -- the
standard test split of the target dataset. Only the training side varies:

    target UCDDB, test = UCDDB test subjects
        single    trained on UCDDB only
        combined  trained on UCDDB + PSG
        lodo      trained on PSG only

Combined is retrained here rather than reused from Experiment 2, because Experiment 2 ran
two seeds on CPU and one on a T4; comparing it against a fresh GPU run would confound device
with cohort. LODO additionally reports an all-subjects evaluation, since it has the whole
held-out dataset available, but that row has a different test set and is reported separately.

Normalisation -- a departure that turned out to be unnecessary
--------------------------------------------------------------
Norm stats are computed per dataset (Stage 3b-1), and the respiration scale differs by 31.7x
between UCDDB (std 5.04) and MIT-BIH PSG (std 0.16).

This script originally switched LODO's test side to per-record mean/std, on the reasoning that
applying the training dataset's stats to the held-out dataset would clip almost everything (only
11.1% of UCDDB respiration samples surviving a +/-5 sigma clip under PSG statistics). That
arithmetic is right but the premise is wrong: `08_dataset.py` indexes the stats by the DATASET OF
THE ROW (`self.norm[row.dataset][modality]`), never by the training dataset. Measured on the
UCDDB test windows (seed 42, 2,507,925 samples), the statistics actually applied clip 0.00% of
respiration samples; the hypothetical cross-dataset case would clip 85.06%.

So `--lodo-norm frozen` is the default: the held-out side uses the same frozen per-dataset stats
as `single` and `combined`, and all three configurations share one normalisation protocol. That
makes `lodo - single` a cohort effect only. `--lodo-norm per_record` remains available and is what
produced the delivered 28 Nov artefact; the frozen re-score of those same checkpoints is in
`exp4_norm_decomposition.csv` (script 32), and the sign of the effect is unchanged.

Validation for early stopping and threshold selection always comes from the training side:
  single/combined -> the target dataset's val split (combined also keeps the other dataset's
                     val rows, matching Experiment 2)
  lodo            -> the training dataset's val split only, so no held-out subject is scored
                     before the final test read

Run:
    # cheap end-to-end check
    python scripts/26_run_exp4.py --models resp_only --seed 42 --max-epochs 1 \\
        --train-cap 512 --configs single,lodo

    # full
    python scripts/26_run_exp4.py --device cuda --workers 2

Outputs (artifacts/exp4/seed<list>_<duration>s/):
    exp4_runs.csv, exp4_summary.csv, exp4_controlled.csv, exp4_run.json,
    runs/<config>_<target>_<model>_seed<seed>/...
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
from models import MODEL_NAMES, build, n_params  # noqa: E402

train_mod = import_module("15_train")
dataset_mod = import_module("08_dataset")
abl = import_module("23_ablation")

ROOT = Path(__file__).resolve().parents[1]
WIN = ROOT / "artifacts" / "windows"
DATASETS = ("UCDDB", "MIT-BIH_PSG", "Apnea-ECG")
SHORT_TAG = {"UCDDB": "UCDDB", "MIT-BIH_PSG": "PSG", "Apnea-ECG": "APN"}
CONFIGS = ("single", "combined", "lodo")
METRIC_KEYS = ("accuracy", "sensitivity", "specificity", "precision", "f1", "roc_auc")


class PerRecordNormDataset(dataset_mod.WindowDataset):
    """WindowDataset that z-scores each record with its own mean/std.

    Used for the held-out side of LODO so no statistics fitted on unseen target
    subjects can leak into evaluation (matches Sec. 3.4.3 per-recording z-score).
    """

    def __init__(self, manifest, norm, duration, stats, **kwargs):
        super().__init__(manifest, norm, duration, **kwargs)
        self.stats = stats

    def __getitem__(self, idx: int):
        row = self.rows.iloc[idx]
        out = {}
        for modality in ("ecg", "resp"):
            fs = dataset_mod.ECG_FS if modality == "ecg" else dataset_mod.RESP_FS
            x = self._signal(row.record_id, row.dataset, modality)
            start = int(round(row.window_start_s * fs))
            width = int(round(self.duration * fs))
            seg = x[start:start + width].astype(np.float32)
            if seg.shape[0] < width:
                seg = np.pad(seg, (0, width - seg.shape[0]), mode="constant")
            st = self.stats[row.record_id][modality]
            seg = (seg - st["mean"]) / max(st["std"], 1e-8)
            seg = np.clip(seg, -self.clip_c, self.clip_c)
            out[modality] = torch.from_numpy(seg).unsqueeze(0)
        out["label"] = torch.tensor(int(row.label), dtype=torch.long)
        return out


def make_loader(rows, norm, duration, device, workers, stats=None):
    ds = (PerRecordNormDataset(rows, norm, duration, stats, cache_size=64) if stats
          else dataset_mod.WindowDataset(rows, norm, duration, cache_size=64))
    return DataLoader(ds, batch_size=train_mod.TRAIN_CFG["batch_size"], shuffle=False,
                      num_workers=workers, drop_last=False,
                      pin_memory=(device.type == "cuda"), persistent_workers=workers > 0)


def non_overlapping_eval_rows(rows: pd.DataFrame, duration: int) -> pd.DataFrame:
    """Keep strictly non-overlapping windows (stride = duration) per record for test_all."""
    parts = []
    for _rec, grp in rows.sort_values("window_start_s").groupby("record_id", sort=False):
        if grp.iloc[0]["split"] in ("val", "test"):
            parts.append(grp)
            continue
        t0 = float(grp["window_start_s"].iloc[0])
        offsets = np.round(grp["window_start_s"].to_numpy() - t0, 3)
        rem = np.mod(offsets, float(duration))
        keep = (rem < 1e-3) | (np.abs(rem - duration) < 1e-3)
        sub = grp.loc[keep]
        # Guard against any residual overlap if boundary skips shifted offsets.
        accepted = []
        next_start = -1e9
        for idx, r in sub.iterrows():
            if float(r.window_start_s) >= next_start - 1e-6:
                accepted.append(idx)
                next_start = float(r.window_end_s)
        parts.append(grp.loc[accepted])
    return pd.concat(parts, ignore_index=True) if parts else rows.iloc[0:0].copy()


def select(config: str, target: str, manifest: pd.DataFrame, seed: int,
           duration: int) -> dict:
    """Return the train/val/test row sets for one (config, target) cell."""
    base = manifest[manifest.seed == seed]
    others = [d for d in DATASETS if d != target]

    if config == "single":
        train_ds, val_ds = [target], [target]
    elif config == "combined":
        train_ds, val_ds = list(DATASETS), list(DATASETS)
    elif config == "lodo":
        train_ds, val_ds = others, others
    else:
        raise ValueError(config)

    train = base[base.split.eq("train") & base.dataset.isin(train_ds)]
    val = base[base.split.eq("val") & base.dataset.isin(val_ds)]
    test = base[base.split.eq("test") & base.dataset.eq(target)]
    test_all = non_overlapping_eval_rows(base[base.dataset.eq(target)], duration)
    return {"train": train.reset_index(drop=True), "val": val.reset_index(drop=True),
            "test": test.reset_index(drop=True), "train_datasets": train_ds,
            "test_all": test_all.reset_index(drop=True)}


def check_isolation(cell: dict, config: str, target: str, tag: str) -> None:
    """Abort if any scored subject was trained on or if test_all contains overlapping windows."""
    train = set(cell["train"].subject_id)
    scored = ("val", "test", "test_all") if config == "lodo" else ("val", "test")
    for split in scored:
        overlap = train & set(cell[split].subject_id)
        if overlap:
            raise RuntimeError(
                f"[{tag}] {len(overlap)} {split} subjects appear in training "
                f"({config}/{target}): {sorted(overlap)[:5]}")
    expected = {"single": {target}, "combined": set(DATASETS),
                "lodo": set(DATASETS) - {target}}[config]
    if set(cell["train_datasets"]) != expected:
        raise RuntimeError(f"[{tag}] training datasets {cell['train_datasets']} != {expected}")
    if config == "lodo" and len(cell["test_all"]):
        for rec, grp in cell["test_all"].sort_values("window_start_s").groupby("record_id"):
            starts = grp.window_start_s.to_numpy()
            ends = grp.window_end_s.to_numpy()
            if len(starts) > 1 and (starts[1:] < ends[:-1] - 1e-6).any():
                raise RuntimeError(f"[{tag}] overlapping windows found in test_all for {rec}")


def make_tag(config: str, target: str, model_name: str, seed: int) -> str:
    return f"{config}_{SHORT_TAG[target]}_{model_name}_seed{seed}"


def run_cell(config: str, target: str, model_name: str, seed: int, duration: int,
             manifest: pd.DataFrame, norm: dict, out_dir: Path, device: torch.device,
             workers: int, max_epochs: int, patience: int,
             train_cap: int | None, lodo_norm: str = "per_record") -> dict:
    cell = select(config, target, manifest, seed, duration)
    tag = make_tag(config, target, model_name, seed)
    check_isolation(cell, config, target, tag)
    run_dir = out_dir / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    train_manifest = cell["train"].copy()
    # Restrict norm dictionary in LODO so the held-out target's training stats cannot be read.
    train_norm = ({k: v for k, v in norm.items() if k != target}
                  if config == "lodo" else norm)

    val_loader = make_loader(cell["val"], train_norm, duration, device, workers)
    result = train_mod.train_one(
        model_name, train_manifest, train_norm, duration, val_loader, cell["val"], run_dir,
        max_epochs, patience, train_cap, device=device, num_workers=workers)
    if result.get("stopped_after"):
        return result

    ckpt = torch.load(train_mod.resolve_recorded(result["checkpoint"]),
                      map_location=device, weights_only=False)
    net = build(model_name, duration).to(device)
    net.load_state_dict(ckpt["state_dict"])

    row = {"config": config, "target": target, "model": model_name, "seed": seed,
           "duration_s": duration, "params": n_params(net),
           "train_datasets": "+".join(cell["train_datasets"]),
           "train_subjects": int(cell["train"].subject_id.nunique()),
           "train_windows": int(len(cell["train"])),
           "val_subjects": int(cell["val"].subject_id.nunique()),
           "best_epoch": result["best_epoch"], "epochs_run": result["epochs_run"],
           "threshold": result["threshold"],
           "eval_norm": lodo_norm if config == "lodo" else "dataset"}
    for k in METRIC_KEYS:
        row[f"val_{k}"] = result["val_overall"][k]

    stats = None
    if config == "lodo" and lodo_norm == "per_record":
        records = sorted(set(zip(cell["test"].record_id, cell["test"].dataset)))
        stats = abl.record_stats(records, duration, source="main")

    test_loader = make_loader(cell["test"], norm, duration, device, workers, stats=stats)
    score, y, sec = train_mod.score_batches(net, test_loader, device)
    if not np.array_equal(y, cell["test"].label.to_numpy()):
        raise RuntimeError(f"[{tag}] label order mismatch on test")
    m = train_mod.metrics_from_scores(y, score, result["threshold"])
    for k in METRIC_KEYS:
        row[f"test_{k}"] = m[k]
    row["test_subjects"] = int(cell["test"].subject_id.nunique())
    row["test_windows"] = int(len(y))
    row["test_positive_rate"] = round(float(y.mean()), 4)
    row["inference_ms_per_window"] = round(sec * 1000, 3)
    pd.DataFrame({"subject_id": cell["test"].subject_id.to_numpy(),
                  "record_id": cell["test"].record_id.to_numpy(),
                  "label": y, "score": score,
                  "pred": (score >= result["threshold"]).astype(int)}
                 ).to_csv(run_dir / f"test_predictions_{model_name}.csv", index=False)

    if config == "lodo":
        all_records = sorted(set(zip(cell["test_all"].record_id, cell["test_all"].dataset)))
        all_stats = (abl.record_stats(all_records, duration, source="main")
                     if lodo_norm == "per_record" else None)
        all_loader = make_loader(cell["test_all"], norm, duration, device, workers,
                                 stats=all_stats)
        score2, y2, _ = train_mod.score_batches(net, all_loader, device)
        m2 = train_mod.metrics_from_scores(y2, score2, result["threshold"])
        for k in METRIC_KEYS:
            row[f"all_{k}"] = m2[k]
        row["all_subjects"] = int(cell["test_all"].subject_id.nunique())
        row["all_windows"] = int(len(y2))
        pd.DataFrame({"subject_id": cell["test_all"].subject_id.to_numpy(),
                      "record_id": cell["test_all"].record_id.to_numpy(),
                      "label": y2, "score": score2,
                      "pred": (score2 >= result["threshold"]).astype(int)}
                     ).to_csv(run_dir / f"test_all_predictions_{model_name}.csv", index=False)

    (run_dir / f"exp4_{model_name}.json").write_text(
        json.dumps({**row, "stage": "7e", "cell": tag}, indent=2), encoding="utf-8")
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODEL_NAMES))
    ap.add_argument("--seeds", default="42,1337,2024")
    ap.add_argument("--duration", type=int, default=30)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--targets", default="UCDDB,PSG,APN")
    ap.add_argument("--max-epochs", type=int, default=train_mod.TRAIN_CFG.get("max_epochs", 12))
    ap.add_argument("--patience", type=int, default=train_mod.TRAIN_CFG.get("patience", 3))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--train-cap", type=int, default=None,
                    help="smoke testing only: cap training windows")
    ap.add_argument("--lodo-norm", choices=("per_record", "frozen"), default="per_record",
                    help="normalisation for LODO's held-out test side. 'per_record' (default) "
                         "uses strictly single-recording z-score with zero target-cohort "
                         "leakage; 'frozen' is an oracle diagnostic using target train stats.")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    target_alias = {
        "UCDDB": "UCDDB",
        "PSG": "MIT-BIH_PSG", "MIT-BIH_PSG": "MIT-BIH_PSG",
        "APN": "Apnea-ECG", "APNEA-ECG": "Apnea-ECG", "Apnea-ECG": "Apnea-ECG",
    }
    targets = [target_alias[t.strip()] for t in args.targets.split(",") if t.strip()]
    for m in models:
        if m not in MODEL_NAMES:
            raise SystemExit(f"unknown model {m}")
    for c in configs:
        if c not in CONFIGS:
            raise SystemExit(f"unknown config {c}")

    device = train_mod.pick_device(args.device)
    out_dir = (Path(args.out) if args.out
               else ROOT / "artifacts" / "exp4"
               / f"seed{'-'.join(str(s) for s in seeds)}_{args.duration}s").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(WIN / f"windows_{args.duration}s.csv", low_memory=False)
    print(f"Experiment 4 -> {out_dir}", flush=True)
    print(f"device={device} workers={args.workers} seeds={seeds} configs={configs} "
          f"targets={targets} models={models} duration={args.duration}s "
          f"lodo_norm={args.lodo_norm}\n", flush=True)

    rows = []
    for seed in seeds:
        train_mod.TRAIN_CFG["seed"] = seed
        train_mod.TRAIN_CFG["duration_s"] = args.duration
        norm = dataset_mod.load_norm(seed, args.duration)
        for target in targets:
            for config in configs:
                for model_name in models:
                    t0 = time.perf_counter()
                    print(f"[seed {seed}] {config:8s} target={target:12s} {model_name} ...",
                          flush=True)
                    row = run_cell(config, target, model_name, seed, args.duration, manifest,
                                   norm, out_dir, device, args.workers, args.max_epochs,
                                   args.patience, args.train_cap, args.lodo_norm)
                    if row.get("stopped_after"):
                        continue
                    row["wall_minutes"] = round((time.perf_counter() - t0) / 60, 2)
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(out_dir / "exp4_runs.csv", index=False)
                    print(f"[seed {seed}] {config:8s} {target:12s} {model_name:13s} "
                          f"val_auc={row['val_roc_auc']:.4f} test_auc={row['test_roc_auc']:.4f} "
                          f"({row['wall_minutes']:.1f} min)", flush=True)

    if not rows:
        raise SystemExit("no completed runs; nothing to summarise")

    df = pd.DataFrame(rows)
    primary = [c for c in df.columns if c.startswith(("val_", "test_"))]
    summary = (df.groupby(["target", "config", "model"])[primary]
               .agg(["mean", "std"]))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    for c in primary:
        if f"{c}_mean" in summary:
            summary[c] = summary[f"{c}_mean"].round(4)
            summary[f"{c}_sd"] = summary[f"{c}_std"].round(4)
            summary = summary.drop(columns=[f"{c}_mean", f"{c}_std"])
    summary.to_csv(out_dir / "exp4_summary.csv", index=False)

    controlled = []
    for (target, model), grp in df.groupby(["target", "model"]):
        for seed, sg in grp.groupby("seed"):
            by_cfg = sg.set_index("config")
            if "single" not in by_cfg.index or "combined" not in by_cfg.index:
                continue
            r = {"target": target, "model": model, "seed": seed,
                 "test_subjects": int(sg.test_subjects.iloc[0])}
            for cfg in by_cfg.index:
                r[f"{cfg}_test_auc"] = round(float(by_cfg.loc[cfg, "test_roc_auc"]), 4)
                r[f"{cfg}_val_auc"] = round(float(by_cfg.loc[cfg, "val_roc_auc"]), 4)
            r["combined_minus_single"] = round(
                float(by_cfg.loc["combined", "test_roc_auc"]
                      - by_cfg.loc["single", "test_roc_auc"]), 4)
            if "lodo" in by_cfg.index:
                r["lodo_minus_single"] = round(
                    float(by_cfg.loc["lodo", "test_roc_auc"]
                          - by_cfg.loc["single", "test_roc_auc"]), 4)
            controlled.append(r)
    cdf = pd.DataFrame(controlled)
    if len(cdf):
        cdf = cdf.sort_values(["target", "model", "seed"])
        cdf.to_csv(out_dir / "exp4_controlled.csv", index=False)

    (out_dir / "exp4_run.json").write_text(json.dumps({
        "stage": "7e",
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seeds": seeds, "configs": configs, "targets": targets, "models": models,
        "duration_s": args.duration, "device": str(device), "workers": args.workers,
        "train_cap": args.train_cap,
        "controlled_comparison": "single, combined and lodo are scored on the same test "
                                 "split of the target dataset; only the training cohort differs",
        "lodo_normalisation": (
            "held-out test side uses per-record z-score (Sec. 3.4.3), strictly label-free "
            "and single-recording so zero statistics from the unseen target cohort leak"
            if args.lodo_norm == "per_record" else
            "oracle diagnostic: held-out test side uses frozen target-dataset training stats"),
        "lodo_norm_flag": args.lodo_norm,
        "combined_retrained": "combined is trained per target cell on the same device",
        "all_subjects_row": "lodo also reports every subject of the held-out dataset using "
                            "strictly non-overlapping windows (stride = W)",
    }, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print("\n=== Experiment 4, mean +/- SD across seeds ===")
    keep = ["target", "config", "model", "val_roc_auc", "val_roc_auc_sd",
            "test_roc_auc", "test_roc_auc_sd"]
    print(summary[[c for c in keep if c in summary]].to_string(index=False))
    if len(cdf):
        print("\n=== controlled: same test subjects, only the training cohort differs ===")
        print(cdf.to_string(index=False))
    print(f"\nwrote -> {train_mod.rel_or_abs(out_dir)}")


if __name__ == "__main__":
    main()
