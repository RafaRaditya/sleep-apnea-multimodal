"""Stage 7d-0: prove that two identical training runs produce identical weights.

Experiment 3 is unreadable until run-to-run variation is zero, because the ablation arms
differ by less than that variation. This script settles the question cheaply: it runs the
same configuration twice with a small cap and a short budget, then compares the final
weights, the per-epoch validation loss, and the selected best epoch.

Exit code 0 means the runs matched and the ablation may be rerun. Exit code 1 means they
disagreed; the printed per-epoch diff shows where divergence starts, and that has to be
fixed before any arm difference is attributed to preprocessing.

Two comparisons are made:

    repeat      same command twice in one process
    resume      one uninterrupted run against one that stops after the first epoch and
                resumes from checkpoint -- this is the Colab preemption path

Run:
    python scripts/24_determinism_check.py --model proposed --duration 30 --epochs 2 --cap 2048
    python scripts/24_determinism_check.py --model proposed --duration 30 --epochs 2 \\
        --cap 2048 --device cuda --workers 2

Outputs (artifacts/determinism/):
    determinism_<model>_<duration>s.json, run_<tag>/...
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import MODEL_NAMES  # noqa: E402

train_mod = import_module("15_train")
dataset_mod = import_module("08_dataset")

ROOT = Path(__file__).resolve().parents[1]
WIN = ROOT / "artifacts" / "windows"


def run_once(name: str, seed: int, duration: int, cap: int, epochs: int, patience: int,
             device: torch.device, workers: int, out_dir: Path, tag: str) -> dict:
    """One full training run from scratch in a clean output directory."""
    run_dir = out_dir / f"run_{tag}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(WIN / f"windows_{duration}s.csv", low_memory=False)
    norm = dataset_mod.load_norm(seed, duration)
    train_mod.TRAIN_CFG["seed"] = seed
    train_mod.TRAIN_CFG["duration_s"] = duration

    val_rows = manifest[(manifest.seed == seed) & (manifest.split == "val")].reset_index(drop=True)
    val_ds = dataset_mod.WindowDataset(val_rows, norm, duration, cache_size=64)
    val_loader = DataLoader(val_ds, batch_size=train_mod.TRAIN_CFG["batch_size"],
                            shuffle=False, num_workers=workers, drop_last=False,
                            pin_memory=(device.type == "cuda"),
                            persistent_workers=workers > 0)

    t0 = time.perf_counter()
    result = train_mod.train_one(
        name, manifest, norm, duration, val_loader, val_rows, run_dir,
        epochs, patience, cap, device=device, num_workers=workers,
        strict_determinism=True)
    result["_wall_minutes"] = round((time.perf_counter() - t0) / 60, 2)
    return result


def compare(tag: str, a: dict, b: dict) -> dict:
    """Diff two runs. Any non-zero field is a failure of determinism."""
    hist_a = {(h["epoch"]): h for h in a["history"]}
    hist_b = {(h["epoch"]): h for h in b["history"]}
    epochs = sorted(set(hist_a) & set(hist_b))
    val_diff = {str(e): abs(hist_a[e]["val_loss"] - hist_b[e]["val_loss"]) for e in epochs}
    train_diff = {str(e): abs(hist_a[e]["train_loss"] - hist_b[e]["train_loss"]) for e in epochs}

    # Rounded losses can match while weights already differ, so epoch-wise digests are the
    # authoritative signal. Earlier this script reported "identical=False, max_val_diff=0.0",
    # which is unreadable: the losses agreed and only the weights had drifted.
    weights_by_epoch = {str(e): (hist_a[e].get("weights_sha256") == hist_b[e].get("weights_sha256"))
                        for e in epochs}
    first_weight_diverge = next((e for e, same in weights_by_epoch.items() if not same), None)

    same_weights = a["weights_sha256"] == b["weights_sha256"]
    max_val = max(val_diff.values()) if val_diff else float("nan")
    first_diverge = next((e for e in epochs if val_diff[str(e)] > 0.0), None)

    return {
        "comparison": tag,
        "same_weights": bool(same_weights),
        "weights_sha256": [a["weights_sha256"], b["weights_sha256"]],
        "same_best_epoch": a["best_epoch"] == b["best_epoch"],
        "best_epoch": [a["best_epoch"], b["best_epoch"]],
        "same_epoch_count": len(a["history"]) == len(b["history"]),
        "epochs": [len(a["history"]), len(b["history"])],
        "max_val_loss_diff": None if max_val != max_val else round(max_val, 10),
        "max_train_loss_diff": round(max(train_diff.values()), 10) if train_diff else None,
        "first_divergent_epoch": first_diverge,
        "first_weight_divergent_epoch": first_weight_diverge,
        "same_weights_per_epoch": weights_by_epoch,
        "per_epoch_val_loss_diff": val_diff,
        # Weights are authoritative. A run whose losses round to the same 4 decimals but whose
        # weights differ is NOT deterministic, and that is the case this check exists to catch.
        "identical": bool(same_weights and first_weight_diverge is None and max_val == 0.0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="proposed")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--duration", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--patience", type=int, default=99,
                    help="high by default so both runs reach --epochs and stay comparable")
    ap.add_argument("--cap", type=int, default=2048,
                    help="training windows per run; small so this stays a cheap check")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-resume", action="store_true",
                    help="only run the repeat comparison")
    args = ap.parse_args()

    if args.model not in MODEL_NAMES:
        raise SystemExit(f"unknown model {args.model}; choose from {MODEL_NAMES}")

    device = train_mod.pick_device(args.device)
    out_dir = (Path(args.out) if args.out
               else ROOT / "artifacts" / "determinism"
               / f"{args.model}_{args.duration}s").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"determinism check -> {out_dir}")
    print(f"model={args.model} seed={args.seed} duration={args.duration}s "
          f"epochs={args.epochs} cap={args.cap} device={device} workers={args.workers}\n",
          flush=True)

    common = dict(name=args.model, seed=args.seed, duration=args.duration, cap=args.cap,
                  epochs=args.epochs, patience=args.patience, device=device,
                  workers=args.workers, out_dir=out_dir)

    results, comparisons = [], []
    a = run_once(tag="repeat_a", **common)
    results.append(a)
    b = run_once(tag="repeat_b", **common)
    results.append(b)
    comparisons.append(compare("repeat", a, b))
    print(f"\nrepeat: identical={comparisons[-1]['identical']} "
          f"max_val_diff={comparisons[-1]['max_val_loss_diff']}", flush=True)

    if not args.skip_resume:
        resume_dir = out_dir / "run_resume"
        if resume_dir.exists():
            shutil.rmtree(resume_dir)
        resume_dir.mkdir(parents=True, exist_ok=True)

        manifest = pd.read_csv(WIN / f"windows_{args.duration}s.csv", low_memory=False)
        norm = dataset_mod.load_norm(args.seed, args.duration)
        train_mod.TRAIN_CFG["seed"] = args.seed
        train_mod.TRAIN_CFG["duration_s"] = args.duration
        val_rows = manifest[(manifest.seed == args.seed)
                            & (manifest.split == "val")].reset_index(drop=True)
        val_ds = dataset_mod.WindowDataset(val_rows, norm, args.duration, cache_size=64)
        val_loader = DataLoader(val_ds, batch_size=train_mod.TRAIN_CFG["batch_size"],
                                shuffle=False, num_workers=args.workers, drop_last=False,
                                pin_memory=(device.type == "cuda"),
                                persistent_workers=args.workers > 0)

        # Simulate a preempted Colab session. max_epochs stays at args.epochs so the cosine
        # schedule is identical to the uninterrupted run; only the session is cut short.
        first = train_mod.train_one(args.model, manifest, norm, args.duration, val_loader,
                                   val_rows, resume_dir, args.epochs, 99, args.cap,
                                   device=device, num_workers=args.workers, stop_after=1)
        second = train_mod.train_one(args.model, manifest, norm, args.duration, val_loader,
                                     val_rows, resume_dir, args.epochs, 99, args.cap,
                                     device=device, num_workers=args.workers)
        # The resumed run has the same total epoch count as an uninterrupted one, so the
        # final weights are directly comparable.
        cmp_resume = compare("resume", a, second)
        cmp_resume["resumed_from_epoch"] = 1
        cmp_resume["first_pass_stopped_after"] = first["stopped_after"]
        comparisons.append(cmp_resume)
        print(f"resume: identical={cmp_resume['identical']} "
              f"max_val_diff={cmp_resume['max_val_loss_diff']}", flush=True)

    verdict = {
        "stage": "7d-0",
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": args.model, "seed": args.seed, "duration_s": args.duration,
        "epochs": args.epochs, "train_cap": args.cap,
        "device": str(device), "workers": args.workers,
        "torch_version": torch.__version__,
        "deterministic_algorithms": True,
        "warn_only": False,
        "sdp_backends_applied": train_mod.disable_nondeterministic_sdp(),
        "comparisons": comparisons,
        "all_identical": all(c["identical"] for c in comparisons),
        "interpretation": (
            "all_identical=true means run-to-run variation is zero for this configuration on "
            "this device, so a rerun of Experiment 3 can attribute arm differences to "
            "preprocessing. all_identical=false means the ablation must not be interpreted; "
            "the first_divergent_epoch field shows where the two runs split."),
    }
    path = out_dir / f"determinism_{args.model}_{args.duration}s.json"
    path.write_text(json.dumps(verdict, indent=2), encoding="utf-8")

    print("\n=== verdict ===")
    for c in comparisons:
        print(f"{c['comparison']:8s} identical={c['identical']} "
              f"same_weights={c['same_weights']} same_best_epoch={c['same_best_epoch']} "
              f"first_weight_divergent_epoch={c['first_weight_divergent_epoch']} "
              f"max_val_diff={c['max_val_loss_diff']}")
    print(f"\nsdp backends: {verdict['sdp_backends_applied']}")
    print(f"wrote -> {train_mod.rel_or_abs(path)}")
    sys.exit(0 if verdict["all_identical"] else 1)


if __name__ == "__main__":
    main()
