"""Stage 5: full training on all training subjects, then freeze.

Uses every training window of the requested seed/duration (no subset), keeps the
validation split for early stopping, checkpoint selection, and threshold
selection, and writes a freeze record. The test split is not read anywhere in this
script, so "test used once" (Section 3.5.2) still holds for Stage 6.

Signals are streamed from the per-record cache instead of materialized: 116,199
10 s windows would need ~580 MB of RAM, and this machine has ~2 GB available.

Run:
    python scripts/15_train.py --models proposed
    python scripts/15_train.py --models proposed,ecg_only,resp_only,simple_fusion

Outputs (default artifacts/train/seed<seed>_<duration>s/):
    run_config.json, history_<model>.csv, metrics_<model>.json,
    val_predictions_<model>.csv, checkpoints/<model>.pt, frozen.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import MODEL_NAMES, build, n_params  # noqa: E402

dataset_mod = import_module("08_dataset")
WindowDataset = dataset_mod.WindowDataset
load_norm = dataset_mod.load_norm

ROOT = Path(__file__).resolve().parents[1]
WIN = ROOT / "artifacts" / "windows"
MODEL_CFG = json.loads((ROOT / "config" / "model.json").read_text(encoding="utf-8"))
TRAIN_CFG = MODEL_CFG["training"]


def pick_device(requested: str = "auto") -> torch.device:
    """CPU stays the default behaviour; CUDA is used only when present and asked for."""
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def disable_nondeterministic_sdp() -> dict:
    """Force scaled_dot_product_attention onto the deterministic math backend.

    PyTorch picks a CUDA attention kernel per call: flash, memory-efficient, or math. Both
    flash and memory-efficient have a non-deterministic backward pass, which is what made
    nn.MultiheadAttention irreproducible on a T4 even with every seed fixed. The observed
    symptom was identical printed losses with a different weight hash.

    The flags are looked up individually because their availability differs across PyTorch
    versions (enable_math_sdp and enable_cudnn_sdp are newer). Returns what was applied so
    the determinism report can record it.
    """
    applied = {}
    backend = torch.backends.cuda
    for flag, value in (("enable_flash_sdp", False),
                        ("enable_mem_efficient_sdp", False),
                        ("enable_cudnn_sdp", False),
                        ("enable_math_sdp", True)):
        fn = getattr(backend, flag, None)
        if fn is None:
            applied[flag] = "unavailable"
            continue
        try:
            fn(value)
            applied[flag] = value
        except Exception as exc:
            applied[flag] = f"failed: {exc}"
    return applied


def set_determinism(seed: int, strict: bool = False) -> None:
    """Make a run repeatable on the same device and library build.

    Two identical invocations must produce identical weights, otherwise run-to-run spread
    cannot be separated from a real effect. The first Experiment 3 sweep was read as if it
    could, and its baseline arm disagreed with Experiment 2 by up to 0.23.

    The attention backends matter and were the actual failure on a T4. PyTorch's
    scaled_dot_product_attention has three CUDA implementations, and both flash and
    memory-efficient have a non-deterministic backward pass. Leaving them enabled makes
    nn.MultiheadAttention non-reproducible even with every seed fixed, which is exactly what
    the first GPU determinism check showed: identical printed losses, different weight hash.
    Disabling them forces the math backend, whose backward is deterministic. The cost is
    negligible here (150 tokens, d_model=64).

    strict=True turns warn_only off, so any remaining non-deterministic kernel raises
    instead of silently producing a different result. Training keeps warn_only=True so a
    long sweep is not aborted mid-run; the determinism check uses strict=True so a problem
    surfaces as a named error rather than a mysterious weight mismatch.

    CUBLAS_WORKSPACE_CONFIG must be a process environment variable before the first cuBLAS
    handle is created, which is why it is set here and not in the trainer's argument parser.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    disable_nondeterministic_sdp()
    torch.use_deterministic_algorithms(True, warn_only=not strict)


def capture_rng_state() -> dict:
    """Snapshot every RNG that decides batch order and dropout masks."""
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
             "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict | None) -> bool:
    """Restore an RNG snapshot. Every tensor is forced back to CPU first.

    The resume file is loaded with map_location=<training device>, and map_location moves
    every tensor in the checkpoint, not just the model weights. torch.set_rng_state rejects
    a CUDA tensor ("RNG state must be a torch.ByteTensor"), so a GPU resume crashed here
    while the CPU path passed and hid the bug.
    """
    if not state:
        return False
    torch.set_rng_state(state["torch"].cpu())
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    return True


def weights_digest(state_dict: dict) -> str:
    """Order-independent fingerprint of a model's weights."""
    h = hashlib.sha256()
    for key in sorted(state_dict):
        h.update(key.encode())
        h.update(state_dict[key].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def rel_or_abs(path: Path) -> str:
    """Record a path relative to the project when possible, otherwise absolute.

    Output directories may legitimately live outside the repo (e.g. --out on Colab), and
    Path.relative_to raises rather than falling back.
    """
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(Path(path).resolve())


def resolve_recorded(path: Path | str) -> Path:
    """Turn a recorded path back into a usable one, on Windows as well as Linux.

    `ROOT / "/abs/path"` is only absolute on POSIX; on Windows a leading backslash keeps
    the current drive and silently drops it. So absolute paths are used as-is. Recorded
    paths may also carry Windows separators from a freeze created on Windows and then be
    opened on Linux (Colab), where a backslash is an ordinary filename character; those
    are normalised to forward slashes before resolution.
    """
    p = Path(str(path).replace("\\", "/"))
    return p if p.is_absolute() else ROOT / p


def metrics_from_scores(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    from sklearn.metrics import roc_auc_score
    pred = (score >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else float("nan")
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    auc = float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else float("nan")
    return {"accuracy": acc, "sensitivity": sens, "specificity": spec, "precision": prec,
            "f1": f1, "roc_auc": auc, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "n": int(len(y)), "positives": int(y.sum())}


def best_threshold(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    grid = np.round(np.linspace(0.01, 0.99, 197), 4)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        f1 = metrics_from_scores(y, score, float(t))["f1"]
        if np.isfinite(f1) and f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t, best_f1


@torch.no_grad()
def score_batches(model: nn.Module, loader: DataLoader,
                  device: torch.device | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    device = device or torch.device("cpu")
    model.eval()
    scores, labels, n = [], [], 0
    t0 = time.perf_counter()
    for batch in loader:
        logits = model(batch["ecg"].to(device), batch["resp"].to(device))
        scores.append(torch.softmax(logits, dim=1)[:, 1].cpu())
        labels.append(batch["label"])
        n += batch["label"].shape[0]
    return (torch.cat(scores).numpy(), torch.cat(labels).numpy(),
            (time.perf_counter() - t0) / max(n, 1))


def train_one(name: str, manifest: pd.DataFrame, norm: dict, duration: int,
              val_loader: DataLoader, val_rows: pd.DataFrame, out_dir: Path,
              max_epochs: int, patience: int, train_cap: int | None = None,
              device: torch.device | None = None, num_workers: int = 0,
              train_ds_factory=None, stop_after: int | None = None,
              strict_determinism: bool = False) -> dict:
    """train_ds_factory(train_rows) -> Dataset, for the preprocessing ablation.

    When omitted, the standard WindowDataset is used, so Stage 5 is unchanged.

    stop_after ends the session after that many epochs without writing the final checkpoint
    or metrics. It exists to simulate a preempted Colab session in the determinism check;
    max_epochs stays unchanged so the learning-rate schedule matches an uninterrupted run,
    which a short max_epochs would not.

    strict_determinism raises instead of warning when a non-deterministic kernel is hit. The
    determinism check passes True; training leaves it False.
    """
    device = device or torch.device("cpu")
    seed = TRAIN_CFG["seed"]
    # Seeding must precede dataset/loader construction: the DataLoader's shuffle generator
    # draws from the global torch RNG at iteration time.
    set_determinism(seed, strict=strict_determinism)

    train_rows = manifest[(manifest.seed == seed) & (manifest.split == "train")]
    if train_cap:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(train_rows), size=min(train_cap, len(train_rows)),
                                  replace=False))
        train_rows = train_rows.iloc[keep].reset_index(drop=True)
    train_ds = (train_ds_factory(train_rows) if train_ds_factory
                else WindowDataset(train_rows, norm, duration, cache_size=64))
    train_loader = DataLoader(train_ds, batch_size=TRAIN_CFG["batch_size"],
                              shuffle=True, num_workers=num_workers, drop_last=True,
                              pin_memory=(device.type == "cuda"),
                              persistent_workers=num_workers > 0)

    counts = torch.bincount(torch.from_numpy(train_rows.label.to_numpy()), minlength=2).float()
    weights = counts.sum() / (2 * counts.clamp(min=1))
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    model = build(name, duration).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAIN_CFG["lr"],
                                  weight_decay=TRAIN_CFG["weight_decay"])
    total_steps = len(train_loader) * max_epochs
    warmup_steps = max(1, int(TRAIN_CFG["warmup_fraction"] * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(f"[{name}] train windows={len(train_rows):,} subjects="
          f"{train_rows.subject_id.nunique()} val windows={len(val_rows):,} "
          f"subjects={val_rows.subject_id.nunique()} params={n_params(model):,} "
          f"steps/epoch={len(train_loader)}", flush=True)

    ckpt_metric = TRAIN_CFG.get("checkpoint_metric", "val_loss")
    best = {"val_loss": float("inf"), "val_roc_auc": -1.0, "epoch": -1, "state": None}
    history = []

    # Resume support: a long run on a preemptible session can be restarted without
    # losing progress. Epoch numbers stay consistent because the scheduler is fast-forwarded.
    resume_path = out_dir / f"resume_{name}.pt"
    final_path = out_dir / "checkpoints" / f"{name}.pt"
    start_epoch = 0
    if final_path.exists() and (out_dir / f"metrics_{name}.json").exists():
        print(f"[{name}] already complete ({final_path.name}), skipping", flush=True)
        return json.loads((out_dir / f"metrics_{name}.json").read_text(encoding="utf-8"))

    if resume_path.exists():
        r = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(r["model"])
        optimizer.load_state_dict(r["optimizer"])
        if r.get("scheduler") is not None:
            scheduler.load_state_dict(r["scheduler"])
        else:
            for _ in range(r["next_epoch"] * len(train_loader)):
                scheduler.step()
        best = {"val_roc_auc": -1.0, **r["best"], "state": r["best_state"]}
        if best["state"] is None:
            raise RuntimeError(
                f"{resume_path} has no best checkpoint state; delete it to restart cleanly")
        best["state"] = {k: v.to(device) for k, v in best["state"].items()}
        history = r["history"]
        start_epoch = r["next_epoch"]
        if not restore_rng_state(r.get("rng")):
            print(f"[{name}] WARNING: {resume_path.name} has no RNG state; the resumed "
                  f"stream will differ from an uninterrupted run", flush=True)
        print(f"[{name}] resuming at epoch {start_epoch + 1} "
              f"(best epoch {best['epoch']}, best val_loss {best['val_loss']:.4f}, "
              f"best val_auc {best.get('val_roc_auc', float('nan')):.4f})",
              flush=True)

    if start_epoch >= max_epochs:
        print(f"[{name}] nothing to do: {start_epoch} epochs already completed "
              f"(max_epochs={max_epochs}); finalising from the stored best checkpoint",
              flush=True)

    def save_resume(next_epoch: int) -> None:
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "next_epoch": next_epoch,
                    "best": {"val_loss": best["val_loss"],
                             "val_roc_auc": best.get("val_roc_auc", -1.0),
                             "epoch": best["epoch"]},
                    "best_state": best["state"], "history": history,
                    "rng": capture_rng_state()}, resume_path)

    from sklearn.metrics import roc_auc_score

    for epoch in range(start_epoch, max_epochs):
        model.train()
        t0 = time.perf_counter()
        running, seen = 0.0, 0
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["ecg"].to(device, non_blocking=True),
                           batch["resp"].to(device, non_blocking=True))
            loss = criterion(logits, batch["label"].to(device, non_blocking=True))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), TRAIN_CFG["grad_clip_norm"])
            optimizer.step()
            scheduler.step()
            running += float(loss.detach()) * batch["label"].shape[0]
            seen += batch["label"].shape[0]
        train_loss = running / max(seen, 1)
        train_s = time.perf_counter() - t0

        model.eval()
        t0 = time.perf_counter()
        v_loss, v_n = 0.0, 0
        v_scores, v_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(batch["ecg"].to(device, non_blocking=True),
                               batch["resp"].to(device, non_blocking=True))
                lbl_dev = batch["label"].to(device, non_blocking=True)
                v_loss += float(criterion(logits, lbl_dev)) * lbl_dev.shape[0]
                v_n += lbl_dev.shape[0]
                v_scores.append(torch.softmax(logits, dim=1)[:, 1].cpu())
                v_labels.append(batch["label"])
        val_loss = v_loss / max(v_n, 1)
        val_y_ep = torch.cat(v_labels).numpy()
        val_s_ep = torch.cat(v_scores).numpy()
        val_auc = (float(roc_auc_score(val_y_ep, val_s_ep))
                   if len(np.unique(val_y_ep)) == 2 else float("nan"))
        val_s = time.perf_counter() - t0

        history.append({"epoch": epoch + 1, "train_loss": round(train_loss, 4),
                        "val_loss": round(val_loss, 4),
                        "val_roc_auc": round(val_auc, 4) if np.isfinite(val_auc) else None,
                        "lr": round(scheduler.get_last_lr()[0], 6),
                        "train_s": round(train_s, 1), "val_s": round(val_s, 1),
                        # Epoch weight digest detects silent kernel divergence even when rounded losses match.
                        "weights_sha256": weights_digest(model.state_dict())})
        pd.DataFrame(history).to_csv(out_dir / f"history_{name}.csv", index=False)
        print(f"[{name}] epoch {epoch + 1}/{max_epochs} train_loss={train_loss:.4f} "
              f"val_loss={val_loss:.4f} val_auc={val_auc:.4f} "
              f"lr={scheduler.get_last_lr()[0]:.2e} ({train_s:.0f}s/{val_s:.0f}s)", flush=True)

        if ckpt_metric == "val_roc_auc" and np.isfinite(val_auc):
            improved = (best["epoch"] == -1) or (val_auc > best.get("val_roc_auc", -1.0) + 1e-6)
        else:
            improved = (best["epoch"] == -1) or (val_loss < best["val_loss"] - 1e-6)

        if improved:
            best = {"val_loss": val_loss, "val_roc_auc": val_auc, "epoch": epoch + 1,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        elif epoch + 1 - best["epoch"] >= patience:
            print(f"[{name}] early stop after epoch {epoch + 1} "
                  f"(no {ckpt_metric} improvement for {patience} epochs)", flush=True)
            break
        save_resume(epoch + 1)
        if stop_after is not None and epoch + 1 >= stop_after:
            print(f"[{name}] stopping after epoch {epoch + 1} (stop_after); "
                  f"resume file written", flush=True)
            return {"model": name, "stopped_after": epoch + 1,
                    "best_epoch": best["epoch"], "history": history}

    model.load_state_dict(best["state"])
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{name}.pt"
    torch.save({"model": name, "duration_s": duration, "seed": seed,
                "epoch": best["epoch"], "val_loss": best["val_loss"],
                "val_roc_auc": best.get("val_roc_auc"),
                "checkpoint_metric": ckpt_metric,
                "state_dict": {k: v.cpu() for k, v in best["state"].items()},
                "config": MODEL_CFG,
                "train_windows": int(len(train_rows))}, ckpt_path)

    score, y, sec_per_window = score_batches(model, val_loader, device)
    threshold, val_f1 = best_threshold(y, score)

    overall = metrics_from_scores(y, score, threshold)
    per_dataset = {d: metrics_from_scores(y[val_rows.dataset.to_numpy() == d],
                                          score[val_rows.dataset.to_numpy() == d], threshold)
                   for d in sorted(val_rows.dataset.unique())}

    pred = pd.DataFrame({"dataset": val_rows.dataset.to_numpy(),
                         "subject_id": val_rows.subject_id.to_numpy(),
                         "record_id": val_rows.record_id.to_numpy(),
                         "window_start_s": val_rows.window_start_s.to_numpy(),
                         "label": y, "score": score,
                         "pred": (score >= threshold).astype(int)})
    pred.to_csv(out_dir / f"val_predictions_{name}.csv", index=False)

    per_subject = []
    for subject, grp in pred.groupby("subject_id"):
        m = metrics_from_scores(grp.label.to_numpy(), grp.score.to_numpy(), threshold)
        per_subject.append({"subject_id": subject, "dataset": grp.dataset.iloc[0],
                            "windows": len(grp), "positive_rate": round(float(grp.label.mean()), 4),
                            **{k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in m.items()}})
    pd.DataFrame(per_subject).to_csv(out_dir / f"val_by_subject_{name}.csv", index=False)

    result = {
        "model": name, "params": n_params(model), "duration_s": duration, "seed": seed,
        "checkpoint_metric": ckpt_metric,
        "weights_sha256": weights_digest(best["state"]),
        "train_windows": int(len(train_rows)),
        "train_subjects": int(train_rows.subject_id.nunique()),
        "val_windows": int(len(val_rows)),
        "val_subjects": int(val_rows.subject_id.nunique()),
        "best_epoch": best["epoch"], "best_val_loss": round(best["val_loss"], 4),
        "best_val_roc_auc": (round(best["val_roc_auc"], 4)
                             if np.isfinite(best.get("val_roc_auc", float("nan"))) else None),
        "epochs_run": len(history), "history": history,
        "class_weights": [round(float(w), 4) for w in weights],
        "threshold": threshold, "threshold_val_f1": round(val_f1, 4),
        "val_overall": {k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in overall.items()},
        "val_by_dataset": {d: {k: (round(v, 4) if isinstance(v, float) else v)
                               for k, v in m.items()} for d, m in per_dataset.items()},
        "inference_ms_per_window": round(sec_per_window * 1000, 3),
        "checkpoint": rel_or_abs(ckpt_path),
    }
    (out_dir / f"metrics_{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[{name}] frozen ({ckpt_metric}): epoch={best['epoch']} val_loss={best['val_loss']:.4f} "
          f"threshold={threshold:.3f} val_auc={overall['roc_auc']:.4f} "
          f"val_f1={overall['f1']:.4f}", flush=True)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="proposed")
    ap.add_argument("--duration", type=int, default=TRAIN_CFG["duration_s"])
    ap.add_argument("--seed", type=int, default=TRAIN_CFG["seed"])
    ap.add_argument("--max-epochs", type=int, default=TRAIN_CFG.get("max_epochs", 12))
    ap.add_argument("--patience", type=int, default=TRAIN_CFG.get("patience", 3))
    ap.add_argument("--out", default=None)
    ap.add_argument("--train-cap", type=int, default=None,
                    help="smoke testing only: cap training windows (recorded in run_config)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0")
    ap.add_argument("--workers", type=int, default=0,
                    help="DataLoader workers; raise on GPU hosts")
    args = ap.parse_args()

    names = [n.strip() for n in args.models.split(",") if n.strip()]
    for n in names:
        if n not in MODEL_NAMES:
            raise SystemExit(f"unknown model {n}; choose from {MODEL_NAMES}")

    device = pick_device(args.device)

    out_dir = (Path(args.out) if args.out
               else ROOT / "artifacts" / "train" / f"seed{args.seed}_{args.duration}s").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(WIN / f"windows_{args.duration}s.csv", low_memory=False)
    norm = load_norm(args.seed, args.duration)
    TRAIN_CFG["seed"] = args.seed
    TRAIN_CFG["duration_s"] = args.duration

    val_rows = manifest[(manifest.seed == args.seed) & (manifest.split == "val")].reset_index(drop=True)
    val_ds = WindowDataset(val_rows, norm, args.duration, cache_size=64)
    val_loader = DataLoader(val_ds, batch_size=TRAIN_CFG["batch_size"], shuffle=False,
                            num_workers=args.workers, drop_last=False,
                            pin_memory=(device.type == "cuda"),
                            persistent_workers=args.workers > 0)

    run_config = {
        "stage": 5, "seed": args.seed, "duration_s": args.duration,
        "models": names, "max_epochs": args.max_epochs, "patience": args.patience,
        "train_cap": args.train_cap,
        "device": str(device), "workers": args.workers,
        "model_config": MODEL_CFG,
        "windows_file": f"artifacts/windows/windows_{args.duration}s.csv",
        "norm_file": "artifacts/normalization/norm_stats.json",
        "test_split_read": False,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
    print(f"stage 5 -> {out_dir} (device={device}, workers={args.workers})", flush=True)

    results = []
    for name in names:
        t0 = time.perf_counter()
        res = train_one(name, manifest, norm, args.duration, val_loader, val_rows,
                        out_dir, args.max_epochs, args.patience, args.train_cap,
                        device=device, num_workers=args.workers)
        res["wall_minutes"] = round((time.perf_counter() - t0) / 60, 2)
        results.append(res)
        (out_dir / f"metrics_{name}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    frozen = {
        "stage": 5, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed, "duration_s": args.duration,
        "rule": "checkpoint, decision threshold, and hyperparameters are fixed before any test prediction",
        "test_split_read": False,
        "models": {r["model"]: {"checkpoint": r["checkpoint"], "threshold": r["threshold"],
                                "best_epoch": r["best_epoch"],
                                "best_val_loss": r["best_val_loss"]} for r in results},
    }
    (out_dir / "frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    print(json.dumps(frozen["models"], indent=2))


if __name__ == "__main__":
    main()
