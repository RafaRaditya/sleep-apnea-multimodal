"""Stage 4b: validation-only hyperparameter tuning (zero test-set access).

Evaluates candidate architecture and optimization settings strictly on seed 42
train and validation splits to select hyperparameters for config/model.json
before any full multi-seed training or test-set evaluation.

Phase 1 tunes single-branch learning dynamics (`lr`, `patch_seconds`, `dropout`,
checkpoint selection metric) on `ecg_only` and `resp_only`.
Phase 2 tunes multimodal regularization (`modality_dropout`) and verifies the
Post-LN formulation on `proposed` and `simple_fusion`.

Outputs:
    artifacts/tuning/tuning_trials.csv
    artifacts/tuning/tuning_summary.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build, n_params  # noqa: E402

dataset_mod = import_module("08_dataset")
train_mod = import_module("15_train")

ROOT = Path(__file__).resolve().parents[1]
WIN = ROOT / "artifacts" / "windows"
OUT = ROOT / "artifacts" / "tuning"
BASE_CFG = json.loads((ROOT / "config" / "model.json").read_text(encoding="utf-8"))


def stratified_subset(df: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    """Sample training windows proportionally per (dataset, label) for fast tuning."""
    if len(df) <= cap:
        return df.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    parts = []
    for (_ds, _lbl), grp in df.groupby(["dataset", "label"]):
        take = max(1, int(round(cap * len(grp) / len(df))))
        idx = np.sort(rng.choice(len(grp), size=min(take, len(grp)), replace=False))
        parts.append(grp.iloc[idx])
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def run_trial(trial_id: str, model_name: str, arch_overrides: dict, train_overrides: dict,
              train_ds, val_loader: DataLoader, train_labels: np.ndarray,
              duration: int, epochs: int, seed: int, device: torch.device) -> dict:
    train_mod.set_determinism(seed)
    arch = {**copy.deepcopy(BASE_CFG["architecture"]), **arch_overrides}
    tcfg = {**copy.deepcopy(BASE_CFG["training"]), **train_overrides}

    train_loader = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True,
                              num_workers=0, drop_last=True)
    counts = torch.bincount(torch.from_numpy(train_labels), minlength=2).float()
    weights = counts.sum() / (2 * counts.clamp(min=1))
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    model = build(model_name, duration, arch=arch).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"],
                                  weight_decay=tcfg["weight_decay"])
    total_steps = max(1, len(train_loader) * epochs)
    warmup_steps = max(1, int(tcfg["warmup_fraction"] * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step / warmup_steps if step < warmup_steps
                      else 0.5 * (1 + np.cos(np.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps))))
    )

    best_by_loss = {"val_loss": float("inf"), "val_auc": float("nan"), "val_f1": float("nan"), "epoch": -1}
    best_by_auc = {"val_loss": float("inf"), "val_auc": -1.0, "val_f1": float("nan"), "epoch": -1}
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            logits = model(batch["ecg"].to(device), batch["resp"].to(device))
            loss = criterion(logits, batch["label"].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip_norm"])
            optimizer.step()
            scheduler.step()

        model.eval()
        v_loss, v_n = 0.0, 0
        scores, labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                logits = model(batch["ecg"].to(device), batch["resp"].to(device))
                lbl = batch["label"].to(device)
                v_loss += float(criterion(logits, lbl)) * lbl.shape[0]
                v_n += lbl.shape[0]
                scores.append(torch.softmax(logits, dim=1)[:, 1].cpu())
                labels.append(batch["label"])
        val_loss = v_loss / max(v_n, 1)
        s_np = torch.cat(scores).numpy()
        y_np = torch.cat(labels).numpy()
        val_auc = float(roc_auc_score(y_np, s_np))
        _, val_f1 = train_mod.best_threshold(y_np, s_np)

        if val_loss < best_by_loss["val_loss"] - 1e-6:
            best_by_loss = {"val_loss": val_loss, "val_auc": val_auc, "val_f1": val_f1, "epoch": epoch}
        if val_auc > best_by_auc["val_auc"] + 1e-6:
            best_by_auc = {"val_loss": val_loss, "val_auc": val_auc, "val_f1": val_f1, "epoch": epoch}

    dt = time.perf_counter() - t0
    row = {
        "trial_id": trial_id,
        "model": model_name,
        "duration_s": duration,
        "params": n_params(model),
        "norm_first": arch["norm_first"],
        "patch_seconds": arch["patch_seconds"],
        "dropout": arch["dropout"],
        "modality_dropout": arch.get("modality_dropout", 0.0),
        "lr": tcfg["lr"],
        "loss_sel_epoch": best_by_loss["epoch"],
        "loss_sel_val_loss": round(best_by_loss["val_loss"], 4),
        "loss_sel_val_auc": round(best_by_loss["val_auc"], 4),
        "loss_sel_val_f1": round(best_by_loss["val_f1"], 4),
        "auc_sel_epoch": best_by_auc["epoch"],
        "auc_sel_val_loss": round(best_by_auc["val_loss"], 4),
        "auc_sel_val_auc": round(best_by_auc["val_auc"], 4),
        "auc_sel_val_f1": round(best_by_auc["val_f1"], 4),
        "wall_s": round(dt, 1),
    }
    print(f"[{trial_id:<22}] {model_name:<13} patch={arch['patch_seconds']} lr={tcfg['lr']:.0e} "
          f"drop={arch['dropout']} mod_drop={arch.get('modality_dropout', 0.0):.2f} | "
          f"loss_sel AUC={row['loss_sel_val_auc']:.4f} (ep{row['loss_sel_epoch']}) | "
          f"auc_sel AUC={row['auc_sel_val_auc']:.4f} F1={row['auc_sel_val_f1']:.4f} "
          f"(ep{row['auc_sel_epoch']}) [{dt:.1f}s]", flush=True)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--duration", type=int, default=30)
    ap.add_argument("--train-cap", type=int, default=1536)
    ap.add_argument("--val-cap", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--resume", action="store_true",
                    help="reuse completed (trial_id, model) rows from tuning_trials.csv")
    ap.add_argument("--max-new-trials", type=int, default=0,
                    help="stop cleanly after running this many new trials (0 = run all)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = pd.read_csv(WIN / f"windows_{args.duration}s.csv", low_memory=False)
    # Strictly forbid reading the test split anywhere in tuning.
    manifest = manifest[(manifest.seed == args.seed) & (manifest.split.isin(["train", "val"]))].copy()
    assert "test" not in set(manifest.split), "test split must never be loaded in tuning"

    norm = dataset_mod.load_norm(args.seed, args.duration)
    train_rows = stratified_subset(manifest[manifest.split == "train"], args.train_cap, args.seed)
    val_rows = stratified_subset(manifest[manifest.split == "val"], args.val_cap, args.seed)

    train_ds = dataset_mod.WindowDataset(train_rows, norm, args.duration, cache_size=96)
    val_ds = dataset_mod.WindowDataset(val_rows, norm, args.duration, cache_size=96)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0, drop_last=False)
    y_train = train_rows.label.to_numpy()

    print(f"Validation-only tuning on {device}: seed={args.seed}, duration={args.duration}s, "
          f"train_sub={len(train_rows):,}, val_sub={len(val_rows):,}, epochs={args.epochs}\n",
          flush=True)

    rows = []
    done_keys: set[tuple[str, str]] = set()
    csv_path = OUT / "tuning_trials.csv"
    if args.resume and csv_path.exists():
        prev_df = pd.read_csv(csv_path)
        rows = prev_df.to_dict(orient="records")
        done_keys = {(str(r["trial_id"]), str(r["model"])) for r in rows}
        print(f"Resumed {len(rows)} completed trials from {csv_path.name}\n", flush=True)
    new_count = 0

    # Phase 1: Post-LN single-branch sweep over patch_seconds and learning rate.
    p1_candidates = [
        ("p0.2_lr1e-3_d0.1", {"norm_first": False, "patch_seconds": 0.2, "dropout": 0.1, "attn_dropout": 0.1}, {"lr": 1e-3}),
        ("p0.2_lr3e-4_d0.1", {"norm_first": False, "patch_seconds": 0.2, "dropout": 0.1, "attn_dropout": 0.1}, {"lr": 3e-4}),
        ("p0.4_lr3e-4_d0.1", {"norm_first": False, "patch_seconds": 0.4, "dropout": 0.1, "attn_dropout": 0.1}, {"lr": 3e-4}),
        ("p1.0_lr3e-4_d0.1", {"norm_first": False, "patch_seconds": 1.0, "dropout": 0.1, "attn_dropout": 0.1}, {"lr": 3e-4}),
        ("p0.4_lr3e-4_d0.15", {"norm_first": False, "patch_seconds": 0.4, "dropout": 0.15, "attn_dropout": 0.15}, {"lr": 3e-4}),
    ]
    for tid, a_ov, t_ov in p1_candidates:
        for m in ("ecg_only", "resp_only"):
            if (tid, m) in done_keys:
                continue
            rows.append(run_trial(tid, m, a_ov, t_ov, train_ds, val_loader,
                                  y_train, args.duration, args.epochs, args.seed, device))
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            new_count += 1
            if args.max_new_trials and new_count >= args.max_new_trials:
                print(f"Saved {len(rows)} trials; pausing after {new_count} new trials.", flush=True)
                return

    p1_ids = {tid for tid, _, _ in p1_candidates}
    p1_df = pd.DataFrame([r for r in rows if r["trial_id"] in p1_ids])
    p1_scores = p1_df.groupby("trial_id")[["auc_sel_val_auc", "loss_sel_val_auc"]].mean()
    best_p1_id = str(p1_scores["auc_sel_val_auc"].idxmax())
    best_a_ov, best_t_ov = next((a, t) for tid, a, t in p1_candidates if tid == best_p1_id)
    print(f"\nPhase 1 winner (mean single-branch val AUC): {best_p1_id}\n", flush=True)

    # Phase 2: Tune modality_dropout on proposed & simple_fusion using the winning Phase 1 setup.
    for mod_drop in (0.0, 0.15):
        tid = f"{best_p1_id}_md{mod_drop:.2f}"
        a_ov = {**best_a_ov, "modality_dropout": mod_drop}
        for m in ("proposed", "simple_fusion"):
            if (tid, m) in done_keys:
                continue
            rows.append(run_trial(tid, m, a_ov, best_t_ov, train_ds, val_loader,
                                  y_train, args.duration, args.epochs, args.seed, device))
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            new_count += 1
            if args.max_new_trials and new_count >= args.max_new_trials:
                print(f"Saved {len(rows)} trials; pausing after {new_count} new trials.", flush=True)
                return

    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)

    p2_df = df[df.model.isin(["proposed", "simple_fusion"])]
    p2_scores = p2_df.groupby("modality_dropout")[["auc_sel_val_auc", "auc_sel_val_f1"]].mean()
    best_mod_drop = float(p2_scores["auc_sel_val_auc"].idxmax())
    mean_auc_gain = float((df["auc_sel_val_auc"] - df["loss_sel_val_auc"]).mean())
    ckpt_metric = "val_roc_auc" if mean_auc_gain >= -1e-4 else "val_loss"

    summary = {
        "seed": args.seed,
        "duration_s": args.duration,
        "train_windows_sampled": int(len(train_rows)),
        "val_windows_sampled": int(len(val_rows)),
        "epochs_per_trial": args.epochs,
        "test_split_read": False,
        "phase1_mean_single_branch_auc": p1_scores.round(4).to_dict(orient="index"),
        "phase2_mean_fusion_metrics": p2_scores.round(4).to_dict(orient="index"),
        "mean_val_auc_gain_auc_vs_loss_selection": round(mean_auc_gain, 4),
        "selected": {
            "norm_first": False,
            "patch_seconds": best_a_ov["patch_seconds"],
            "dropout": best_a_ov["dropout"],
            "attn_dropout": best_a_ov["attn_dropout"],
            "modality_dropout": best_mod_drop,
            "lr": best_t_ov["lr"],
            "checkpoint_metric": ckpt_metric,
        },
    }
    (OUT / "tuning_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== Validation Tuning Summary ===")
    print(json.dumps(summary["selected"], indent=2))


if __name__ == "__main__":
    main()
