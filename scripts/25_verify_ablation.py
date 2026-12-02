"""Stage 7d-1: gate the rerun of Experiment 3 before any number is quoted.

The first sweep was invalid because a seed bug trained every arm on seed 42's split. That
bug was fixed and guarded, but the results still have to be checked from the outside: a
downloaded folder can be mixed with the old sweep, contain a smoke run, or come back with
the seed bug if the guard was bypassed. This script checks the artefact itself, not the
code's intentions.

Checks:
  1. Folder is a full sweep: 5 arms x 2 models x 3 seeds, no extra run directories.
  2. No smoke leftovers: a run trained with a capped window count is not a result.
  3. train_windows differs per seed and matches the window manifest exactly. If all seeds
     share one count, the seed bug is back.
  4. No subject from val or test appears in that seed's training split.
  5. Per-run values are reported so the baseline can be compared with Experiment 2.

Run:
    python scripts/25_verify_ablation.py
    python scripts/25_verify_ablation.py --dir artifacts/ablation/seed42-1337-2024_30s
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WIN = ROOT / "artifacts" / "windows"
DEFAULT_ARMS = ["baseline", "no_clip", "clip_per_record", "norm_per_record", "no_norm", "no_filter"]
DEFAULT_MODELS = ["proposed", "simple_fusion", "ecg_only", "resp_only"]
SEEDS = [42, 1337, 2024]


def parse_run_name(name: str, known_models: list[str]) -> tuple[str, str, int]:
    arm_model, seed_s = name.rsplit("_seed", 1)
    for m in sorted(known_models, key=len, reverse=True):
        suffix = f"_{m}"
        if arm_model.endswith(suffix):
            return arm_model[:-len(suffix)], m, int(seed_s)
    arm, model = arm_model.rsplit("_", 1)
    return arm, model, int(seed_s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "artifacts" / "ablation"
                                       / "seed42-1337-2024_30s"))
    ap.add_argument("--duration", type=int, default=30)
    args = ap.parse_args()

    out = Path(args.dir)
    if not out.is_dir():
        raise SystemExit(f"not a directory: {out}")
    runs = out / "runs"
    if not runs.is_dir():
        raise SystemExit(f"no runs/ directory in {out}")

    run_meta = (json.loads((out / "ablation_run.json").read_text(encoding="utf-8"))
                if (out / "ablation_run.json").exists() else {})
    arms = run_meta.get("arms", DEFAULT_ARMS)
    models = run_meta.get("models", DEFAULT_MODELS)
    seeds = run_meta.get("seeds", SEEDS)

    stray_dirs = [p for p in out.iterdir() if p.is_dir() and p.name != "runs"]
    stray_dirs += [p for p in out.parent.iterdir() if p.is_dir() and p.name == "smoke"]

    manifest = pd.read_csv(WIN / f"windows_{args.duration}s.csv", low_memory=False)
    expected_windows = {s: int(((manifest.seed == s) & (manifest.split == "train")).sum())
                        for s in seeds}

    problems: list[str] = []
    found = sorted(p.name for p in runs.iterdir() if p.is_dir())
    expected = {f"{a}_{m}_seed{s}" for a in arms for m in models for s in seeds}

    print(f"=== Experiment {args.duration}s ablation artefact check ===")
    print(f"directory: {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
    print(f"run directories: {len(found)} (expected {len(expected)})\n")

    extra = sorted(set(found) - expected)
    missing = sorted(expected - set(found))
    if extra:
        problems.append(f"unexpected run directories (smoke run kept as a result?): {extra}")
    if missing:
        problems.append(f"missing run directories: {missing}")
    for p in stray_dirs:
        problems.append(f"smoke output present and must not be treated as a result: {p}")

    rows = []
    for name in found:
        metrics = list((runs / name).glob("metrics_*.json"))
        if not metrics:
            continue
        d = json.loads(metrics[0].read_text(encoding="utf-8"))
        arm, model, seed_i = parse_run_name(name, DEFAULT_MODELS)
        rows.append({"run": name, "arm": arm, "model": model, "seed": seed_i,
                     "train_windows": d.get("train_windows"),
                     "train_subjects": d.get("train_subjects"),
                     "best_epoch": d.get("best_epoch"),
                     "epochs_run": d.get("epochs_run"),
                     "recorded_seed": d.get("seed"),
                     "val_auc": d.get("val_overall", {}).get("roc_auc")})

    if not rows:
        raise SystemExit("no metrics_*.json found in any run directory")

    df = pd.DataFrame(rows).sort_values(["model", "arm", "seed"])

    w = df.groupby("seed").train_windows.agg(["min", "max", "nunique"])
    print("train windows per seed:")
    print(w.to_string())
    print(f"expected (from window manifest): {expected_windows}\n")

    # Compare ACROSS seeds. Within one seed every run shares a count, so a per-seed
    # nunique is always 1 and would flag nothing.
    per_seed_windows = df.groupby("seed").train_windows.first()
    if per_seed_windows.nunique() == 1:
        problems.append(
            f"all seeds trained on the same window count "
            f"({int(per_seed_windows.iloc[0])}); the seed bug is back")
    for seed, exp in expected_windows.items():
        got = df.loc[df.seed == seed, "train_windows"]
        if len(got) and int(got.iloc[0]) != exp:
            problems.append(f"seed {seed}: train_windows={int(got.iloc[0])} "
                            f"but the manifest has {exp}")

    capped = df[df.train_windows < df.groupby("seed").train_windows.transform("max")]
    if len(capped):
        problems.append(f"runs trained on a capped subset ({len(capped)}): "
                        f"{sorted(capped.run)[:5]}")

    # 4. subject isolation, recomputed from the manifest
    for seed in SEEDS:
        sub = manifest[manifest.seed == seed]
        train = set(sub[sub.split == "train"].subject_id)
        for split in ("val", "test"):
            overlap = train & set(sub[sub.split == split].subject_id)
            if overlap:
                problems.append(f"seed {seed}: {len(overlap)} {split} subjects in training: "
                                f"{sorted(overlap)}")

    # 5. baseline vs Experiment 2, same model and seed
    print("baseline vs Experiment 2 (test AUC, same model):")
    agg = ROOT / "artifacts" / "aggregate" / f"seed42-1337-2024_{args.duration}s"
    per_seed = agg / "test_per_seed.csv"
    base = pd.read_csv(out / "ablation_per_seed.csv")
    if per_seed.exists():
        e2 = pd.read_csv(per_seed)[["model", "seed", "test_roc_auc"]]
        e2 = e2.rename(columns={"test_roc_auc": "exp2_test_auc"})
        b = base[base.arm == "baseline"][["model", "seed", "test_roc_auc"]].copy()
        b = b.rename(columns={"test_roc_auc": "baseline_test_auc"})
        m = b.merge(e2, on=["model", "seed"], how="left")
        m["diff"] = (m.baseline_test_auc - m.exp2_test_auc).round(4)
        print(m.sort_values(["model", "seed"]).to_string(index=False))
        print("\nNote: Experiment 2 seed 42 and 1337 ran on CPU, seed 2024 on a T4.")
        print("Only the seed 2024 row is a same-device comparison. The other two carry a")
        print("device difference, so a small gap there is expected and not a failure.")
    else:
        print(f"  {per_seed} missing; cannot compare")

    print(f"\n=== verdict ===")
    if problems:
        for p in problems:
            print(f"FAIL  {p}")
        print("\nDo not interpret arm differences until these are fixed.")
        sys.exit(1)

    print("PASS  all structural checks")
    print(f"      every seed trained on its own split ({dict(w['max'])} windows)")
    print("      no val/test subject appears in training")
    print("\nArm differences may now be read, with the device note from above.")


if __name__ == "__main__":
    main()
