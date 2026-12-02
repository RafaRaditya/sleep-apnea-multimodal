"""Stage 7e-1: gate Experiment 4 before any number is quoted.

Same principle as 25_verify_ablation.py: check the artefact, not the code's intentions.
Experiment 3 was invalidated by a cohort that did not match what was claimed, so this script
re-derives the expected cohort from the window manifest and compares it with what each run
actually trained on.

Checks:
  1. Every expected (target, config, model, seed) cell exists, and nothing extra.
  2. Reported train_subjects/train_datasets match the manifest for that config and target.
  3. No subject from val, test, or (for LODO) the full held-out dataset appears in training.
  4. Every run carries weights_sha256, the field only the fixed code writes.
  5. The primary test set is the same subjects for single/combined/lodo within a target.
  6. Prints the controlled comparison so the cohort effect can be read directly.

Run:
    python scripts/27_verify_exp4.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WIN = ROOT / "artifacts" / "windows"
DATASETS = ("UCDDB", "MIT-BIH_PSG", "Apnea-ECG")
SHORT_TAG = {"UCDDB": "UCDDB", "MIT-BIH_PSG": "PSG", "Apnea-ECG": "APN"}
MODELS = ("proposed", "simple_fusion", "ecg_only", "resp_only")
CONFIGS = ("single", "combined", "lodo")
SEEDS = (42, 1337, 2024)


def expected_cohort(config: str, target: str, m: pd.DataFrame, seed: int,
                    all_datasets: tuple[str, ...]) -> tuple[int, set]:
    base = m[(m.seed == seed) & (m.split == "train")]
    if config == "single":
        sub, ds = base[base.dataset == target], {target}
    elif config == "combined":
        sub, ds = base[base.dataset.isin(all_datasets)], set(all_datasets)
    elif config == "lodo":
        others = set(all_datasets) - {target}
        sub, ds = base[base.dataset.isin(others)], others
    else:
        raise ValueError(config)
    return int(sub.subject_id.nunique()), ds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "artifacts" / "exp4"
                                       / "seed42-1337-2024_30s"))
    ap.add_argument("--duration", type=int, default=30)
    args = ap.parse_args()

    out = Path(args.dir)
    runs = out / "runs"
    if not runs.is_dir():
        raise SystemExit(f"no runs/ directory in {out}")

    run_meta = (json.loads((out / "exp4_run.json").read_text(encoding="utf-8"))
                if (out / "exp4_run.json").exists() else {})
    targets = tuple(run_meta.get("targets", DATASETS))
    configs = tuple(run_meta.get("configs", CONFIGS))
    models = tuple(run_meta.get("models", MODELS))
    seeds = tuple(run_meta.get("seeds", SEEDS))

    manifest = pd.read_csv(WIN / f"windows_{args.duration}s.csv", low_memory=False)
    found = sorted(p.name for p in runs.iterdir() if p.is_dir())
    expected = {f"{cfg}_{SHORT_TAG[tgt]}_{model}_seed{seed}"
                for tgt in targets for cfg in configs for model in models for seed in seeds}

    problems: list[str] = []
    stray = [p.name for p in out.iterdir() if p.is_dir() and p.name != "runs"]
    stray += [p.name for p in out.parent.iterdir() if p.is_dir() and p.name == "_smoke"]

    print(f"=== Experiment 4 artefact check ({args.duration}s) ===")
    print(f"directory: {out}")
    print(f"run directories: {len(found)} (expected {len(expected)})\n")

    if missing := sorted(expected - set(found)):
        problems.append(f"missing {len(missing)} run directories: {missing[:5]}")
    if extra := sorted(set(found) - expected):
        problems.append(f"{len(extra)} unexpected run directories: {extra[:5]}")
    for name in stray:
        problems.append(f"smoke output present, not a result: {name}")

    rows = []
    for name in found:
        exp = list((runs / name).glob("exp4_*.json"))
        met = list((runs / name).glob("metrics_*.json"))
        if not exp:
            problems.append(f"{name}: no exp4_*.json")
            continue
        d = json.loads(exp[0].read_text(encoding="utf-8"))
        d["run"] = name
        d["has_weights_sha256"] = bool(
            met and json.loads(met[0].read_text(encoding="utf-8")).get("weights_sha256"))
        rows.append(d)

    if not rows:
        raise SystemExit("no exp4_*.json found")

    df = pd.DataFrame(rows)
    df["target_short"] = df.target.replace(SHORT_TAG)

    for _, r in df.iterrows():
        n_exp, ds_exp = expected_cohort(r.config, r.target, manifest, int(r.seed), DATASETS)
        if int(r.train_subjects) != n_exp:
            problems.append(f"{r.run}: train_subjects={r.train_subjects} expected {n_exp}")
        if set(str(r.train_datasets).split("+")) != ds_exp:
            problems.append(f"{r.run}: train_datasets={r.train_datasets} expected {ds_exp}")
        if r.config == "lodo" and r.get("eval_norm") == "frozen":
            problems.append(f"{r.run}: LODO used target-cohort frozen norm stats (leakage)")

        seed_rows = manifest[manifest.seed == r.seed]
        train_ds = str(r.train_datasets).split("+")
        train = set(seed_rows[(seed_rows.split == "train")
                              & seed_rows.dataset.isin(train_ds)].subject_id)
        tgt_rows = seed_rows[seed_rows.dataset == r.target]
        scored = ["val", "test"] if r.config == "single" else ["test"]
        for split in scored:
            overlap = train & set(tgt_rows[tgt_rows.split == split].subject_id)
            if overlap:
                problems.append(f"{r.run}: {len(overlap)} {split} subjects in training: "
                                f"{sorted(overlap)[:4]}")
        if r.config == "lodo":
            overlap_all = train & set(tgt_rows.subject_id)
            if overlap_all:
                problems.append(f"{r.run}: LODO trained on target subjects {sorted(overlap_all)[:4]}")

    no_prov = df[~df.has_weights_sha256]
    if len(no_prov):
        problems.append(f"{len(no_prov)} runs lack weights_sha256 (old code?): "
                        f"{sorted(no_prov.run)[:4]}")

    # 5: the controlled comparison needs the same test set across CONFIGS. Different seeds
    # have different test splits by design, so the check is within (target, seed).
    print("primary test set per (target, seed): must be constant across configs:")
    for (tgt, seed), g in df.groupby(["target", "seed"]):
        sizes = g.test_windows.astype(int).unique()
        subs = g.test_subjects.astype(int).unique()
        print(f"  {tgt:12s} seed {int(seed):5d} windows={sorted(sizes)} subjects={sorted(subs)}")
        if len(sizes) > 1 or len(subs) > 1:
            problems.append(f"{tgt} seed {seed}: test set differs across configs "
                            f"(windows {sorted(sizes)}, subjects {sorted(subs)})")

    # 6: the result the experiment exists to produce
    print("\ncontrolled comparison (same test subjects; only the cohort differs):")
    controlled = []
    for (tgt, model), g in df.groupby(["target", "model"]):
        for seed, sg in g.groupby("seed"):
            idx = sg.set_index("config")
            if "single" not in idx.index:
                continue
            row = {"target": tgt, "model": model, "seed": seed}
            for cfg in CONFIGS:
                if cfg in idx.index:
                    row[f"{cfg}_test"] = round(float(idx.loc[cfg, "test_roc_auc"]), 4)
            if "combined" in idx.index:
                row["combined-single"] = round(
                    float(idx.loc["combined", "test_roc_auc"]
                          - idx.loc["single", "test_roc_auc"]), 4)
            if "lodo" in idx.index:
                row["lodo-single"] = round(
                    float(idx.loc["lodo", "test_roc_auc"]
                          - idx.loc["single", "test_roc_auc"]), 4)
            controlled.append(row)
    cdf = pd.DataFrame(controlled)
    if len(cdf):
        print(cdf.sort_values(["target", "model", "seed"]).to_string(index=False))
        print("\ncentered on single (mean over seeds):")
        print(cdf.groupby(["target", "model"])[
            [c for c in cdf.columns if c.endswith("-single")]
        ].agg(["mean", "std"]).round(4).to_string())

    print("\n=== verdict ===")
    if problems:
        for p in problems[:20]:
            print(f"FAIL  {p}")
        if len(problems) > 20:
            print(f"... {len(problems) - 20} more")
        print("\nDo not interpret cohort effects until these are fixed.")
        sys.exit(1)
    print(f"PASS  {len(df)} runs, cohorts match the manifest, nothing scored was trained on")
    print("      every run carries weights_sha256 (fixed code confirmed)")


if __name__ == "__main__":
    main()
