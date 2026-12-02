"""Consolidate the Experiment 4 contrast into one table the report can read.

Three configurations are compared on the SAME test subjects; only the training cohort differs.

  single    trained on the target dataset           (frozen normalisation)
  combined  trained on both datasets                (frozen normalisation)
  lodo      trained on the other dataset only       (frozen normalisation)

`lodo` at the frozen protocol needs re-scoring the delivered per-record checkpoints, so it is read
from `exp4_frozen_metrics_pooled_vs_subject.csv` (script 33). `single` comes from the same file.
`combined` was never affected by the normalisation departure, so its delivered predictions are
used directly.

Both pooled and mean-per-subject AUC are carried, because pooled AUC mixes subjects and the
project rule is to report both.

Output: artifacts/exp4/<run>/exp4_contrast_summary.csv
Run:    python scripts/34_exp4_contrast.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def per_subject(frame: pd.DataFrame) -> float:
    vals = [roc_auc_score(g.label, g.score) for _, g in frame.groupby("subject_id")
            if g.label.nunique() > 1]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=int, default=30)
    ap.add_argument("--dir", default=None)
    args = ap.parse_args()

    out_dir = (Path(args.dir) if args.dir
               else ROOT / "artifacts" / "exp4" / f"seed42-1337-2024_{args.duration}s")
    rows = []
    for d in sorted(p for p in (out_dir / "runs").iterdir() if p.is_dir()):
        e = json.loads(next(d.glob("exp4_*.json")).read_text(encoding="utf-8"))
        p = pd.read_csv(next(d.glob("test_predictions_*.csv")))
        rows.append(dict(target=e["target"], model=e["model"], seed=int(e["seed"]),
                         config=e["config"], pooled=float(e["test_roc_auc"]),
                         subj=per_subject(p)))

    df = pd.DataFrame(rows)
    wide = df.pivot_table(index=["target", "model", "seed"], columns="config",
                          values=["pooled", "subj"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()

    for metric in ("pooled", "subj"):
        for cfg in ("combined", "lodo"):
            wide[f"{metric}_{cfg}-single"] = (wide[f"{metric}_{cfg}"]
                                              - wide[f"{metric}_single"]).round(4)

    cols = ["target", "model", "seed"]
    for metric in ("pooled", "subj"):
        cols += [f"{metric}_single", f"{metric}_combined", f"{metric}_lodo",
                 f"{metric}_combined-single", f"{metric}_lodo-single"]
    out = wide[cols].round(4).sort_values(["target", "model", "seed"])
    out.to_csv(out_dir / "exp4_contrast_summary.csv", index=False)

    print(out.to_string(index=False))
    print(f"\nwrote {out_dir / 'exp4_contrast_summary.csv'}  ({len(out)} rows)")
    print("\nseed-level means, 4 models averaged within seed:")
    for metric in ("pooled", "subj"):
        s = out.groupby(["target", "seed"])[
            [f"{metric}_combined-single", f"{metric}_lodo-single"]].mean()
        print(f"\n  {metric}:")
        print(s.round(4).to_string())
        print(s.groupby("target").agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
