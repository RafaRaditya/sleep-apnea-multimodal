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

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "exp4" / "seed42-1337-2024_30s"


def per_subject(frame: pd.DataFrame) -> float:
    vals = [roc_auc_score(g.label, g.score) for _, g in frame.groupby("subject_id")
            if g.label.nunique() > 1]
    return float(np.mean(vals)) if vals else float("nan")


def main() -> None:
    frozen = pd.read_csv(OUT / "exp4_frozen_metrics_pooled_vs_subject.csv")
    rows = []

    # single and lodo(frozen) already carry both metrics
    for _, r in frozen.iterrows():
        cfg = "single" if r.trained_on == "single" else "lodo"
        rows.append(dict(target=r.target, model=r.model, seed=int(r.seed), config=cfg,
                         pooled=float(r.pooled), subj=float(r.subj)))

    # combined: delivered predictions, per-subject computed here
    for d in sorted(p for p in (OUT / "runs").iterdir() if p.is_dir()):
        e = json.loads(next(d.glob("exp4_*.json")).read_text(encoding="utf-8"))
        if e["config"] != "combined":
            continue
        p = pd.read_csv(next(d.glob("test_predictions_*.csv")))
        rows.append(dict(target=e["target"], model=e["model"], seed=int(e["seed"]),
                         config="combined", pooled=float(e["test_roc_auc"]),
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
    out.to_csv(OUT / "exp4_contrast_summary.csv", index=False)

    print(out.to_string(index=False))
    print(f"\nwrote {OUT / 'exp4_contrast_summary.csv'}  ({len(out)} rows)")
    print("\nseed-level means, 4 models averaged within seed (n=3 per target):")
    for metric in ("pooled", "subj"):
        s = out.groupby(["target", "seed"])[
            [f"{metric}_combined-single", f"{metric}_lodo-single"]].mean()
        print(f"\n  {metric}:")
        print(s.round(4).to_string())
        print(s.groupby("target").agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main()
