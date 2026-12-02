"""Does the LODO cohort effect survive a per-subject metric instead of pooled AUC?

Pooled AUC mixes subjects; with 2 (PSG) or 4 (UCDDB) test subjects, a single high-prevalence
subject can carry it. Re-scores frozen checkpoints and reports both metrics.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("UCDDB", "MIT-BIH_PSG", "Apnea-ECG")
SHORT_TAG = {"UCDDB": "UCDDB", "MIT-BIH_PSG": "PSG", "Apnea-ECG": "APN"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=int, default=30)
    ap.add_argument("--dir", default=None)
    args = ap.parse_args()

    out = (Path(args.dir) if args.dir
           else ROOT / "artifacts" / "exp4" / f"seed42-1337-2024_{args.duration}s")
    rows = []
    for seed in (42, 1337, 2024):
        for target in DATASETS:
            for model in ("proposed", "ecg_only", "resp_only", "simple_fusion"):
                for trained_on in ("single", "combined", "lodo"):
                    tag = f"{trained_on}_{SHORT_TAG[target]}_{model}_seed{seed}"
                    d = out / "runs" / tag
                    if not d.is_dir():
                        continue
                    pred = pd.read_csv(d / f"test_predictions_{model}.csv")
                    per = [roc_auc_score(g.label, g.score)
                           for _, g in pred.groupby("subject_id") if g.label.nunique() > 1]
                    rows.append(dict(
                        target=target, model=model, seed=seed, trained_on=trained_on,
                        pooled=round(float(roc_auc_score(pred.label, pred.score)), 4),
                        subj=round(float(np.mean(per)), 4) if per else float("nan"),
                    ))

    df = pd.DataFrame(rows)
    df.to_csv(out / "exp4_metrics_pooled_vs_subject.csv", index=False)
    w = df.pivot_table(index=["target", "model", "seed"], columns="trained_on",
                       values=["pooled", "subj"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reset_index()
    w["pooled_delta"] = w.pooled_lodo - w.pooled_single
    w["subj_delta"] = w.subj_lodo - w.subj_single

    print("\n=== seed-level means (4 models within seed) ===")
    s = w.groupby(["target", "seed"])[["pooled_delta", "subj_delta"]].mean().round(4)
    print(s.to_string())
    print()
    print(s.groupby("target").agg(["mean", "std"]).round(4).to_string())
    print()
    print("=== per target x model (mean over seeds) ===")
    print(w.groupby(["target", "model"])[["pooled_delta", "subj_delta"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
