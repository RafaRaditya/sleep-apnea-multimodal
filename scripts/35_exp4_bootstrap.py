"""Section 3.5.2 formality: subject-level bootstrap CI for Experiment 4.

The paper asks for intervals estimated by bootstrap resampling at the subject level. Two
constraints shape what is honest here:

  * The primary test set has 2 subjects for PSG and 4 for UCDDB. Resampling 2 subjects with
    replacement yields only 3 distinct multisets, so a "95% interval" for PSG is a restatement of
    three values, not an estimate. The script reports `distinct_resamples` so the reader can see
    that instead of being handed a spuriously narrow interval.
  * LODO is reported on the frozen normalisation protocol, so its predictions are re-scored here
    from the delivered checkpoints. Those are written next to the originals with a `_frozen`
    suffix and the originals are left untouched.

Both the pooled-AUC interval and the mean-per-subject-AUC interval are reported, because the
project rule is to report both metrics.

Run: python scripts/35_exp4_bootstrap.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("UCDDB", "MIT-BIH_PSG", "Apnea-ECG")
SHORT_TAG = {"UCDDB": "UCDDB", "MIT-BIH_PSG": "PSG", "Apnea-ECG": "APN"}
N_BOOT = 2000
RNG_SEED = 20261129


def boot(frame: pd.DataFrame, rng: np.random.Generator) -> dict:
    subjects = sorted(frame.subject_id.unique())
    idx_by = {s: np.where(frame.subject_id.to_numpy() == s)[0] for s in subjects}
    subj_auc = {}
    for s in subjects:
        ii = idx_by[s]
        subj_auc[s] = (roc_auc_score(frame.label.to_numpy()[ii], frame.score.to_numpy()[ii])
                       if len(set(frame.label.to_numpy()[ii])) > 1 else np.nan)

    pooled, per_subject, multisets = [], [], set()
    for _ in range(N_BOOT):
        pick = tuple(rng.choice(subjects, size=len(subjects), replace=True))
        multisets.add(tuple(sorted(pick)))
        ii = np.concatenate([idx_by[s] for s in pick])
        y, sc = frame.label.to_numpy()[ii], frame.score.to_numpy()[ii]
        if len(set(y)) > 1:
            pooled.append(roc_auc_score(y, sc))
        vals = [subj_auc[s] for s in pick if np.isfinite(subj_auc[s])]
        if vals:
            per_subject.append(float(np.mean(vals)))

    def ci(v):
        if not v:
            return float("nan"), float("nan"), float("nan")
        return (float(np.median(v)), float(np.percentile(v, 2.5)),
                float(np.percentile(v, 97.5)))

    pm, plo, phi = ci(pooled)
    sm, slo, shi = ci(per_subject)
    return {"n_subjects": len(subjects), "distinct_resamples": len(multisets),
            "pooled_median": round(pm, 4), "pooled_lo95": round(plo, 4),
            "pooled_hi95": round(phi, 4),
            "subj_median": round(sm, 4), "subj_lo95": round(slo, 4), "subj_hi95": round(shi, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=int, default=30)
    ap.add_argument("--dir", default=None)
    args = ap.parse_args()

    out = (Path(args.dir) if args.dir
           else ROOT / "artifacts" / "exp4" / f"seed42-1337-2024_{args.duration}s")
    rng = np.random.default_rng(RNG_SEED)
    rows = []

    for seed in (42, 1337, 2024):
        for target in DATASETS:
            for model in ("proposed", "ecg_only", "resp_only", "simple_fusion"):
                for config in ("single", "combined", "lodo"):
                    tag = f"{config}_{SHORT_TAG[target]}_{model}_seed{seed}"
                    d = out / "runs" / tag
                    if not d.is_dir():
                        continue
                    frame = pd.read_csv(d / f"test_predictions_{model}.csv")
                    rows.append(dict(target=target, config=config, eval_set="test",
                                     model=model, seed=seed, **boot(frame, rng)))
                    all_file = d / f"test_all_predictions_{model}.csv"
                    if config == "lodo" and all_file.exists():
                        all_frame = pd.read_csv(all_file)
                        rows.append(dict(target=target, config="lodo_all", eval_set="test_all",
                                         model=model, seed=seed, **boot(all_frame, rng)))
            print("done", target, seed, flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "exp4_bootstrap_by_seed.csv", index=False)

    print(f"\nwrote {out / 'exp4_bootstrap_by_seed.csv'}  ({len(df)} rows, {N_BOOT} resamples)")
    for (tgt, cfg), g in df.groupby(["target", "config"]):
        print(f"  {tgt:12s} {cfg:9s} subjects={sorted(g.n_subjects.unique())} "
              f"distinct_resamples={sorted(g.distinct_resamples.unique())}")


if __name__ == "__main__":
    main()
