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

import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from models import build  # noqa: E402

train_mod = import_module("15_train")
dataset_mod = import_module("08_dataset")

ROOT = SCRIPTS.parent
OUT = ROOT / "artifacts" / "exp4" / "seed42-1337-2024_30s"
WIN = ROOT / "artifacts" / "windows"
DUR = 30
DATASETS = ("UCDDB", "MIT-BIH_PSG")
N_BOOT = 2000
RNG_SEED = 20261129


def frozen_predictions(seed: int, target: str, model: str, tag: str,
                       manifest: pd.DataFrame, norm: dict,
                       device: torch.device) -> pd.DataFrame:
    """Re-score a LODO run on the frozen protocol and persist the predictions."""
    d = OUT / "runs" / tag
    base = manifest[manifest.seed == seed]
    test = base[base.split.eq("test") & base.dataset.eq(target)].reset_index(drop=True)
    ck = torch.load(train_mod.resolve_recorded(str(next(d.glob("checkpoints/*.pt")))),
                    map_location=device, weights_only=False)
    # The checkpoint carries weights and epoch metadata but not the frozen threshold; that was
    # chosen on validation and recorded in metrics_<model>.json by train_one.
    metrics = json.loads(next(d.glob("metrics_*.json")).read_text(encoding="utf-8"))
    threshold = float(metrics["threshold"])
    net = build(model, DUR).to(device)
    net.load_state_dict(ck["state_dict"])
    ds = dataset_mod.WindowDataset(test, norm, DUR, cache_size=64)
    ld = DataLoader(ds, batch_size=train_mod.TRAIN_CFG["batch_size"], shuffle=False,
                    num_workers=0, drop_last=False)
    score, y, _ = train_mod.score_batches(net, ld, device)
    frame = pd.DataFrame({"subject_id": test.subject_id.to_numpy(), "label": y,
                          "score": score, "pred": (score >= threshold).astype(int)})
    frame.to_csv(d / f"test_predictions_frozen_{model}.csv", index=False)
    return frame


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
    device = torch.device("cpu")
    manifest = pd.read_csv(WIN / f"windows_{DUR}s.csv", low_memory=False)
    rng = np.random.default_rng(RNG_SEED)
    rows = []

    for seed in (42, 1337, 2024):
        norm = dataset_mod.load_norm(seed, DUR)
        for target in DATASETS:
            for model in ("proposed", "ecg_only", "resp_only", "simple_fusion"):
                for config in ("single", "combined", "lodo"):
                    tag = (f"{config}_{target}_{model}_seed{seed}"
                           .replace("MIT-BIH_PSG", "PSG"))
                    d = OUT / "runs" / tag
                    if not d.is_dir():
                        continue
                    frozen_file = d / f"test_predictions_frozen_{model}.csv"
                    if config == "lodo":
                        frame = (pd.read_csv(frozen_file) if frozen_file.exists()
                                 else frozen_predictions(seed, target, model, tag,
                                                         manifest, norm, device))
                    else:
                        frame = pd.read_csv(next(d.glob("test_predictions_*.csv")))
                    res = boot(frame, rng)
                    rows.append(dict(target=target, config=config, model=model, seed=seed,
                                     normalisation="frozen", **res))
            print("done", target, seed, flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "exp4_bootstrap_by_seed.csv", index=False)

    print(f"\nwrote {OUT / 'exp4_bootstrap_by_seed.csv'}  ({len(df)} rows, {N_BOOT} resamples)")
    print("\n--- does the interval mean anything? ---")
    for (tgt, cfg), g in df.groupby(["target", "config"]):
        print(f"  {tgt:12s} {cfg:9s} subjects={sorted(g.n_subjects.unique())} "
              f"distinct_resamples={sorted(g.distinct_resamples.unique())}")

    print("\n--- context: point estimates, mean over seeds (per-subject AUC) ---")
    print(df.groupby(["target", "config"])[["pooled_median", "subj_median"]]
          .mean().round(4).to_string())


if __name__ == "__main__":
    main()
