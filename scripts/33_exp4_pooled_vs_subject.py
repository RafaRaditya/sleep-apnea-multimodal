"""Does the LODO cohort effect survive a per-subject metric instead of pooled AUC?

Pooled AUC mixes subjects; with 2 (PSG) or 4 (UCDDB) test subjects, a single high-prevalence
subject can carry it. Re-scores frozen checkpoints and reports both metrics.
"""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

SCRIPTS = Path(r"C:\Users\MyBook PRO K7\Desktop\KULIAH\Research_v2\scripts")
sys.path.insert(0, str(SCRIPTS))
from models import build  # noqa: E402

train_mod = import_module("15_train")
dataset_mod = import_module("08_dataset")

ROOT = Path(r"C:\Users\MyBook PRO K7\Desktop\KULIAH\Research_v2")
OUT = ROOT / "artifacts" / "exp4" / "seed42-1337-2024_30s"
WIN = ROOT / "artifacts" / "windows"
DUR = 30
DATASETS = ("UCDDB", "MIT-BIH_PSG")
device = torch.device("cpu")

manifest = pd.read_csv(WIN / f"windows_{DUR}s.csv", low_memory=False)
rows = []
for seed in (42, 1337, 2024):
    norm = dataset_mod.load_norm(seed, DUR)
    for target in DATASETS:
        base = manifest[manifest.seed == seed]
        test = base[base.split.eq("test") & base.dataset.eq(target)].reset_index(drop=True)
        for model in ("proposed", "ecg_only", "resp_only", "simple_fusion"):
            for trained_on in ("single", "lodo"):
                tag = f"{trained_on}_{target}_{model}_seed{seed}".replace("MIT-BIH_PSG", "PSG")
                d = OUT / "runs" / tag
                if not d.is_dir():
                    continue
                ck = torch.load(train_mod.resolve_recorded(
                    str(next(d.glob("checkpoints/*.pt")))), map_location=device,
                    weights_only=False)
                net = build(model, DUR).to(device)
                net.load_state_dict(ck["state_dict"])
                ds = dataset_mod.WindowDataset(test, norm, DUR, cache_size=64)
                ld = DataLoader(ds, batch_size=train_mod.TRAIN_CFG["batch_size"],
                                shuffle=False, num_workers=0, drop_last=False)
                score, y, _ = train_mod.score_batches(net, ld, device)
                per = []
                for sid, idx in test.groupby("subject_id").groups.items():
                    ii = np.asarray(sorted(idx))
                    yy, ss = y[ii], score[ii]
                    per.append(roc_auc_score(yy, ss) if len(set(yy)) > 1 else np.nan)
                rows.append(dict(target=target, model=model, seed=seed,
                                 trained_on=trained_on,
                                 pooled=round(float(roc_auc_score(y, score)), 4),
                                 subj=round(float(np.nanmean(per)), 4)))
            print("done", target, model, seed, flush=True)

df = pd.DataFrame(rows)
df.to_csv(OUT / "exp4_frozen_metrics_pooled_vs_subject.csv", index=False)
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
print("=== sign of every cell ===")
print(f"pooled: {int((w.pooled_delta > 0).sum())}/24 positive | "
      f"subj: {int((w.subj_delta > 0).sum())}/24 positive")
print()
print("=== per target x model (mean over seeds) ===")
print(w.groupby(["target", "model"])[["pooled_delta", "subj_delta"]].mean().round(4).to_string())
print()
print("correlation pooled_delta vs subj_delta:",
      round(float(w.pooled_delta.corr(w.subj_delta)), 3))
