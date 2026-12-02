"""Score the same frozen checkpoints under both normalisations on the SAME test set.

This separates the two things bundled into lodo_minus_single:
   * the normalisation switch (frozen per-dataset stats vs per-record stats)
   * the cohort change (trained on the other dataset)

No training. CPU-only, a few minutes.
"""
import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from models import build  # noqa: E402

train_mod = import_module("15_train")
dataset_mod = import_module("08_dataset")
abl = import_module("23_ablation")

ROOT = SCRIPTS.parent
WIN = ROOT / "artifacts" / "windows"
DATASETS = ("UCDDB", "MIT-BIH_PSG", "Apnea-ECG")
SHORT_TAG = {"UCDDB": "UCDDB", "MIT-BIH_PSG": "PSG", "Apnea-ECG": "APN"}


class PerRecordDataset(dataset_mod.WindowDataset):
    def __init__(self, manifest, norm, duration, stats, **kw):
        super().__init__(manifest, norm, duration, **kw)
        self.stats = stats

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        out = {}
        for modality in ("ecg", "resp"):
            fs = dataset_mod.ECG_FS if modality == "ecg" else dataset_mod.RESP_FS
            x = self._signal(row.record_id, row.dataset, modality)
            start = int(round(row.window_start_s * fs))
            width = int(round(self.duration * fs))
            seg = x[start:start + width].astype(np.float32)
            if seg.shape[0] < width:
                seg = np.pad(seg, (0, width - seg.shape[0]), mode="constant")
            st = self.stats[row.record_id][modality]
            seg = (seg - st["mean"]) / max(st["std"], 1e-8)
            seg = np.clip(seg, -self.clip_c, self.clip_c)
            out[modality] = torch.from_numpy(seg).unsqueeze(0)
        out["label"] = torch.tensor(int(row.label), dtype=torch.long)
        return out


def loader(rows, norm, dur: int, stats=None):
    ds = (PerRecordDataset(rows, norm, dur, stats, cache_size=64) if stats
          else dataset_mod.WindowDataset(rows, norm, dur, cache_size=64))
    return DataLoader(ds, batch_size=train_mod.TRAIN_CFG["batch_size"], shuffle=False,
                      num_workers=0, drop_last=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=int, default=30)
    ap.add_argument("--dir", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    out = (Path(args.dir) if args.dir
           else ROOT / "artifacts" / "exp4" / f"seed42-1337-2024_{args.duration}s")
    device = train_mod.pick_device(args.device)
    manifest = pd.read_csv(WIN / f"windows_{args.duration}s.csv", low_memory=False)
    rows = []
    for seed in (42, 1337, 2024):
        norm = dataset_mod.load_norm(seed, args.duration)
        for target in DATASETS:
            base = manifest[manifest.seed == seed]
            test = base[base.split.eq("test") & base.dataset.eq(target)].reset_index(drop=True)
            recs = sorted(set(zip(test.record_id, test.dataset)))
            percall = abl.record_stats(recs, args.duration, source="main")

            for model in ("proposed", "ecg_only", "resp_only", "simple_fusion"):
                tag_single = f"single_{SHORT_TAG[target]}_{model}_seed{seed}"
                tag_lodo = f"lodo_{SHORT_TAG[target]}_{model}_seed{seed}"
                for label, tag in (("single", tag_single), ("lodo", tag_lodo)):
                    d = out / "runs" / tag
                    if not d.is_dir():
                        continue
                    ck = torch.load(train_mod.resolve_recorded(
                        str(next(d.glob("checkpoints/*.pt")))), map_location=device,
                        weights_only=False)
                    met = json.loads(next(d.glob("metrics_*.json")).read_text(encoding="utf-8"))
                    net = build(model, args.duration).to(device)
                    net.load_state_dict(ck["state_dict"])
                    thr = float(met.get("threshold", 0.5))
                    for nname, stats in (("per_record", percall), ("frozen_oracle", None)):
                        score, y, _ = train_mod.score_batches(
                            net, loader(test, norm, args.duration, stats=stats), device)
                        auc = train_mod.metrics_from_scores(y, score, thr)["roc_auc"]
                        rows.append(dict(target=target, model=model, seed=seed, trained_on=label,
                                         normalisation=nname, auc=round(float(auc), 4)))
                print(f"done {target} {model} seed{seed}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "exp4_norm_decomposition.csv", index=False)
    print()
    print(df.pivot_table(index=["target", "model", "seed"], columns=["trained_on", "normalisation"],
                         values="auc").to_string())


if __name__ == "__main__":
    main()
