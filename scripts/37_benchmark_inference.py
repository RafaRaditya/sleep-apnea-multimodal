"""Stage 7g: per-window inference benchmark for Section 3.5.3.

The timing recorded during the test pass (``16_test.py``) is a single un-synchronised
pass over the test loader, so it mixes data loading with compute and, on CUDA, can
stop before the kernels finish. That is not a benchmark. This script measures the
same quantity the paper asks for -- inference time per window, parameter count, both
durations, proposed and baselines -- under a protocol that is stated with the numbers:

  * inputs are materialised once, so the timing excludes signal loading;
  * a warm-up pass runs before any measurement;
  * every timed pass is followed by ``torch.cuda.synchronize()`` on CUDA;
  * ``--repeats`` timed passes are taken and the per-window times are summarised by
    mean, SD, and median, instead of a single flattering number;
  * device, PyTorch version, batch size, window count, warm-up, and repeat count are
    written next to the result.

Inputs are validation windows, never test: timing does not need test data, and using
it would blur the "test read once" rule. Checkpoints are used as frozen.

Run (CPU, local):
    python scripts/37_benchmark_inference.py

Run (Colab T4, matching the training device):
    python scripts/37_benchmark_inference.py --device cuda --repeats 30

Outputs:
    artifacts/aggregate/inference_benchmark.csv      one row per (seed, duration, model)
    artifacts/aggregate/inference_benchmark_meta.json protocol and hardware
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from models import build, n_params  # noqa: E402

train_mod = import_module("15_train")
dataset_mod = import_module("08_dataset")

ROOT = SCRIPTS.parent
ART = ROOT / "artifacts"
WIN = ART / "windows"
OUT = ART / "aggregate"
DURATIONS = (10, 30)
SEEDS = (42, 1337, 2024)


def pick_rows(seed: int, duration: int, n_windows: int) -> pd.DataFrame:
    manifest = pd.read_csv(WIN / f"windows_{duration}s.csv", low_memory=False)
    rows = manifest[(manifest.seed == seed) & (manifest.split == "val")].reset_index(drop=True)
    if rows.empty:
        raise SystemExit(f"no validation windows for seed={seed} duration={duration}s")
    if len(rows) > n_windows:
        idx = np.linspace(0, len(rows) - 1, n_windows).astype(int)
        rows = rows.iloc[idx].reset_index(drop=True)
    return rows


def materialise(rows: pd.DataFrame, norm: dict, duration: int,
                device: torch.device, batch_size: int):
    ds = dataset_mod.WindowDataset(rows, norm, duration, cache_size=64)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0,
                        drop_last=False)
    ecg, resp = [], []
    for batch in loader:
        ecg.append(batch["ecg"])
        resp.append(batch["resp"])
    return torch.cat(ecg).to(device), torch.cat(resp).to(device)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def measure(model: torch.nn.Module, ecg: torch.Tensor, resp: torch.Tensor,
            device: torch.device, batch_size: int, warmup: int, repeats: int) -> dict:
    model.eval()
    n = ecg.shape[0]

    for _ in range(warmup):
        for i in range(0, n, batch_size):
            model(ecg[i:i + batch_size], resp[i:i + batch_size])
        sync(device)

    per_window_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for i in range(0, n, batch_size):
            model(ecg[i:i + batch_size], resp[i:i + batch_size])
        sync(device)
        per_window_ms.append((time.perf_counter() - t0) * 1000 / n)

    return {
        "windows": n,
        "batches": int(np.ceil(n / batch_size)),
        "ms_per_window_mean": round(statistics.fmean(per_window_ms), 4),
        "ms_per_window_sd": round(statistics.stdev(per_window_ms), 4) if len(per_window_ms) > 1 else 0.0,
        "ms_per_window_median": round(statistics.median(per_window_ms), 4),
        "ms_per_window_min": round(min(per_window_ms), 4),
    }


def device_label(device: torch.device) -> tuple[str, str]:
    if device.type == "cuda":
        return "cuda", torch.cuda.get_device_name(device)
    return "cpu", f"{platform.processor() or platform.machine()} | {platform.machine()}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,1337,2024")
    ap.add_argument("--durations", default="10,30")
    ap.add_argument("--models", default="proposed,ecg_only,resp_only,simple_fusion")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--windows", type=int, default=512,
                    help="validation windows materialised once and reused for every pass")
    ap.add_argument("--warmup", type=int, default=3, help="untimed passes before measuring")
    ap.add_argument("--repeats", type=int, default=20, help="timed passes")
    ap.add_argument("--out", default=str(OUT / "inference_benchmark.csv"))
    ap.add_argument("--train-root", default=str(ART / "train"),
                    help="root directory containing seed<seed>_<duration>s/frozen.json")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    durations = [int(d) for d in args.durations.split(",") if d.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    device = train_mod.pick_device(args.device)
    kind, name = device_label(device)
    train_root = Path(args.train_root).resolve()

    rows = []
    for duration in durations:
        for seed in seeds:
            frozen_path = train_root / f"seed{seed}_{duration}s" / "frozen.json"
            if not frozen_path.exists():
                print(f"missing freeze record, skipped: {frozen_path}", flush=True)
                continue
            frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
            norm = dataset_mod.load_norm(seed, duration)
            val_rows = pick_rows(seed, duration, args.windows)
            ecg, resp = materialise(val_rows, norm, duration, device, args.batch_size)

            for model_name in models:
                if model_name not in frozen["models"]:
                    print(f"{model_name} not frozen for seed={seed} {duration}s, skipped", flush=True)
                    continue
                ckpt_path = train_mod.resolve_recorded(frozen["models"][model_name]["checkpoint"])
                ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
                model = build(model_name, duration).to(device)
                model.load_state_dict(ckpt["state_dict"])
                res = measure(model, ecg, resp, device, args.batch_size,
                              args.warmup, args.repeats)
                rows.append({
                    "seed": seed, "duration_s": duration, "model": model_name,
                    "params": n_params(model), "device": kind, "device_name": name,
                    "batch_size": args.batch_size, "warmup": args.warmup,
                    "repeats": args.repeats, **res,
                })
                print(f"{duration:>2}s seed={seed:<5} {model_name:<14} "
                      f"{res['ms_per_window_median']:.4f} ms/window (median, "
                      f"mean {res['ms_per_window_mean']:.4f} ± {res['ms_per_window_sd']:.4f})",
                      flush=True)

    if not rows:
        raise SystemExit("nothing was measured")

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    meta = {
        "protocol": {
            "inputs": "validation windows, materialised once; data loading excluded",
            "warmup_passes": args.warmup,
            "timed_passes": args.repeats,
            "aggregation": "per-window time within each pass; mean, SD, median across passes",
            "synchronisation": "torch.cuda.synchronize() after every pass on CUDA",
            "batch_size": args.batch_size,
            "windows": args.windows,
        },
        "device": {"type": kind, "name": name},
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "run_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoints": "frozen validation checkpoints, used unchanged",
    }
    (out.parent / "inference_benchmark_meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\nwrote {train_mod.rel_or_abs(out)} ({len(df)} rows)")
    print(f"device: {kind} | {name} | torch {torch.__version__}")
    print("Section 3.5.3 needs the device stated with the numbers; rerun this script "
          "with --device cuda to obtain T4 timings.")


if __name__ == "__main__":
    main()
