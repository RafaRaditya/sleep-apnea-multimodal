"""Section 3.5.3: parameter count and inference time per window.

Consumes the benchmark written by ``37_benchmark_inference.py``, not the incidental
timing recorded during the test pass. The benchmark materialises inputs once, warms
up, synchronises CUDA after each pass, and repeats; this script only tabulates it.

Parameter count is NOT identical across durations: the positional embeddings are
learned and sized to the token count, so 50 tokens (10 s) versus 150 (30 s) gives
e.g. 217,602 vs 230,402 for ``proposed``. The 10 s setting therefore saves both
compute per window and a small number of parameters, not compute alone.

Timing is per window on the device named in the table. It is not an isolated
hardware benchmark and it is not a claim of real-time operation. Run the benchmark
on the device you intend to report; do not mix devices in one column.

Run: python scripts/36_efficiency_table.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
BENCH = ART / "aggregate" / "inference_benchmark.csv"
META = ART / "aggregate" / "inference_benchmark_meta.json"
OUT = ART / "aggregate" / "efficiency_table.csv"
SOURCES = {
    "10s": ART / "aggregate" / "seed42-1337-2024_10s" / "test_per_seed.csv",
    "30s": ART / "aggregate" / "seed42-1337-2024_30s" / "test_per_seed.csv",
}


def main() -> None:
    if not BENCH.exists():
        raise SystemExit(
            f"missing {BENCH.relative_to(ROOT)}; run scripts/37_benchmark_inference.py first")

    bench = pd.read_csv(BENCH)
    rows = []
    for (model, duration), g in bench.groupby(["model", "duration_s"]):
        devices = sorted(g.device.unique())
        names = sorted(g.device_name.unique())
        if len(devices) > 1 or len(names) > 1:
            raise SystemExit(f"{model} {duration}s mixes devices: {names}")
        rows.append({
            "model": model,
            "duration": f"{duration}s",
            "params_k": round(g.params.iloc[0] / 1000, 1),
            "device": devices[0],
            "device_name": names[0],
            "batch_size": int(g.batch_size.iloc[0]),
            "windows": int(g.windows.iloc[0]),
            "warmup": int(g.warmup.iloc[0]),
            "repeats": int(g.repeats.iloc[0]),
            "n_seeds": int(g.seed.nunique()),
            "ms_per_window_mean": round(g.ms_per_window_median.mean(), 4),
            "ms_per_window_sd": round(g.ms_per_window_median.std(ddof=1), 4),
            "ms_within_seed_sd": round(g.ms_per_window_sd.mean(), 4),
        })
    summary = pd.DataFrame(rows).sort_values(["model", "duration"]).reset_index(drop=True)

    auc = []
    for label, path in SOURCES.items():
        if not path.exists():
            print(f"missing, AUC column skipped: {path.relative_to(ROOT)}")
            continue
        d = pd.read_csv(path)[["model", "test_roc_auc"]].copy()
        d["duration"] = label
        auc.append(d.groupby(["model", "duration"], as_index=False).test_roc_auc
                   .mean().round(4))
    auc = pd.concat(auc, ignore_index=True) if auc else pd.DataFrame(
        columns=["model", "duration", "test_roc_auc"])

    merged = summary.merge(auc, on=["model", "duration"], how="left")
    wide = merged.pivot(index="model", columns="duration",
                        values=["params_k", "ms_per_window_mean", "ms_per_window_sd",
                                "test_roc_auc"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()
    meta = merged.groupby("model")[["device", "device_name", "batch_size",
                                    "warmup", "repeats", "n_seeds"]].first().reset_index()
    wide = wide.merge(meta, on="model", how="left")
    wide["ms_ratio_30_over_10"] = (wide["ms_per_window_mean_30s"]
                                   / wide["ms_per_window_mean_10s"]).round(2)
    wide["auc_change_30_minus_10"] = (wide["test_roc_auc_30s"]
                                      - wide["test_roc_auc_10s"]).round(4)
    columns = ["model",
               "params_k_10s", "params_k_30s",
               "ms_per_window_mean_10s", "ms_per_window_sd_10s",
               "ms_per_window_mean_30s", "ms_per_window_sd_30s",
               "ms_ratio_30_over_10",
               "test_roc_auc_10s", "test_roc_auc_30s", "auc_change_30_minus_10",
               "device", "device_name", "batch_size", "warmup", "repeats", "n_seeds"]
    wide = wide[[c for c in columns if c in wide.columns]]
    wide = wide.sort_values("test_roc_auc_30s", ascending=False)

    summary.to_csv(ART / "aggregate" / "efficiency_summary.csv", index=False)
    wide.to_csv(OUT, index=False)

    print("=== per (model, duration), benchmark protocol ===")
    print(summary.to_string(index=False))
    print(f"\n=== wide table -> {OUT.relative_to(ROOT)} ===")
    print(wide.to_string(index=False))
    if META.exists():
        print(f"\nprotocol/hardware: {META.relative_to(ROOT)}")
    print("\nms per window is measured on the named device with warm-up, CUDA sync, "
          "and repeated passes; it is not the incidental timing from the test pass.")


if __name__ == "__main__":
    main()
