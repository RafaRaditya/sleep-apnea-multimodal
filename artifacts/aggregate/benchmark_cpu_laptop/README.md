# CPU benchmark archive (30 Nov 2026)

This folder keeps the laptop-CPU run of `scripts/37_benchmark_inference.py` that preceded the
T4 measurement in the parent directory. It is not the reported table; it is kept so the device
dependence can be checked.

- device: CPU, Intel64 Family 6 Model 140, AMD64
- torch: 2.14.1+cpu
- protocol: 512 validation windows materialised once, batch 64, 3 warm-up passes, 20 timed
  passes, per-window median per seed then mean ± SD across three checkpoints
- ratio 30 s / 10 s: 4.4–4.8× (T4: 3.8×)
- run at: 2026-11-30 08:58:04

A repeat on the same laptop while it was busy gave 4.4–6.2× with much larger spread, which is
why the table uses the low-contention run and why CPU timings are labelled with their device.
