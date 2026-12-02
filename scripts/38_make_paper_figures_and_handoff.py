"""Generate publication-ready 300 DPI figures and package teammate handoff zip.

Reads only verified aggregate/ablation/exp4/apnea_ecg_arm CSVs under `artifacts/`,
writes 5 clean figures into `reports/figures/`, and creates a self-contained
`reports/handoff_results_discussion.zip` ready to send to the groupmate writing
the Results & Discussion sections.

Run:
    python scripts/38_make_paper_figures_and_handoff.py
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
REP = ROOT / "reports"
FIG = REP / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Clean academic palette (colorblind-safe Okabe-Ito inspired)
PALETTE = {
    "proposed": "#0072B2",       # deep blue
    "resp_only": "#009E73",      # teal green
    "simple_fusion": "#E69F00",  # amber orange
    "ecg_only": "#CC79A7",       # muted magenta
}
MODEL_ORDER = ["proposed", "resp_only", "simple_fusion", "ecg_only"]
MODEL_LABEL = {
    "proposed": "Proposed\n(Cross-Attn)",
    "resp_only": "Resp-Only",
    "simple_fusion": "Simple\nFusion",
    "ecg_only": "ECG-Only",
}
MODEL_SHORT = {
    "proposed": "Proposed (Cross-Attn)",
    "resp_only": "Resp-Only",
    "simple_fusion": "Simple Fusion",
    "ecg_only": "ECG-Only",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def fig1_exp1_exp2() -> Path:
    s10 = pd.read_csv(ART / "aggregate/seed42-1337-2024_10s/test_summary_mean_sd.csv").set_index("model")
    s30 = pd.read_csv(ART / "aggregate/seed42-1337-2024_30s/test_summary_mean_sd.csv").set_index("model")
    d10 = pd.read_csv(ART / "aggregate/seed42-1337-2024_10s/test_auc_decomposition_mean_sd.csv").set_index("model")
    d30 = pd.read_csv(ART / "aggregate/seed42-1337-2024_30s/test_auc_decomposition_mean_sd.csv").set_index("model")

    x = np.arange(len(MODEL_ORDER))
    w = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True)

    panels = [
        (axes[0], "A. Pooled Test ROC-AUC",
         [s10.loc[m, "test_roc_auc"] for m in MODEL_ORDER],
         [s10.loc[m, "test_roc_auc_sd"] for m in MODEL_ORDER],
         [s30.loc[m, "test_roc_auc"] for m in MODEL_ORDER],
         [s30.loc[m, "test_roc_auc_sd"] for m in MODEL_ORDER],
         (0.35, 1.03), "ROC-AUC"),
        (axes[1], "B. Mean Subject Test ROC-AUC",
         [d10.loc[m, "mean_subject_auc"] for m in MODEL_ORDER],
         [d10.loc[m, "mean_subject_auc_sd"] for m in MODEL_ORDER],
         [d30.loc[m, "mean_subject_auc"] for m in MODEL_ORDER],
         [d30.loc[m, "mean_subject_auc_sd"] for m in MODEL_ORDER],
         (0.35, 0.90), "Mean Subject ROC-AUC"),
        (axes[2], "C. Test F1-Score (Val-Frozen Threshold)",
         [s10.loc[m, "test_f1"] for m in MODEL_ORDER],
         [s10.loc[m, "test_f1_sd"] for m in MODEL_ORDER],
         [s30.loc[m, "test_f1"] for m in MODEL_ORDER],
         [s30.loc[m, "test_f1_sd"] for m in MODEL_ORDER],
         (0.30, 0.88), "F1-Score"),
    ]

    for ax, title, v10, e10, v30, e30, ylim, ylabel in panels:
        b1 = ax.bar(x - w / 2, v10, w, yerr=e10, capsize=3.5, label="10 s Window (Exp 1)",
                    color="#56B4E9", edgecolor="#1F4E79", linewidth=0.8, alpha=0.92)
        b2 = ax.bar(x + w / 2, v30, w, yerr=e30, capsize=3.5, label="30 s Window (Exp 2)",
                    color="#0072B2", edgecolor="#0B2E4E", linewidth=0.8, alpha=0.95)
        ax.set_title(title, pad=10)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABEL[m] for m in MODEL_ORDER])
        ax.set_ylim(*ylim)
        ax.set_axisbelow(True)
        for bars, errs in ((b1, e10), (b2, e30)):
            for bar, err in zip(bars, errs):
                val = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, val + err + 0.012,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="semibold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("Experiments 1 & 2: Detection Performance Across Models and Window Durations (Mean ± SD, 3 Seeds)",
                 fontsize=12.5, fontweight="bold", y=1.12)

    out = FIG / "fig1_exp1_exp2_models_10s_vs_30s.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig2_efficiency() -> Path:
    eff = pd.read_csv(ART / "aggregate/efficiency_table.csv").set_index("model")
    d10 = pd.read_csv(ART / "aggregate/seed42-1337-2024_10s/test_auc_decomposition_mean_sd.csv").set_index("model")
    d30 = pd.read_csv(ART / "aggregate/seed42-1337-2024_30s/test_auc_decomposition_mean_sd.csv").set_index("model")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), constrained_layout=True)

    # Panel A: Latency bar comparison
    x = np.arange(len(MODEL_ORDER))
    w = 0.35
    lat10 = [eff.loc[m, "ms_per_window_mean_10s"] for m in MODEL_ORDER]
    lat30 = [eff.loc[m, "ms_per_window_mean_30s"] for m in MODEL_ORDER]
    sd10 = [eff.loc[m, "ms_per_window_sd_10s"] for m in MODEL_ORDER]
    sd30 = [eff.loc[m, "ms_per_window_sd_30s"] for m in MODEL_ORDER]

    b1 = ax1.bar(x - w / 2, lat10, w, yerr=sd10, capsize=3, label="10 s (50 tokens)",
                 color="#56B4E9", edgecolor="#1F4E79", linewidth=0.8)
    b2 = ax1.bar(x + w / 2, lat30, w, yerr=sd30, capsize=3, label="30 s (150 tokens)",
                 color="#0072B2", edgecolor="#0B2E4E", linewidth=0.8)
    ax1.set_title("A. Inference Latency on NVIDIA Tesla T4 (Batch 64)", pad=10)
    ax1.set_ylabel("Inference Time (ms / window)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABEL[m] for m in MODEL_ORDER])
    ax1.set_ylim(0, 0.145)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="upper right")

    for i, m in enumerate(MODEL_ORDER):
        ratio = eff.loc[m, "ms_ratio_30_over_10"]
        ax1.text(x[i] - w / 2, lat10[i] + 0.003, f"{lat10[i]:.4f}", ha="center", va="bottom", fontsize=7.8)
        ax1.text(x[i] + w / 2, lat30[i] + 0.003, f"{lat30[i]:.4f}", ha="center", va="bottom", fontsize=7.8)
        ax1.text(x[i], max(lat10[i], lat30[i]) + 0.015, f"{ratio:.2f}x faster",
                 ha="center", va="bottom", fontsize=8.2, color="#0B5394", fontweight="bold")

    # Panel B: Trade-off scatter (Latency vs Mean Subject AUC)
    offsets = {
        ("proposed", "10s"): (8, -14),
        ("proposed", "30s"): (-68, 9),
        ("resp_only", "10s"): (-6, 10),
        ("resp_only", "30s"): (7, 6),
        ("simple_fusion", "10s"): (4, -15),
        ("simple_fusion", "30s"): (8, -4),
        ("ecg_only", "10s"): (7, 5),
        ("ecg_only", "30s"): (7, -12),
    }
    for m in MODEL_ORDER:
        l10, l30 = eff.loc[m, "ms_per_window_mean_10s"], eff.loc[m, "ms_per_window_mean_30s"]
        a10, a30 = d10.loc[m, "mean_subject_auc"], d30.loc[m, "mean_subject_auc"]
        p10, p30 = eff.loc[m, "params_k_10s"], eff.loc[m, "params_k_30s"]
        col = PALETTE[m]
        ax2.plot([l10, l30], [a10, a30], linestyle="--", color=col, alpha=0.65, linewidth=1.3)
        ax2.scatter([l10], [a10], s=p10 * 0.9, color=col, marker="o", edgecolor="black", linewidth=0.8, zorder=4)
        ax2.scatter([l30], [a30], s=p30 * 0.9, color=col, marker="s", edgecolor="black", linewidth=0.8, zorder=4)
        ax2.annotate(f"{MODEL_SHORT[m].split()[0]} 10s", (l10, a10), xytext=offsets[(m, "10s")],
                     textcoords="offset points", fontsize=8.2, color=col, fontweight="semibold")
        ax2.annotate(f"{MODEL_SHORT[m].split()[0]} 30s", (l30, a30), xytext=offsets[(m, "30s")],
                     textcoords="offset points", fontsize=8.2, color=col, fontweight="semibold")

    # Marker legend for duration
    ax2.scatter([], [], s=70, color="gray", marker="o", edgecolor="black", label="10 s window")
    ax2.scatter([], [], s=70, color="gray", marker="s", edgecolor="black", label="30 s window")
    ax2.set_title("B. Efficiency-Accuracy Trade-off (Marker Size ∝ Params)", pad=10)
    ax2.set_xlabel("Inference Latency on Tesla T4 (ms / window)")
    ax2.set_ylabel("Mean Subject Test ROC-AUC")
    ax2.set_xlim(0.005, 0.135)
    ax2.set_ylim(0.50, 0.81)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="lower right")

    fig.suptitle("Section 3.5.3: Computational Efficiency vs. Detection Performance (10 s vs. 30 s)",
                 fontsize=12.5, fontweight="bold", y=1.05)

    out = FIG / "fig2_efficiency_tradeoff_t4.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig3_ablation() -> Path:
    df = pd.read_csv(ART / "ablation/seed42-1337-2024_30s/ablation_test.csv")
    arm_order = ["norm_per_record", "clip_per_record", "baseline", "no_clip", "no_filter", "no_norm"]
    arm_labels = {
        "norm_per_record": "Per-Record Z-Score\n(norm_per_record)",
        "clip_per_record": "Per-Record Clip\n(clip_per_record)",
        "baseline": "Full Pipeline\n(baseline)",
        "no_clip": "No Clipping\n(no_clip)",
        "no_filter": "No Added Filter*\n(no_filter)",
        "no_norm": "No Normalization\n(no_norm)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), constrained_layout=True)

    # Panel A: Proposed model AUC & F1 horizontal comparison with delta vs baseline
    prop = df[df["model"] == "proposed"].set_index("arm").loc[arm_order]
    base_auc = prop.loc["baseline", "test_roc_auc"]
    y = np.arange(len(arm_order))
    h = 0.36

    ax1.barh(y + h / 2, prop["test_roc_auc"], h, xerr=prop["test_roc_auc_sd"], capsize=3,
             color="#0072B2", edgecolor="#0B2E4E", linewidth=0.8, label="Test ROC-AUC")
    ax1.barh(y - h / 2, prop["test_f1"], h, xerr=prop["test_f1_sd"], capsize=3,
             color="#E69F00", edgecolor="#7F5200", linewidth=0.8, label="Test F1-Score")
    ax1.axvline(base_auc, color="#0072B2", linestyle=":", linewidth=1.2, alpha=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels([arm_labels[a] for a in arm_order])
    ax1.invert_yaxis()
    ax1.set_xlim(0.50, 1.07)
    ax1.set_xlabel("Score (Mean ± SD, 3 Seeds)")
    ax1.set_title("A. Proposed Model: Impact of Each Preprocessing Decision", pad=24)
    ax1.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    ax1.set_axisbelow(True)

    for idx, arm in enumerate(arm_order):
        auc_v = prop.loc[arm, "test_roc_auc"]
        auc_sd = prop.loc[arm, "test_roc_auc_sd"]
        f1_v = prop.loc[arm, "test_f1"]
        f1_sd = prop.loc[arm, "test_f1_sd"]
        delta = auc_v - base_auc
        tag = f"{auc_v:.3f}" if arm == "baseline" else f"{auc_v:.3f} ({delta:+.3f})"
        ax1.text(auc_v + auc_sd + 0.008, y[idx] + h / 2, tag, va="center", ha="left",
                 fontsize=8.2, fontweight="bold" if arm in ("baseline", "no_norm") else "normal",
                 color="#B22222" if delta <= -0.05 else "#111111")
        ax1.text(f1_v + f1_sd + 0.008, y[idx] - h / 2, f"{f1_v:.3f}", va="center", ha="left", fontsize=8.0)

    # Panel B: Delta Test ROC-AUC vs baseline across all 4 models
    piv = df.pivot(index="arm", columns="model", values="test_roc_auc").loc[arm_order]
    delta_df = piv.subtract(piv.loc["baseline"], axis=1).drop(index="baseline")
    arms_d = list(delta_df.index)
    x = np.arange(len(arms_d))
    w = 0.19
    for i, m in enumerate(MODEL_ORDER):
        vals = [delta_df.loc[a, m] for a in arms_d]
        ax2.bar(x + (i - 1.5) * w, vals, w, label=MODEL_SHORT[m], color=PALETTE[m],
                edgecolor="black", linewidth=0.5, alpha=0.92)
    ax2.axhline(0.0, color="black", linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([a.replace("_", "\n") for a in arms_d], fontsize=8.8)
    ax2.set_ylabel("Δ Test ROC-AUC vs. Baseline")
    ax2.set_title("B. ROC-AUC Shift Relative to Baseline Across All 4 Models", pad=24)
    ax2.set_ylim(-0.16, 0.145)
    ax2.legend(frameon=False, ncol=2, loc="lower left")
    ax2.set_axisbelow(True)

    fig.suptitle("Experiment 3: Preprocessing Ablation on 30 s Windows (72 Runs, NVIDIA L4)",
                 fontsize=12.5, fontweight="bold", y=1.05)

    out = FIG / "fig3_exp3_ablation_30s.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig4_exp4_harmonization() -> Path:
    e4 = pd.read_csv(ART / "exp4/seed42-1337-2024_30s/exp4_contrast_summary.csv")
    mean_df = e4.groupby(["target", "model"])[["pooled_single", "pooled_combined", "pooled_lodo"]].mean()
    sd_df = e4.groupby(["target", "model"])[["pooled_single", "pooled_combined", "pooled_lodo"]].std()

    targets = ["Apnea-ECG", "MIT-BIH_PSG", "UCDDB"]
    t_titles = {
        "Apnea-ECG": "A. Target: Apnea-ECG (Multimodal)",
        "MIT-BIH_PSG": "B. Target: MIT-BIH PSG",
        "UCDDB": "C. Target: UCDDB",
    }
    models_show = ["proposed", "resp_only", "simple_fusion", "ecg_only"]
    x = np.arange(len(models_show))
    w = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), constrained_layout=True)

    def clip_yerr(means: list[float], sds: list[float]) -> np.ndarray:
        m_arr = np.asarray(means, dtype=float)
        s_arr = np.asarray(sds, dtype=float)
        lo = np.minimum(s_arr, m_arr)
        hi = np.minimum(s_arr, np.maximum(0.0, 1.0 - m_arr))
        return np.vstack([lo, hi])

    for ax, tgt in zip(axes, targets):
        s_m = [mean_df.loc[(tgt, m), "pooled_single"] for m in models_show]
        c_m = [mean_df.loc[(tgt, m), "pooled_combined"] for m in models_show]
        l_m = [mean_df.loc[(tgt, m), "pooled_lodo"] for m in models_show]
        s_e = [sd_df.loc[(tgt, m), "pooled_single"] for m in models_show]
        c_e = [sd_df.loc[(tgt, m), "pooled_combined"] for m in models_show]
        l_e = [sd_df.loc[(tgt, m), "pooled_lodo"] for m in models_show]

        ax.bar(x - w, s_m, w, yerr=clip_yerr(s_m, s_e), capsize=2.8, label="Single-Dataset Train",
               color="#A6CEE3", edgecolor="#1F4E79", linewidth=0.7)
        ax.bar(x, c_m, w, yerr=clip_yerr(c_m, c_e), capsize=2.8, label="Combined 3-Dataset Train",
               color="#0072B2", edgecolor="#0B2E4E", linewidth=0.7)
        ax.bar(x + w, l_m, w, yerr=clip_yerr(l_m, l_e), capsize=2.8, label="LODO Zero-Shot (Per-Record Norm)",
               color="#D55E00", edgecolor="#6E2C00", linewidth=0.7)

        ax.set_title(t_titles[tgt], pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_LABEL[m] for m in models_show], fontsize=8.8)
        ax.set_ylim(0.0, 1.15)
        ax.set_axisbelow(True)
        if tgt == "Apnea-ECG":
            ax.set_ylabel("Test ROC-AUC on Target Subjects (Mean ± SD)")

        # Annotate Proposed combined - single delta clearly
        p_delta = c_m[0] - s_m[0]
        top_y = min(1.0, max(s_m[0] + s_e[0], c_m[0] + c_e[0], l_m[0] + l_e[0])) + 0.035
        ax.text(0, top_y, f"Proposed Δ(Comb−Sing):\n{p_delta:+.3f}",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#005282",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#EEF6FC", edgecolor="#0072B2", lw=0.7))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("Experiment 4: Multi-Dataset Harmonization & Leave-One-Dataset-Out (LODO) Generalization (30 s, 108 Cells)",
                 fontsize=12.5, fontweight="bold", y=1.12)

    out = FIG / "fig4_exp4_harmonization_lodo.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def fig5_per_dataset_and_apnea_arm() -> Path:
    ds30 = pd.read_csv(ART / "aggregate/seed42-1337-2024_30s/test_by_dataset_mean_sd.csv")
    ap30 = pd.read_csv(ART / "apnea_ecg_arm/seed42-1337-2024_30s/apnea_ecg_runs.csv")
    ap10 = pd.read_csv(ART / "apnea_ecg_arm/seed42-1337-2024_10s/apnea_ecg_runs.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)

    # Panel A: Per-dataset breakdown (Exp 2, 30s)
    datasets = ["Apnea-ECG", "UCDDB", "MIT-BIH_PSG"]
    x = np.arange(len(datasets))
    w = 0.19
    piv_m = ds30.pivot(index="dataset", columns="model", values="roc_auc").loc[datasets]
    piv_s = ds30.pivot(index="dataset", columns="model", values="roc_auc_sd").loc[datasets]

    for i, m in enumerate(MODEL_ORDER):
        vals = [piv_m.loc[d, m] for d in datasets]
        errs = [piv_s.loc[d, m] for d in datasets]
        bars = ax1.bar(x + (i - 1.5) * w, vals, w, yerr=errs, capsize=2.5,
                       label=MODEL_SHORT[m], color=PALETTE[m], edgecolor="black", linewidth=0.5)
        for bar, err in zip(bars, errs):
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + err + 0.015,
                     f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)

    ax1.set_title("A. Experiment 2 (30 s): Test ROC-AUC Breakdown by Dataset", pad=10)
    ax1.set_ylabel("Test ROC-AUC (Mean ± SD, 3 Seeds)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Apnea-ECG\n(2 test subj/seed)", "UCDDB\n(4 test subj/seed)", "MIT-BIH PSG\n(2 test subj/seed)"])
    ax1.set_ylim(0.25, 1.12)
    ax1.legend(frameon=False, ncol=2, loc="upper right")
    ax1.set_axisbelow(True)

    # Panel B: Supplementary 70-record / 32-patient Apnea-ECG ECG-only arm
    seeds = [42, 1337, 2024]
    x2 = np.arange(len(seeds))
    w2 = 0.20
    ap30_i = ap30.set_index("seed")
    ap10_i = ap10.set_index("seed")

    ax2.bar(x2 - 1.5 * w2, [ap30_i.loc[s, "val_roc_auc"] for s in seeds], w2,
            label="30 s Val AUC", color="#A6CEE3", edgecolor="#1F4E79", linewidth=0.7)
    ax2.bar(x2 - 0.5 * w2, [ap30_i.loc[s, "test_roc_auc"] for s in seeds], w2,
            label="30 s Test AUC", color="#0072B2", edgecolor="#0B2E4E", linewidth=0.7)
    ax2.bar(x2 + 0.5 * w2, [ap10_i.loc[s, "val_roc_auc"] for s in seeds], w2,
            label="10 s Val AUC", color="#FDBF6F", edgecolor="#7F5200", linewidth=0.7)
    ax2.bar(x2 + 1.5 * w2, [ap10_i.loc[s, "test_roc_auc"] for s in seeds], w2,
            label="10 s Test AUC", color="#D55E00", edgecolor="#6E2C00", linewidth=0.7)

    ax2.axhline(ap30["test_roc_auc"].mean(), color="#0072B2", linestyle="--", linewidth=1.1, alpha=0.8)
    ax2.text(2.43, ap30["test_roc_auc"].mean() + 0.015,
             f"Mean Test:\n30s={ap30['test_roc_auc'].mean():.3f}\n10s={ap10['test_roc_auc'].mean():.3f}",
             ha="right", va="bottom", fontsize=8.0, color="#0B2E4E",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F8FB", edgecolor="#0072B2", lw=0.6))

    ax2.set_title("B. Supplementary 70-Record Apnea-ECG Arm (ECG-Only, 32 Patients)", pad=10)
    ax2.set_ylabel("ROC-AUC (5 Held-Out Patients / Seed)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"Seed {s}" for s in seeds])
    ax2.set_ylim(0.25, 1.05)
    ax2.legend(frameon=False, ncol=2, loc="upper left")
    ax2.set_axisbelow(True)

    fig.suptitle("Cohort Heterogeneity and Inter-Patient ECG Variability Across Datasets",
                 fontsize=12.5, fontweight="bold", y=1.04)

    out = FIG / "fig5_per_dataset_and_apnea_arm.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def build_handoff_zip(figure_paths: list[Path]) -> Path:
    zip_path = REP / "handoff_results_discussion.zip"
    table_map = {
        "tables/exp1_10s_test_summary.csv": ART / "aggregate/seed42-1337-2024_10s/test_summary_mean_sd.csv",
        "tables/exp1_10s_test_by_dataset.csv": ART / "aggregate/seed42-1337-2024_10s/test_by_dataset_mean_sd.csv",
        "tables/exp1_10s_auc_decomposition.csv": ART / "aggregate/seed42-1337-2024_10s/test_auc_decomposition_mean_sd.csv",
        "tables/exp1_10s_bootstrap_ci.csv": ART / "aggregate/seed42-1337-2024_10s/test_bootstrap_by_seed.csv",
        "tables/exp2_30s_test_summary.csv": ART / "aggregate/seed42-1337-2024_30s/test_summary_mean_sd.csv",
        "tables/exp2_30s_test_by_dataset.csv": ART / "aggregate/seed42-1337-2024_30s/test_by_dataset_mean_sd.csv",
        "tables/exp2_30s_auc_decomposition.csv": ART / "aggregate/seed42-1337-2024_30s/test_auc_decomposition_mean_sd.csv",
        "tables/exp2_30s_bootstrap_ci.csv": ART / "aggregate/seed42-1337-2024_30s/test_bootstrap_by_seed.csv",
        "tables/sec353_efficiency_table.csv": ART / "aggregate/efficiency_table.csv",
        "tables/exp3_30s_ablation_test.csv": ART / "ablation/seed42-1337-2024_30s/ablation_test.csv",
        "tables/exp3_30s_ablation_per_seed.csv": ART / "ablation/seed42-1337-2024_30s/ablation_per_seed.csv",
        "tables/exp4_30s_contrast_summary.csv": ART / "exp4/seed42-1337-2024_30s/exp4_contrast_summary.csv",
        "tables/exp4_30s_bootstrap_ci.csv": ART / "exp4/seed42-1337-2024_30s/exp4_bootstrap_by_seed.csv",
        "tables/exp4_30s_runs.csv": ART / "exp4/seed42-1337-2024_30s/exp4_runs.csv",
        "tables/supp_apnea_ecg_30s_summary.csv": ART / "apnea_ecg_arm/seed42-1337-2024_30s/apnea_ecg_summary.csv",
        "tables/supp_apnea_ecg_10s_summary.csv": ART / "apnea_ecg_arm/seed42-1337-2024_10s/apnea_ecg_summary.csv",
        "tables/tuning_trials_val_only.csv": ART / "tuning/tuning_trials.csv",
    }

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(REP / "HANDOFF_RESULTS_DISCUSSION.md", "HANDOFF_RESULTS_DISCUSSION.md")
        zf.write(REP / "stage_report.html", "stage_report.html")
        for fp in figure_paths:
            zf.write(fp, f"figures/{fp.name}")
        for arc_name, src in table_map.items():
            if not src.exists():
                raise FileNotFoundError(f"missing expected table: {src}")
            zf.write(src, arc_name)

    return zip_path


def main() -> None:
    figs = [
        fig1_exp1_exp2(),
        fig2_efficiency(),
        fig3_ablation(),
        fig4_exp4_harmonization(),
        fig5_per_dataset_and_apnea_arm(),
    ]
    for fp in figs:
        print(f"wrote {fp.relative_to(ROOT)} ({fp.stat().st_size / 1024:.0f} KB)")
    zp = build_handoff_zip(figs)
    print(f"\nwrote {zp.relative_to(ROOT)} ({zp.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
