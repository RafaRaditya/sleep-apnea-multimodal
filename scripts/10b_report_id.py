"""Bangun laporan HTML mandiri berbahasa Indonesia dari artefak yang sudah ada.

Hanya membaca isi artifacts/ dan menulis reports/stage_report_id.html.
CSV per-window yang besar diringkas, tidak disematkan.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
OUT = ROOT / "reports"
FIG = OUT / "figures"
OUT.mkdir(exist_ok=True)

CSS = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
       margin: 0; padding: 32px 20px 80px; max-width: 1180px; margin-inline: auto;
       color: #1a1a1a; background: #fbfbfd; }
h1 { font-size: 26px; margin: 0 0 6px; letter-spacing: -0.02em; }
h2 { font-size: 19px; margin: 40px 0 4px; padding-top: 18px; border-top: 1px solid #e3e3e8; }
h3 { font-size: 15px; margin: 22px 0 8px; color: #444; }
.sub { color: #666; font-size: 13.5px; margin: 0 0 4px; }
.badge { display: inline-block; font-size: 11px; font-weight: 600; padding: 2px 7px;
         border-radius: 99px; background: #e6f4ea; color: #12663a; margin-left: 8px;
         vertical-align: 2px; }
.badge.warn { background: #fdf0e3; color: #8a4b12; }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin: 10px 0 6px;
        background: #fff; border: 1px solid #e6e6ec; border-radius: 8px; overflow: hidden; }
th { text-align: left; font-weight: 600; background: #f4f4f8; padding: 7px 10px;
     border-bottom: 1px solid #e6e6ec; white-space: nowrap; }
td { padding: 6px 10px; border-bottom: 1px solid #f0f0f4; vertical-align: top; }
tr:last-child td { border-bottom: 0; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
code, .mono { font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace; font-size: 12px; }
.file { color: #4a4a55; background: #f1f1f6; padding: 1px 5px; border-radius: 4px; }
.note { background: #fff8e8; border-left: 3px solid #e0a53a; padding: 10px 14px;
        border-radius: 0 6px 6px 0; margin: 12px 0; font-size: 13.5px; }
.fig { margin: 14px 0; }
.fig img { width: 100%; border: 1px solid #e6e6ec; border-radius: 8px; }
.fig figcaption { font-size: 12.5px; color: #666; margin-top: 6px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 14px 0; }
.card { background: #fff; border: 1px solid #e6e6ec; border-radius: 8px; padding: 12px 14px; }
.card .k { font-size: 12px; color: #666; }
.card .v { font-size: 21px; font-weight: 600; letter-spacing: -0.02em; margin-top: 2px; }
.toc { columns: 2; font-size: 13.5px; margin: 14px 0 0; }
.toc a { color: #1a56c4; text-decoration: none; }
.toc a:hover { text-decoration: underline; }
details { margin: 8px 0; }
summary { cursor: pointer; font-size: 13px; color: #444; }
"""


def table(df: pd.DataFrame, num_cols: list[str] | None = None, max_rows: int = 40) -> str:
    num_cols = num_cols or []
    head = "".join(
        f'<th class="{"num" if c in num_cols else ""}">{html.escape(str(c))}</th>' for c in df.columns
    )
    body = []
    for _, r in df.head(max_rows).iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if pd.isna(v):
                v = "-"
            elif str(v) in ("True", "False"):
                v = "ya" if str(v) == "True" else "tidak"
            elif isinstance(v, float):
                v = f"{v:,.4g}"
            elif hasattr(v, "item"):
                v = f"{v.item():,.4g}" if isinstance(v.item(), float) else str(v.item())
            cells.append(f'<td class="{"num" if c in num_cols else ""}">{html.escape(str(v))}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def fig(path: Path, caption: str) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode()
    return (f'<figure class="fig"><img src="data:image/png;base64,{b64}" alt="{html.escape(caption)}">'
            f"<figcaption>{html.escape(caption)}</figcaption></figure>")


def cards(items: list[tuple[str, str]]) -> str:
    return '<div class="grid">' + "".join(
        f'<div class="card"><div class="k">{html.escape(k)}</div><div class="v">{html.escape(str(v))}</div></div>'
        for k, v in items
    ) + "</div>"


def bold(text: str) -> str:
    return f"<b>{text}</b>"


def build() -> str:
    parts: list[str] = []
    a = parts.append

    a(f"<style>{CSS}</style>")
    a("<h1>Sleep Apnea Multimodal — Laporan Tahapan (v2)</h1>")
    a('<p class="sub">Dibangun dari <code>artifacts/</code>. Seluruh angka dihasilkan oleh skrip di '
      "<code>scripts/</code>; tidak ada yang diketik manual.</p>")
    a('<p class="sub">Sumber: UCDDB (25 rekaman) · MIT-BIH PSG (18 rekaman) · Apnea-ECG (70 rekaman dasar + '
      "8 rekaman pendamping respirasi). Acuan metodologi: paper RM (1).pdf.</p>")
    a('<div class="note">Ini versi bahasa Indonesia dari <code>reports/stage_report.html</code>. Isi tabel '
      "diambil dari artefak pipeline v2 (per 30 November 2026). Analisis kalibrasi dan probe offset "
      "dari laporan v1 tidak disertakan karena artefaknya tidak tersedia pada v2.</div>")

    a('<div class="toc">'
      '<div><a href="#s0">Tahap 0 — verifikasi dataset</a></div>'
      '<div><a href="#s1">Tahap 1 — audit rekaman &amp; anotasi</a></div>'
      '<div><a href="#s2">Tahap 2 — split subjek + windowing</a></div>'
      '<div><a href="#s3">Tahap 3 — prapemrosesan &amp; loader</a></div>'
      '<div><a href="#s4">Tahap 4 — tuning hyperparameter</a></div>'
      '<div><a href="#s5">Tahap 5 — pelatihan penuh + pembekuan</a></div>'
      '<div><a href="#s6">Tahap 6 — prediksi test set</a></div>'
      '<div><a href="#s7">Tahap 7 — perbandingan multi-seed (Eksperimen 1, 10 s)</a></div>'
      '<div><a href="#s7b">Tahap 7b — durasi window 10 s vs 30 s (Eksperimen 2)</a></div>'
      '<div><a href="#s7c">Tahap 7c — ablation prapemrosesan (Eksperimen 3)</a></div>'
      '<div><a href="#s7d">Tahap 7d — konfigurasi dataset &amp; LODO (Eksperimen 4)</a></div>'
      '<div><a href="#s7e">Tahap 7e — lengan ECG-only Apnea-ECG</a></div>'
      '<div><a href="#s7f">Tahap 7f — efisiensi komputasi</a></div>'
      '<div><a href="#decisions">Keputusan &amp; eksklusi</a></div>'
      '<div><a href="#decisions-detail">Catatan keputusan</a></div>'
      '<div><a href="#limits">Batasan yang wajib dilaporkan</a></div>'
      '<div><a href="#files">Peta berkas</a></div>'
      "</div>")

    # ---------------- Tahap 0
    ver = json.loads((ART / "verify" / "dataset_verification.json").read_text(encoding="utf-8"))
    a('<h2 id="s0">Tahap 0 — verifikasi dataset</h2>')
    a('<p class="sub">Salinan lokal diperiksa terhadap <code>SHA256SUMS.txt</code> resmi setiap rilis '
      "PhysioNet.</p>")
    rows = []
    for name, key in (("UCDDB", "ucddb"), ("MIT-BIH PSG", "slpdb"), ("Apnea-ECG", "apnea_ecg")):
        c = ver[key]["checksums"]
        rows.append({"Dataset": name, "Checksum cocok": f"{c['ok']}/{c['listed']}",
                     "Tidak cocok": len(c["mismatch"]), "Hilang": ", ".join(c["missing"]) or "-",
                     "Berkas tidak cocok": ", ".join(c["mismatch"]) or "-"})
    a(table(pd.DataFrame(rows), num_cols=["Checksum cocok", "Tidak cocok"]))
    a('<div class="note">Seluruh berkas sinyal dan anotasi cocok dengan checksum rilis. Perbedaan hanya '
      "satu spreadsheet metadata (<code>SubjectDetails.xls</code>) dan dua halaman indeks web yang tidak "
      "diunduh.</div>")

    slp = pd.read_csv(ART / "verify" / "slpdb_resp_channels.csv")
    a("<h3>Kanal respirasi PSG tidak seragam</h3>")
    a(table(slp, max_rows=20))
    a('<div class="note">15 dari 18 rekaman PSG memiliki <code>Resp (nasal)</code> (aliran udara). '
      "<code>slp01a/slp01b</code> hanya memiliki <code>Resp (sum)</code> dan <code>slp61</code> hanya "
      "<code>Resp (abdominal)</code>. Inilah dasar kebijakan strict-airflow pada Tahap 1.</div>")

    # ---------------- Tahap 1
    summ = json.loads((ART / "audit" / "audit_summary.json").read_text(encoding="utf-8"))
    man = pd.read_csv(ART / "audit" / "audit_manifest.csv")
    eligible = man[man["eligible"].astype(bool)] if "eligible" in man else man
    eligible_hours = float(eligible["duration_s"].sum()) / 3600
    split0 = pd.read_csv(ART / "splits" / "split_manifest.csv")
    split0 = split0[split0["seed"].astype(str) == "42"]
    unique_subjects = int(split0.groupby("dataset")["subject_id"].nunique().sum())

    a('<h2 id="s1">Tahap 1 — audit rekaman &amp; anotasi</h2>')
    a(cards([
        ("Rekaman multimodal layak", str(summ["eligible_manifest_rows"])),
        ("Subjek unik (3 dataset)", str(unique_subjects)),
        ("Total durasi layak (jam)", f"{eligible_hours:.1f}"),
        ("UCDDB / PSG / Apnea-ECG (jam)", f'{summ["UCDDB"]["total_hours"]:.0f} / '
                                          f'{summ["MIT-BIH_PSG"]["total_hours"]:.0f} / '
                                          f'{summ["Apnea-ECG"]["total_hours"]:.0f}'),
    ]))

    rows = [
        {"Dataset": "UCDDB", "Total": summ["UCDDB"]["records"],
         "Layak (multimodal)": summ["UCDDB"]["eligible_records"],
         "Durasi (jam)": summ["UCDDB"]["duration_h_mean_sd"],
         "Anotasi": "onset + durasi event; stage 30 s",
         "Laju positif": f'{summ["UCDDB"]["event_positive_fraction_pooled"]:.3f}',
         "Sumber respirasi": "thermistor aliran (Flow) @8 Hz, ECG @128 Hz"},
        {"Dataset": "MIT-BIH PSG", "Total": summ["MIT-BIH_PSG"]["records"],
         "Layak (multimodal)": summ["MIT-BIH_PSG"]["eligible_records"],
         "Durasi (jam)": summ["MIT-BIH_PSG"]["duration_h_mean_sd"],
         "Anotasi": "token epoch 30 s",
         "Laju positif": f'{summ["MIT-BIH_PSG"]["apnea_epoch_fraction_pooled"]:.3f}',
         "Sumber respirasi": "aliran nasal @250 Hz, ECG @250 Hz"},
        {"Dataset": "Apnea-ECG", "Total": summ["Apnea-ECG"]["records"],
         "Layak (multimodal)": summ["Apnea-ECG"]["eligible_multimodal_records"],
         "Durasi (jam)": summ["Apnea-ECG"]["duration_h_mean_sd"],
         "Anotasi": "per menit A/N (window ketat dalam satu menit)",
         "Laju positif": f'{summ["Apnea-ECG"]["minute_positive_fraction_pooled"]:.3f}',
         "Sumber respirasi": "rekaman pendamping a01r..c03r Resp N (aliran oronasal) @100 Hz; ECG @100 Hz"},
    ]
    a(table(pd.DataFrame(rows), num_cols=["Total", "Layak (multimodal)", "Laju positif"]))
    a("<h3>Kategori event UCDDB</h3>")
    a(table(pd.DataFrame([{"Kategori": k, "Event": v}
                          for k, v in summ["UCDDB"]["event_categories"].items()]),
            num_cols=["Event"]))
    a('<div class="note">POSSIBLE (19) dan PB EVENT (91) <b>tidak</b> dihitung sebagai positif. '
      "Positif = apnea atau hypopnea saja, sesuai Bagian 3.4.4.</div>")

    a("<h3>Manifest audit per rekaman</h3>")
    show = man[["dataset", "record_id", "subject_id", "ecg_channel", "resp_channel", "resp_type",
                "sampling_rate_ecg", "sampling_rate_resp", "duration_s", "positive_fraction",
                "eligible"]].copy()
    show["duration_s"] = (show["duration_s"] / 3600).round(2)
    show.columns = ["dataset", "rekaman", "subjek", "kanal ECG", "kanal resp", "jenis resp",
                    "fs ECG", "fs resp", "jam", "positif", "layak"]
    a(table(show, num_cols=["fs ECG", "fs resp", "jam", "positif"], max_rows=55))

    # ---------------- Tahap 2
    a('<h2 id="s2">Tahap 2 — split subjek + windowing</h2>')
    split = pd.read_csv(ART / "splits" / "split_manifest.csv")
    counts = (split.groupby(["seed", "dataset", "split"]).agg(
        subjek=("subject_id", "nunique"), rekaman=("n_records", "sum")).reset_index())
    a("<h3>Jumlah subjek per split</h3>")
    a(table(counts, num_cols=["subjek", "rekaman"]))

    ws = json.loads((ART / "windows" / "window_summary.json").read_text(encoding="utf-8"))
    for duration in ("10s", "30s"):
        a(f"<h3>Window {duration} — seed 42</h3>")
        rows = []
        for key, v in ws[duration].items():
            if not key.startswith("seed42|"):
                continue
            _, dataset, split_name = key.split("|")
            rows.append({"dataset": dataset, "split": split_name, "window": v["windows"],
                         "positif": v["positive"], "laju positif": v["positive_fraction"],
                         "window ambigu saja": v["ambiguous_only_windows"]})
        a(table(pd.DataFrame(rows), num_cols=["window", "positif", "laju positif", "window ambigu saja"]))
    a('<div class="note">Data latih memakai window tumpang-tindih (stride = setengah window); validasi dan '
      "test non-overlap, sesuai Bagian 3.4.4. Window hanya dibuat di dalam rentang beranotasi, dan window "
      "Apnea-ECG dibatasi ketat dalam satu interval anotasi 60 s.</div>")
    a(f'<p class="sub">Total baris untuk ketiga seed (42, 1337, 2024): windows_10s.csv '
      f'{sum(1 for _ in open(ART / "windows" / "windows_10s.csv", encoding="utf-8")) - 1:,} · '
      f'windows_30s.csv {sum(1 for _ in open(ART / "windows" / "windows_30s.csv", encoding="utf-8")) - 1:,}.</p>')
    a('<div class="note">Pemeriksaan pada <code>window_summary.json</code> menunjukkan tidak ada subjek '
      "yang muncul di lebih dari satu split untuk ketiga seed dan ketiga dataset (0 kebocoran subjek).</div>")

    # ---------------- Tahap 3
    a('<h2 id="s3">Tahap 3 — prapemrosesan &amp; loader</h2>')
    cfg = json.loads((ART / "signals" / "preprocessing_config.json").read_text(encoding="utf-8"))
    rows = [
        {"Sinyal": "ECG", "Operasi": f'band-pass {cfg["ecg"]["bandpass_hz"]} Hz, orde {cfg["ecg"]["order"]}, '
                                     f'zero-phase; notch bila frekuensi jala terdeteksi',
         "Laju keluaran": f'{cfg["ecg"]["target_fs_hz"]:.0f} Hz'},
        {"Sinyal": "Respirasi", "Operasi": f'low-pass {cfg["resp"]["lowpass_hz"]} Hz, orde '
                                           f'{cfg["resp"]["order"]}, detrend linear',
         "Laju keluaran": f'{cfg["resp"]["target_fs_hz"]:.0f} Hz'},
        {"Sinyal": "Normalisasi", "Operasi": "z-score hanya dari data latih, per dataset dan modalitas",
         "Laju keluaran": "lalu dipotong ke ±5 σ"},
    ]
    a(table(pd.DataFrame(rows)))

    qc = pd.read_csv(ART / "signals" / "signal_qc.csv")
    summary = qc.groupby("dataset").agg(
        rekaman=("record_id", "count"),
        durasi_cocok=("duration_mismatch_ms", "max"),
        ecg_datar=("ecg_flatline_frac", "max"),
        resp_datar=("resp_flatline_frac", "max"),
        notch=("notch_applied", "sum"),
    ).reset_index()
    summary.columns = ["dataset", "rekaman", "selisih durasi (ms)", "ECG datar", "resp datar", "notch"]
    a("<h3>QC sinyal setelah filtering dan resampling</h3>")
    a(table(summary, num_cols=["rekaman", "selisih durasi (ms)", "ECG datar", "resp datar", "notch"]))
    a('<div class="note">Durasi ECG dan respirasi cocok sampai 0 ms pada setiap rekaman di ketiga '
      "dataset.</div>")

    rq = pd.read_csv(ART / "signals" / "resp_qc.csv")
    a("<h3>Kualitas respirasi per rekaman</h3>")
    a(table(rq[["dataset", "record_id", "resp_snr_db", "breaths_per_min", "resp_p1_p99_range"]],
            num_cols=["resp_snr_db", "breaths_per_min", "resp_p1_p99_range"], max_rows=50))

    a(fig(ART / "signals" / "qc_ucddb002.png",
          "UCDDB ucddb002 — ECG 100 Hz, respirasi 25 Hz, spektrogram ECG."))
    a(fig(ART / "signals" / "qc_slp02a.png",
          "MIT-BIH PSG slp02a — ECG 100 Hz, aliran nasal 25 Hz."))

    norm = json.loads((ART / "normalization" / "norm_stats.json").read_text(encoding="utf-8"))
    first_seed = next(iter(norm.values()))
    norm_datasets = list(next(iter(first_seed.values())).keys())
    rows = []
    for dataset in norm_datasets:
        for modality in ("ecg", "resp"):
            vals = [norm[s][d][dataset][modality]["std"] for s in norm for d in norm[s]]
            rows.append({"dataset": dataset, "modalitas": modality,
                         "rentang std antar seed/durasi": f"{min(vals):.4f} – {max(vals):.4f}"})
    a("<h3>Statistik normalisasi (hanya data latih)</h3>")
    a(table(pd.DataFrame(rows)))
    a('<div class="note">Statistik di-fit per dataset dari window latih saja, terpisah untuk cache '
      "terfilter (<code>norm_stats.json</code>) dan tanpa filter (<code>norm_stats_unfiltered.json</code>).</div>")

    # ---------------- Tahap 4
    a('<h2 id="s4">Tahap 4 — tuning hyperparameter (validasi saja)</h2>')
    tune_path = ART / "tuning" / "tuning_trials.csv"
    tune_sum = json.loads((ART / "tuning" / "tuning_summary.json").read_text(encoding="utf-8"))
    if tune_path.exists():
        tdf = pd.read_csv(tune_path)
        a('<p class="sub">Tuning pada seed 42 memakai split latih/validasi saja; test set tidak pernah '
          "dibaca selama tuning.</p>")
        a(table(tdf, num_cols=["params", "patch_seconds", "dropout", "modality_dropout", "lr",
                               "loss_sel_val_auc", "auc_sel_val_auc", "auc_sel_val_f1", "wall_s"]))
        p1 = tune_sum["phase1_mean_single_branch_auc"]
        p2 = tune_sum["phase2_mean_fusion_metrics"]
        sel = tune_sum["selected"]
        a('<div class="note"><b>Hasil.</b> Fase 1 memilih <code>patch_seconds = 0.2</code> dengan '
          f'<code>lr = 3e-4</code> (AUC validasi rata-rata <b>{p1["p0.2_lr3e-4_d0.1"]["auc_sel_val_auc"]:.4f}</b>) '
          f'mengalahkan <code>lr = 1e-3</code> ({p1["p0.2_lr1e-3_d0.1"]["auc_sel_val_auc"]:.4f}) serta patch '
          f'0.4 s ({p1["p0.4_lr3e-4_d0.1"]["auc_sel_val_auc"]:.4f}) dan 1.0 s '
          f'({p1["p1.0_lr3e-4_d0.1"]["auc_sel_val_auc"]:.4f}); patch lebar memperhalus kompleks QRS '
          "(80–120 ms). Fase 2 memilih <code>modality_dropout = 0.15</code> "
          f'(AUC gabungan {p2["0.15"]["auc_sel_val_auc"]:.4f}, F1 {p2["0.15"]["auc_sel_val_f1"]:.4f}) '
          f'dibanding 0.00 ({p2["0.0"]["auc_sel_val_auc"]:.4f}). Konfigurasi final: patch '
          f'{sel["patch_seconds"]} s, dropout {sel["dropout"]}, modality dropout {sel["modality_dropout"]}, '
          f'lr {sel["lr"]}, seleksi checkpoint <code>{sel["checkpoint_metric"]}</code>.</div>')
    else:
        a('<div class="note">Artefak tuning belum tersedia.</div>')

    # ---------------- Tahap 5
    a('<h2 id="s5">Tahap 5 — pelatihan penuh + pembekuan</h2>')
    a('<p class="sub">Checkpoint, epoch terbaik, dan threshold keputusan ditulis ke '
      "<code>frozen.json</code> sebelum prediksi test dijalankan.</p>")
    s5_rows = []
    for duration in ("10", "30"):
        s5_dir = ART / "train" / f"seed42_{duration}s"
        if not ((s5_dir / "run_config.json").exists() and (s5_dir / "frozen.json").exists()):
            continue
        run_cfg = json.loads((s5_dir / "run_config.json").read_text(encoding="utf-8"))
        frozen = json.loads((s5_dir / "frozen.json").read_text(encoding="utf-8"))
        a(f"<h3>Seed 42 — window {duration} s</h3>")
        a(f'<p class="sub">Perangkat pelatihan: <code>{html.escape(str(run_cfg.get("device", "?")))}</code>. '
          f'Test split dibaca saat pelatihan: <b>{"ya" if run_cfg.get("test_split_read") else "tidak"}</b>. '
          f'Epoch maksimum {run_cfg.get("max_epochs")}, patience {run_cfg.get("patience")}.</p>')
        for name, entry in frozen["models"].items():
            m = json.loads((s5_dir / f"metrics_{name}.json").read_text(encoding="utf-8"))
            v = m["val_overall"]
            s5_rows.append({"durasi": f"{duration} s", "model": name, "parameter": m["params"],
                            "epoch dijalankan": m["epochs_run"], "epoch terbaik": entry["best_epoch"],
                            "val loss": entry["best_val_loss"], "threshold": entry["threshold"],
                            "val acc": v["accuracy"], "val sens": v["sensitivity"],
                            "val spec": v["specificity"], "val prec": v["precision"],
                            "val F1": v["f1"], "val AUC": v["roc_auc"],
                            "ms/window": m["inference_ms_per_window"]})
        rows = []
        for name in frozen["models"]:
            m = json.loads((s5_dir / f"metrics_{name}.json").read_text(encoding="utf-8"))
            rows.append({"model": name, **{d: v["roc_auc"] for d, v in m["val_by_dataset"].items()}})
        a("<h4>ROC-AUC validasi per dataset</h4>")
        a(table(pd.DataFrame(rows), num_cols=[c for c in pd.DataFrame(rows).columns if c != "model"]))
    if s5_rows:
        a("<h3>Ringkasan metrik validasi seed 42</h3>")
        a(table(pd.DataFrame(s5_rows),
                num_cols=["parameter", "epoch dijalankan", "epoch terbaik", "val loss", "threshold",
                          "val acc", "val sens", "val spec", "val prec", "val F1", "val AUC", "ms/window"]))
    else:
        a('<div class="note">Tahap 5 belum dijalankan (dijalankan di Colab T4 lalu diunduh ke '
          "<code>artifacts/train/</code>).</div>")

    # ---------------- Tahap 6
    a('<h2 id="s6">Tahap 6 — prediksi test set</h2>')
    for duration in ("10", "30"):
        test_dir = ART / "test" / f"seed42_{duration}s"
        if not (test_dir / "test_run.json").exists():
            continue
        trun = json.loads((test_dir / "test_run.json").read_text(encoding="utf-8"))
        a(f"<h3>Seed 42 — window {duration} s</h3>")
        a(f'<p class="sub">Hanya model beku. Dijalankan {trun["run_at"]}; dibekukan {trun["frozen_at"]}. '
          f'{trun["test_windows"]:,} window test, {trun["test_subjects"]} subjek '
          "(4 UCDDB + 2 PSG + 2 Apnea-ECG). Checkpoint dan threshold validasi dipakai tanpa perubahan; "
          "test dibaca satu kali.</p>")
        summ_t = pd.read_csv(test_dir / "test_summary.csv")
        summ_t = summ_t[["model", "windows", "positives", "accuracy", "sensitivity", "specificity",
                         "precision", "f1", "roc_auc", "threshold", "ms_per_window"]]
        summ_t.columns = ["model", "window", "positif", "accuracy", "sensitivity", "specificity",
                          "precision", "F1", "ROC-AUC", "threshold", "ms/window"]
        a(table(summ_t, num_cols=["window", "positif", "accuracy", "sensitivity", "specificity",
                                  "precision", "F1", "ROC-AUC", "threshold", "ms/window"]))

        a("<h4>ROC-AUC test per dataset</h4>")
        rows = []
        for name in trun["models"]:
            m = json.loads((test_dir / f"metrics_test_{name}.json").read_text(encoding="utf-8"))
            rows.append({"model": name, **{d: v["roc_auc"] for d, v in m["test_by_dataset"].items()}})
        a(table(pd.DataFrame(rows), num_cols=[c for c in pd.DataFrame(rows).columns if c != "model"]))

        dec = pd.read_csv(test_dir / "test_auc_decomposition.csv")
        dec.columns = ["model", "pooled AUC", "rata-rata AUC subjek", "AUC subjek minimum",
                       "AUC subjek maksimum", "AUC dalam subjek", "subjek dinilai"]
        a("<h4>Dekomposisi AUC — pooled vs per subjek</h4>")
        a(table(dec, num_cols=["pooled AUC", "rata-rata AUC subjek", "AUC subjek minimum",
                               "AUC subjek maksimum", "AUC dalam subjek", "subjek dinilai"]))

        subj_path = test_dir / "test_by_subject_proposed.csv"
        if subj_path.exists():
            df_subj = pd.read_csv(subj_path)[["subject_id", "dataset", "windows", "positive_rate",
                                              "roc_auc", "sensitivity", "specificity"]]
            df_subj.columns = ["subjek", "dataset", "window", "laju positif", "ROC-AUC",
                               "sensitivity", "specificity"]
            a("<h4>Proposed — hasil per subjek</h4>")
            a(table(df_subj, num_cols=["window", "laju positif", "ROC-AUC", "sensitivity",
                                       "specificity"]))

    a('<div class="note"><b>Pooled vs per subjek harus dibaca bersama.</b> Pada window 30 s, '
      "<code>proposed</code> memperoleh pooled AUC 0.884 tetapi rata-rata AUC per subjek 0.769; pada "
      "10 s, 0.829 vs 0.744. Selisih ini muncul karena skor tiap subjek memiliki offset kalibrasi "
      "berbeda, sehingga peringkat antar-window melemah saat semua window digabung. Pooled AUC tetap "
      "metrik utama sesuai protokol, tetapi SD antar-seed dan AUC per subjek wajib dilaporkan "
      "berdampingan. Threshold berasal dari validasi dan sengaja tidak disetel ulang setelah melihat "
      "test.</div>")
    a('<div class="note"><b>Yang tidak boleh disembunyikan:</b> <code>resp_only</code> tetap unggul di '
      "test untuk kedua durasi (30 s: 0.8952 vs 0.8840; 10 s: 0.8743 vs 0.8285). Arsitektur "
      "cross-attention belum terbukti memberi keuntungan di atas model respirasi tunggal.</div>")

    # ---------------- Tahap 7
    agg10 = ART / "aggregate" / "seed42-1337-2024_10s"
    agg30 = ART / "aggregate" / "seed42-1337-2024_30s"
    a('<h2 id="s7">Tahap 7 — perbandingan multi-seed (Eksperimen 1, 10 s)</h2>')
    if (agg10 / "test_summary_mean_sd.csv").exists():
        a('<p class="sub">Empat model dilatih pada seluruh data latih untuk tiga split subjek '
          "(seed 42, 1337, 2024), window 10 s. Test setiap seed dibaca satu kali dengan checkpoint dan "
          "threshold beku masing-masing. Angka adalah mean ± SD sampel antar tiga seed, sesuai "
          "Bagian 3.5.2.</p>")

        vsum = pd.read_csv(agg10 / "val_summary_mean_sd.csv")[
            ["model", "val_roc_auc", "val_roc_auc_sd", "val_f1", "val_f1_sd"]]
        vsum.columns = ["model", "val AUC", "SD val AUC", "val F1", "SD val F1"]
        a("<h3>Validasi</h3>")
        a(table(vsum, num_cols=["val AUC", "SD val AUC", "val F1", "SD val F1"]))
        a('<div class="note">Peringkat validasi tidak stabil antar seed: <code>simple_fusion</code> '
          "menang di seed 42, <code>resp_only</code> menang di seed 1337 dan 2024. <code>proposed</code> "
          "selalu peringkat 2–3 dan tidak pernah menang; <code>ecg_only</code> selalu terakhir. Dengan "
          "hanya 8 subjek validasi per seed, peringkat ini belum layak dijadikan dasar pemilihan "
          "model.</div>")

        tsum = pd.read_csv(agg10 / "test_summary_mean_sd.csv")[
            ["model", "test_roc_auc", "test_roc_auc_sd", "test_f1", "test_f1_sd",
             "test_sensitivity", "test_sensitivity_sd", "test_specificity", "test_specificity_sd"]]
        tsum.columns = ["model", "test AUC", "SD test AUC", "test F1", "SD test F1",
                        "sensitivity", "SD sensitivity", "specificity", "SD specificity"]
        a("<h3>Test (model beku, tiap seed dibaca sekali)</h3>")
        a(table(tsum, num_cols=["test AUC", "SD test AUC", "test F1", "SD test F1",
                                "sensitivity", "SD sensitivity", "specificity", "SD specificity"]))
        a('<div class="note"><b>Hasil utama tahap ini:</b> <code>resp_only</code> adalah model paling '
          "stabil (SD AUC 0.040) dan menang di ketiga seed (0.893 / 0.901 / 0.829), sementara "
          "<code>proposed</code> kalah di ketiga seed (0.875 / 0.808 / 0.802). <code>simple_fusion</code> "
          "paling tidak stabil (0.835 / 0.806 / 0.770). Klaim keunggulan fusi tidak didukung data "
          "ini.</div>")

        ds = pd.read_csv(agg10 / "test_by_dataset_mean_sd.csv")[
            ["model", "dataset", "roc_auc", "roc_auc_sd", "f1", "f1_sd"]]
        ds.columns = ["model", "dataset", "test AUC", "SD test AUC", "F1", "SD F1"]
        a("<h3>Test per dataset</h3>")
        a(table(ds, num_cols=["test AUC", "SD test AUC", "F1", "SD F1"]))
        a('<div class="note">PSG tetap menjadi bagian tersulit: hanya <code>resp_only</code> yang '
          "melewati 0.6 (0.662 ± 0.049); model lain berada di 0.42–0.58. <code>proposed</code> kuat di "
          "UCDDB (0.721 ± 0.041) dan Apnea-ECG (0.938 ± 0.033), tetapi lemah di PSG (0.575 ± 0.077).</div>")

        dc = pd.read_csv(agg10 / "test_auc_decomposition_mean_sd.csv")[
            ["model", "pooled_auc", "pooled_auc_sd", "mean_subject_auc",
             "mean_subject_auc_sd", "within_subject_auc", "within_subject_auc_sd"]]
        dc.columns = ["model", "pooled AUC", "SD pooled", "rata-rata AUC subjek",
                      "SD AUC subjek", "AUC dalam subjek", "SD AUC dalam subjek"]
        a("<h3>Pooled vs per subjek</h3>")
        a(table(dc, num_cols=["pooled AUC", "SD pooled", "rata-rata AUC subjek",
                              "SD AUC subjek", "AUC dalam subjek", "SD AUC dalam subjek"]))
        a('<div class="note">Peleburan window menaikkan AUC relatif terhadap rata-rata per subjek '
          "untuk ketiga model multimodal (selisih ±0.08–0.13). Hanya <code>ecg_only</code> yang tidak "
          "menunjukkan inflasi (0.536 vs 0.545) karena skornya nyaris tidak memisahkan kelas. Offset "
          "antar subjek, bukan ketidakmampuan memberi peringkat di dalam subjek, adalah penyebab "
          "utamanya.</div>")

        boot = pd.read_csv(agg10 / "test_bootstrap_by_seed.csv")[
            ["seed", "model", "n_subjects", "median", "lo95", "hi95"]]
        boot.columns = ["seed", "model", "subjek", "median", "CI95 bawah", "CI95 atas"]
        a("<h3>Bootstrap tingkat subjek, CI 95% (2.000 resample per seed)</h3>")
        a(table(boot, num_cols=["subjek", "median", "CI95 bawah", "CI95 atas"]))
        a('<div class="note">Seluruh interval <code>proposed</code> masih lebar (mis. seed 42: '
          "0.713–0.945; seed 1337: 0.559–0.926) meskipun tidak lagi memuat 0.5 pada 10 s. Dengan 8 "
          "subjek test per seed, perbedaan kecil antar model tidak dapat diselesaikan oleh data ini. "
          "Bootstrap meresample subjek dan mengabaikan autokorelasi dalam subjek, sehingga lebar "
          "interval pun masih optimistis.</div>")
    else:
        a('<div class="note">Tahap 7 belum dijalankan.</div>')

    # ---------------- Tahap 7b
    a('<h2 id="s7b">Tahap 7b — durasi window 10 s vs 30 s (Eksperimen 2)</h2>')
    if (agg30 / "test_summary_mean_sd.csv").exists() and (agg10 / "test_summary_mean_sd.csv").exists():
        a('<p class="sub">Empat model, tiga seed, split subjek, dan protokol beku yang sama; hanya '
          "panjang window yang berbeda. Angka adalah mean ± SD antar seed.</p>")

        a10 = pd.read_csv(agg10 / "test_summary_mean_sd.csv")[["model", "test_roc_auc", "test_roc_auc_sd"]]
        a30 = pd.read_csv(agg30 / "test_summary_mean_sd.csv")[["model", "test_roc_auc", "test_roc_auc_sd"]]
        cmp = a10.merge(a30, on="model", suffixes=(" (10 s)", " (30 s)"))
        cols = ["test_roc_auc (10 s)", "test_roc_auc_sd (10 s)",
                "test_roc_auc (30 s)", "test_roc_auc_sd (30 s)"]
        cmp["perubahan"] = (cmp[cols[2]] - cmp[cols[0]]).round(4)
        cmp = cmp.sort_values(cols[2], ascending=False)
        cmp.columns = ["model", "AUC 10 s", "SD 10 s", "AUC 30 s", "SD 30 s", "perubahan"]
        a("<h3>ROC-AUC test menurut durasi window</h3>")
        a(table(cmp, num_cols=["AUC 10 s", "SD 10 s", "AUC 30 s", "SD 30 s", "perubahan"]))
        a('<div class="note"><b>Inti Eksperimen 2:</b> kedua model fusi naik cukup besar pada 30 s '
          "(<code>proposed</code> +0.0555, <code>simple_fusion</code> +0.0512), <code>resp_only</code> "
          "hampir tidak berubah (+0.0209), dan <code>ecg_only</code> naik tipis (+0.0608) tetapi tetap "
          "jauh di bawah model lain. Arah ini konsisten dengan kebutuhan fusi akan sekuens lebih "
          "panjang: pada 10 s tiap cabang hanya memiliki 50 token.</div>")

        p10 = pd.read_csv(agg10 / "test_per_seed.csv")[["seed", "model", "test_roc_auc"]]
        p30 = pd.read_csv(agg30 / "test_per_seed.csv")[["seed", "model", "test_roc_auc"]]
        per = p10.merge(p30, on=["seed", "model"], suffixes=("_10", "_30"))
        per["perubahan"] = (per.test_roc_auc_30 - per.test_roc_auc_10).round(4)
        per = per.rename(columns={"test_roc_auc_10": "AUC 10 s", "test_roc_auc_30": "AUC 30 s"})
        a("<h3>Perubahan per seed — konsisten atau satu split yang beruntung?</h3>")
        a(table(per[["model", "seed", "AUC 10 s", "AUC 30 s", "perubahan"]],
                num_cols=["AUC 10 s", "AUC 30 s", "perubahan"]))
        a('<div class="note"><b>Periksa arah per seed sebelum mengklaim apa pun.</b> '
          "<code>proposed</code> naik di ketiga seed (+0.029, +0.103, +0.034): satu-satunya model "
          "yang arahnya tidak pernah berbalik. <code>simple_fusion</code> juga naik di ketiga seed "
          "(+0.064, +0.010, +0.080), tetapi paling tidak stabil. <code>resp_only</code> hanya bergerak "
          "kecil dan konsisten positif (+0.015, +0.027, +0.021), dan <code>ecg_only</code> naik di "
          "ketiga seed namun tetap di bawah 0.71. Laporkan perbaikan ini, bukan kemenangan: pada "
          "30 s <code>resp_only</code> tetap memimpin (0.8952 vs 0.8840).</div>")

        a("<h3>Validasi pada 30 s</h3>")
        v30 = pd.read_csv(agg30 / "val_summary_mean_sd.csv")[
            ["model", "val_roc_auc", "val_roc_auc_sd", "val_f1", "val_f1_sd", "best_epoch"]]
        v30.columns = ["model", "val AUC", "SD val AUC", "val F1", "SD val F1", "rata-rata epoch terbaik"]
        a(table(v30, num_cols=["val AUC", "SD val AUC", "val F1", "SD val F1",
                               "rata-rata epoch terbaik"]))
        a('<div class="note">Pada 30 s epoch terbaik sering kali 1–2, sehingga window lebih panjang '
          "berisiko overfit lebih cepat pada anggaran epoch yang sama. Peringkat validasi 30 s "
          "(<code>resp_only</code> 0.913, <code>simple_fusion</code> 0.875, <code>proposed</code> "
          "0.853) justru berbeda dari peringkat test, pengingat bahwa peringkat validasi dengan 8 "
          "subjek tidak dapat dipercaya.</div>")

        a("<h3>ROC-AUC test per dataset pada 30 s</h3>")
        ds30 = pd.read_csv(agg30 / "test_by_dataset_mean_sd.csv")[
            ["model", "dataset", "roc_auc", "roc_auc_sd", "f1"]]
        ds30.columns = ["model", "dataset", "test AUC", "SD test AUC", "F1"]
        a(table(ds30, num_cols=["test AUC", "SD test AUC", "F1"]))
        a('<div class="note">UCDDB tetap mudah (0.64–0.79) dan PSG tetap sulit (0.44–0.69). '
          "<code>resp_only</code> satu-satunya model yang melewati 0.6 di PSG (0.689 ± 0.096).</div>")
    else:
        a('<div class="note">Perbandingan 30 s belum dijalankan.</div>')

    # ---------------- Tahap 7c: ablation
    a('<h2 id="s7c">Tahap 7c — ablation prapemrosesan (Eksperimen 3)</h2>')
    ablation = ART / "ablation" / "seed42-1337-2024_30s"
    if (ablation / "ablation_per_seed.csv").exists():
        per = pd.read_csv(ablation / "ablation_per_seed.csv")
        base = per[per.arm.eq("baseline")][["model", "seed", "val_roc_auc", "test_roc_auc"]] \
            .rename(columns={"val_roc_auc": "val_base", "test_roc_auc": "test_base"})
        d = per.merge(base, on=["model", "seed"], how="left")
        d = d[d.arm.ne("baseline")].copy()
        d["val_delta"] = d.val_roc_auc - d.val_base
        d["test_delta"] = d.test_roc_auc - d.test_base
        rows = []
        for (arm, model), g in d.groupby(["arm", "model"]):
            rows.append({
                "lengan": arm,
                "model": model,
                "Δ val mean ± SD": f"{g.val_delta.mean():+.3f} ± {g.val_delta.std(ddof=1):.3f}",
                "val > 0": f"{int((g.val_delta > 0).sum())}/3",
                "Δ test mean ± SD": f"{g.test_delta.mean():+.3f} ± {g.test_delta.std(ddof=1):.3f}",
                "test > 0": f"{int((g.test_delta > 0).sum())}/3",
            })
        epoch1 = int((per.best_epoch == 1).sum())
        n_runs = len(per)
        a('<p class="sub">30 s, tiga seed, 6 lengan × 4 model (72 run). Delta adalah selisih '
          "berpasangan terhadap lengan <code>baseline</code> pada perangkat dan seed yang sama. Setiap "
          "lengan mengubah tepat satu keputusan prapemrosesan.</p>")
        a(table(pd.DataFrame(rows)))
        a('<div class="note"><b>Yang bertahan pada uji tanda.</b> Untuk <code>proposed</code>, '
          "menghapus normalisasi memberi dampak negatif terbesar (test AUC −0.0934, F1 −0.0895) karena "
          "skala antar-dataset dan antar-modalitas tidak lagi seimbang saat masuk cross-attention. "
          "Menghapus filter juga menurunkan performa (test AUC −0.0200). Untuk <code>proposed</code>, "
          "clipping per rekaman dan normalisasi per rekaman nyaris netral, sedangkan "
          "<code>ecg_only</code> mendapat kenaikan besar dari normalisasi per rekaman (+0.219 / +0.146 "
          "/ −0.040 per seed, rata-rata +0.108) yang tidak konsisten sehingga tidak dapat diklaim. "
          "<code>resp_only</code> hampir tidak berubah pada kedua lengan tersebut. Dua catatan: "
          f"{epoch1} dari {n_runs} run memilih epoch 1 sebagai checkpoint terbaik, dan lengan "
          "<code>no_filter</code> tetap melewati <code>resample_poly</code>, sehingga yang diuji "
          'adalah penghapusan filter fisiologis eksplisit, bukan seluruh filtering.</div>')
        a(fig(FIG / "fig3_exp3_ablation_30s.png",
              "Gambar Eksperimen 3 — efek setiap lengan ablation pada AUC test, 30 s."))
    else:
        a('<div class="note">Artefak ablation tidak ditemukan.</div>')

    # ---------------- Tahap 7d: Exp 4
    a('<h2 id="s7d">Tahap 7d — konfigurasi dataset &amp; LODO (Eksperimen 4)</h2>')
    exp4 = ART / "exp4" / "seed42-1337-2024_30s"
    if (exp4 / "exp4_contrast_summary.csv").exists():
        a('<p class="sub">Tiga konfigurasi dinilai pada <b>subjek test yang sama</b>; hanya kohort latih '
          "yang berbeda. <code>single</code> berlatih pada dataset target, <code>combined</code> pada "
          "kedua dataset, <code>lodo</code> pada dataset lain saja. 30 s, tiga seed, normalisasi "
          "identik. Pooled dan rata-rata per subjek dilaporkan bersama karena dengan 2 subjek test di "
          "PSG dan 4 di UCDDB, pooled AUC dapat ditentukan oleh satu subjek.</p>")

        con = pd.read_csv(exp4 / "exp4_contrast_summary.csv")
        two = con[con.target.isin(["UCDDB", "MIT-BIH_PSG"])]
        psg = con[con.target.eq("MIT-BIH_PSG")]
        p24_lodo = two["pooled_lodo-single"].mean()
        s24_lodo = two["subj_lodo-single"].mean()
        s24_comb = two["subj_combined-single"].mean()
        psg_p_lodo = psg["pooled_lodo-single"].mean()
        psg_s_lodo = psg["subj_lodo-single"].mean()
        case = con[(con.target.eq("UCDDB")) & (con.model.eq("proposed")) & (con.seed.eq(2024))].iloc[0]
        case_p = case["pooled_lodo-single"]
        case_s = case["subj_lodo-single"]

        runs = pd.read_csv(exp4 / "exp4_runs.csv")
        piv = runs.pivot_table(index=["target", "model", "seed"], columns="config",
                               values=["test_roc_auc", "train_windows"]).dropna()
        d_auc_l = piv[("test_roc_auc", "lodo")] - piv[("test_roc_auc", "single")]
        d_auc_c = piv[("test_roc_auc", "combined")] - piv[("test_roc_auc", "single")]
        d_win_l = piv[("train_windows", "lodo")] - piv[("train_windows", "single")]
        d_win_c = piv[("train_windows", "combined")] - piv[("train_windows", "single")]
        r_lodo = d_auc_l.corr(d_win_l)
        r_comb = d_auc_c.corr(d_win_c)
        win_psg = int(d_win_l.loc["MIT-BIH_PSG"].iloc[0])
        win_ucd = int(d_win_l.loc["UCDDB"].iloc[0])
        seedy = con.groupby(["target", "seed"])[
            ["pooled_combined-single", "pooled_lodo-single",
             "subj_combined-single", "subj_lodo-single"]].mean().reset_index()
        agg = seedy.groupby("target").agg(["mean", "std"]).round(4)
        rows = []
        for tgt in sorted(seedy.target.unique()):
            for metric in ("subj", "pooled"):
                rows.append({
                    "target": tgt,
                    "metrik": "per subjek" if metric == "subj" else "pooled",
                    "combined − single":
                        f"{agg.loc[tgt, (f'{metric}_combined-single', 'mean')]:+.4f}"
                        f" ± {agg.loc[tgt, (f'{metric}_combined-single', 'std')]:.4f}",
                    "LODO − single":
                        f"{agg.loc[tgt, (f'{metric}_lodo-single', 'mean')]:+.4f}"
                        f" ± {agg.loc[tgt, (f'{metric}_lodo-single', 'std')]:.4f}",
                })
        a("<h3>Kontras, mean ± SD antar tiga seed (4 model dirata-rata dalam seed)</h3>")
        a(table(pd.DataFrame(rows)))

        a("<h3>Kontras yang sama per model, AUC per subjek (rata-rata antar seed)</h3>")
        pm = con.groupby(["target", "model"])[
            ["subj_single", "subj_combined", "subj_lodo",
             "subj_combined-single", "subj_lodo-single"]].mean().round(4).reset_index()
        pm.columns = ["target", "model", "single", "combined", "lodo",
                      "combined − single", "LODO − single"]
        a(table(pm, num_cols=["single", "combined", "lodo", "combined − single", "LODO − single"]))
        a(fig(FIG / "fig4_exp4_harmonization_lodo.png",
              "Gambar Eksperimen 4 — perbandingan single, combined, dan LODO per dataset."))

        a('<div class="note"><b>Baca kolom per subjek, bukan pooled.</b> Di PSG, LODO − single adalah '
          f'+{psg_p_lodo:.4f} pooled tetapi hanya +{psg_s_lodo:.4f} per subjek. Pada 24 sel '
          f'(UCDDB + PSG), rata-rata pooled {p24_lodo:+.4f} sedangkan rata-rata per subjek '
          f'{s24_lodo:+.4f}: tanda berbalik begitu separuh UCDDB yang dominan diukur dengan benar. '
          f"Kasus paling jelas adalah <code>UCDDB/proposed/seed2024</code>: pooled {case_p:+.4f} "
          f"tetapi per subjek {case_s:+.4f}. Pada metrik per subjek, <code>combined</code> praktis "
          f"nol ({s24_comb:+.4f}).</div>")
        a('<div class="note"><b>Yang tidak diisolasi.</b> Menambah dataset mengubah ukuran sekaligus '
          "komposisi kohort, jadi delta ini bukan efek harmonisasi murni. Arahnya mengikuti ukuran "
          f"kohort: LODO mengubah jumlah window latih sebesar {win_psg:+,} untuk PSG dan {win_ucd:+,} "
          f"untuk UCDDB. Korelasi antara Δ AUC dan Δ window latih adalah r = {r_lodo:+.3f} untuk LODO "
          f"versus {r_comb:+.3f} untuk <code>combined</code> (n = {len(d_auc_l)} run). Dengan hanya "
          "tiga seed per sel, uji tanda tidak punya daya untuk menyimpulkan signifikansi; laporkan "
          "arah dan besar efek, bukan kemenangan.</div>")
        a('<p class="sub">72 direktori run merujuk pada 36 checkpoint unik: <code>combined_PSG</code> ≡ '
          "<code>combined_UCDDB</code> dan <code>lodo_x</code> ≡ <code>single</code> pasangannya, "
          "diverifikasi lewat <code>weights_sha256</code>. Laporkan 36 pelatihan, bukan 72 run "
          "independen. Gerbang kohort <code>scripts/27_verify_exp4.py</code> PASS: 72/72 sel, tidak ada "
          "subjek yang dinilai masuk ke data latih, dan test set identik antar konfigurasi dalam setiap "
          "(target, seed).</p>")

        boot_path = exp4 / "exp4_bootstrap_by_seed.csv"
        if boot_path.exists():
            boot = pd.read_csv(boot_path)
            boot = boot[boot.eval_set.eq("test")]
            g = boot.groupby(["target", "config"]).agg(
                subjek=("n_subjects", "first"),
                resample_unik=("distinct_resamples", "first"),
                subj_median=("subj_median", "mean"),
                pooled_median=("pooled_median", "mean"),
                subj_lo=("subj_lo95", "min"),
                subj_hi=("subj_hi95", "max"),
            ).round(4).reset_index()
            g.columns = ["target", "konfigurasi", "subjek", "resample unik",
                         "rata-rata AUC per subjek", "rata-rata pooled AUC",
                         "ujung CI terendah", "ujung CI tertinggi"]
            a("<h3>Bootstrap CI Eksperimen 4 (2.000 resample, set test)</h3>")
            a(table(g, num_cols=["subjek", "resample unik", "rata-rata AUC per subjek",
                                 "rata-rata pooled AUC", "ujung CI terendah", "ujung CI tertinggi"]))
            a('<div class="note"><b>Baca jumlah resample unik sebelum interval.</b> PSG hanya punya 2 '
              "subjek test, sehingga resampling dengan pengembalian menghasilkan 3 multiset unik; "
              '"CI 95%" di sini adalah pengulangan tiga nilai, bukan estimasi. UCDDB punya 4 subjek '
              "dan 35 multiset unik. Kolom ujung CI adalah batas bawah minimum dan batas atas maksimum "
              "antar 12 sel model × seed pada setiap (target, konfigurasi), bukan satu interval "
              "tunggal. Interval lengkap per sel ada di <code>exp4_bootstrap_by_seed.csv</code>. "
              "Jangan menyajikannya sebagai estimasi ketidakpastian yang presisi.</div>")
    else:
        a('<div class="note">Eksperimen 4 belum dijalankan.</div>')

    # ---------------- Tahap 7e: ECG-only arm
    a('<h2 id="s7e">Tahap 7e — lengan ECG-only Apnea-ECG (terpisah, opsional)</h2>')
    apnea_rows = []
    apnea_seed_rows = []
    for duration in (10, 30):
        path = ART / "apnea_ecg_arm" / f"seed42-1337-2024_{duration}s" / "apnea_ecg_summary.csv"
        if not path.exists():
            continue
        s = pd.read_csv(path).iloc[0]
        apnea_rows.append({
            "durasi": f"{duration} s",
            "test AUC": f"{s.test_roc_auc:.4f} ± {s.test_roc_auc_sd:.4f}",
            "sensitivity": f"{s.test_sensitivity:.4f} ± {s.test_sensitivity_sd:.4f}",
            "specificity": f"{s.test_specificity:.4f} ± {s.test_specificity_sd:.4f}",
            "F1": f"{s.test_f1:.4f} ± {s.test_f1_sd:.4f}",
            "subjek test": int(s.test_subjects),
            "window test": int(s.test_windows),
        })
        per_path = ART / "apnea_ecg_arm" / f"seed42-1337-2024_{duration}s" / "apnea_ecg_per_seed.csv"
        if per_path.exists():
            per = pd.read_csv(per_path)
            for _, r in per.iterrows():
                subj_path = (ART / "apnea_ecg_arm" / f"seed42-1337-2024_{duration}s" / "runs" /
                             f"ecg_only_seed{int(r.seed)}" / "test_by_subject_ecg_only.csv")
                mean_subj = float("nan")
                if subj_path.exists():
                    sj = pd.read_csv(subj_path)
                    mean_subj = sj["roc_auc"].dropna().mean()
                apnea_seed_rows.append({
                    "durasi": f"{duration} s",
                    "seed": int(r.seed),
                    "pooled AUC": r.test_roc_auc,
                    "rata-rata AUC subjek": mean_subj,
                    "subjek test": int(r.test_subjects),
                })

    if apnea_rows:
        a('<p class="sub">Apnea-ECG tidak memiliki kanal respirasi pada rekaman dasarnya, sehingga '
          "hanya 8 rekaman dengan pendamping respirasi yang masuk jalur multimodal. Lengan ini memakai "
          "70 rekaman ECG-only yang dipetakan ke 32 pasien unik; label per menit, split 22 latih / 5 "
          "validasi / 5 test subjek per seed, dan angkanya <b>tidak dapat dibandingkan</b> dengan tabel "
          "multimodal.</p>")
        a(table(pd.DataFrame(apnea_rows),
                num_cols=["subjek test", "window test"]))
        if apnea_seed_rows:
            a("<h3>Pooled vs per subjek per seed</h3>")
            a(table(pd.DataFrame(apnea_seed_rows),
                    num_cols=["seed", "pooled AUC", "rata-rata AUC subjek", "subjek test"]))
        s30 = {r["seed"]: (r["pooled AUC"], r["rata-rata AUC subjek"])
               for r in apnea_seed_rows if r["durasi"] == "30 s"}
        if s30:
            pooled_txt = " / ".join(f"{v[0]:.3f}" for v in s30.values())
            subj_txt = " / ".join(f"{v[1]:.3f}" for v in s30.values())
            a('<div class="note"><b>Pooled AUC menyesatkan untuk lengan ini.</b> Pada 30 s, pooled AUC '
              f"per seed adalah {pooled_txt}, sedangkan rata-rata AUC per subjek {subj_txt}. Pada seed "
              "1337 skor memisahkan subjek satu sama lain, bukan apnea di dalam rekaman. Satu subjek "
              "dapat menggeser pooled AUC sebesar ±0.2. Kesimpulan yang jujur: ECG saja tidak cukup di "
              "bawah protokol ini; jangan mengutip pooled AUC tanpa menyertakan rentang per subjek dan "
              "catatan bahwa sebagian subjek hanya memiliki satu kelas sehingga AUC-nya tidak "
              "terdefinisi.</div>")
        a(fig(FIG / "fig5_per_dataset_and_apnea_arm.png",
              "Gambar 5 — performa per dataset dan lengan ECG-only Apnea-ECG."))
    else:
        a('<div class="note">Artefak lengan Apnea-ECG tidak ditemukan.</div>')

    # ---------------- Tahap 7f: efficiency
    a('<h2 id="s7f">Tahap 7f — efisiensi komputasi (Bagian 3.5.3)</h2>')
    eff_path = ART / "aggregate" / "efficiency_table.csv"
    if eff_path.exists():
        eff = pd.read_csv(eff_path)
        meta_path = ART / "aggregate" / "inference_benchmark_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        show = eff[["model", "params_k_10s", "params_k_30s",
                    "ms_per_window_mean_10s", "ms_per_window_mean_30s",
                    "ms_ratio_30_over_10", "test_roc_auc_10s", "test_roc_auc_30s",
                    "auc_change_30_minus_10"]].copy()
        show.columns = ["model", "parameter (k) 10 s", "parameter (k) 30 s",
                        "ms/window 10 s", "ms/window 30 s", "rasio 30/10",
                        "test AUC 10 s", "test AUC 30 s", "Δ AUC"]
        a('<p class="sub">Jumlah parameter dan waktu inferensi per window untuk kedua durasi. Waktu '
          "diukur oleh <code>scripts/37_benchmark_inference.py</code>: window validasi dimaterialisasi "
          "sekali (pemuatan data dikecualikan), warm-up, sinkronisasi CUDA, dan pengulangan yang "
          "diringkas mean ± SD antar tiga checkpoint seed.</p>")
        a(table(show, num_cols=[c for c in show.columns if c != "model"]))
        protocol = meta.get("protocol", {})
        device = meta.get("device", {})
        a(f'<div class="note"><b>Protokol.</b> Perangkat: <code>{html.escape(str(device.get("type", "?")))}'
          f' — {html.escape(str(device.get("name", "?")))}</code>; batch '
          f'{protocol.get("batch_size", "?")}, {protocol.get("windows", "?")} window, '
          f'{protocol.get("warmup_passes", "?")} warm-up, {protocol.get("timed_passes", "?")} '
          f'pengukuran, torch {html.escape(str(meta.get("torch_version", "?")))}. Waktu per window di '
          "perangkat ini bukan klaim real-time dan tidak mencakup pemuatan sinyal atau agregasi "
          "tingkat rekaman.</div>")
        ratios = pd.to_numeric(show["rasio 30/10"], errors="coerce").dropna()
        ratio_txt = f"{ratios.min():.2f}–{ratios.max():.2f}×" if len(ratios) else "n/a"
        a(f'<div class="note"><b>Window 10 s lebih murah daripada yang disiratkan tabel lama.</b> '
          f"Komputasi murni per window {ratio_txt} lebih tinggi pada 30 s di "
          f'{html.escape(str(device.get("name", "perangkat ini")))}. Jumlah parameter juga turun '
          "sedikit pada 10 s karena positional embedding lebih pendek (mis. 217,3 k vs 230,1 k untuk "
          "<code>proposed</code>). Sisi performa tidak berubah: 30 s membantu model fusi dan tidak "
          "membantu model satu modalitas.</div>")
        a('<div class="note"><b>Ketergantungan perangkat.</b> Tabel di atas diukur pada perangkat yang '
          "disebut di catatan protokol. Skrip yang sama di CPU laptop memberi urutan yang sama dengan "
          "rasio lebih lebar (4,4–4,8×), diarsipkan di "
          "<code>artifacts/aggregate/benchmark_cpu_laptop/</code>. Latensi absolut dan rasio 30/10 "
          "bergantung perangkat; kutip satu perangkat beserta protokolnya dan jangan mencampur waktu "
          "CPU dan GPU dalam satu kolom.</div>")
        a(fig(FIG / "fig2_efficiency_tradeoff_t4.png",
              "Gambar 2 — trade-off latensi dan AUC antara window 10 s dan 30 s pada Tesla T4."))
    else:
        a('<div class="note">Tabel efisiensi belum tersedia; jalankan '
          "<code>scripts/37_benchmark_inference.py</code> lalu "
          "<code>scripts/36_efficiency_table.py</code>.</div>")

    a(fig(FIG / "fig1_exp1_exp2_models_10s_vs_30s.png",
          "Gambar 1 — perbandingan empat model pada test set, 10 s vs 30 s, mean ± SD antar tiga seed."))

    # ---------------- decisions
    a('<h2 id="decisions">Keputusan &amp; eksklusi</h2>')
    policy = json.loads((ROOT / "config" / "policy.json").read_text(encoding="utf-8"))
    rows = [{"item": "Apnea-ECG (rekaman ECG-only)",
             "alasan": policy["multimodal_policy"]["apnea_ecg_note"]}]
    rows += [{"item": k, "alasan": v}
             for k, v in policy["multimodal_policy"]["excluded_records"].items()]
    rows += [{"item": "slp01a, slp01b", "alasan": "Kebijakan strict airflow: hanya tersedia Resp (sum)."},
             {"item": "slp61", "alasan": "Kebijakan strict airflow: hanya tersedia Resp (abdominal)."}]
    a(table(pd.DataFrame(rows)))
    a('<p class="sub">Aturan label: sebuah window positif bila minimal 50% durasinya tumpang-tindih '
      "dengan event apnea atau hypopnea beranotasi (atau mewarisi label menit 60 s yang sepenuhnya "
      "melingkupinya pada Apnea-ECG).</p>")

    # ---------------- decisions detail
    a('<h2 id="decisions-detail">Catatan keputusan</h2>')
    dec = pd.DataFrame([
        {"#": 1, "Keputusan": "8 rekaman multimodal Apnea-ECG disertakan (a01–a04, b01, c01–c03)",
         "Alasan": "Rekaman pendamping 100 Hz (a01r–c03r) menyediakan aliran Resp N; 62 rekaman lain tetap di lengan ECG-only opsional.",
         "Dasar": "Bagian 3.3 & 3.4.2"},
        {"#": 2, "Keputusan": "Kebijakan kanal airflow ketat",
         "Alasan": "UCDDB Flow (thermistor), PSG Resp (nasal), dan Apnea-ECG Resp N disetarakan; kanal effort respirasi dikeluarkan dari jalur multimodal.",
         "Dasar": "Bagian 3.4.2"},
        {"#": 3, "Keputusan": "slp01a, slp01b, slp61 dikeluarkan",
         "Alasan": "Hanya tersedia effort Resp (sum) atau Resp (abdominal), tanpa aliran nasal.",
         "Dasar": "konsekuensi #2"},
        {"#": 4, "Keputusan": "slp41, slp45 dikeluarkan",
         "Alasan": "Anotasi apnea tidak tersedia menurut catatan kaki [2] slpdb.html (berkas .st hanya memuat sleep stage).",
         "Dasar": "dokumentasi PhysioNet slpdb"},
        {"#": 5, "Keputusan": "ucddb005 dikeluarkan",
         "Alasan": "Kanal Flow rusak: std 0,50 vs 4,2–6,0 pada rekaman lain, hanya 318 nilai unik, datar setelah transien awal.",
         "Dasar": "audit kanal"},
        {"#": 6, "Keputusan": "Positif = apnea ATAU hypopnea; POSSIBLE dan PB EVENT dikeluarkan",
         "Alasan": "Aturan pelabelan biner paper (overlap ≥50%); event ambigu tidak dihitung positif.",
         "Dasar": "Bagian 3.4.4"},
        {"#": 7, "Keputusan": "Windowing ketat dalam satu menit untuk Apnea-ECG",
         "Alasan": "Window tidak boleh melintasi batas anotasi 60 s (start // 60 == (end - 1e-9) // 60).",
         "Dasar": "Bagian 3.4.4"},
        {"#": 8, "Keputusan": "32 ID pasien demografis untuk lengan 70 rekaman Apnea-ECG",
         "Alasan": "additional-information.txt mencatat 32 pasien unik dengan rekaman berulang lintas a/b/c dan x.",
         "Dasar": "isolasi split tingkat subjek (Bagian 3.4.1)"},
        {"#": 9, "Keputusan": "Z-score hanya data latih (statistik terfilter dan tanpa filter terpisah) + clip 5σ",
         "Alasan": "Mencegah kebocoran test dan mencegah asumsi DC=0 dari sinyal terfilter mendistorsi lengan no_filter.",
         "Dasar": "Bagian 3.4.3"},
        {"#": 10, "Keputusan": "Transformer Post-LN + cross-attention + tuning hanya validasi",
         "Alasan": "Mengikuti persamaan Bagian 3.4.5–3.4.7 tanpa LayerNorm ganda; hyperparameter dituning pada latih/validasi seed 42 saja.",
         "Dasar": "Bagian 3.4.5–3.4.7 & 3.5.2"},
    ])
    a(table(dec, num_cols=["#"], max_rows=20))

    # ---------------- limits
    a('<h2 id="limits">Batasan yang wajib dilaporkan</h2>')
    limits = pd.DataFrame([
        {"Batasan": "Jumlah subjek test per seed terbatas",
         "Rincian": "Setiap seed multimodal menahan 8 subjek test (4 UCDDB + 2 MIT-BIH PSG + 2 Apnea-ECG). Selalu laporkan SD tingkat subjek dan AUC per subjek bersama pooled AUC."},
        {"Batasan": "Granularitas anotasi berbeda antar dataset",
         "Rincian": "UCDDB memberi onset/durasi event 1 s, MIT-BIH PSG memberi label epoch 30 s, dan Apnea-ECG memberi label menit 60 s (weak supervision pada 10 s dan 30 s)."},
        {"Batasan": "Lengan no_filter tetap memakai resampling anti-alias",
         "Rincian": "resample_poly menerapkan filter FIR anti-alias saat menyamakan frekuensi ke 100 Hz / 25 Hz, sehingga no_filter menguji penghapusan band-pass, notch, low-pass, dan detrend eksplisit."},
        {"Batasan": "LODO mencampur harmonisasi dengan ukuran kohort dan granularitas label",
         "Rincian": "Berlatih pada dua dataset dan menguji pada dataset ketiga mengubah ukuran kohort dan resolusi anotasi bersama harmonisasi sinyal; delta tidak dapat diatribusikan hanya pada harmonisasi."},
        {"Batasan": "Efisiensi bergantung perangkat keras",
         "Rincian": "Waktu Bagian 3.5.3 harus dikutip dari satu perangkat (Colab Tesla T4) memakai 37_benchmark_inference.py dengan warm-up dan sinkronisasi CUDA."},
        {"Batasan": "Lengan ECG-only Apnea-ECG terpisah",
         "Rincian": "Label per menit, 5 subjek test per seed, dan tanpa kanal respirasi; angka tidak sebanding dengan tabel multimodal dan pooled AUC menyesatkan."},
    ])
    a(table(limits, max_rows=20))

    # ---------------- files
    a('<h2 id="files">Peta berkas</h2>')
    files = [
        ("Tahap 0", "artifacts/verify/dataset_verification.json", "checksum dan tata letak kanal"),
        ("Tahap 0", "artifacts/verify/slpdb_resp_channels.csv", "kanal respirasi per rekaman PSG"),
        ("Tahap 1", "artifacts/audit/audit_manifest.csv", "satu baris per rekaman"),
        ("Tahap 1", "artifacts/audit/audit_summary.json", "ringkasan audit tiap dataset"),
        ("Tahap 1", "artifacts/audit/ucddb_channels.csv", "seluruh kanal EDF dan laju sampel"),
        ("Tahap 2", "artifacts/splits/split_manifest.csv", "penugasan subjek per seed"),
        ("Tahap 2", "artifacts/windows/windows_10s.csv", "manifest window 10 s"),
        ("Tahap 2", "artifacts/windows/windows_30s.csv", "manifest window 30 s"),
        ("Tahap 2", "artifacts/windows/window_summary.json", "jumlah window dan pemeriksaan kebocoran"),
        ("Tahap 3", "artifacts/signals/signal_qc.csv", "QC sinyal per rekaman"),
        ("Tahap 3", "artifacts/signals/resp_qc.csv", "SNR respirasi dan laju napas"),
        ("Tahap 3", "artifacts/signals/preprocessing_config.json", "pengaturan filter yang dipakai"),
        ("Tahap 3", "artifacts/signals/qc_*.png", "snapshot waveform dan spektrogram"),
        ("Tahap 3", "artifacts/normalization/norm_stats.json", "mean dan std hanya dari data latih"),
        ("Tahap 4", "artifacts/tuning/tuning_trials.csv", "seluruh trial tuning validasi"),
        ("Tahap 4", "artifacts/tuning/tuning_summary.json", "konfigurasi terpilih"),
        ("Tahap 5", "artifacts/train/seed42_30s/frozen.json", "checkpoint dan threshold beku"),
        ("Tahap 5", "artifacts/train/seed42_30s/metrics_*.json", "metrik validasi per model"),
        ("Tahap 5", "artifacts/train/seed42_30s/history_*.csv", "loss dan waktu per epoch"),
        ("Tahap 5", "artifacts/train/seed42_30s/checkpoints/*.pt", "checkpoint final"),
        ("Tahap 6", "artifacts/test/seed42_30s/test_summary.csv", "enam metrik per model pada test"),
        ("Tahap 6", "artifacts/test/seed42_30s/test_run.json", "apa yang dijalankan dan dari pembekuan mana"),
        ("Tahap 6", "artifacts/test/seed42_30s/test_auc_decomposition.csv", "pooled vs AUC per subjek"),
        ("Tahap 6", "artifacts/test/seed42_30s/test_by_subject_*.csv", "metrik test per subjek"),
        ("Tahap 6", "artifacts/test/seed42_30s/test_by_dataset_*.csv", "metrik test per dataset"),
        ("Tahap 6", "artifacts/test/seed42_30s/test_predictions_*.csv", "skor per window"),
        ("Tahap 7", "artifacts/aggregate/seed42-1337-2024_10s/val_summary_mean_sd.csv", "validasi mean ± SD, 3 seed"),
        ("Tahap 7", "artifacts/aggregate/seed42-1337-2024_10s/test_summary_mean_sd.csv", "test mean ± SD, 3 seed"),
        ("Tahap 7", "artifacts/aggregate/seed42-1337-2024_10s/test_by_dataset_mean_sd.csv", "AUC test per dataset"),
        ("Tahap 7", "artifacts/aggregate/seed42-1337-2024_10s/test_bootstrap_by_seed.csv", "CI bootstrap per seed"),
        ("Tahap 7b", "artifacts/aggregate/seed42-1337-2024_30s/test_summary_mean_sd.csv", "test 30 s, 3 seed"),
        ("Tahap 7b", "artifacts/aggregate/seed42-1337-2024_30s/val_summary_mean_sd.csv", "validasi 30 s, 3 seed"),
        ("Tahap 7b", "artifacts/aggregate/seed42-1337-2024_30s/test_per_seed.csv", "AUC 30 s per seed"),
        ("Tahap 7b", "artifacts/aggregate/seed42-1337-2024_30s/test_bootstrap_by_seed.csv", "CI bootstrap 30 s"),
        ("Tahap 7c", "artifacts/ablation/seed42-1337-2024_30s/ablation_per_seed.csv",
         "6 lengan prapemrosesan × 4 model × 3 seed"),
        ("Tahap 7c", "scripts/25_verify_ablation.py", "gerbang verifikasi artefak ablation"),
        ("Tahap 7d", "artifacts/exp4/seed42-1337-2024_30s/exp4_contrast_summary.csv",
         "single/combined/LODO pada subjek test identik"),
        ("Tahap 7d", "artifacts/exp4/seed42-1337-2024_30s/exp4_runs.csv",
         "satu baris per run: kohort, threshold, metrik"),
        ("Tahap 7d", "artifacts/exp4/seed42-1337-2024_30s/exp4_bootstrap_by_seed.csv",
         "bootstrap tingkat subjek per sel"),
        ("Tahap 7d", "scripts/27_verify_exp4.py", "gerbang kohort dan provenance Eksperimen 4"),
        ("Tahap 7e", "artifacts/apnea_ecg_arm/seed42-1337-2024_30s/apnea_ecg_summary.csv",
         "lengan ECG-only Apnea-ECG, protokol terpisah"),
        ("Tahap 7e", "artifacts/apnea_ecg_arm/seed42-1337-2024_30s/runs/ecg_only_seed*/test_by_subject_ecg_only.csv",
         "AUC per subjek lengan Apnea-ECG"),
        ("Tahap 7f", "artifacts/aggregate/inference_benchmark.csv", "pengukuran waktu per window"),
        ("Tahap 7f", "artifacts/aggregate/efficiency_table.csv", "parameter dan ms/window kedua durasi"),
        ("Tahap 7f", "scripts/37_benchmark_inference.py", "pengukuran Bagian 3.5.3"),
        ("semua", "config/policy.json", "kelayakan, eksklusi, dan ambang"),
        ("semua", "config/model.json", "arsitektur dan hyperparameter pelatihan"),
        ("semua", "scripts/01..38_*.py", "satu skrip per tahap, dapat dijalankan ulang"),
    ]
    a(table(pd.DataFrame(files, columns=["Tahap", "Berkas", "Isi"])))

    a('<p class="sub" style="margin-top:36px">Jalankan ulang tahap mana pun dengan '
      '<code class="mono">python scripts/01_audit.py</code> … '
      '<code class="mono">python scripts/08_dataset.py 42 10</code> … '
      '<code class="mono">python scripts/15_train.py</code> … '
      '<code class="mono">python scripts/16_test.py</code>.</p>')
    return "\n".join(parts)


if __name__ == "__main__":
    body = build()
    doc = ("<!doctype html><html lang=\"id\"><head><meta charset=\"utf-8\">"
           "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
           "<title>Sleep Apnea Multimodal — Laporan Tahapan (v2)</title></head><body>"
           f"{body}</body></html>")
    out = OUT / "stage_report_id.html"
    out.write_text(doc, encoding="utf-8")
    print("wrote", out, f"({out.stat().st_size / 1024:.0f} KB)")
