# -*- coding: utf-8 -*-
"""Halaman Kinerja Model: metrik data uji, baseline, simulasi ambang, penjelasan fitur, keterbatasan. DATA DUMMY."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dashboard_util as U  # noqa: E402

bundle, _ = U.muat_model()
metrik, perbandingan, importance = U.muat_metrik()
df = U.muat_skor()
uji = df[df["Set"] == "Data Uji"].copy()
y = uji["Anomaly_Reference_Label"].astype(int).values
AMBANG = bundle["ambang"]
NAMA = bundle["nama_model"]

U.judul_halaman("grafik", "Kinerja Model",
                f"Seberapa jauh skor model dapat dipercaya? Dievaluasi pada {U.fmt_angka(len(uji))} klaim data uji "
                "yang tidak dipakai melatih model.")

terpilih = perbandingan[perbandingan["Model"] == NAMA].iloc[0]
dummy = perbandingan[perbandingan["Model"].str.contains("Dummy")].iloc[0]
aturan = perbandingan[perbandingan["Model"].str.contains("Aturan")].iloc[0]
cv = pd.DataFrame(metrik["cv"])
cv_t = cv[cv["Model"] == NAMA].iloc[0]

t1, t2, t3, t4, t5 = st.tabs([":material/summarize: Ringkasan", ":material/tune: Simulasi ambang",
                              ":material/show_chart: Kurva & perbandingan", ":material/lightbulb: Penjelasan model",
                              ":material/report: Keterbatasan"])

# ================================================================ 1. ringkasan
with t1:
    U.baris_kartu([
        U.kartu("presisi", "Precision", U.fmt_pct(terpilih["Precision"]),
                "klaim ditandai yang memang tidak wajar", warna=U.TEAL, latar="#E3F7F4"),
        U.kartu("tinjau", "Recall", U.fmt_pct(terpilih["Recall"]),
                "klaim tidak wajar yang tertangkap", warna=U.MERAH, latar="#FDECEC"),
        U.kartu("grafik", "PR-AUC", U.fmt_angka(terpilih["PR-AUC"], 3),
                f"aturan rasio {U.fmt_angka(aturan['PR-AUC'], 3)} · acak {U.fmt_angka(dummy['PR-AUC'], 3)}"),
        U.kartu("cek", "Precision@100", U.fmt_pct(terpilih["Precision@100"], 0),
                "dari 100 klaim berskor tertinggi", warna=U.NAVY),
        U.kartu("model", "CV PR-AUC (5-fold)", U.fmt_angka(cv_t["CV PR-AUC"], 3),
                f"± {U.fmt_angka(cv_t['± sd'], 3)} · dekat dengan hasil uji", warna=U.ORANYE,
                latar="#FEF3E6"),
    ])
    st.write("")
    kiri, kanan = st.columns([1.8, 1])
    with kiri, st.container(border=True):
        st.markdown("**Perbandingan dengan baseline (data uji)**")
        tampil = perbandingan.copy()
        tampil["Model"] = np.where(tampil["Model"] == NAMA, "⭐ " + tampil["Model"] + " (terpilih)",
                                   tampil["Model"].str.replace("Baseline: ", "Baseline · ", regex=False)
                                   .str.replace("Dummy (prior)", "kelas mayoritas", regex=False))
        kol = ["Model", "PR-AUC", "Precision", "Recall", "F1", "Precision@100"]
        st.dataframe(tampil[kol].rename(columns={"Precision@100": "P@100"}), hide_index=True, width="stretch",
                     column_config={
                         "Model": st.column_config.TextColumn(width=200),
                         "PR-AUC": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1, width=115),
                         "Precision": st.column_config.NumberColumn(format="percent", width=80),
                         "Recall": st.column_config.NumberColumn(format="percent", width=72),
                         "F1": st.column_config.NumberColumn(format="%.3f", width=58),
                         "P@100": st.column_config.NumberColumn(format="percent", width=70,
                                                               help="Precision pada 100 klaim berskor tertinggi"),
                     })
        st.caption("Model dipilih dari skor validasi silang pada data latih, bukan dari data uji. Ambang tiap model "
                   "dipilih dari prediksi out-of-fold data latih (memaksimalkan F1).")
    with kanan, st.container(border=True):
        st.markdown("**Artinya dalam bahasa sehari-hari**")
        tp_rate = terpilih["Precision"]
        st.html(f"""
        <div class="cek">{U.ik("cek", U.TEAL)}<div>Dari <b>10 klaim</b> yang ditandai model, sekitar
          <b>{round(10 * tp_rate)}</b> memang tidak wajar.</div></div>
        <div class="cek">{U.ik("cek", U.TEAL)}<div>Dari <b>4 klaim</b> tidak wajar, sekitar <b>3</b> tertangkap; sisanya
          lolos, terutama penggelembungan biaya yang halus (A1).</div></div>
        <div class="cek">{U.ik("cek", U.TEAL)}<div>Dibanding aturan tunggal "tagihan &gt; 1,5 × tarif acuan", kemampuan
          mengurutkan klaim <b>{U.fmt_angka(terpilih['PR-AUC'] / aturan['PR-AUC'], 1)}×</b> lebih baik.</div></div>
        <div class="cek">{U.ik("cek", U.TEAL)}<div>Hasil validasi silang ({U.fmt_angka(cv_t['CV PR-AUC'], 3)}) dekat dengan
          hasil uji ({U.fmt_angka(terpilih['PR-AUC'], 3)}), sehingga model tidak sekadar menghafal data latih.</div></div>
        """)
    st.write("")
    U.catatan_dummy("<b>DATA DUMMY</b> — angka ini membuktikan pipeline bekerja pada pola yang ditanam generator, "
                    "<b>bukan</b> kinerja pada data nyata.")

# ================================================================ 2. simulasi ambang
with t2:
    st.markdown("Geser ambang untuk melihat **kompromi** antara beban kerja verifikator dan klaim yang lolos. "
                f"Ambang resmi model tetap **{U.fmt_angka(AMBANG, 3)}** (dipilih dari data latih); simulasi ini hanya "
                "untuk diskusi kapasitas, bukan untuk memilih ulang ambang dari data uji.")
    amb = st.slider("Ambang skor risiko", 0.050, 0.950, float(round(AMBANG, 3)), 0.001, key="k_ambang",
                    format="%.3f")
    pred = (uji["Skor_Risiko"].values >= amb).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    U.baris_kartu([
        U.kartu("tinjau", "Klaim harus ditinjau", U.fmt_angka(tp + fp), f"{U.fmt_pct((tp + fp) / len(y))} dari data uji",
                warna=U.NAVY),
        U.kartu("presisi", "Precision", U.fmt_pct(prec), f"{tp} benar dari {tp + fp} ditandai", warna=U.TEAL,
                latar="#E3F7F4"),
        U.kartu("cek", "Recall", U.fmt_pct(rec), f"{tp} dari {tp + fn} klaim tidak wajar tertangkap", warna=U.MERAH,
                latar="#FDECEC"),
        U.kartu("peringatan", "Klaim tidak wajar lolos", U.fmt_angka(fn), f"F1 = {U.fmt_angka(f1, 3)}",
                warna=U.ORANYE, latar="#FEF3E6"),
    ])
    st.write("")
    s1, s2 = st.columns([1.3, 1])
    with s1, st.container(border=True):
        st.markdown("**Kurva Precision–Recall dan posisi ambang**")
        p, r, thr = precision_recall_curve(y, uji["Skor_Risiko"])
        fig = go.Figure()
        fig.add_scatter(x=r, y=p, mode="lines", line=dict(color=U.BIRU, width=2.5), name=NAMA,
                        hovertemplate="recall %{x:.2f} · precision %{y:.2f}<extra></extra>")
        i_res = int(np.argmin(np.abs(thr - AMBANG)))
        fig.add_scatter(x=[r[i_res]], y=[p[i_res]], mode="markers+text", text=["ambang resmi"],
                        textposition="bottom left", marker=dict(size=11, color=U.NAVY, symbol="diamond"),
                        name="Ambang resmi", hoverinfo="skip")
        fig.add_scatter(x=[rec], y=[prec], mode="markers", marker=dict(size=15, color=U.GOLD,
                        line=dict(color=U.NAVY, width=2)), name="Ambang simulasi", hoverinfo="skip")
        fig.add_hline(y=y.mean(), line_dash="dash", line_color=U.MERAH,
                      annotation_text=f"tebakan acak ({U.fmt_angka(y.mean(), 2)})", annotation_position="bottom right")
        fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", yaxis_range=[0, 1.05], xaxis_range=[0, 1.02])
        U.tampilkan_grafik(U.gaya(fig, 340, legenda_bawah=True))
    with s2, st.container(border=True):
        st.markdown("**Confusion matrix pada ambang simulasi**")
        cm = np.array([[tn, fp], [fn, tp]])
        pct = cm / cm.sum(axis=1, keepdims=True)
        teks = [[f"<b>{U.fmt_angka(cm[i, j])}</b><br>{U.fmt_pct(pct[i, j], 0)} dari baris" for j in range(2)]
                for i in range(2)]
        fig = go.Figure(go.Heatmap(z=pct, x=["Diprediksi wajar", "Diprediksi tidak wajar"],
                                   y=["Sebenarnya wajar", "Sebenarnya tidak wajar"], text=teks, texttemplate="%{text}",
                                   colorscale=[[0, "#F3F7FC"], [1, U.BIRU]], showscale=False, zmin=0, zmax=1,
                                   textfont=dict(size=15), hoverinfo="skip"))
        fig.update_layout(yaxis=dict(autorange="reversed"))
        U.tampilkan_grafik(U.gaya(fig, 340))

# ================================================================ 3. kurva & perbandingan
with t3:
    g1, g2 = st.columns(2)
    with g1, st.container(border=True):
        st.markdown("**Kurva Precision–Recall: model vs baseline**")
        fig = go.Figure()
        seri = {NAMA: (uji["Skor_Risiko"], U.BIRU),
                "Isolation Forest (tanpa label)": (uji["Skor_Anomali_IF"], U.GOLD),
                "Aturan rasio tagihan/tarif": (uji["Rasio_Tagihan_thd_Estimasi"].fillna(1), U.ABU)}
        for nama, (s, warna) in seri.items():
            p, r, _ = precision_recall_curve(y, s)
            fig.add_scatter(x=r, y=p, mode="lines", line=dict(color=warna, width=2.5),
                            name=f"{nama} (AP {U.fmt_angka(average_precision_score(y, s), 2)})")
        fig.add_hline(y=y.mean(), line_dash="dash", line_color=U.MERAH,
                      annotation_text=f"tebakan acak ({U.fmt_angka(y.mean(), 2)})", annotation_position="bottom right")
        fig.update_layout(xaxis_title="Recall", yaxis_title="Precision", yaxis_range=[0, 1.05])
        U.tampilkan_grafik(U.gaya(fig, 380, legenda_bawah=True))
    with g2, st.container(border=True):
        st.markdown("**Precision@k: berapa yang benar bila meninjau k klaim teratas**")
        ks = [25, 50, 100, 150, 200, 250, 300]

        def pk(s, k):
            return y[np.argsort(-np.asarray(s))[:k]].mean()
        pkdf = pd.DataFrame({"k": ks * 3,
                             "Precision@k": [pk(uji["Skor_Risiko"], k) for k in ks]
                             + [pk(uji["Skor_Anomali_IF"], k) for k in ks] + [y.mean()] * len(ks),
                             "Model": [NAMA] * len(ks) + ["Isolation Forest (tanpa label)"] * len(ks)
                             + ["Tebakan acak"] * len(ks)})
        fig = px.line(pkdf, x="k", y="Precision@k", color="Model", markers=True,
                      color_discrete_map={NAMA: U.BIRU, "Isolation Forest (tanpa label)": U.GOLD,
                                          "Tebakan acak": U.MERAH})
        fig.update_layout(yaxis_range=[0, 1.05], yaxis_tickformat=".0%",
                          xaxis_title="k (jumlah klaim teratas yang ditinjau)")
        U.tampilkan_grafik(U.gaya(fig, 380, legenda_bawah=True))
    with st.expander("Hasil validasi silang 5-fold dan parameter terbaik", icon=":material/table_chart:"):
        cv_tbl = cv.copy()
        cv_tbl["Parameter terbaik"] = cv_tbl["Model"].map(lambda m: str(metrik.get("parameter_terbaik", {}).get(m, "-")))
        st.dataframe(cv_tbl, hide_index=True, width="stretch")
        selisih = float((uji["Skor_Risiko"] - uji["Skor_Notebook"]).abs().max())
        st.caption(f"Pemeriksaan konsistensi: selisih maksimum skor dashboard vs notebook = {selisih:.2e} "
                   "(model yang sama dimuat ulang, tidak dilatih ulang).")

# ================================================================ 4. penjelasan model
with t4:
    g3, g4 = st.columns(2)
    with g3, st.container(border=True):
        st.markdown("**Fitur yang paling memengaruhi model** (permutation importance)")
        imp = importance.sort_values("Penurunan PR-AUC", ascending=False).head(12).iloc[::-1].copy()
        imp["Fitur"] = imp["Fitur"].map(lambda f: U._LABEL.get(f, f))
        fig = px.bar(imp, x="Penurunan PR-AUC", y="Fitur", orientation="h", error_x="sd",
                     color_discrete_sequence=[U.BIRU])
        fig.update_layout(yaxis_title=None, xaxis_title="Penurunan PR-AUC bila fitur diacak")
        U.tampilkan_grafik(U.gaya(fig, 420))
        st.caption("Makin panjang batang, makin besar ketergantungan model pada fitur itu. Fitur kontrol seperti jenis "
                   "kelamin dan wilayah bernilai ≈ 0: model tidak menebak dari fitur acak.")
    with g4, st.container(border=True):
        st.markdown("**Recall per pola yang ditanam generator** (kunci jawaban)")
        pos_ = uji[uji["Anomaly_Reference_Label"] == 1]
        batas_if = np.sort(uji["Skor_Anomali_IF"])[-int(y.sum())]
        rec_ = (pos_.assign(tertangkap=(pos_["Skor_Risiko"] >= AMBANG).astype(int),
                            IF=(pos_["Skor_Anomali_IF"] >= batas_if).astype(int))
                .groupby("Anomaly_Reference_Type")[["tertangkap", "IF"]].mean().reset_index())
        POLA = {"A1": "A1 Penggelembungan biaya", "A2": "A2 Lama rawat diperpanjang", "A3": "A3 Tindakan tak selaras",
                "A4": "A4 Alkes tanpa operasi", "A5": "A5 Klaim ganda", "A6": "A6 Waktu laka–masuk RS janggal"}
        rec_["Pola"] = rec_["Anomaly_Reference_Type"].str.slice(0, 2).map(POLA)
        fig = go.Figure()
        fig.add_bar(y=rec_["Pola"], x=rec_["tertangkap"], orientation="h", name=f"{NAMA} (berlabel)",
                    marker_color=U.BIRU, text=[U.fmt_pct(v, 0) for v in rec_["tertangkap"]], textposition="outside")
        fig.add_bar(y=rec_["Pola"], x=rec_["IF"], orientation="h", name="Isolation Forest (tanpa label)",
                    marker_color=U.GOLD, text=[U.fmt_pct(v, 0) for v in rec_["IF"]], textposition="outside")
        fig.update_layout(barmode="group", xaxis_tickformat=".0%", xaxis_range=[0, 1.12], yaxis=dict(autorange="reversed"),
                          xaxis_title="Recall")
        U.tampilkan_grafik(U.gaya(fig, 420, legenda_bawah=True))
        st.caption("Label pola hanya dipakai untuk analisis kesalahan, tidak pernah menjadi fitur model.")

# ================================================================ 5. keterbatasan
with t5:
    st.markdown("""
- **Data sintetis.** Pola anomali ditanam oleh penyusun data. Model hanya *menemukan kembali* asumsi generator,
  sehingga angka PR-AUC/F1 **tidak boleh** diklaim sebagai kinerja di dunia nyata.
- **Label bersih dan lengkap.** Pada data nyata, label hasil verifikasi bisa keliru, hanya tersedia untuk klaim
  yang diperiksa (bias seleksi), dan polanya bergeser dari waktu ke waktu.
- **Kelemahan yang terlihat:** penggelembungan biaya yang halus (A1) paling sering lolos karena mirip komplikasi sah
  dan variasi tarif antar-RS; klaim ganda dengan identitas diubah butuh *entity resolution*.
- **Skor bukan vonis.** Skor menentukan urutan pemeriksaan; keputusan tetap pada verifikator (*human oversight*).
- **Syarat lanjut ke data nyata:** label verifikasi terdokumentasi, tarif acuan resmi per RS, validasi temporal
  (latih periode lama, uji periode baru), persetujuan tata kelola dan perlindungan data pribadi, serta uji coba
  terbatas bersama verifikator.
""")
    with st.container(border=True):
        st.markdown("**Tingkat risiko pada data uji** (konvensi tampilan dashboard)")
        lv = uji.groupby("Tingkat_Risiko").agg(Klaim=("Synthetic_Record_ID", "size"),
                                               Tidak_wajar=("Anomaly_Reference_Label", "sum")).reindex(list(U.LEVEL))
        lv["Porsi tidak wajar"] = lv["Tidak_wajar"] / lv["Klaim"]
        lv["Batas skor"] = [f"≥ {U.fmt_angka(AMBANG, 3)} (ambang model)",
                            f"{U.fmt_angka(U.BATAS_SEDANG, 2)} – {U.fmt_angka(AMBANG, 3)}",
                            f"< {U.fmt_angka(U.BATAS_SEDANG, 2)}"]
        lv["Tindakan"] = [U.LEVEL[k]["aksi"] for k in lv.index]
        st.dataframe(lv.reset_index().rename(columns={"Tingkat_Risiko": "Tingkat", "Tidak_wajar": "Tidak wajar (label)"})
                     [["Tingkat", "Batas skor", "Klaim", "Tidak wajar (label)", "Porsi tidak wajar", "Tindakan"]],
                     hide_index=True, width="stretch",
                     column_config={"Porsi tidak wajar": st.column_config.NumberColumn(format="percent")})
        st.caption(f"Batas Sedang {U.fmt_angka(U.BATAS_SEDANG, 2)} adalah angka bulat tetap untuk tampilan, "
                   "bukan hasil penyetelan pada data uji. Batas Tinggi = ambang model dari data latih.")
