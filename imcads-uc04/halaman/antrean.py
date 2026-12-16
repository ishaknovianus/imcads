# -*- coding: utf-8 -*-
"""Halaman Antrean Verifikasi: daftar klaim berurut skor risiko + detail alasan per klaim. DATA DUMMY."""
import sys
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dashboard_util as U  # noqa: E402

bundle, _ = U.muat_model()
AMBANG = bundle["ambang"]
df_f = U.data_terfilter(U.muat_skor())

U.judul_halaman("periksa", "Antrean Verifikasi",
                "Klaim diurutkan dari skor risiko tertinggi. <b>Klik satu baris</b> di tabel untuk melihat "
                "alasan skor dan hal yang perlu dicek.")

if df_f.empty:
    st.info("Tidak ada klaim untuk filter ini. Pilih minimal satu wilayah atau perlebar periode.",
            icon=":material/filter_alt_off:")
    st.stop()

# ---------------------------------------------------------------- kontrol
n_baru = int(df_f["Set"].str.startswith("Klaim Baru").sum())
n_uji = int((df_f["Set"] == "Data Uji").sum())
with st.container(border=True):
    c1, c2, c3 = st.columns([1.2, 1.45, 1.5], vertical_alignment="bottom")
    sumber = c1.segmented_control(
        "Sumber klaim", ["baru", "uji"], default="baru", key="a_sumber",
        format_func=lambda s: f"Klaim baru ({n_baru})" if s == "baru" else f"Data uji ({U.fmt_angka(n_uji)})",
        help="Klaim baru = masih dalam proses verifikasi. Data uji = klaim yang disisihkan untuk menguji model.")
    sumber = sumber or "baru"
    level = c2.pills("Tingkat risiko", list(U.LEVEL), selection_mode="multi", default=list(U.LEVEL), key="a_level",
                     format_func=lambda k: f"{U.LEVEL[k]['lambang']} {k}")
    cari = c3.text_input("Cari", placeholder="ID klaim, rumah sakit, atau diagnosis", key="a_cari",
                         icon=":material/search:")

pilih = df_f[df_f["Set"].str.startswith("Klaim Baru")] if sumber == "baru" else df_f[df_f["Set"] == "Data Uji"]
pilih = pilih.sort_values("Skor_Risiko", ascending=False).reset_index(drop=True)
pilih["No"] = np.arange(1, len(pilih) + 1)
if level:
    pilih = pilih[pilih["Tingkat_Risiko"].isin(level)]
if cari:
    q = cari.strip().lower()
    pilih = pilih[pilih["Synthetic_Record_ID"].str.lower().str.contains(q, regex=False)
                  | pilih["Nama Rumah Sakit"].str.lower().str.contains(q, regex=False)
                  | pilih["Diagnosa Cedera"].astype(str).str.lower().str.contains(q, regex=False)]
pilih = pilih.reset_index(drop=True)

hit = pilih["Tingkat_Risiko"].value_counts()
r1, r2 = st.columns([4, 1.1], vertical_alignment="center")
with r2:
    kunci = st.toggle("Kunci jawaban", key="a_kunci", disabled=(sumber != "uji"),
                      help="Khusus data uji: tampilkan label dummy dari generator untuk demonstrasi ketepatan model. "
                           "Label ini tidak pernah dipakai sebagai fitur model.")
r1.html('<div style="margin:2px 0 4px">'
        f'<span class="ringkas-chip">Menampilkan <b>{U.fmt_angka(len(pilih))}</b> klaim</span>'
        + "".join(f'<span class="ringkas-chip">{U.LEVEL[k]["lambang"]} {k}: <b>{U.fmt_angka(int(hit.get(k, 0)))}</b></span>'
                  for k in U.LEVEL)
        + f'<span class="ringkas-chip">Nilai diajukan: <b>{U.fmt_rp(pilih["Nilai Klaim Diajukan"].sum())}</b></span>'
        + "</div>")

if pilih.empty:
    st.info("Tidak ada klaim yang cocok. Ubah tingkat risiko atau kata pencarian.", icon=":material/search_off:")
    st.stop()

# ---------------------------------------------------------------- tabel
tabel = pd.DataFrame({
    "No": pilih["No"],
    "Tingkat": pilih["Tingkat_Risiko"].map(lambda k: f"{U.LEVEL[k]['lambang']} {k}"),
    "Skor risiko": pilih["Skor_Risiko"],
    "ID klaim": pilih["Synthetic_Record_ID"],
    "Rumah sakit": pilih["Nama Rumah Sakit"],
    "Pendorong utama": pilih["Pendorong_Utama"].map(lambda k: f"{U.LAMBANG_KAT.get(k, '')} {k}"),
    "Alasan (2 teratas)": pilih["Alasan_Ringkas"],
    "Diagnosis": pilih["Diagnosa Cedera"],
    "Nilai diajukan (Rp)": pilih["Nilai Klaim Diajukan"],
    "Tgl pengajuan": pilih["Tanggal_Pengajuan_Klaim"],
})
if sumber == "uji" and kunci:
    lab = pilih["Anomaly_Reference_Label"].astype(int)
    tabel.insert(3, "Label dummy", np.where(lab == 1, pilih["Anomaly_Reference_Type"].str.slice(0, 2), "Normal"))
    tabel.insert(4, "Hasil model", np.select(
        [(lab == 1) & (pilih["Prediksi_Tidak_Wajar"] == 1), (lab == 0) & (pilih["Prediksi_Tidak_Wajar"] == 1),
         (lab == 1) & (pilih["Prediksi_Tidak_Wajar"] == 0)],
        ["✅ Benar ditandai", "⚠️ Salah tandai", "❌ Lolos"], "✔️ Benar wajar"))

kejadian = st.dataframe(
    tabel, hide_index=True, width="stretch", height=min(40 + 35 * len(tabel), 430), key="a_tabel",
    on_select="rerun", selection_mode="single-row",
    column_config={
        "No": st.column_config.NumberColumn(width=45, help="Peringkat dalam sumber klaim ini"),
        "Tingkat": st.column_config.TextColumn(width=95),
        "Skor risiko": st.column_config.ProgressColumn(format="%.3f", min_value=0.0, max_value=1.0, width=120,
                                                       help="0 = wajar, 1 = sangat mencurigakan"),
        "ID klaim": st.column_config.TextColumn(width=120),
        "Rumah sakit": st.column_config.TextColumn(width=125),
        "Diagnosis": st.column_config.TextColumn(width=170),
        "Pendorong utama": st.column_config.TextColumn(width=175),
        "Alasan (2 teratas)": st.column_config.TextColumn(width=330),
        "Nilai diajukan (Rp)": st.column_config.NumberColumn(format="localized", width=115),
        "Tgl pengajuan": st.column_config.DateColumn(format="DD/MM/YYYY", width=100),
    })
k1, k2 = st.columns([3, 1], vertical_alignment="center")
k1.caption(":material/touch_app: Klik baris untuk melihat detail. Tanpa pilihan, detail menampilkan klaim teratas.")
k2.download_button("Unduh daftar (CSV)", tabel.to_csv(index=False).encode("utf-8-sig"), icon=":material/download:",
                   file_name="antrean_verifikasi_UC04_DUMMY.csv", mime="text/csv", width="stretch")

# ---------------------------------------------------------------- detail klaim
baris = kejadian.selection.rows if kejadian and kejadian.selection else []
pos = baris[0] if baris and baris[0] < len(pilih) else 0
r = pilih.iloc[pos]
lv = r["Tingkat_Risiko"]

with st.container(border=True):
    st.html(f'<div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap">'
            f'<span style="font-size:1.25rem;font-weight:700;color:{U.NAVY}">Detail klaim {escape(r["Synthetic_Record_ID"])}</span>'
            f'{U.badge(lv)}<span style="color:{U.TEKS_2}">Peringkat {int(r["No"])} · {U.LEVEL[lv]["aksi"]}</span></div>')
    kiri, kanan = st.columns([1.05, 1], gap="large")

    with kiri:
        skor = float(r["Skor_Risiko"])
        st.html(f"""
        <div style="display:flex;align-items:baseline;gap:10px;margin-top:6px">
          <span style="font-size:2.2rem;font-weight:700;color:{U.LEVEL[lv]['warna']}">{U.fmt_angka(skor, 3)}</span>
          <span style="color:{U.TEKS_2}">skor risiko (0 = wajar, 1 = sangat mencurigakan)</span></div>
        <div class="skorbar"><div class="pin" style="left:calc({100 * skor:.1f}% - 2px)"></div></div>
        <div style="display:flex;justify-content:space-between;font-size:.75rem;color:{U.TEKS_2}">
          <span>0 · Rendah</span><span>{U.fmt_angka(U.BATAS_SEDANG, 2)} · Sedang</span>
          <span>{U.fmt_angka(AMBANG, 3)} · Tinggi</span><span>1</span></div>""")

        def f(label, isi):
            return f"<div><span>{label}</span>{escape(str(isi))}</div>"
        icu = int(r["Jumlah_Hari_ICU"]) if pd.notna(r["Jumlah_Hari_ICU"]) else 0
        st.html('<div class="fakta">'
                + f("Rumah sakit", f"{r['Nama Rumah Sakit']} · tipe {r['Tipe_RS']}")
                + f("Wilayah", U.nama_wilayah(r["Wilayah"]))
                + f("Diagnosis", f"{r['Diagnosa Cedera']}")
                + f("Kategori cedera · skor ISS", f"{r['Kategori Cedera']} · {U.fmt_angka(r['Skor_Keparahan_ISS'])}")
                + f("Tindakan", r["Deskripsi Tindakan"] if pd.notna(r["Deskripsi Tindakan"]) else r["Tindakan Operasi"])
                + f("Rawatan · kelas", f"{r['Jenis Rawatan']} · {U.teks_kelas(r['Kelas Kamar'])}")
                + f("Lama rawat", f"{U.fmt_angka(r['LOS'])} hari" + (f" (ICU {icu} hari)" if icu else ""))
                + f("Kelengkapan dokumen", f"{U.fmt_angka(r['Kelengkapan_Dokumen_Persen'])}%")
                + f("Total tagihan · tarif acuan", f"{U.fmt_rp(r['Total_Tagihan_RS'])} · {U.fmt_rp(r['Estimasi_Biaya_Medis'])}")
                + f("Nilai klaim diajukan", U.fmt_rp(r["Nilai Klaim Diajukan"]))
                + "</div>")

        jeda = r["Jeda_Laka_ke_Masuk_RS_Hari"]
        janggal = pd.notna(jeda) and (jeda < 0 or jeda > 6)
        st.html('<div style="margin-top:14px;font-weight:600;color:%s">Linimasa</div><div class="linimasa">' % U.NAVY
                + f'<div class="t"><b>{U.fmt_tgl(r["Tanggal_Kecelakaan"])}</b>Kecelakaan</div>'
                + f'<div class="t{" janggal" if janggal else ""}"><b>{U.fmt_tgl(r["Tanggal_Masuk_RS"])}</b>Masuk RS</div>'
                + f'<div class="t"><b>{U.fmt_tgl(r["Tanggal_Keluar_RS"])}</b>Keluar RS</div>'
                + f'<div class="t"><b>{U.fmt_tgl(r["Tanggal_Pengajuan_Klaim"])}</b>Pengajuan</div></div>')

        st.markdown("**Rincian tagihan rumah sakit** dibandingkan tarif acuan")
        komp = {"Kamar": "Biaya_Kamar", "Tindakan": "Biaya_Tindakan_Medis", "Obat/BHP": "Biaya_Obat_BHP",
                "Alkes/implan": "Biaya_Alkes_Implan", "Penunjang": "Biaya_Penunjang_Diagnostik",
                "Administrasi": "Biaya_Administrasi"}
        warna = [U.NAVY, U.BIRU, U.BIRU_MUDA, U.GOLD, U.TEAL, U.ABU]
        fig = go.Figure()
        for (nama, kol), w in zip(komp.items(), warna):
            v = float(r[kol]) if pd.notna(r[kol]) else 0.0
            fig.add_bar(y=["Tagihan"], x=[v / 1e6], name=nama, orientation="h", marker_color=w,
                        hovertemplate=f"{nama}: {U.fmt_rp(v)}<extra></extra>")
        if pd.notna(r["Estimasi_Biaya_Medis"]):
            fig.add_vline(x=float(r["Estimasi_Biaya_Medis"]) / 1e6, line_color=U.MERAH, line_width=2, line_dash="dash",
                          annotation_text="tarif acuan", annotation_position="top",
                          annotation_font_color=U.MERAH)
        fig.update_layout(barmode="stack", showlegend=True, yaxis=dict(visible=False),
                          xaxis=dict(title="juta rupiah", title_standoff=2))
        U.tampilkan_grafik(U.gaya(fig, 190, legenda_bawah=True).update_layout(margin=dict(l=4, r=12, t=24, b=4),
                                                                              legend=dict(y=-0.55, traceorder="normal")),
                           key=f"biaya_{r['Synthetic_Record_ID']}")

    with kanan:
        st.markdown("**Mengapa skornya seperti ini?**")
        X = pilih.iloc[[pos]][bundle["fitur_input"]]
        kon = U.kontribusi_shap(bundle["pipeline"], X)
        if kon is None:
            st.info("Penjelasan SHAP tidak tersedia di lingkungan ini. Alasan ringkas: " + r["Alasan_Ringkas"])
            positif = [f for f, _ in U.urai_alasan(r["Alasan_Utama"])]
        else:
            s = kon.iloc[0]
            top = s.reindex(s.abs().sort_values(ascending=False).index).head(7)
            Xv = U.nilai_fitur(bundle["pipeline"], X)
            label = [U.uraian(ft, Xv.iloc[0][ft] if ft in Xv.columns else None) for ft in top.index]
            fig = go.Figure(go.Bar(
                x=top.values[::-1], y=label[::-1], orientation="h",
                marker_color=[U.MERAH if v > 0 else U.BIRU_MUDA for v in top.values[::-1]],
                hovertemplate="%{y}<br>kontribusi %{x:+.2f}<extra></extra>"))
            fig.add_vline(x=0, line_color="#9AA9BC", line_width=1)
            fig.update_layout(xaxis_title="← turunkan · naikkan skor →", yaxis=dict(automargin=True))
            U.tampilkan_grafik(U.gaya(fig, 300), key=f"shap_{r['Synthetic_Record_ID']}")
            st.caption("Merah menaikkan skor, biru menurunkan skor (nilai SHAP, satuan log-odds model).")
            positif = list(s[s > 0].sort_values(ascending=False).index[:3])

        st.markdown("**Yang perlu dicek verifikator**")
        if lv == "Rendah":
            st.html(f'<div class="cek">{U.ik("cek", U.TEAL)}<div>Tidak ada tanda kuat. Proses sesuai prosedur normal.</div></div>')
        else:
            kats = list(dict.fromkeys(U.kategori(ft) for ft in positif))
            st.html("".join(f'<div class="cek">{U.ik("cek", U.TEAL)}<div><b>{U.LAMBANG_KAT.get(k, "")} {k}.</b> '
                            f'{U.CEK_VERIFIKATOR.get(k, "Periksa dokumen pendukung.")}</div></div>'
                            for k in kats if k != "Lainnya"))
        if sumber == "uji" and kunci:
            lab = r["Anomaly_Reference_Type"]
            st.info(f"Kunci jawaban (label dummy): **{lab}**", icon=":material/key:")

# ---------------------------------------------------------------- skor berkas baru
with st.expander("Nilai berkas klaim baru (unggah CSV berformat dataset IMCADS)", icon=":material/upload_file:"):
    st.caption("Model tersimpan menilai berkas Anda tanpa pelatihan ulang. Kolom harus sama dengan dataset IMCADS v2.")
    berkas = st.file_uploader("Pilih CSV", type="csv", label_visibility="collapsed")
    if berkas is not None:
        try:
            baru = U.bersihkan_dan_fitur(pd.read_csv(berkas, low_memory=False))
            Xb = baru[bundle["fitur_input"]]
            baru["Skor risiko"] = bundle["pipeline"].predict_proba(Xb)[:, 1]
            baru["Tingkat"] = [f"{U.LEVEL[k]['lambang']} {k}" for k in U.tingkat_risiko(baru["Skor risiko"].values, AMBANG)]
            baru = baru.sort_values("Skor risiko", ascending=False)
            top = baru.head(50).copy()
            top["Alasan utama"] = U.alasan_shap(bundle["pipeline"], top[bundle["fitur_input"]])
            n_t = int(baru["Tingkat"].str.endswith("Tinggi").sum())
            st.success(f"{U.fmt_angka(len(baru))} klaim dinilai; {n_t} berisiko tinggi. Ditampilkan 50 teratas.")
            st.dataframe(top[["Synthetic_Record_ID", "Nama Rumah Sakit", "Diagnosa Cedera", "Tingkat", "Skor risiko",
                              "Alasan utama"]].rename(columns={"Synthetic_Record_ID": "ID klaim",
                                                               "Nama Rumah Sakit": "Rumah sakit",
                                                               "Diagnosa Cedera": "Diagnosis"}),
                         hide_index=True, width="stretch",
                         column_config={"Skor risiko": st.column_config.ProgressColumn(format="%.3f", min_value=0.0,
                                                                                       max_value=1.0)})
        except KeyError as e:
            st.error(f"Kolom wajib tidak ditemukan: {e}. Gunakan format kolom dataset IMCADS v2.")

st.write("")
U.catatan_dummy()
