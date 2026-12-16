# -*- coding: utf-8 -*-
"""Halaman Ringkasan: gambaran risiko klaim untuk pimpinan dan koordinator verifikasi. DATA DUMMY."""
import sys
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dashboard_util as U  # noqa: E402

bundle, _ = U.muat_model()
_, perbandingan, _ = U.muat_metrik()
AMBANG = bundle["ambang"]
df = U.data_terfilter(U.muat_skor())

# ---------------------------------------------------------------- kepala halaman
st.html(f"""
<div class="hero">
  <div class="judul">Dashboard Prediktif Deteksi Anomali Biaya Rawatan</div>
  <div class="sub">UC-04 · Pilar Pelayanan · Horizon H2 — membantu verifikator memilih klaim yang paling perlu
  diperiksa lebih dulu</div>
  <span class="chip dummy">{U.ik("dummy", U.NAVY)} DATA DUMMY</span>
  <span class="chip">{U.ik("model", "#FFFFFF")} Model: {bundle['nama_model']}</span>
  <span class="chip">{U.ik("tinjau", "#FFFFFF")} Ambang risiko tinggi: {U.fmt_angka(AMBANG, 3)}</span>
  <span class="chip">{U.ik("kalender", "#FFFFFF")} Model dilatih {U.fmt_tgl(bundle['dibuat'][:10])}</span>
</div>
<div class="langkah">
  <div class="l"><div class="no">1</div><div>Pilih wilayah dan periode di panel kiri.</div></div>
  <div class="l"><div class="no">2</div><div>Baca ringkasan risiko dan rumah sakit yang menonjol di halaman ini.</div></div>
  <div class="l"><div class="no">3</div><div>Buka <b>Antrean Verifikasi</b> untuk memeriksa klaim satu per satu.</div></div>
</div>
""")

if df.empty:
    st.info("Tidak ada klaim untuk filter ini. Pilih minimal satu wilayah atau perlebar periode.", icon=":material/filter_alt_off:")
    st.stop()

# ---------------------------------------------------------------- kartu KPI
n = len(df)
tinggi = df[df["Tingkat_Risiko"] == "Tinggi"]
baru = df[df["Set"].str.startswith("Klaim Baru")]
baru_tinggi = int((baru["Tingkat_Risiko"] == "Tinggi").sum())
uji = perbandingan[perbandingan["Model"] == bundle["nama_model"]].iloc[0]
U.baris_kartu([
    U.kartu("klaim", "Klaim dinilai model", U.fmt_angka(n), "data uji + klaim baru, di luar data latih"),
    U.kartu("tinjau", "Risiko tinggi — perlu ditinjau", U.fmt_angka(len(tinggi)),
            f"{U.fmt_pct(len(tinggi) / n)} dari klaim yang dinilai", warna=U.MERAH, latar="#FDECEC"),
    U.kartu("uang", "Nilai klaim risiko tinggi", U.fmt_rp(tinggi["Nilai Klaim Diajukan"].sum()),
            f"dari total diajukan {U.fmt_rp(df['Nilai Klaim Diajukan'].sum())}", warna=U.ORANYE, latar="#FEF3E6"),
    U.kartu("presisi", "Ketepatan model (data uji)", U.fmt_pct(uji["Precision"]),
            f"±8 dari 10 tandaan benar · recall {U.fmt_pct(uji['Recall'])}",
            warna=U.TEAL, latar="#E3F7F4"),
])

st.write("")
# ---------------------------------------------------------------- ajakan ke antrean
with st.container(border=True):
    a1, a2 = st.columns([3.2, 1], vertical_alignment="center")
    with a1:
        st.html(f'<div style="display:flex;gap:12px;align-items:center">'
                f'<div class="kartu" style="padding:8px;border:none;box-shadow:none;background:{U.LANGIT};'
                f'width:44px;height:44px">{U.ik("baru", U.BIRU)}</div>'
                f'<div><b style="color:{U.NAVY};font-size:1.05rem">{len(baru)} klaim baru menunggu verifikasi</b><br>'
                f'<span style="color:{U.TEKS_2}">{U.badge("Tinggi")} {baru_tinggi} klaim &nbsp; '
                f'{U.badge("Sedang")} {int((baru["Tingkat_Risiko"] == "Sedang").sum())} klaim &nbsp; '
                f'{U.badge("Rendah")} {int((baru["Tingkat_Risiko"] == "Rendah").sum())} klaim</span></div></div>')
    with a2:
        st.page_link("halaman/antrean.py", label="Buka antrean verifikasi", icon=":material/arrow_forward:",
                     width="stretch")

# ---------------------------------------------------------------- baris grafik 1
g1, g2 = st.columns([1, 1.35])
with g1, st.container(border=True):
    st.markdown("**Sebaran tingkat risiko**")
    hit = df["Tingkat_Risiko"].value_counts().reindex(list(U.LEVEL)).fillna(0).astype(int)
    fig = go.Figure(go.Pie(labels=hit.index, values=hit.values, hole=0.62, sort=False, direction="clockwise",
                           marker=dict(colors=[U.LEVEL[k]["warna"] for k in hit.index], line=dict(color="white", width=2)),
                           texttemplate="%{label}<br>%{value:,}", textposition="outside",
                           hovertemplate="%{label}: %{value:,} klaim (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{U.fmt_angka(n)}</b><br>klaim", showarrow=False, font=dict(size=18, color=U.NAVY))
    U.tampilkan_grafik(U.gaya(fig, 300).update_layout(showlegend=False, margin=dict(l=30, r=30, t=20, b=20)))
    st.caption(f"Tinggi = skor ≥ ambang model {U.fmt_angka(AMBANG, 3)}. Sedang = skor "
               f"{U.fmt_angka(U.BATAS_SEDANG, 2)}–{U.fmt_angka(AMBANG, 3)}. Sebagian besar klaim berisiko rendah.")

with g2, st.container(border=True):
    st.markdown("**Pendorong utama skor pada klaim risiko tinggi**")
    kat = (tinggi["Pendorong_Utama"].value_counts().rename_axis("Kategori").reset_index(name="Klaim")
           .sort_values("Klaim"))
    kat["Label"] = kat["Kategori"].map(lambda k: f"{U.LAMBANG_KAT.get(k, '')} {k}")
    fig = px.bar(kat, x="Klaim", y="Label", orientation="h", text="Klaim", color_discrete_sequence=[U.BIRU])
    fig.update_traces(textposition="outside", cliponaxis=False,
                      hovertemplate="%{y}: %{x} klaim<extra></extra>")
    U.tampilkan_grafik(U.gaya(fig, 300).update_layout(yaxis_title=None, xaxis_title="Jumlah klaim risiko tinggi"))
    st.caption("Kategori dari faktor SHAP yang paling menaikkan skor tiap klaim. Membantu menentukan dokumen "
               "yang perlu disiapkan verifikator.")

# ---------------------------------------------------------------- baris grafik 2
g3, g4 = st.columns([1, 1.35])
with g3, st.container(border=True):
    st.markdown("**Rumah sakit dengan proporsi risiko tinggi terbesar**")
    rs = (df.groupby("Nama Rumah Sakit")
          .agg(klaim=("Synthetic_Record_ID", "size"), tinggi=("Prediksi_Tidak_Wajar", "sum"))
          .query("klaim >= 20").assign(proporsi=lambda d: d["tinggi"] / d["klaim"])
          .sort_values("proporsi", ascending=False).head(8).reset_index().iloc[::-1])
    if rs.empty:
        st.info("Belum ada rumah sakit dengan ≥ 20 klaim pada filter ini.")
    else:
        fig = px.bar(rs, x="proporsi", y="Nama Rumah Sakit", orientation="h", color="proporsi",
                     color_continuous_scale=[[0, "#9CC3F0"], [1, U.NAVY]],
                     text=rs.apply(lambda r: f"{U.fmt_pct(r.proporsi, 0)} ({int(r.tinggi)}/{int(r.klaim)})", axis=1),
                     custom_data=["tinggi", "klaim"])
        fig.update_traces(textposition="outside", cliponaxis=False,
                          hovertemplate="%{y}<br>%{customdata[0]} dari %{customdata[1]} klaim berisiko tinggi<extra></extra>")
        rata = df["Prediksi_Tidak_Wajar"].mean()
        fig.add_vline(x=rata, line_dash="dot", line_color=U.GOLD_TUA, line_width=2)
        fig.update_layout(coloraxis_showscale=False, xaxis_tickformat=".0%", yaxis_title=None,
                          xaxis_title="Proporsi klaim risiko tinggi",
                          xaxis_range=[0, max(0.35, rs["proporsi"].max() * 1.35)])
        U.tampilkan_grafik(U.gaya(fig, 320))
        st.caption(f"Garis titik-titik = rata-rata semua klaim ({U.fmt_pct(rata, 1)}). Hanya RS dengan ≥ 20 klaim. "
                   "Proporsi tinggi = kandidat audit RS, bukan bukti kecurangan.")

with g4, st.container(border=True):
    st.markdown("**Tren bulanan klaim risiko tinggi**")
    tren = (df.groupby("Periode_Pengajuan").agg(klaim=("Synthetic_Record_ID", "size"),
                                                tinggi=("Prediksi_Tidak_Wajar", "sum")).reset_index())
    tren["proporsi"] = tren["tinggi"] / tren["klaim"]
    tren["Bulan"] = tren["Periode_Pengajuan"].map(U.fmt_periode)
    fig = go.Figure()
    fig.add_bar(x=tren["Bulan"], y=tren["tinggi"], name="Klaim risiko tinggi", marker_color=U.BIRU,
                hovertemplate="%{x}: %{y} klaim<extra></extra>")
    fig.add_scatter(x=tren["Bulan"], y=tren["proporsi"], name="Proporsi dari klaim bulan itu", yaxis="y2",
                    mode="lines+markers", line=dict(color=U.GOLD, width=2.5), marker=dict(size=6),
                    hovertemplate="%{x}: %{y:.1%}<extra></extra>")
    fig.update_layout(yaxis=dict(title="Jumlah klaim"),
                      yaxis2=dict(title="Proporsi", overlaying="y", side="right", tickformat=".0%",
                                  rangemode="tozero", showgrid=False),
                      xaxis=dict(tickangle=0, tickvals=tren["Bulan"].iloc[::3].tolist(),
                                 ticktext=[b.replace(" ", "<br>") for b in tren["Bulan"].iloc[::3]]))
    U.tampilkan_grafik(U.gaya(fig, 320, legenda_bawah=True).update_layout(legend=dict(y=1.13, yanchor="bottom")))

st.write("")
U.catatan_dummy()
