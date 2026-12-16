# -*- coding: utf-8 -*-
"""
Dashboard Prediktif UC-04 — Deteksi Anomali dan Potensi Kecurangan Biaya Rawatan (DATA DUMMY)
Jalankan:  streamlit run app.py
Halaman: (1) Ringkasan  (2) Antrean Verifikasi  (3) Kinerja Model.
Model dimuat dari artefak/, tidak dilatih ulang.
"""
import streamlit as st

import dashboard_util as U

st.set_page_config(page_title="UC-04 · Deteksi Anomali Biaya Rawatan (DATA DUMMY)", page_icon="🩺", layout="wide",
                   initial_sidebar_state="expanded")

halaman = st.navigation([
    st.Page("halaman/ringkasan.py", title="Ringkasan", icon=":material/space_dashboard:", default=True),
    st.Page("halaman/antrean.py", title="Antrean Verifikasi", icon=":material/fact_check:"),
    st.Page("halaman/kinerja.py", title="Kinerja Model", icon=":material/monitoring:"),
], position="top")

bundle, _ = U.muat_model()
U.pasang_css(bundle["ambang"])
df_all = U.muat_skor()

# ---------------------------------------------------------------- filter bersama (sidebar)
WILAYAH = sorted(df_all["Wilayah"].dropna().unique())
PERIODE = sorted(df_all["Periode_Pengajuan"].dropna().unique())


def atur_ulang():
    for k in ("f_wilayah", "f_periode"):
        st.session_state.pop(k, None)  # widget kembali ke nilai bawaan


hal_kinerja = halaman.title == "Kinerja Model"
with st.sidebar:
    st.markdown("### :material/tune: Filter data")
    st.pills("Wilayah", WILAYAH, selection_mode="multi", default=WILAYAH, key="f_wilayah", format_func=U.nama_wilayah,
             disabled=hal_kinerja)
    st.select_slider("Periode pengajuan klaim", options=PERIODE, value=(PERIODE[0], PERIODE[-1]), key="f_periode", format_func=U.fmt_periode,
                     disabled=hal_kinerja)
    st.button("Atur ulang filter", icon=":material/restart_alt:", on_click=atur_ulang, width="stretch",
              disabled=hal_kinerja)
    if hal_kinerja:
        st.caption("Halaman ini selalu memakai seluruh data uji, sehingga filter tidak berlaku.")
    st.divider()
    st.markdown("**Tingkat risiko**")
    for nama, c in U.LEVEL.items():
        batas = {"Tinggi": f"skor ≥ {U.fmt_angka(bundle['ambang'], 3)}",
                 "Sedang": f"{U.fmt_angka(U.BATAS_SEDANG, 2)} – {U.fmt_angka(bundle['ambang'], 3)}",
                 "Rendah": f"skor < {U.fmt_angka(U.BATAS_SEDANG, 2)}"}[nama]
        st.markdown(f"{c['lambang']} **{nama}** · {batas}  \n<small>{c['aksi']}</small>", unsafe_allow_html=True)
    st.divider()
    st.caption(f"Model: {bundle['nama_model']} · dilatih {U.fmt_tgl(bundle['dibuat'][:10])} · dimuat dari `artefak/`, "
               "tidak dilatih ulang. Semua data adalah **DATA DUMMY** (seed 20261209).")

halaman.run()
