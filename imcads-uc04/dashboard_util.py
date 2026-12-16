# -*- coding: utf-8 -*-
"""Fungsi bersama dashboard IMCADS (UC-04): memuat model & data, format angka Indonesia, tingkat risiko,
uraian alasan dalam bahasa awam, dan komponen tampilan (kartu, judul halaman, gaya grafik).
Model hanya DIMUAT, tidak dilatih ulang."""
import base64
import json
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import imcads_fitur as F  # wajib ada agar pipeline joblib (kelas LOSRelatifICD) dapat dimuat
from ikon import IKON

ROOT = Path(__file__).parent
ART = ROOT / "artefak"
DATA = ROOT / "data" / "imcads_dummy_v2.csv"

# ---------------------------------------------------------------- warna (selaras dengan slide presentasi)
NAVY, BIRU, BIRU_MUDA, LANGIT = "#0B2B66", "#1450A0", "#5B9BE6", "#EAF2FC"
GOLD, TEAL, ABU, TEKS, TEKS_2 = "#F2B705", "#16B3A3", "#94A3B8", "#14213D", "#5B6B82"
MERAH, ORANYE, HIJAU = "#D64545", "#EE8A2A", "#2E9E6B"
# alias lama (dipakai beberapa grafik)
GOLD_TUA = "#C9A227"

# ---------------------------------------------------------------- tingkat risiko (konvensi tampilan)
BATAS_SEDANG = 0.30  # angka bulat tetap; ambang "Tinggi" = ambang model dari data latih
LEVEL = {
    "Tinggi": {"warna": MERAH, "latar": "#FDECEC", "lambang": "🔴", "aksi": "Tinjau sebelum dibayar"},
    "Sedang": {"warna": ORANYE, "latar": "#FEF3E6", "lambang": "🟠", "aksi": "Tinjau bila kapasitas tersedia"},
    "Rendah": {"warna": HIJAU, "latar": "#E8F6EF", "lambang": "🟢", "aksi": "Proses normal"},
}

BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]


def ik(nama, warna=BIRU):
    """Ikon sebagai <img> data-URI berwarna (st.html membuang <svg> inline)."""
    svg = (IKON[nama].replace("currentColor", warna)
           .replace('height="100%" width="100%"', 'height="24" width="24"'))
    return f'<img alt="" src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}">'


# ================================================================ format angka & tanggal
def fmt_angka(x, d=0):
    if x is None or pd.isna(x):
        return "-"
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_rp(x):
    """Format rupiah ringkas gaya Indonesia (Rp 2,38 M; Rp 12,5 jt)."""
    if x is None or pd.isna(x):
        return "-"
    a = abs(x)
    if a >= 1e12:
        return "Rp " + fmt_angka(x / 1e12, 2) + " T"
    if a >= 1e9:
        return "Rp " + fmt_angka(x / 1e9, 2) + " M"
    if a >= 1e6:
        return "Rp " + fmt_angka(x / 1e6, 1) + " jt"
    return "Rp " + fmt_angka(x, 0)


def fmt_pct(x, d=1):
    return fmt_angka(100 * x, d) + "%"


def fmt_tgl(t):
    if t is None or pd.isna(t):
        return "-"
    t = pd.Timestamp(t)
    return f"{t.day} {BULAN[t.month - 1]} {t.year}"


def fmt_periode(p):
    """'2025-03' -> 'Mar 2025'."""
    th, bl = str(p).split("-")
    return f"{BULAN[int(bl) - 1]} {th}"


def nama_wilayah(w):
    return str(w).replace("WILAYAH SIMULASI ", "Wilayah ")


def tingkat_risiko(skor, ambang):
    return np.select([skor >= ambang, skor >= BATAS_SEDANG], ["Tinggi", "Sedang"], "Rendah")


# ================================================================ memuat model & data
@st.cache_resource(show_spinner="Memuat model tersimpan...")
def muat_model():
    bundle = joblib.load(ART / "model_klasifikasi.joblib")
    iso = joblib.load(ART / "model_isolation_forest.joblib")
    return bundle, iso


@st.cache_data(show_spinner=False)
def muat_metrik():
    with open(ART / "metrik_model.json", encoding="utf-8") as f:
        metrik = json.load(f)
    perbandingan = pd.read_csv(ART / "perbandingan_model.csv")
    importance = pd.read_csv(ART / "feature_importance.csv")
    return metrik, perbandingan, importance


def bersihkan_dan_fitur(df_raw):
    return F.tambah_fitur(F.bersihkan(df_raw, verbose=False))


@st.cache_data(show_spinner="Menyiapkan data dan menghitung skor model (±10 detik pada pemuatan pertama)...")
def muat_skor():
    """Skor dihitung LANGSUNG oleh model yang dimuat (bukan dilatih ulang) untuk klaim yang tidak
    dipakai saat pelatihan: data uji dan klaim baru (status Dalam Proses Verifikasi).
    Alasan SHAP ringkas diambil dari file skor hasil notebook 02 karena perhitungannya berat."""
    bundle, iso = muat_model()
    ref = pd.read_csv(ART / "skor_klaim_dashboard.csv")
    df = bersihkan_dan_fitur(pd.read_csv(DATA, low_memory=False))
    df = df[df["Synthetic_Record_ID"].isin(ref["Synthetic_Record_ID"])].reset_index(drop=True)
    X = df[bundle["fitur_input"]]
    df["Skor_Risiko"] = bundle["pipeline"].predict_proba(X)[:, 1]
    df["Skor_Anomali_IF"] = -iso["pipeline"].decision_function(X[iso["fitur_input"]])
    df["Prediksi_Tidak_Wajar"] = (df["Skor_Risiko"] >= bundle["ambang"]).astype(int)
    df["Tingkat_Risiko"] = tingkat_risiko(df["Skor_Risiko"].values, bundle["ambang"])
    df["Estimasi_Nilai_Berisiko"] = df["Skor_Risiko"] * df["Nilai Klaim Diajukan"]
    df = df.merge(ref[["Synthetic_Record_ID", "Set", "Alasan_Utama", "Skor_Risiko"]]
                  .rename(columns={"Skor_Risiko": "Skor_Notebook"}), on="Synthetic_Record_ID", how="left")
    df["Periode_Pengajuan"] = df["Tanggal_Pengajuan_Klaim"].dt.strftime("%Y-%m")
    alasan = df["Alasan_Utama"].fillna("").map(urai_alasan)
    df["Pendorong_Utama"] = alasan.map(lambda a: kategori(a[0][0]) if a else "Lainnya")
    df["Alasan_Ringkas"] = alasan.map(lambda a: " · ".join(uraian(f, v) for f, v in a[:2]))
    return df


def data_terfilter(df):
    """Terapkan filter bersama di sidebar (wilayah, periode)."""
    wil = st.session_state.get("f_wilayah")
    per = st.session_state.get("f_periode")
    if wil is not None:
        df = df[df["Wilayah"].isin(wil)]  # tidak ada wilayah dipilih -> tabel kosong (halaman memberi pesan)
    if per:
        df = df[df["Periode_Pengajuan"].between(per[0], per[1])]
    return df


# ================================================================ alasan dalam bahasa awam
_LABEL = dict(F.LABEL_FITUR)
_LABEL.update({
    "Flag_Operasi": "Operasi", "Tipe_RS": "Tipe RS", "Kepemilikan_RS": "Kepemilikan RS",
    "Integrasi_Sistem_RS": "Integrasi sistem RS", "Status_PKS_RS": "Status PKS RS", "Jam_Kecelakaan": "Jam kecelakaan",
    "Peran_Korban": "Peran korban", "Jenis_Kendaraan_Korban": "Kendaraan korban", "Jenis_Kelamin": "Jenis kelamin",
    "Jumlah_Klaim_RS_30Hari": "Klaim RS 30 hari terakhir", "Hari_GL_dari_Masuk_RS": "Hari GL terbit dari masuk RS",
    "Flag_GL_Sebelum_Masuk_RS": "GL terbit sebelum masuk RS", "Jumlah_Korban_dalam_LP": "Jumlah korban dalam LP",
    "Flag_Rujukan": "Pasien rujukan", "Nilai_Melebihi_Plafon": "Nilai melebihi plafon", "Kelas Kamar": "Kelas kamar",
    "Wilayah": "Wilayah", "LOS_Relatif_ICD": "Lama rawat relatif thd median diagnosis",
})
_KE_FITUR = {v: k for k, v in F.LABEL_FITUR.items()}  # label versi notebook
_KE_FITUR.update({v: k for k, v in _LABEL.items()})
_KE_FITUR.update({k: k for k in _LABEL})  # nama mentah juga dikenali

_UANG = {"Biaya_Kamar", "Biaya_Tindakan_Medis", "Biaya_Obat_BHP", "Biaya_Alkes_Implan", "Biaya_Penunjang_Diagnostik",
         "Biaya_Administrasi", "Total_Tagihan_RS", "Estimasi_Biaya_Medis", "Pengajuan P3K", "Pengajuan Ambulance",
         "Sisa_Plafon_Sebelum_Klaim", "Nilai_Melebihi_Plafon"}
_YA_TIDAK = {"Flag_Alkes_Tanpa_Operasi", "Flag_Diagnosis_Tindakan_Tidak_Selaras", "Flag_Masuk_Sebelum_Laka",
             "Flag_Jeda_Panjang", "Flag_Potensi_Duplikasi", "Flag_P3K_Maksimum", "Flag_Ambulans_Lebih_Plafon",
             "Flag_Jam_Malam", "Flag_GL_Sebelum_Masuk_RS", "Flag_Rujukan"}

KATEGORI = {
    "Biaya & tarif": ["Rasio_Tagihan_thd_Estimasi", "Biaya_Tindakan_Medis", "Biaya_Obat_BHP", "Biaya_Kamar",
                      "Biaya_Penunjang_Diagnostik", "Biaya_Administrasi", "Total_Tagihan_RS", "Estimasi_Biaya_Medis",
                      "Porsi_Obat_Alkes", "Pengajuan P3K", "Pengajuan Ambulance", "Sisa_Plafon_Sebelum_Klaim",
                      "Nilai_Melebihi_Plafon", "Flag_P3K_Maksimum", "Flag_Ambulans_Lebih_Plafon"],
    "Lama rawat & ICU": ["LOS", "LOS_Relatif_ICD", "Jumlah_Hari_ICU"],
    "Tindakan & diagnosis": ["Tindakan_per_Hari", "Jumlah_Tindakan_Medis", "Flag_Diagnosis_Tindakan_Tidak_Selaras",
                             "Tindakan Operasi", "Kode_ICD10", "Kategori Cedera", "Selisih_Kategori_ISS",
                             "Skor_Keparahan_ISS", "Flag_Operasi", "Jenis Rawatan", "Kelas Kamar"],
    "Alkes & implan": ["Biaya_Alkes_Implan", "Flag_Alkes_Tanpa_Operasi"],
    "Klaim ganda & riwayat": ["Flag_Potensi_Duplikasi", "Jumlah_Klaim_Korban_Sebelumnya", "Hari_Overlap_Klaim_Sebelumnya"],
    "Waktu & lokasi kejadian": ["Jeda_Laka_ke_Masuk_RS_Hari", "Flag_Masuk_Sebelum_Laka", "Flag_Jeda_Panjang",
                                "Jam_Kecelakaan", "Flag_Jam_Malam", "Jarak_Lokasi_ke_RS_km", "Jenis_Kecelakaan",
                                "Jumlah_Korban_dalam_LP", "Peran_Korban", "Jenis_Kendaraan_Korban", "Flag_Rujukan"],
    "Dokumen & administrasi": ["Kelengkapan_Dokumen_Persen", "Hari_Pengajuan_setelah_Pulang", "Hari_GL_dari_Masuk_RS",
                               "Flag_GL_Sebelum_Masuk_RS"],
    "Profil RS & wilayah": ["Kode_RS", "Tipe_RS", "Kepemilikan_RS", "Status_PKS_RS", "Integrasi_Sistem_RS", "Wilayah",
                            "Jumlah_Klaim_RS_30Hari"],
    "Profil korban": ["Usia_Korban", "Jenis_Kelamin"],
}
_KAT_DARI_FITUR = {f: k for k, fs in KATEGORI.items() for f in fs}
LAMBANG_KAT = {"Biaya & tarif": "💰", "Lama rawat & ICU": "🛏️", "Tindakan & diagnosis": "🩺", "Alkes & implan": "🦴",
               "Klaim ganda & riwayat": "📑", "Waktu & lokasi kejadian": "⏱️", "Dokumen & administrasi": "🗂️",
               "Profil RS & wilayah": "🏥", "Profil korban": "👤", "Lainnya": "•"}
CEK_VERIFIKATOR = {
    "Biaya & tarif": "Bandingkan rincian tagihan dengan tarif acuan dan kuitansi rumah sakit.",
    "Lama rawat & ICU": "Periksa resume medis: apakah ada indikasi rawat lanjutan atau ICU.",
    "Tindakan & diagnosis": "Cocokkan tindakan pada laporan operasi dengan diagnosis (ICD-10) dan tingkat keparahan.",
    "Alkes & implan": "Minta bukti pemasangan alkes/implan (laporan operasi, label implan).",
    "Klaim ganda & riwayat": "Cek klaim lain korban yang sama pada periode rawat yang tumpang tindih.",
    "Waktu & lokasi kejadian": "Cocokkan tanggal dan jam di laporan polisi (LP) dengan tanggal masuk RS.",
    "Dokumen & administrasi": "Lengkapi dokumen dan konfirmasi alasan pengajuan yang terlambat.",
    "Profil RS & wilayah": "Lihat riwayat temuan rumah sakit ini sebagai konteks, bukan bukti tunggal.",
    "Profil korban": "Faktor profil korban lemah; utamakan pemeriksaan faktor lain.",
}


def kategori(fitur):
    return _KAT_DARI_FITUR.get(fitur, "Lainnya")


def _ke_angka(v):
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(v)
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        return None


def uraian(fitur, nilai):
    """Satu alasan dalam bahasa awam, mis. ('Rasio_Tagihan_thd_Estimasi', 2.42) -> 'Tagihan 2,42× tarif acuan'."""
    label = _LABEL.get(fitur, fitur)
    if nilai is None:
        return label
    if (not isinstance(nilai, str) and pd.isna(nilai)) or nilai == "kosong":
        return f"{label}: tidak diisi"
    x = _ke_angka(nilai)
    if fitur == "Rasio_Tagihan_thd_Estimasi" and x is not None:
        return f"Tagihan {fmt_angka(x, 2)}× tarif acuan"
    if fitur == "Jeda_Laka_ke_Masuk_RS_Hari" and x is not None:
        return (f"Masuk RS {fmt_angka(-x)} hari sebelum tanggal laka" if x < 0
                else f"Masuk RS {fmt_angka(x)} hari setelah laka")
    if fitur == "Flag_Operasi" and x is not None:
        return "Tanpa operasi" if x == 0 else "Dengan operasi"
    if fitur in _YA_TIDAK and x is not None:
        return label if x >= 1 else f"Tidak: {label.lower()}"
    if fitur == "LOS_Relatif_ICD" and x is not None:
        return f"Lama rawat {fmt_angka(x, 1)}× median diagnosis"
    if fitur == "Tindakan_per_Hari" and x is not None:
        return f"{fmt_angka(x, 0 if float(x).is_integer() else 1)} item tindakan per hari"
    if fitur == "Porsi_Obat_Alkes" and x is not None:
        return f"Porsi obat+alkes {fmt_pct(x, 0)}"
    if fitur in _UANG and x is not None:
        return f"{label} {fmt_rp(x)}"
    if fitur == "Wilayah":
        return nama_wilayah(nilai)
    if x is not None:
        satuan = ""
        for akhiran, s in (("(hari)", " hari"), ("(%)", "%"), ("(km)", " km")):
            if label.endswith(akhiran):
                label, satuan = label[: -len(akhiran)].strip(), s
        d = 0 if float(x).is_integer() else 1
        return f"{label}: {fmt_angka(x, d)}{satuan}"
    return f"{label}: {nilai}"


def urai_alasan(teks):
    """'Label = nilai; Label2 = nilai2' (keluaran notebook) -> [(fitur, nilai), ...]."""
    hasil = []
    for bagian in [b for b in str(teks).split("; ") if b.strip()]:
        lab, _, nilai = bagian.partition(" = ")
        hasil.append((_KE_FITUR.get(lab.strip(), lab.strip()), nilai.strip() if nilai else None))
    return hasil


# ================================================================ SHAP per klaim (detail)
@st.cache_resource(show_spinner=False)
def _penjelas():
    import shap
    bundle, _ = muat_model()
    return shap.TreeExplainer(bundle["pipeline"].named_steps["model"])


def nilai_fitur(pipeline, X):
    """X ditambah fitur yang dibuat di dalam pipeline (LOS_Relatif_ICD), untuk menampilkan nilai alasan."""
    try:
        return pipeline.named_steps["los_relatif"].transform(X)
    except Exception:
        return X


def kontribusi_shap(pipeline, X):
    """Kontribusi SHAP per fitur asal (baris = klaim). None bila SHAP tidak tersedia."""
    from sklearn.pipeline import Pipeline
    try:
        Z = Pipeline(pipeline.steps[:-1]).transform(X)
        Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
        sv = _penjelas().shap_values(Z)
        sv = sv[1] if isinstance(sv, list) else sv
        sv = sv[:, :, 1] if np.ndim(sv) == 3 else sv
    except Exception:
        return None
    asal = [F.nama_asal(n) for n in pipeline.named_steps["praproses"].get_feature_names_out()]
    return pd.DataFrame(sv, columns=asal, index=X.index).T.groupby(level=0).sum().T


def alasan_shap(pipeline, X, top_n=3):
    """Tiga alasan teratas per klaim (bahasa awam). Dipakai untuk berkas yang diunggah."""
    kon = kontribusi_shap(pipeline, X)
    if kon is None:
        return ["(SHAP tidak tersedia)"] * len(X)
    X = nilai_fitur(pipeline, X)
    hasil = []
    for idx in kon.index:
        top = kon.loc[idx][kon.loc[idx] > 0].sort_values(ascending=False).head(top_n)
        hasil.append(" · ".join(uraian(f, X.loc[idx][f] if f in X.columns else None) for f in top.index))
    return hasil


# ================================================================ komponen tampilan
CSS = """
<style>
.block-container {padding-top: 3.6rem; padding-bottom: 2rem; max-width: 1380px;}
h1, h2, h3 {color: %(navy)s;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {font-size: 0.9rem;}
.hero {background: linear-gradient(115deg, %(navy)s 0%%, %(biru)s 62%%, #2F7DE1 100%%); color: #fff;
       border-radius: 18px; padding: 22px 28px 20px; margin-bottom: 1.1rem; position: relative; overflow: hidden;}
.hero:after {content: ""; position: absolute; right: -60px; top: -80px; width: 280px; height: 280px;
       border-radius: 50%%; background: rgba(255,255,255,0.07);}
.hero .judul {font-size: 1.75rem; font-weight: 700; line-height: 1.25; margin: 0 0 4px; color: #fff;}
.hero .sub {font-size: 1rem; opacity: 0.9; margin-bottom: 12px;}
.chip {display: inline-flex; align-items: center; gap: 6px; padding: 4px 11px; border-radius: 999px; font-size: 0.82rem;
       font-weight: 600; margin: 0 6px 4px 0; background: rgba(255,255,255,0.16); color: #fff;
       border: 1px solid rgba(255,255,255,0.28);}
.chip.dummy {background: %(gold)s; color: %(navy)s; border-color: %(gold)s;}
.chip img {width: 15px; height: 15px;}
.kartu {background: #fff; border: 1px solid #D6E2F0; border-radius: 14px; padding: 14px 16px 12px;
        box-shadow: 0 1px 3px rgba(11,43,102,0.06); min-height: 124px;}
.kartu .kepala {display: flex; align-items: center; gap: 10px; color: %(teks2)s; font-size: 0.86rem; font-weight: 600;}
.kartu .ik {width: 34px; height: 34px; border-radius: 10px; display: flex; align-items: center; justify-content: center;
            flex: 0 0 34px;}
.kartu .ik img {width: 20px; height: 20px;}
.kartu .nilai {font-size: 1.9rem; font-weight: 700; color: %(navy)s; margin: 8px 0 2px; line-height: 1.1;}
.kartu .ket {font-size: 0.82rem; color: %(teks2)s;}
.langkah {display: flex; gap: 12px; margin: 0 0 1rem;}
.langkah .l {flex: 1; display: flex; gap: 10px; align-items: center; background: %(langit)s; border-radius: 12px;
             padding: 10px 14px; font-size: 0.88rem; color: %(teks)s;}
.langkah .no {width: 26px; height: 26px; border-radius: 50%%; background: %(biru)s; color: #fff; font-weight: 700;
              display: flex; align-items: center; justify-content: center; flex: 0 0 26px; font-size: 0.85rem;}
.badge {display: inline-block; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.8rem;}
.skorbar {position: relative; height: 10px; border-radius: 6px; background: linear-gradient(90deg, %(hijau)s 0%%,
          %(hijau)s %(p_sedang)s%%, %(oranye)s %(p_sedang)s%%, %(oranye)s %(p_ambang)s%%, %(merah)s %(p_ambang)s%%);
          opacity: 0.9; margin: 10px 0 4px;}
.skorbar .pin {position: absolute; top: -5px; width: 4px; height: 20px; border-radius: 2px; background: %(navy)s;}
.fakta {display: grid; grid-template-columns: 1fr 1fr; gap: 8px 18px; margin-top: 6px;}
.fakta div {font-size: 0.88rem; color: %(teks)s;}
.fakta span {display: block; font-size: 0.74rem; color: %(teks2)s; text-transform: uppercase; letter-spacing: .03em;}
.linimasa {display: flex; align-items: flex-start; margin: 10px 0 4px;}
.linimasa .t {flex: 1; text-align: center; font-size: 0.78rem; color: %(teks2)s; position: relative;}
.linimasa .t b {display: block; color: %(navy)s; font-size: 0.84rem;}
.linimasa .t:before {content: ""; display: block; width: 12px; height: 12px; border-radius: 50%%; background: %(biru)s;
                     margin: 0 auto 4px; position: relative; z-index: 2;}
.linimasa .t:after {content: ""; position: absolute; top: 5px; left: 50%%; width: 100%%; height: 2px; background: #9DB5D6; z-index: 1;}
.linimasa .t:last-child:after {display: none;}
.linimasa .t.janggal:before {background: %(merah)s;}
.cek {display: flex; gap: 8px; align-items: flex-start; font-size: 0.9rem; margin: 6px 0; color: %(teks)s;}
.cek img {width: 18px; height: 18px; color: %(teal)s; flex: 0 0 18px; margin-top: 2px;}
.catatan {background: #FEF7E0; border: 1px solid #F6D57A; border-radius: 12px; padding: 10px 14px; font-size: 0.86rem;
          color: %(navy)s; display: flex; gap: 10px; align-items: center;}
.catatan img {width: 20px; height: 20px; flex: 0 0 20px; color: #B7791F;}
.judul-hal {display: flex; align-items: center; gap: 12px; margin: 0 0 .2rem;}
.judul-hal .ik {width: 42px; height: 42px; border-radius: 12px; background: %(langit)s; color: %(biru)s; display: flex;
                align-items: center; justify-content: center;}
.judul-hal .ik img {width: 26px; height: 26px;}
.judul-hal h2 {margin: 0; padding: 0; font-size: 1.6rem;}
.sub-hal {color: %(teks2)s; margin: 0 0 1rem 54px; font-size: 0.95rem;}
.ringkas-chip {display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: 0.85rem; font-weight: 600;
               margin-right: 6px; border: 1px solid #D6E2F0; background: #fff; color: %(teks)s;}
</style>
"""


def pasang_css(ambang):
    st.html(CSS % {"navy": NAVY, "biru": BIRU, "gold": GOLD, "teks": TEKS, "teks2": TEKS_2, "langit": LANGIT,
                   "merah": MERAH, "oranye": ORANYE, "hijau": HIJAU, "teal": TEAL,
                   "p_sedang": round(100 * BATAS_SEDANG, 1), "p_ambang": round(100 * ambang, 1)})


def judul_halaman(ikon, judul, sub):
    st.html(f'<div class="judul-hal"><div class="ik">{ik(ikon, BIRU)}</div><h2>{escape(judul)}</h2></div>'
            f'<div class="sub-hal">{sub}</div>')


def kartu(ikon, judul, nilai, ket="", warna=BIRU, latar=LANGIT, bantuan=""):
    t = f' title="{escape(bantuan)}"' if bantuan else ""
    return (f'<div class="kartu"{t}><div class="kepala"><div class="ik" style="background:{latar};color:{warna}">'
            f'{ik(ikon, warna)}</div>{escape(judul)}</div><div class="nilai">{escape(nilai)}</div>'
            f'<div class="ket">{ket}</div></div>')


def baris_kartu(daftar):
    for kol, isi in zip(st.columns(len(daftar)), daftar):
        with kol:
            st.html(isi)


def badge(level):
    c = LEVEL[level]
    return f'<span class="badge" style="background:{c["latar"]};color:{c["warna"]}">{c["lambang"]} {level}</span>'


def catatan_dummy(teks=None):
    teks = teks or ("<b>DATA DUMMY</b> — semua klaim, rumah sakit, wilayah, dan rupiah di dashboard ini fiktif. "
                    "Skor adalah <b>prioritas pemeriksaan, bukan vonis kecurangan</b>; keputusan tetap pada verifikator.")
    st.html(f'<div class="catatan">{ik("peringatan", "#B7791F")}<div>{teks}</div></div>')


def gaya(fig, tinggi=340, legenda_bawah=False):
    """Gaya grafik Plotly yang seragam."""
    fig.update_layout(
        template="plotly_white", height=tinggi, margin=dict(l=4, r=12, t=10, b=4),
        font=dict(family="Source Sans Pro, Segoe UI, Arial, sans-serif", size=13, color=TEKS),
        hoverlabel=dict(bgcolor="white", font_size=13, bordercolor="#C9D8EC"),
        separators=",.", plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(gridcolor="#E8EEF6", zerolinecolor="#C9D8EC", linecolor="#C9D8EC", title_font_color=TEKS_2)
    fig.update_yaxes(gridcolor="#E8EEF6", zerolinecolor="#C9D8EC", linecolor="#C9D8EC", title_font_color=TEKS_2)
    if legenda_bawah:
        fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, title=None))
    return fig


def tampilkan_grafik(fig, key=None):
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)


def teks_kelas(k):
    k = str(k)
    return "Tidak berlaku" if k.upper().startswith("TIDAK BERLAKU") else k.replace("KELAS", "Kelas")
