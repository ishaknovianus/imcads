# -*- coding: utf-8 -*-
"""
imcads_fitur.py — pembersihan data, rekayasa fitur, dan transformer kustom
untuk Projek Akhir UC-04 (DATA DUMMY IMCADS v2).

Dipakai bersama oleh notebook pelatihan dan dashboard, supaya model joblib
dapat dimuat ulang (kelas kustom harus dapat di-import dengan nama yang sama).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PLAFON_RAWAT = 20_000_000
PLAFON_P3K = 1_000_000
PLAFON_AMB = 500_000

TARGET = "Anomaly_Reference_Label"

# Kolom yang TIDAK boleh menjadi fitur (label, pasca-keputusan, metadata)
KOLOM_BOCOR = [
    "Anomaly_Reference_Label", "Anomaly_Reference_Type", "Data_Quality_Issue", "Synthetic_Data_Flag",
    "Nilai Klaim Dibayarkan", "Selisih_Klaim_Diajukan_Dibayar", "Rasio_Selisih_Klaim", "Status_Klaim",
    "Tanggal_Verifikasi", "Tanggal_Pembayaran", "Durasi_Verifikasi_Hari", "Durasi_Pembayaran_Hari",
]
KOLOM_ID = ["Synthetic_Record_ID", "ID Jaminan", "Synthetic_Victim_ID", "Nama Korban", "No_LP_Fiktif",
            "Potensi_Duplikasi_Group"]

KOMPONEN_BIAYA = ["Biaya_Kamar", "Biaya_Tindakan_Medis", "Biaya_Obat_BHP", "Biaya_Alkes_Implan",
                  "Biaya_Penunjang_Diagnostik", "Biaya_Administrasi"]

# ---------------------------------------------------------------------------
# Fitur yang dipakai model (semua tersedia saat klaim diajukan)
# ---------------------------------------------------------------------------
FITUR_NUM = [
    # klinis & rawat
    "LOS", "Usia_Korban", "Skor_Keparahan_ISS", "Jumlah_Hari_ICU", "Jumlah_Tindakan_Medis", "Flag_Operasi",
    "Flag_Rujukan",
    # biaya
    "Estimasi_Biaya_Medis", "Total_Tagihan_RS", "Rasio_Tagihan_thd_Estimasi", "Porsi_Obat_Alkes",
    "Nilai_Melebihi_Plafon", "Sisa_Plafon_Sebelum_Klaim", "Pengajuan P3K", "Pengajuan Ambulance",
] + KOMPONEN_BIAYA + [
    # waktu
    "Jeda_Laka_ke_Masuk_RS_Hari", "Hari_GL_dari_Masuk_RS", "Hari_Pengajuan_setelah_Pulang", "Jam_Kecelakaan",
    # dokumen & aturan bisnis
    "Kelengkapan_Dokumen_Persen", "Flag_Diagnosis_Tindakan_Tidak_Selaras", "Flag_Potensi_Duplikasi",
    "Flag_GL_Sebelum_Masuk_RS",
    # riwayat & konteks
    "Jumlah_Klaim_Korban_Sebelumnya", "Hari_Overlap_Klaim_Sebelumnya", "Jumlah_Klaim_RS_30Hari",
    "Jumlah_Korban_dalam_LP", "Jarak_Lokasi_ke_RS_km",
    # rekayasa fitur (baris per baris, lihat tambah_fitur)
    "Tindakan_per_Hari", "Selisih_Kategori_ISS", "Flag_Masuk_Sebelum_Laka", "Flag_Jeda_Panjang",
    "Flag_Alkes_Tanpa_Operasi", "Flag_Ambulans_Lebih_Plafon", "Flag_P3K_Maksimum", "Flag_Jam_Malam",
    # fitur yang dipelajari dari data latih (LOSRelatifICD)
    "LOS_Relatif_ICD",
]
FITUR_KAT = [
    "Jenis Rawatan", "Kode_ICD10", "Kategori Cedera", "Tindakan Operasi", "Kelas Kamar", "Tipe_RS",
    "Kepemilikan_RS", "Status_PKS_RS", "Integrasi_Sistem_RS", "Jenis_Kecelakaan", "Peran_Korban",
    "Jenis_Kendaraan_Korban", "Jenis_Kelamin", "Wilayah", "Kode_RS",
]

LABEL_FITUR = {
    "Rasio_Tagihan_thd_Estimasi": "Tagihan/tarif acuan",
    "LOS_Relatif_ICD": "LOS relatif thd median diagnosis",
    "LOS": "Lama rawat (hari)",
    "Jumlah_Hari_ICU": "Hari ICU",
    "Jumlah_Tindakan_Medis": "Jumlah item tindakan",
    "Tindakan_per_Hari": "Item tindakan per hari",
    "Biaya_Alkes_Implan": "Biaya alkes/implan",
    "Biaya_Tindakan_Medis": "Biaya tindakan",
    "Biaya_Obat_BHP": "Biaya obat/BHP",
    "Porsi_Obat_Alkes": "Porsi obat+alkes",
    "Flag_Alkes_Tanpa_Operasi": "Alkes tinggi tanpa operasi",
    "Flag_Diagnosis_Tindakan_Tidak_Selaras": "Tindakan tidak selaras diagnosis",
    "Tindakan Operasi": "Tindakan",
    "Jeda_Laka_ke_Masuk_RS_Hari": "Jeda laka-masuk RS (hari)",
    "Flag_Masuk_Sebelum_Laka": "Masuk RS sebelum laka",
    "Flag_Jeda_Panjang": "Jeda laka-masuk RS > 6 hari",
    "Hari_Overlap_Klaim_Sebelumnya": "Hari overlap dgn klaim sebelumnya",
    "Jumlah_Klaim_Korban_Sebelumnya": "Klaim korban sebelumnya",
    "Flag_Potensi_Duplikasi": "Kandidat duplikasi",
    "Sisa_Plafon_Sebelum_Klaim": "Sisa plafon",
    "Selisih_Kategori_ISS": "Kategori cedera vs ISS",
    "Kelengkapan_Dokumen_Persen": "Kelengkapan dokumen (%)",
    "Flag_P3K_Maksimum": "P3K tepat plafon",
    "Flag_Ambulans_Lebih_Plafon": "Ambulans melebihi plafon",
    "Jenis_Kecelakaan": "Jenis kecelakaan",
    "Flag_Jam_Malam": "Kejadian malam hari",
    "Kode_RS": "Rumah sakit",
    "Hari_Pengajuan_setelah_Pulang": "Hari pengajuan setelah pulang",
    "Biaya_Penunjang_Diagnostik": "Biaya penunjang",
    "Biaya_Kamar": "Biaya kamar",
    "Biaya_Administrasi": "Biaya administrasi",
    "Estimasi_Biaya_Medis": "Tarif acuan",
    "Total_Tagihan_RS": "Total tagihan",
    "Jarak_Lokasi_ke_RS_km": "Jarak lokasi-RS (km)",
    "Skor_Keparahan_ISS": "Skor ISS",
    "Kategori Cedera": "Kategori cedera",
    "Pengajuan P3K": "P3K diajukan",
    "Pengajuan Ambulance": "Ambulans diajukan",
    "Usia_Korban": "Usia korban",
    "Jenis Rawatan": "Jenis rawatan",
    "Kode_ICD10": "Diagnosis (ICD-10)",
}


# ---------------------------------------------------------------------------
# 1. Pembersihan (baris per baris, tanpa statistik dari data -> aman sebelum split)
# ---------------------------------------------------------------------------
def bersihkan(df_raw: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    df = df_raw.copy()
    log = {}
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log["duplikat_persis_dibuang"] = n0 - len(df)

    for c in [c for c in df.columns if c.startswith("Tanggal_")]:
        df[c] = pd.to_datetime(df[c], errors="coerce")

    # format kategori
    jk = df["Jenis_Kelamin"].astype("string").str.strip().str.lower()
    map_jk = {"l": "Laki-laki", "laki-laki": "Laki-laki", "laki laki": "Laki-laki", "pria": "Laki-laki",
              "p": "Perempuan", "perempuan": "Perempuan", "wanita": "Perempuan"}
    log["jenis_kelamin_dinormalkan"] = int((~df["Jenis_Kelamin"].isin(["Laki-laki", "Perempuan"])).sum())
    df["Jenis_Kelamin"] = jk.map(map_jk)

    kk = df["Kelas Kamar"].astype("string").str.strip().str.upper().str.replace(".", "", regex=False)
    map_kk = {"KELAS III": "KELAS III", "KLS III": "KELAS III", "KELAS 3": "KELAS III",
              "KELAS II": "KELAS II", "KLS II": "KELAS II", "KELAS 2": "KELAS II",
              "KELAS I": "KELAS I", "KLS I": "KELAS I", "KELAS 1": "KELAS I",
              "VIP": "VIP", "KELAS VIP": "VIP", "TIDAK BERLAKU (RAWAT JALAN)": "TIDAK BERLAKU"}
    df["Kelas Kamar"] = kk.map(map_kk)

    nama = df["Nama Rumah Sakit"].astype("string").str.strip().str.upper().str.replace("RS. ", "RS ", regex=False)
    df["Nama Rumah Sakit"] = nama
    # saling isi Kode_RS <-> Nama RS (pola fiktif RS SIMULASI nn <-> RS-SIM-nn)
    kode_dari_nama = "RS-SIM-" + nama.str.extract(r"(\d{2})$")[0]
    nama_dari_kode = "RS SIMULASI " + df["Kode_RS"].astype("string").str.extract(r"(\d{2})$")[0]
    log["kode_rs_diisi"] = int((df["Kode_RS"].isna() & kode_dari_nama.notna()).sum())
    df["Kode_RS"] = df["Kode_RS"].fillna(kode_dari_nama)
    df["Nama Rumah Sakit"] = df["Nama Rumah Sakit"].fillna(nama_dari_kode)

    # pencilan salah entri -> NaN
    log["usia_tidak_valid"] = int((df["Usia_Korban"] > 100).sum())
    df.loc[df["Usia_Korban"] > 100, "Usia_Korban"] = np.nan
    log["jarak_sentinel"] = int((df["Jarak_Lokasi_ke_RS_km"] >= 900).sum())
    df.loc[df["Jarak_Lokasi_ke_RS_km"] >= 900, "Jarak_Lokasi_ke_RS_km"] = np.nan

    # LOS dihitung ulang dari tanggal
    los = (df["Tanggal_Keluar_RS"] - df["Tanggal_Masuk_RS"]).dt.days
    log["los_diperbaiki"] = int((los != df["LOS"]).sum())
    df["LOS"] = los

    # biaya penunjang kosong -> sisa total; total dihitung ulang dari komponen
    lain = [c for c in KOMPONEN_BIAYA if c != "Biaya_Penunjang_Diagnostik"]
    sisa = df["Total_Tagihan_RS"] - df[lain].sum(axis=1)
    m = df["Biaya_Penunjang_Diagnostik"].isna() & (sisa >= 0) & (sisa <= 0.6 * df["Total_Tagihan_RS"])
    log["penunjang_diisi_dari_total"] = int(m.sum())
    df.loc[m, "Biaya_Penunjang_Diagnostik"] = sisa[m]
    total_baru = df[KOMPONEN_BIAYA].sum(axis=1, min_count=len(KOMPONEN_BIAYA))
    beda = total_baru.notna() & (total_baru != df["Total_Tagihan_RS"])
    log["total_tagihan_diperbaiki"] = int(beda.sum())
    df.loc[total_baru.notna(), "Total_Tagihan_RS"] = total_baru[total_baru.notna()]

    # turunan dihitung ulang setelah perbaikan
    df["Rasio_Tagihan_thd_Estimasi"] = df["Total_Tagihan_RS"] / df["Estimasi_Biaya_Medis"]
    df["Porsi_Obat_Alkes"] = (df["Biaya_Obat_BHP"] + df["Biaya_Alkes_Implan"]) / df["Total_Tagihan_RS"]
    df["Nilai_Melebihi_Plafon"] = (df["Total_Tagihan_RS"] - PLAFON_RAWAT).clip(lower=0)
    df["Nilai_Klaim_per_LOS"] = df["Nilai Klaim Diajukan"] / df["LOS"].clip(lower=1)
    df["Hari_GL_dari_Masuk_RS"] = (df["Tanggal_Terbit_GL"] - df["Tanggal_Masuk_RS"]).dt.days
    # samakan tipe teks ke object dengan NaN biasa (pd.NA dari dtype "string" tidak didukung SimpleImputer)
    for c in df.columns:
        if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object:
            df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    if verbose:
        print("Log pembersihan:", log)
    df.attrs["log_pembersihan"] = log
    return df


# ---------------------------------------------------------------------------
# 2. Rekayasa fitur baris per baris (tidak memakai statistik data -> aman)
# ---------------------------------------------------------------------------
def tambah_fitur(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Tindakan_per_Hari"] = df["Jumlah_Tindakan_Medis"] / df["LOS"].clip(lower=1)
    kat = df["Kategori Cedera"].map({"Ringan": 1, "Sedang": 2, "Berat": 3})
    iss_band = pd.cut(df["Skor_Keparahan_ISS"], bins=[0, 3, 8, 100], labels=[1, 2, 3]).astype(float)
    df["Selisih_Kategori_ISS"] = kat - iss_band  # >0: kategori lebih berat dari ISS
    jeda = df["Jeda_Laka_ke_Masuk_RS_Hari"]
    df["Flag_Masuk_Sebelum_Laka"] = (jeda < 0).astype(int)
    df["Flag_Jeda_Panjang"] = (jeda > 6).astype(int)
    df["Flag_Alkes_Tanpa_Operasi"] = ((df["Biaya_Alkes_Implan"] > 1_000_000) & (df["Flag_Operasi"] == 0)).astype(int)
    df["Flag_Ambulans_Lebih_Plafon"] = (df["Pengajuan Ambulance"] > PLAFON_AMB).astype(int)
    df["Flag_P3K_Maksimum"] = (df["Pengajuan P3K"] >= PLAFON_P3K).astype(int)
    df["Flag_Jam_Malam"] = df["Jam_Kecelakaan"].isin([22, 23, 0, 1, 2, 3, 4]).astype(int)
    return df


# ---------------------------------------------------------------------------
# 3. Transformer kustom: LOS relatif terhadap median LOS diagnosis (dipelajari HANYA dari data latih)
# ---------------------------------------------------------------------------
class LOSRelatifICD(BaseEstimator, TransformerMixin):
    """Menambah kolom LOS_Relatif_ICD = LOS / median LOS rawat inap per Kode_ICD10.
    Median dihitung saat fit (data latih) sehingga tidak ada kebocoran ke data uji."""

    def fit(self, X, y=None):
        inap = X[X["Jenis Rawatan"] == "Rawat Inap"]
        self.median_ = inap.groupby("Kode_ICD10")["LOS"].median().to_dict()
        self.global_ = float(inap["LOS"].median())
        return self

    def transform(self, X):
        X = X.copy()
        med = X["Kode_ICD10"].map(self.median_).fillna(self.global_).clip(lower=1)
        X["LOS_Relatif_ICD"] = np.where(X["Jenis Rawatan"] == "Rawat Inap", X["LOS"] / med, 0.0)
        return X


def nama_asal(nama_out: str) -> str:
    """Petakan nama kolom hasil ColumnTransformer kembali ke nama fitur asal."""
    n = nama_out.split("__", 1)[-1].replace("missingindicator_", "")
    kandidat = [f for f in FITUR_NUM + FITUR_KAT if n == f or n.startswith(f + "_")]
    return max(kandidat, key=len) if kandidat else n
