#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_imcads_dummy.py  —  Generator Data Dummy IMCADS v2
===========================================================
Projek Akhir Sistem Kecerdasan Buatan (Magister SI)
Use case UC-04: Deteksi anomali dan potensi kecurangan biaya rawatan (Pilar Pelayanan, H2)

DATA DUMMY. Seluruh baris, nama, nomor, rumah sakit, wilayah, loket, polres, dan
nilai rupiah dibangkitkan acak oleh skrip ini. Tidak ada data asli organisasi yang
dipakai, disalin, atau diturunkan. Workbook IMCADS v1 hanya dipakai sebagai acuan
NAMA 48 kolom agar kode pipeline yang sudah ada tetap jalan.

Parameter publik yang dipakai (bukan data organisasi):
  plafon santunan perawatan Rp20.000.000, P3K Rp1.000.000, ambulans Rp500.000
  (PMK No. 15/PMK.010/2017 dan No. 16/PMK.010/2017).

Cara pakai
----------
    pip install numpy pandas xlsxwriter
    python generate_imcads_dummy.py                 # seed bawaan 20261209
    python generate_imcads_dummy.py --seed 123 --n-base 20000 --out hasil

Keluaran (folder --out):
    imcads_dummy_v2.csv                 data lengkap (UTF-8, pemisah koma)
    IMCADS_Dataset_Dummy_Sintetis_v2.xlsx   data + kamus data + kunci jawaban + log data kotor
    manifest.json                       seed, parameter, jumlah baris, SHA-256 CSV

Seed yang sama + versi pustaka yang sama  ->  CSV identik (cek SHA-256 di manifest).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "2.0"
DEFAULT_SEED = 20261209
DEFAULT_N_BASE = 15800

# ---------------------------------------------------------------------------
# 1. PARAMETER GLOBAL
# ---------------------------------------------------------------------------
START = pd.Timestamp("2025-01-01")          # tanggal kecelakaan paling awal
END = pd.Timestamp("2026-10-31")            # tanggal kecelakaan paling akhir
SNAPSHOT = pd.Timestamp("2026-11-30")       # tanggal tarik data (cut-off)
LEBARAN = [pd.Timestamp("2025-03-31"), pd.Timestamp("2026-03-20")]

PLAFON_RAWAT = 20_000_000
PLAFON_P3K = 1_000_000
PLAFON_AMB = 500_000

TARGET_POS_RATE = 0.09     # target proporsi kelas positif (klaim tidak wajar) pada klaim unik
SHARE = {                  # porsi tiap skenario di antara kelas positif
    "A1": 0.30, "A2": 0.18, "A3": 0.15, "A4": 0.10, "A5": 0.12, "A6": 0.15,
}
ATYPE_NAME = {
    "A1": "A1 Penggelembungan biaya (upcoding/unbundling)",
    "A2": "A2 Lama rawat diperpanjang tanpa indikasi",
    "A3": "A3 Tindakan tidak selaras diagnosis",
    "A4": "A4 Alkes/implan ditagihkan tanpa tindakan operatif",
    "A5": "A5 Klaim ganda (penagihan berulang)",
    "A6": "A6 Ketidakwajaran waktu kecelakaan-masuk RS",
}

WILAYAH = [f"WILAYAH SIMULASI {c}" for c in "ABCDEF"]
KAMAR_RATE = {"KELAS III": 250_000, "KELAS II": 400_000, "KELAS I": 650_000, "VIP": 1_200_000}
KELAS_LIST = list(KAMAR_RATE)
ICU_RATE = 2_500_000
VISITE = 100_000
TIPE_MULT = {"A": 1.35, "B": 1.15, "C": 1.00, "D": 0.85}
TIPE_ATTRACT = {"A": 1.4, "B": 1.3, "C": 1.0, "D": 0.8}
OBAT_BASE = {"Ringan": 250_000, "Sedang": 600_000, "Berat": 1_800_000}
OBAT_DAY = {"Ringan": 120_000, "Sedang": 200_000, "Berat": 450_000}
ROMAN = ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]

# Tindakan: (jasa tindakan dasar RS tipe C, alkes min, alkes maks, variasi deskripsi)
PROC = {
    "Tidak Ada": (0, 0, 150_000, ["Tidak ada tindakan operatif"]),
    "Penjahitan luka": (350_000, 50_000, 150_000,
                        ["Hecting luka robek", "Penjahitan luka laserasi", "Jahit situasi luka terbuka"]),
    "Debridement": (1_200_000, 100_000, 400_000,
                    ["Debridement luka terbuka", "Debridement dan irigasi luka", "Pembersihan jaringan nekrotik"]),
    "Reposisi": (1_500_000, 200_000, 800_000,
                 ["Reposisi tertutup + pemasangan gips", "Reposisi tertutup + bidai", "Closed reduction + cast"]),
    "Open reduction internal fixation": (6_000_000, 4_000_000, 12_000_000,
                                         ["ORIF plate and screw", "ORIF fiksasi interna", "ORIF pemasangan implan"]),
    "Kraniotomi": (12_000_000, 1_500_000, 4_000_000,
                   ["Kraniotomi evakuasi hematoma", "Kraniotomi dekompresi"]),
    "Laparotomi": (9_000_000, 1_000_000, 2_500_000,
                   ["Laparotomi eksplorasi", "Laparotomi splenektomi"]),
    "Lainnya": (2_000_000, 200_000, 1_500_000,
                ["Tindakan minor lain-lain", "Prosedur tambahan", "Tindakan lainnya"]),
}
MAJOR_OPS = {"Reposisi", "Open reduction internal fixation", "Kraniotomi", "Laparotomi"}
MISMATCH_W = {"Open reduction internal fixation": 0.35, "Debridement": 0.30, "Reposisi": 0.20,
              "Kraniotomi": 0.08, "Laparotomi": 0.07}

# Diagnosis: kode, nama, kategori bawaan, ISS (min, modus, maks), peluang rawat inap,
# LOS harapan (non-operatif, operatif), tindakan sah, peluang tindakan, bobot frekuensi,
# biaya penunjang diagnostik dasar.
DX = [
    dict(kode="S00.9", nama="Superficial injury of head", kat="Ringan", iss=(1, 2, 4), p_inap=0.25,
         los=(1.5, None), ops={"Penjahitan luka": 1.0}, p_op=0.10, w=11, pen=350_000),
    dict(kode="S01.0", nama="Open wound of scalp", kat="Ringan", iss=(1, 2, 4), p_inap=0.30,
         los=(1.5, 2.0), ops={"Penjahitan luka": 0.8, "Debridement": 0.2}, p_op=0.85, w=10, pen=300_000),
    dict(kode="S80.0", nama="Contusion of knee", kat="Ringan", iss=(1, 1, 3), p_inap=0.20,
         los=(1.5, None), ops={}, p_op=0.0, w=9, pen=250_000),
    dict(kode="S50.0", nama="Contusion of elbow", kat="Ringan", iss=(1, 1, 3), p_inap=0.15,
         los=(1.5, None), ops={}, p_op=0.0, w=6, pen=250_000),
    dict(kode="S09.9", nama="Unspecified injury of head", kat="Sedang", iss=(2, 4, 6), p_inap=0.55,
         los=(2.5, None), ops={}, p_op=0.0, w=9, pen=900_000),
    dict(kode="S06.0", nama="Concussion", kat="Sedang", iss=(4, 5, 9), p_inap=0.80,
         los=(3.0, None), ops={}, p_op=0.0, w=8, pen=1_100_000),
    dict(kode="S52.5", nama="Fracture of lower end of radius", kat="Sedang", iss=(4, 4, 9), p_inap=0.70,
         los=(2.5, 3.5), ops={"Reposisi": 0.55, "Open reduction internal fixation": 0.45}, p_op=0.70, w=9,
         pen=450_000),
    dict(kode="S92.3", nama="Fracture of metatarsal bone", kat="Sedang", iss=(4, 4, 8), p_inap=0.55,
         los=(2.0, 3.0), ops={"Reposisi": 0.6, "Open reduction internal fixation": 0.4}, p_op=0.50, w=7,
         pen=450_000),
    dict(kode="S42.0", nama="Fracture of clavicle", kat="Sedang", iss=(4, 4, 9), p_inap=0.65,
         los=(2.5, 4.0), ops={"Reposisi": 0.4, "Open reduction internal fixation": 0.6}, p_op=0.60, w=9,
         pen=450_000),
    dict(kode="S22.3", nama="Fracture of rib", kat="Sedang", iss=(4, 9, 13), p_inap=0.85,
         los=(4.0, None), ops={}, p_op=0.0, w=6, pen=500_000),
    dict(kode="S82.1", nama="Fracture of upper end of tibia", kat="Berat", iss=(9, 9, 16), p_inap=0.97,
         los=(4.0, 7.0), ops={"Open reduction internal fixation": 0.85, "Debridement": 0.15}, p_op=0.85, w=7,
         pen=600_000),
    dict(kode="S72.3", nama="Fracture of shaft of femur", kat="Berat", iss=(9, 9, 18), p_inap=1.0,
         los=(5.0, 9.0), ops={"Open reduction internal fixation": 0.95, "Debridement": 0.05}, p_op=0.92, w=5,
         pen=650_000),
    dict(kode="S06.5", nama="Traumatic subdural haemorrhage", kat="Berat", iss=(16, 20, 29), p_inap=1.0,
         los=(7.0, 12.0), ops={"Kraniotomi": 1.0}, p_op=0.55, w=4, pen=1_600_000),
    dict(kode="S36.0", nama="Injury of spleen", kat="Berat", iss=(9, 16, 25), p_inap=1.0,
         los=(6.0, 10.0), ops={"Laparotomi": 1.0}, p_op=0.60, w=2, pen=1_800_000),
]
FRACTURE_DX = {"S52.5", "S92.3", "S42.0", "S82.1", "S72.3"}
for _d in DX:
    _d["allowed"] = set(_d["ops"]) | {"Tidak Ada", "Penjahitan luka", "Lainnya"}
    _d["label"] = f"{_d['nama']} {_d['kode']}"

FIRST_M = ["Ahmad", "Budi", "Dedi", "Eko", "Fajar", "Hendra", "Indra", "Joko", "Kevin", "Arif", "Bayu",
           "Dimas", "Rizal", "Agus", "Andi", "Yoga", "Rudi", "Hadi", "Wahyu", "Teguh", "Irfan", "Rendra",
           "Gilang", "Fikri", "Ilham", "Bagus", "Doni", "Taufik", "Reza", "Yusuf", "Aditya", "Bima",
           "Galih", "Satria", "Hafiz", "Sandi", "Feri", "Rahmat"]
FIRST_F = ["Ayu", "Citra", "Dewi", "Fitri", "Indah", "Lestari", "Maya", "Nabila", "Putri", "Rina", "Sari",
           "Tika", "Vina", "Wulan", "Yuni", "Zahra", "Anisa", "Dian", "Eka", "Intan", "Kartika", "Laila",
           "Mega", "Nurul", "Ratna", "Siti", "Tari", "Wati", "Yulia", "Rahma", "Desi", "Novi"]
LAST = ["Pratama", "Saputra", "Wibowo", "Hidayat", "Nugroho", "Setiawan", "Kurniawan", "Ramadhan",
        "Permata", "Lestari", "Santoso", "Susanto", "Hakim", "Syahputra", "Gunawan", "Firmansyah",
        "Maulana", "Siregar", "Nasution", "Harahap", "Lubis", "Simanjuntak", "Sitompul", "Tanjung",
        "Wijaya", "Halim", "Utami", "Rahayu", "Purnama", "Ananda", "Mahendra", "Kusuma", "Fauzi",
        "Hasibuan", "Manurung", "Sembiring", "Ginting", "Tarigan", "Pohan", "Daulay"]

JENIS_LAKA = ["Tabrakan Ganda", "Pejalan Kaki Tertabrak", "Penumpang Angkutan Umum", "Tabrak Lari"]
HOURS_W = np.array([1.2, 1.0, 0.9, 0.9, 1.1, 2.0, 4.0, 6.0, 5.5, 4.0, 3.6, 3.6,
                    3.8, 3.8, 4.0, 4.6, 5.8, 6.5, 6.0, 4.6, 3.5, 2.8, 2.2, 1.6])
NIGHT_HOURS = [22, 23, 0, 1, 2, 3, 4]

# Urutan 48 kolom asli IMCADS v1 (dipertahankan), lalu kolom baru v2.
ORIGINAL_COLS = [
    "Synthetic_Record_ID", "ID Jaminan", "Nama Korban", "LOS", "Jenis Rawatan", "Nama Rumah Sakit",
    "Diagnosa Cedera", "Kategori Cedera", "Tindakan Operasi", "Deskripsi Tindakan", "Kelas Kamar",
    "Nilai Klaim Diajukan", "Pengajuan P3K", "Pengajuan Ambulance", "Nilai Klaim Dibayarkan", "Wilayah",
    "Loket", "Synthetic_Victim_ID", "Usia_Korban", "Jenis_Kelamin", "Tanggal_Kecelakaan", "Tanggal_Masuk_RS",
    "Tanggal_Terbit_GL", "Tanggal_Keluar_RS", "Tanggal_Pengajuan_Klaim", "Tanggal_Verifikasi",
    "Tanggal_Pembayaran", "Hari_GL_dari_Masuk_RS", "Hari_Pengajuan_setelah_Pulang", "Durasi_Verifikasi_Hari",
    "Durasi_Pembayaran_Hari", "Kode_ICD10", "Flag_Operasi", "Estimasi_Biaya_Medis",
    "Selisih_Klaim_Diajukan_Dibayar", "Rasio_Selisih_Klaim", "Nilai_Klaim_per_LOS",
    "Kelengkapan_Dokumen_Persen", "Flag_Dokumen_Medis_Lengkap", "Flag_Diagnosis_Tindakan_Tidak_Selaras",
    "Flag_GL_Sebelum_Masuk_RS", "Flag_Pengajuan_Tidak_Wajar", "Potensi_Duplikasi_Group",
    "Flag_Potensi_Duplikasi", "Anomaly_Reference_Label", "Anomaly_Reference_Type", "Synthetic_Data_Flag",
    "Data_Quality_Issue",
]
NEW_COLS = [
    "Kode_RS", "Tipe_RS", "Kepemilikan_RS", "Status_PKS_RS", "Integrasi_Sistem_RS", "Kode_Polres_Fiktif",
    "No_LP_Fiktif", "Jumlah_Korban_dalam_LP", "Jenis_Kecelakaan", "Peran_Korban", "Jenis_Kendaraan_Korban",
    "Jam_Kecelakaan", "Jarak_Lokasi_ke_RS_km", "Flag_Rujukan", "Jeda_Laka_ke_Masuk_RS_Hari",
    "Skor_Keparahan_ISS", "Jumlah_Hari_ICU", "Jumlah_Tindakan_Medis", "Biaya_Kamar", "Biaya_Tindakan_Medis",
    "Biaya_Obat_BHP", "Biaya_Alkes_Implan", "Biaya_Penunjang_Diagnostik", "Biaya_Administrasi",
    "Total_Tagihan_RS", "Sisa_Plafon_Sebelum_Klaim", "Nilai_Melebihi_Plafon", "Rasio_Tagihan_thd_Estimasi",
    "Porsi_Obat_Alkes", "Jumlah_Klaim_Korban_Sebelumnya", "Hari_Overlap_Klaim_Sebelumnya",
    "Jumlah_Klaim_RS_30Hari", "Status_Klaim", "Periode_Pengajuan",
]
ALL_COLS = ORIGINAL_COLS + NEW_COLS


# ---------------------------------------------------------------------------
# 2. UTILITAS
# ---------------------------------------------------------------------------
def pick(rng, items, p=None):
    """Pilih satu elemen (mengembalikan tipe Python biasa, bukan numpy)."""
    i = int(rng.choice(len(items), p=p))
    return items[i]


def make_name(rng, sex):
    pool = FIRST_M if sex == "Laki-laki" else FIRST_F
    first = pick(rng, pool)
    u = rng.random()
    if u < 0.10:
        return first
    last = pick(rng, LAST)
    if u < 0.88:
        return f"{first} {last}"
    return f"{first} {pick(rng, pool)} {last}"


def typo_name(rng, name):
    """Variasi ejaan nama (untuk skenario klaim ganda dengan identitas diubah)."""
    chars = list(name)
    idx = [i for i, c in enumerate(chars) if c.isalpha()][1:]
    i = int(rng.choice(idx))
    op = int(rng.integers(0, 4))
    if op == 0 and i + 1 < len(chars) and chars[i + 1].isalpha():
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    elif op == 1:
        del chars[i]
    elif op == 2:
        swap = {"a": "e", "e": "a", "i": "y", "o": "u", "u": "o", "y": "i"}
        chars[i] = swap.get(chars[i].lower(), chars[i])
    else:
        chars.insert(i, chars[i])
    out = "".join(chars)
    if out == name:
        out = name[: i + 1] + name[i] + name[i + 1:]
    return out


def pick_mismatch(rng, dx):
    """Tindakan yang TIDAK sah untuk diagnosis (berbobot: ORIF/debridement lebih sering)."""
    cands = [p for p in MISMATCH_W if p not in dx["allowed"]]
    w = np.array([MISMATCH_W[p] for p in cands])
    return pick(rng, cands, w / w.sum())


def r100(x):
    return int(round(x / 100.0) * 100)


def expected_los(dx, tindakan):
    lo_non, lo_op = dx["los"]
    if tindakan in MAJOR_OPS:
        return lo_op if lo_op else lo_non + 3.0
    return lo_non


def tarif_acuan(dx, tindakan, inap, kelas, tipe, kontrol=False):
    """Tarif acuan paket (dummy, mirip konsep paket per kelompok kasus).
    Tidak bergantung pada nilai tagihan aktual -> sah dipakai sebagai pembanding."""
    m = TIPE_MULT[tipe]
    if kontrol:
        return int(round(800_000 * m, -3))
    pc, alo, ahi, _ = PROC[tindakan]
    amid = (alo + ahi) / 2
    kat = dx["kat"]
    if inap:
        el = expected_los(dx, tindakan)
        v = 150_000 + dx["pen"] + OBAT_BASE[kat] + el * (KAMAR_RATE[kelas] + OBAT_DAY[kat] + VISITE) + pc + amid
    else:
        v = 300_000 + 0.5 * dx["pen"] + 0.4 * OBAT_BASE[kat] + pc + amid
    return int(round(v * m, -3))


def harga_aktual(c, dx, tipe, rng, rs_mult=1.0):
    """Komponen tagihan RS pada kondisi normal. rs_mult = pengali tarif khas RS (TIDAK masuk estimasi)."""
    m = TIPE_MULT[tipe] * rs_mult
    pc, alo, ahi, _ = PROC[c["tindakan"]]
    kat = dx["kat"]
    if c["kind"] == "kontrol":
        kamar = 0.0
        tind = 150_000 * m * rng.lognormal(0, 0.15)
        obat = rng.uniform(100_000, 400_000)
        pen = 250_000 * rng.lognormal(0, 0.2)
        alkes = 0.0
        admin = rng.uniform(30_000, 100_000)
    else:
        if c["inap"]:
            kamar = (c["los"] * KAMAR_RATE[c["kelas"]] * m * rng.uniform(0.92, 1.08)
                     + c["icu"] * ICU_RATE * m * rng.uniform(0.9, 1.1))
            tind = pc * m * rng.lognormal(0, 0.25) + c["los"] * VISITE * m * rng.uniform(0.8, 1.2)
            obat = (OBAT_BASE[kat] + c["los"] * OBAT_DAY[kat] + c["icu"] * 600_000) * rs_mult * rng.lognormal(0, 0.35)
            pen = dx["pen"] * rs_mult * rng.lognormal(0, 0.3) + c["icu"] * 300_000
        else:
            kamar = 0.0
            tind = (150_000 + pc) * m * rng.lognormal(0, 0.25)
            obat = 0.4 * OBAT_BASE[kat] * rs_mult * rng.lognormal(0, 0.35)
            pen = 0.5 * dx["pen"] * rs_mult * rng.lognormal(0, 0.3)
        if c["tindakan"] == "Tidak Ada":
            alkes = 0.0 if rng.random() < 0.5 else rng.uniform(0, 150_000)
        else:
            alkes = rng.uniform(alo, ahi)
        admin = rng.uniform(50_000, 250_000)
    return dict(b_kamar=kamar, b_tind=tind, b_obat=obat, b_alkes=alkes, b_pen=pen, b_admin=admin)


# ---------------------------------------------------------------------------
# 3. MASTER DATA FIKTIF
# ---------------------------------------------------------------------------
def build_masters(rng):
    tipe = list(rng.permutation(["A"] * 3 + ["B"] * 9 + ["C"] * 12 + ["D"] * 6))
    kep = list(rng.permutation(["Pemerintah"] * 12 + ["Swasta"] * 18))
    pks = list(rng.permutation(["Aktif"] * 25 + ["Dalam Perpanjangan"] * 5))
    integ = list(rng.permutation(["Terintegrasi"] * 20 + ["Manual"] * 10))
    loket_of_w = {w: [f"LOKET SIMULASI {3 * i + j + 1:02d}" for j in range(3)] for i, w in enumerate(WILAYAH)}
    polres_of_w = {w: [f"POLRES SIMULASI {4 * i + j + 1:02d}" for j in range(4)] for i, w in enumerate(WILAYAH)}
    rs = []
    for i in range(30):
        w = WILAYAH[i // 5]
        rs.append(dict(idx=i, nama=f"RS SIMULASI {i + 1:02d}", kode=f"RS-SIM-{i + 1:02d}", wilayah=w,
                       tipe=str(tipe[i]), kepemilikan=str(kep[i]), pks=str(pks[i]), integrasi=str(integ[i]),
                       loket=pick(rng, loket_of_w[w]), tarif_mult=round(float(rng.uniform(0.85, 1.20)), 3)))
    # Profil risiko tersembunyi (kunci jawaban): 3 RS tinggi (swasta), 5 RS sedang.
    swasta = [r["idx"] for r in rs if r["kepemilikan"] == "Swasta"]
    high = sorted(int(x) for x in rng.choice(swasta, 3, replace=False))
    rest = [r["idx"] for r in rs if r["idx"] not in high]
    medium = sorted(int(x) for x in rng.choice(rest, 5, replace=False))
    for r in rs:
        r["risk"] = "Tinggi" if r["idx"] in high else ("Sedang" if r["idx"] in medium else "Rendah")
    return rs, loket_of_w, polres_of_w


RISK_W = {  # pengali peluang anomali per skenario menurut profil risiko RS
    "A1": {"Tinggi": 4.0, "Sedang": 2.0, "Rendah": 1.0},
    "A2": {"Tinggi": 4.0, "Sedang": 2.0, "Rendah": 1.0},
    "A3": {"Tinggi": 2.5, "Sedang": 1.6, "Rendah": 1.0},
    "A4": {"Tinggi": 4.0, "Sedang": 2.0, "Rendah": 1.0},
    "A5": {"Tinggi": 2.0, "Sedang": 1.4, "Rendah": 1.0},
    "A6": {"Tinggi": 1.3, "Sedang": 1.1, "Rendah": 1.0},
}


# ---------------------------------------------------------------------------
# 4. PEMBANGKITAN KLAIM NORMAL
# ---------------------------------------------------------------------------
def choose_rs(rng, rs, wilayah):
    cands = [r for r in rs if r["wilayah"] == wilayah]
    w = np.array([TIPE_ATTRACT[r["tipe"]] for r in cands])
    return cands[int(rng.choice(len(cands), p=w / w.sum()))]


def sample_kelas(rng, kepemilikan):
    p = [0.35, 0.32, 0.23, 0.10] if kepemilikan == "Swasta" else [0.45, 0.30, 0.18, 0.07]
    return pick(rng, KELAS_LIST, p)


def sample_peng_delay(rng):
    u = rng.random()
    if u < 0.85:
        return int(rng.integers(1, 15))
    if u < 0.98:
        return int(rng.integers(15, 46))
    if u < 0.996:
        return int(rng.integers(46, 91))
    return int(rng.integers(91, 121))


def sample_gl_delay(rng, inap):
    if not inap:
        return pick(rng, [0, 1, 2], [0.6, 0.3, 0.1])
    u = rng.random()
    if u < 0.35:
        return 0
    if u < 0.65:
        return 1
    if u < 0.80:
        return 2
    if u < 0.97:
        return int(rng.integers(3, 8))
    return int(rng.integers(8, 21))


def clinical(rng, c, dx_idx, age, rujukan, rs_kep):
    """Isi atribut klinis + rawat untuk satu klaim primer."""
    dx = DX[dx_idx]
    c["dx"] = dx_idx
    kat = dx["kat"]
    if rng.random() < 0.10:  # perbedaan kategori klinisi vs pengode
        kat = {"Ringan": "Sedang", "Berat": "Sedang"}.get(kat) or pick(rng, ["Ringan", "Berat"])
    c["kat"] = kat
    lo, mo, hi = dx["iss"]
    c["iss"] = int(round(rng.triangular(lo, mo, hi))) if hi > lo else lo
    if dx["ops"] and rng.random() < dx["p_op"]:
        names = list(dx["ops"])
        t = pick(rng, names, np.array([dx["ops"][n] for n in names]))
    else:
        t = "Tidak Ada"
        if rng.random() < 0.05:
            t = "Lainnya"
    if t in MAJOR_OPS:
        inap = True if t != "Reposisi" else (rng.random() < 0.6)
    else:
        inap = rng.random() < dx["p_inap"]
    # multi-trauma sah: tindakan di luar daftar sah diagnosis (bukan anomali)
    if inap and rng.random() < 0.012:
        t = pick_mismatch(rng, dx)
    c["tindakan"], c["inap"] = t, inap
    c["kelas"] = sample_kelas(rng, rs_kep) if inap else None
    if inap:
        f_age = 1.35 if age >= 60 else (0.85 if age < 12 else 1.0)
        f_ruj = 1.2 if rujukan else 1.0
        c["los"] = max(1, int(round(expected_los(dx, t) * f_age * f_ruj * rng.lognormal(0, 0.35))))
        p_icu = {"S06.5": 0.8, "S36.0": 0.6}.get(dx["kode"], 0.35 if dx["kat"] == "Berat" else
                                                  (0.03 if dx["kat"] == "Sedang" else 0.0))
        c["icu"] = int(rng.integers(1, 6 if dx["kat"] == "Berat" else 3)) if rng.random() < p_icu else 0
        if c["icu"] >= c["los"]:
            c["los"] = c["icu"] + 1
    else:
        c["los"], c["icu"] = 0, 0


def generate_base(rng, rs, polres_of_w, n_base):
    days = pd.date_range(START, END, freq="D")
    w = np.ones(len(days))
    w *= np.where(days.dayofweek >= 5, 1.12, 1.0)
    for L in LEBARAN:
        w *= np.where(np.abs((days - L).days) <= 7, 1.5, 1.0)
    nataru = ((days.month == 12) & (days.day >= 20)) | ((days.month == 1) & (days.day <= 3))
    w *= np.where(nataru, 1.3, 1.0)
    w *= 1 + 0.08 * (days - START).days / (END - START).days
    p_day = w / w.sum()

    n_primary = int(round(n_base / 1.075))
    accidents, claims = [], []
    vkey = 0
    while len(claims) < n_primary:
        a = dict(idx=len(accidents))
        a["date"] = days[int(rng.choice(len(days), p=p_day))]
        a["jam"] = int(rng.choice(24, p=HOURS_W / HOURS_W.sum()))
        night = a["jam"] in NIGHT_HOURS
        a["jenis"] = pick(rng, JENIS_LAKA, [0.66, 0.10, 0.06, 0.18] if night else [0.72, 0.12, 0.08, 0.08])
        a["wilayah"] = pick(rng, WILAYAH)
        a["polres"] = pick(rng, polres_of_w[a["wilayah"]])
        if a["jenis"] == "Penumpang Angkutan Umum":
            nv = pick(rng, [1, 2, 3, 4], [0.40, 0.30, 0.20, 0.10])
        elif a["jenis"] == "Pejalan Kaki Tertabrak":
            nv = pick(rng, [1, 2], [0.92, 0.08])
        else:
            nv = pick(rng, [1, 2, 3, 4], [0.76, 0.18, 0.045, 0.015])
        a["n_victims"] = nv
        accidents.append(a)
        first_rs = None
        for k in range(nv):
            if len(claims) >= n_primary:
                break
            sex = "Laki-laki" if rng.random() < 0.72 else "Perempuan"
            # peran & kendaraan
            if a["jenis"] == "Pejalan Kaki Tertabrak" and k == 0:
                peran, kend = "Pejalan Kaki", "Tidak Ada (Pejalan Kaki)"
            elif a["jenis"] == "Penumpang Angkutan Umum":
                peran, kend = "Penumpang", "Angkutan Umum"
            elif a["jenis"] == "Tabrak Lari" and rng.random() < 0.25:
                peran, kend = "Pejalan Kaki", "Tidak Ada (Pejalan Kaki)"
            else:
                peran = "Pengemudi" if rng.random() < 0.68 else "Penumpang/Pembonceng"
                kend = pick(rng, ["Sepeda Motor", "Mobil Pribadi", "Lainnya"], [0.84, 0.13, 0.03])
            # usia
            u = rng.random()
            if peran == "Pejalan Kaki":
                age = (rng.uniform(4, 14) if u < 0.30 else rng.uniform(55, 85) if u < 0.60 else rng.normal(35, 12))
            else:
                age = (rng.normal(26, 9) if u < 0.70 else rng.uniform(40, 75) if u < 0.88 else
                       rng.uniform(6, 15) if u < 0.95 else rng.uniform(60, 85))
            age = int(np.clip(round(age), 1, 90))
            # rumah sakit
            if k > 0 and first_rs is not None and rng.random() < 0.7:
                r = first_rs
            else:
                w_rs = a["wilayah"] if rng.random() < 0.92 else pick(rng, [x for x in WILAYAH if x != a["wilayah"]])
                r = choose_rs(rng, rs, w_rs)
            first_rs = first_rs or r
            jarak = float(np.clip(rng.lognormal(np.log(5), 0.75), 0.3, 45))
            if r["wilayah"] != a["wilayah"]:
                jarak += rng.uniform(25, 90)
            rujukan = rng.random() < 0.10
            if rujukan:
                jarak += rng.uniform(5, 30)
            # diagnosis
            wdx = np.array([d["w"] * ((1.8 if peran == "Pejalan Kaki" else 1.0) * (1.3 if age >= 60 else 1.0)
                                      if d["kat"] == "Berat" else 1.0) for d in DX], dtype=float)
            dx_idx = int(rng.choice(len(DX), p=wdx / wdx.sum()))
            c = dict(kind="primer", parent=-1, gap=0, victim=vkey, acc=a["idx"], sex=sex, age=age,
                     name=make_name(rng, sex), peran=peran, kend=kend, rs=r["idx"], jarak=round(jarak, 1),
                     rujukan=int(rujukan), label=0, atype="Normal", variant="", komplikasi=False,
                     has_kids=False, gl_key=None, dup_of=-1)
            clinical(rng, c, dx_idx, age, rujukan, r["kepemilikan"])
            c["jeda"] = int(rng.integers(0, 5)) if rujukan else pick(rng, [0, 1, 2, 3, 4, 5],
                                                                      [.82, .13, .02, .015, .01, .005])
            c["gl_delay"] = sample_gl_delay(rng, c["inap"])
            c["peng_delay"] = sample_peng_delay(rng)
            ber = DX[dx_idx]["kat"] == "Berat"
            c["p3k"] = 0
            if rng.random() < 0.28 + 0.25 * rujukan:
                c["p3k"] = PLAFON_P3K if rng.random() < 0.04 else int(round(rng.uniform(100_000, 950_000), -4))
            c["amb"] = 0
            if rng.random() < 0.30 + 0.25 * ber + 0.15 * (jarak > 15):
                c["amb"] = (int(round(rng.uniform(600_000, 800_000), -4)) if rng.random() < 0.005
                            else int(round(rng.uniform(150_000, 500_000), -4)))
            c["kelengkapan"] = int(np.clip(round(rng.normal(93, 6)), 55, 100))
            claims.append(c)
            vkey += 1

    # --- rujukan antar-RS (sah): klaim primer singkat di RS tipe C/D -> klaim lanjutan di RS tipe A/B
    n0 = len(claims)
    for i in range(n0):
        c = claims[i]
        r = rs[c["rs"]]
        if not (c["inap"] and DX[c["dx"]]["kat"] in ("Sedang", "Berat") and r["tipe"] in ("C", "D")):
            continue
        if rng.random() >= 0.12:
            continue
        orig_t = c["tindakan"]
        c["los"], c["icu"] = int(rng.integers(1, 3)), 0
        if c["tindakan"] != "Penjahitan luka":
            c["tindakan"] = "Tidak Ada"
        c["has_kids"] = True
        targets = [x for x in rs if x["wilayah"] == r["wilayah"] and x["tipe"] in ("A", "B")] or \
                  [x for x in rs if x["tipe"] in ("A", "B")]
        tw = np.array([TIPE_ATTRACT[x["tipe"]] for x in targets])
        r2 = targets[int(rng.choice(len(targets), p=tw / tw.sum()))]
        t = dict(c)
        t.update(kind="transfer", parent=i, rs=r2["idx"], rujukan=1, has_kids=False,
                 jarak=round(c["jarak"] + rng.uniform(10, 60), 1))
        dx = DX[c["dx"]]
        if orig_t in MAJOR_OPS:
            t["tindakan"] = orig_t
        elif dx["ops"] and rng.random() < min(1.0, dx["p_op"] + 0.2):
            names = list(dx["ops"])
            t["tindakan"] = pick(rng, names, np.array([dx["ops"][n] for n in names]))
        else:
            t["tindakan"] = "Tidak Ada"
        t["inap"] = True
        t["kelas"] = sample_kelas(rng, r2["kepemilikan"])
        f_age = 1.35 if c["age"] >= 60 else 1.0
        t["los"] = max(1, int(round(expected_los(dx, t["tindakan"]) * f_age * 1.2 * rng.lognormal(0, 0.35))))
        p_icu = 0.4 if dx["kat"] == "Berat" else 0.05
        t["icu"] = int(rng.integers(1, 5)) if rng.random() < p_icu else 0
        if t["icu"] >= t["los"]:
            t["los"] = t["icu"] + 1
        t["gl_delay"] = sample_gl_delay(rng, True)
        t["peng_delay"] = sample_peng_delay(rng)
        t["p3k"] = 0
        t["amb"] = int(round(rng.uniform(200_000, 500_000), -4)) if rng.random() < 0.7 else 0
        t["kelengkapan"] = int(np.clip(round(rng.normal(93, 6)), 55, 100))
        claims.append(t)

    # --- kontrol rawat jalan lanjutan (sah) untuk kasus fraktur rawat inap
    last_of_victim = {}
    for i, c in enumerate(claims):
        last_of_victim[c["victim"]] = i
    for v, li in list(last_of_victim.items()):
        c = claims[li]
        if not (c["inap"] and DX[c["dx"]]["kode"] in FRACTURE_DX):
            continue
        if rng.random() >= 0.25:
            continue
        n_k = 1 if rng.random() < 0.7 else 2
        parent = li
        for _ in range(n_k):
            claims[parent]["has_kids"] = True
            k = dict(claims[li])
            k.update(kind="kontrol", parent=parent, gap=int(rng.integers(7, 32)), inap=False, kelas=None, los=0,
                     icu=0, tindakan="Tidak Ada", rujukan=0, p3k=0, amb=0, has_kids=False,
                     gl_delay=pick(rng, [0, 1], [0.7, 0.3]), peng_delay=sample_peng_delay(rng),
                     kelengkapan=int(np.clip(round(rng.normal(94, 5)), 55, 100)),
                     jarak=round(float(np.clip(rng.lognormal(np.log(5), 0.75), 0.3, 45)), 1))
            claims.append(k)
            parent = len(claims) - 1
    return accidents, claims


# ---------------------------------------------------------------------------
# 5. PENANAMAN SKENARIO ANOMALI (KUNCI JAWABAN)
# ---------------------------------------------------------------------------
def plant_anomalies(rng, claims, accidents, rs, n_unique_target):
    n_pos = int(round(TARGET_POS_RATE * n_unique_target))
    counts = {k: int(round(n_pos * v)) for k, v in SHARE.items()}
    chosen = set()

    def weights(idxs, scen):
        out = []
        for i in idxs:
            r = rs[claims[i]["rs"]]
            wv = RISK_W[scen][r["risk"]]
            wv *= 1.25 if r["integrasi"] == "Manual" else 1.0
            wv *= 1.20 if r["pks"] == "Dalam Perpanjangan" else 1.0
            out.append(wv)
        out = np.array(out)
        return out / out.sum()

    def eligible(scen):
        res = []
        for i, c in enumerate(claims):
            if i in chosen or c["kind"] not in ("primer", "transfer"):
                continue
            dx = DX[c["dx"]]
            if scen == "A4" and not (c["inap"] and c["tindakan"] in ("Tidak Ada", "Penjahitan luka")):
                continue
            if scen == "A2" and not (dx["kat"] in ("Ringan", "Sedang") and c["tindakan"] not in MAJOR_OPS):
                continue
            if scen == "A6" and not (c["kind"] == "primer" and not c["has_kids"]
                                     and accidents[c["acc"]]["n_victims"] == 1):
                continue
            if scen == "A3" and c["tindakan"] in MAJOR_OPS:
                continue
            res.append(i)
        return res

    for scen in ["A4", "A2", "A6", "A3", "A1"]:
        pool = eligible(scen)
        sel = rng.choice(pool, size=counts[scen], replace=False, p=weights(pool, scen))
        for i in sorted(int(x) for x in sel):
            chosen.add(i)
            c = claims[i]
            c["label"], c["atype"] = 1, scen
            dx = DX[c["dx"]]
            r = rs[c["rs"]]
            if scen == "A2":
                if not c["inap"]:
                    c["inap"], c["kelas"], c["los"] = True, sample_kelas(rng, r["kepemilikan"]), int(rng.integers(1, 3))
                c["los"] += int(rng.integers(3, 13))
                if dx["kat"] == "Ringan" and rng.random() < 0.30:
                    c["icu"] = int(rng.integers(1, 4))
                c["variant"] = "LOS+ICU" if c["icu"] > 0 else "LOS"
            elif scen == "A3":
                if rng.random() < 0.20:
                    c["tindakan"], c["variant"] = "Lainnya", "Lainnya+alkes"
                else:
                    c["tindakan"] = pick_mismatch(rng, dx)
                    c["variant"] = "Tindakan mayor tidak sah"
                if not c["inap"]:
                    c["inap"], c["kelas"] = True, sample_kelas(rng, r["kepemilikan"])
                c["los"] = max(c["los"], int(rng.integers(2, 7)))
            elif scen == "A4":
                c["variant"] = "Alkes tanpa operasi"
            elif scen == "A6":
                a = accidents[c["acc"]]
                if rng.random() < 0.40:
                    c["jeda"], c["variant"] = -int(rng.integers(1, 11)), "Masuk RS sebelum laka"
                else:
                    c["jeda"], c["variant"] = int(rng.integers(7, 46)), "Jeda laka-masuk RS panjang"
                if rng.random() < 0.35:
                    a["jenis"] = "Tabrak Lari"
                    if c["peran"] == "Penumpang":
                        c["peran"], c["kend"] = "Pengemudi", "Sepeda Motor"
                if rng.random() < 0.40:
                    a["jam"] = pick(rng, NIGHT_HOURS)
            elif scen == "A1":
                c["variant"] = "Kuat" if rng.random() < 0.60 else "Halus"
            # sinyal lemah bersama
            c["kelengkapan"] = int(np.clip(round(rng.normal(89, 8)), 50, 100))
            if rng.random() < 0.12:
                c["p3k"] = PLAFON_P3K
            if rng.random() < 0.06:
                c["amb"] = int(round(rng.uniform(600_000, 1_000_000), -4))
            if scen in ("A1", "A2", "A4") and r["risk"] == "Tinggi" and rng.random() < 0.35:
                c["jarak"] = round(rng.uniform(20, 70), 1)
            if c["inap"] and c["icu"] >= c["los"]:
                c["los"] = c["icu"] + 1

    # Kasus sulit (hard negative): komplikasi sah -> biaya & LOS tinggi tapi label 0
    normal_inap = [i for i, c in enumerate(claims) if c["label"] == 0 and c["inap"] and c["kind"] != "kontrol"]
    for i in sorted(int(x) for x in rng.choice(normal_inap, size=int(0.04 * len(normal_inap)), replace=False)):
        claims[i]["komplikasi"] = True
        claims[i]["los"] += int(rng.integers(2, 7))
    return counts


def price_all(rng, claims, rs):
    for c in claims:
        dx = DX[c["dx"]]
        tipe = rs[c["rs"]]["tipe"]
        c["estimasi"] = tarif_acuan(dx, c["tindakan"], c["inap"], c["kelas"], tipe, c["kind"] == "kontrol")
        c.update(harga_aktual(c, dx, tipe, rng, rs[c["rs"]]["tarif_mult"]))
        lam = 1 + 0.6 * c["los"] + 2.5 * (c["tindakan"] in MAJOR_OPS) + 1.0 * (c["icu"] > 0)
        c["ntind"] = int(rng.poisson(lam)) + 1
        if c["komplikasi"]:
            c["b_tind"] *= rng.uniform(1.4, 2.2)
            c["b_obat"] *= rng.uniform(1.4, 2.2)
        if c["atype"] == "A1":
            if c["variant"] == "Kuat":
                c["b_tind"] *= rng.uniform(1.8, 4.0)
                c["b_obat"] *= rng.uniform(1.6, 3.0)
                c["b_pen"] *= rng.uniform(1.2, 2.2)
            else:
                c["b_tind"] *= rng.uniform(1.15, 1.5)
                c["b_obat"] *= rng.uniform(1.1, 1.5)
            if rng.random() < 0.50:
                c["ntind"] += int(rng.integers(2, 9))
                c["variant"] += "+unbundling"
            if rng.random() < 0.30 and c["kat"] != "Berat":
                c["kat"] = "Berat"
                c["variant"] += "+upcode kategori"
        elif c["atype"] == "A3" and c["variant"] == "Lainnya+alkes":
            c["b_alkes"] = rng.uniform(2_000_000, 6_000_000)
        elif c["atype"] == "A4":
            c["b_alkes"] += rng.uniform(1_000_000, 8_000_000)
        elif (c["label"] == 0 and c["inap"] and c["tindakan"] == "Tidak Ada" and c["kind"] != "kontrol"
              and rng.random() < 0.03):
            c["b_alkes"] = rng.uniform(500_000, 3_000_000)  # alat bantu sah (collar/brace/bidai khusus)
        for k in ("b_kamar", "b_tind", "b_obat", "b_alkes", "b_pen", "b_admin"):
            c[k] = r100(c[k])
        c["total"] = c["b_kamar"] + c["b_tind"] + c["b_obat"] + c["b_alkes"] + c["b_pen"] + c["b_admin"]


def assign_dates(rng, claims, accidents):
    for c in claims:
        a = accidents[c["acc"]]
        c["laka"] = a["date"]
        if c["kind"] == "primer":
            c["masuk"] = a["date"] + pd.Timedelta(days=c["jeda"])
        elif c["kind"] == "transfer":
            c["masuk"] = claims[c["parent"]]["keluar"]
        else:
            c["masuk"] = claims[c["parent"]]["keluar"] + pd.Timedelta(days=c["gap"])
        c["keluar"] = c["masuk"] + pd.Timedelta(days=c["los"])
        c["gl"] = c["masuk"] + pd.Timedelta(days=c["gl_delay"])
        c["pengajuan"] = c["keluar"] + pd.Timedelta(days=c["peng_delay"])


def make_duplicates(rng, claims, rs, n_dup):
    """A5: salinan klaim normal yang ditagihkan ulang."""
    cut = SNAPSHOT - pd.Timedelta(days=50)
    pool = [i for i, c in enumerate(claims) if c["label"] == 0 and not c["komplikasi"] and c["pengajuan"] <= cut]
    w = np.array([RISK_W["A5"][rs[claims[i]["rs"]]["risk"]] for i in pool])
    src = sorted(int(x) for x in rng.choice(pool, size=n_dup, replace=False, p=w / w.sum()))
    next_v = max(c["victim"] for c in claims) + 1
    dups = []
    for i in src:
        o = claims[i]
        d = dict(o)
        d.update(kind="duplikat", dup_of=i, label=1, atype="A5", has_kids=False, komplikasi=False)
        var = []
        for k in ("b_kamar", "b_tind", "b_obat", "b_alkes", "b_pen", "b_admin"):
            d[k] = r100(o[k] * rng.uniform(0.97, 1.03))
        d["total"] = sum(d[k] for k in ("b_kamar", "b_tind", "b_obat", "b_alkes", "b_pen", "b_admin"))
        if rng.random() < 0.40:  # ditagihkan di RS lain dalam wilayah yang sama
            r0 = rs[o["rs"]]
            others = [x for x in rs if x["wilayah"] == r0["wilayah"] and x["idx"] != r0["idx"]]
            r1 = others[int(rng.integers(0, len(others)))]
            d["rs"] = r1["idx"]
            d["estimasi"] = tarif_acuan(DX[o["dx"]], o["tindakan"], o["inap"], o["kelas"], r1["tipe"],
                                        o["kind"] == "kontrol")
            var.append("RS lain")
        if rng.random() < 0.30:
            sh = pd.Timedelta(days=int(pick(rng, [-1, 1])))
            d["masuk"], d["keluar"] = o["masuk"] + sh, o["keluar"] + sh
            var.append("tanggal digeser")
        if rng.random() < 0.50:
            d["gl_key"] = ("orig", i)
            d["gl"] = o["gl"]
            var.append("GL sama")
        else:
            d["gl_key"] = None
            d["gl"] = d["masuk"] + pd.Timedelta(days=sample_gl_delay(rng, d["inap"]))
        if rng.random() < 0.30:  # identitas diubah: ID korban baru + ejaan nama berbeda
            d["victim"] = next_v
            next_v += 1
            d["name"] = typo_name(rng, o["name"])
            var.append("identitas diubah")
        d["pengajuan"] = o["pengajuan"] + pd.Timedelta(days=int(rng.integers(7, 46)))
        d["kelengkapan"] = int(np.clip(round(rng.normal(89, 8)), 50, 100))
        d["variant"] = ", ".join(var) if var else "salinan identik"
        dups.append(d)
    return dups


# ---------------------------------------------------------------------------
# 6. PASCA-KEPUTUSAN (verifikasi & pembayaran) — kolom BOCOR untuk model pra-bayar
# ---------------------------------------------------------------------------
def post_outcome(rng, df):
    n = len(df)
    lab = df["label"].to_numpy()
    is_a5 = (df["atype"] == "A5").to_numpy()
    d_ver = np.where(lab == 1, 4 + rng.gamma(3, 2.5, n), 1 + rng.gamma(2, 1.8, n)).round().astype(int)
    t_ver = df["pengajuan"] + pd.to_timedelta(d_ver, unit="D")
    u = rng.random(n)
    status = np.where(lab == 0,
                      np.where(u < 0.74, "Dibayar Penuh", np.where(u < 0.97, "Dibayar dengan Koreksi", "Ditolak")),
                      np.where(is_a5,
                               np.where(u < 0.80, "Ditolak", np.where(u < 0.90, "Dibayar dengan Koreksi", "Dibayar Penuh")),
                               np.where(u < 0.60, "Dibayar dengan Koreksi", np.where(u < 0.80, "Ditolak", "Dibayar Penuh"))))
    status = np.where(df["diajukan"].to_numpy() <= 0, "Ditolak", status).astype(object)
    payable = (df["diajukan"] + np.minimum(df["p3k"], PLAFON_P3K) + np.minimum(df["amb"], PLAFON_AMB)).to_numpy()
    cut = np.where(lab == 1, rng.uniform(0.2, 0.7, n), rng.uniform(0.01, 0.10, n))
    paid = np.where(status == "Dibayar Penuh", payable,
                    np.where(status == "Dibayar dengan Koreksi", np.round(payable * (1 - cut), -2), 0)).astype(float)
    t_bayar = t_ver + pd.to_timedelta(rng.integers(1, 11, n), unit="D")
    t_bayar = t_bayar.where(status != "Ditolak")
    # cut-off snapshot
    pending_pay = (t_bayar > SNAPSHOT).to_numpy()
    in_proc = (t_ver > SNAPSHOT).to_numpy()
    status = np.where(pending_pay, "Disetujui - Menunggu Pembayaran", status)
    status = np.where(in_proc, "Dalam Proses Verifikasi", status)
    paid = np.where(pending_pay | in_proc, np.nan, paid)
    t_bayar = t_bayar.where(~(pending_pay | in_proc))
    t_ver = t_ver.where(~in_proc)
    df["verifikasi"], df["bayar"], df["dibayar"], df["status"] = t_ver, t_bayar, paid, status
    return df


# ---------------------------------------------------------------------------
# 7. DATA KOTOR (disisipkan, dicatat di Data_Quality_Issue)
# ---------------------------------------------------------------------------
def inject_dirty(rng, df):
    n = len(df)
    issues = [[] for _ in range(n)]
    log = []

    def mark(mask, text, col, mekanisme, saran):
        idx = np.flatnonzero(mask)
        for i in idx:
            issues[i].append(text)
        log.append(dict(Isu=text, Kolom=col, Jumlah_Baris=len(idx), Persen_Baris=round(100 * len(idx) / n, 2),
                        Mekanisme=mekanisme, Saran_Penanganan=saran))
        return idx

    def rmask(p, base=None):
        m = rng.random(n) < p
        return m if base is None else (m & base)

    # nilai hilang
    m_both = rmask(0.001)
    m_nama = rmask(0.008) | m_both
    idx = mark(m_nama, "Missing:Nama Rumah Sakit", "Nama Rumah Sakit", "MCAR",
               "Isi ulang dari Kode_RS (lookup Ref_Master_RS); bila keduanya kosong -> kategori 'Tidak Diketahui'")
    df.loc[idx, "rs_nama"] = np.nan
    m_kode = rmask(0.003) | m_both
    idx = mark(m_kode, "Missing:Kode_RS", "Kode_RS", "MCAR", "Isi ulang dari Nama Rumah Sakit")
    df.loc[idx, "rs_kode"] = np.nan
    inap = df["inap"].to_numpy()
    idx = mark(rmask(0.015, inap), "Missing:Kelas Kamar", "Kelas Kamar", "MCAR (hanya rawat inap)",
               "Imputasi modus per Kepemilikan_RS di dalam pipeline")
    df.loc[idx, "kelas_out"] = np.nan
    idx = mark(rmask(0.025), "Missing:Pengajuan Ambulance", "Pengajuan Ambulance", "MCAR",
               "Imputasi 0 + indikator missing, atau median")
    df.loc[idx, "amb_out"] = np.nan
    manual = (df["integrasi"] == "Manual").to_numpy()
    m_kel = (manual & (rng.random(n) < 0.04)) | (~manual & (rng.random(n) < 0.015))
    idx = mark(m_kel, "Missing:Kelengkapan_Dokumen_Persen", "Kelengkapan_Dokumen_Persen",
               "MAR (lebih sering di RS Manual)", "Imputasi median + indikator missing")
    df.loc[idx, "kelengkapan_out"] = np.nan
    idx = mark(rmask(0.010), "Missing:Usia_Korban", "Usia_Korban", "MCAR", "Imputasi median")
    df.loc[idx, "age_out"] = np.nan
    tl = (df["jenis"] == "Tabrak Lari").to_numpy()
    m_jar = (tl & (rng.random(n) < 0.08)) | (~tl & (rng.random(n) < 0.025))
    idx = mark(m_jar, "Missing:Jarak_Lokasi_ke_RS_km", "Jarak_Lokasi_ke_RS_km",
               "MAR (lebih sering pada Tabrak Lari)", "Imputasi median + indikator missing (missingness informatif)")
    df.loc[idx, "jarak_out"] = np.nan
    idx = mark(rmask(0.020), "Missing:Skor_Keparahan_ISS", "Skor_Keparahan_ISS", "MCAR",
               "Imputasi median per Kode_ICD10")
    df.loc[idx, "iss_out"] = np.nan
    idx = mark(rmask(0.012), "Missing:Biaya_Penunjang_Diagnostik", "Biaya_Penunjang_Diagnostik", "MCAR",
               "Hitung ulang = Total_Tagihan_RS - komponen lain")
    df.loc[idx, "b_pen_out"] = np.nan
    has_op = (df["tindakan"] != "Tidak Ada").to_numpy()
    idx = mark(rmask(0.04, has_op), "Missing:Deskripsi Tindakan", "Deskripsi Tindakan",
               "MCAR (hanya baris bertindakan)", "Isi 'Tidak tercatat'; fitur utama tetap Tindakan Operasi")
    df.loc[idx, "desk_out"] = np.nan

    # format tidak konsisten
    idx = mark(rmask(0.015), "Format:Jenis_Kelamin", "Jenis_Kelamin", "Entri manual",
               "Normalisasi ke 'Laki-laki'/'Perempuan'")
    variants_l, variants_p = ["L", "LAKI-LAKI", "laki laki", "Pria"], ["P", "PEREMPUAN", "perempuan ", "Wanita"]
    for i in idx:
        df.at[i, "sex_out"] = pick(rng, variants_l if df.at[i, "sex"] == "Laki-laki" else variants_p)
    idx = mark(rmask(0.010, inap & ~df["kelas_out"].isna().to_numpy()), "Format:Kelas Kamar", "Kelas Kamar",
               "Entri manual", "Normalisasi (mis. 'Kelas 3'/'KLS III' -> 'KELAS III')")
    alt = {"KELAS III": ["Kelas 3", "KLS III", "kelas iii"], "KELAS II": ["Kelas 2", "KLS II", "kelas ii"],
           "KELAS I": ["Kelas 1", "KLS I", "kelas i"], "VIP": ["vip", "V.I.P", "Kelas VIP"]}
    for i in idx:
        df.at[i, "kelas_out"] = pick(rng, alt[df.at[i, "kelas"]])
    idx = mark(rmask(0.010, ~df["rs_nama"].isna().to_numpy()), "Format:Nama Rumah Sakit", "Nama Rumah Sakit",
               "Entri manual", "strip() + upper()")
    for i in idx:
        v = df.at[i, "rs_nama"]
        df.at[i, "rs_nama"] = pick(rng, [v.lower(), f" {v}", f"{v}  ", v.replace("RS ", "RS. ")])

    # pencilan / salah entri (BUKAN anomali bisnis; label tetap)
    idx = mark(rmask(0.0015, ~df["age_out"].isna().to_numpy()), "Outlier:Usia_Korban (salah entri)",
               "Usia_Korban", "Salah ketik (999/150)", "Ubah usia >100 menjadi NaN lalu imputasi")
    for i in idx:
        df.at[i, "age_out"] = pick(rng, [999, 150])
    idx = mark(rmask(0.002, inap), "Outlier:LOS negatif (salah entri)", "LOS", "Tanda minus terketik",
               "Hitung ulang LOS = Tanggal_Keluar_RS - Tanggal_Masuk_RS")
    df.loc[idx, "los_out"] = -df.loc[idx, "los"].abs()
    idx = mark(rmask(0.0015), "Outlier:Total_Tagihan_RS x10 (salah entri)", "Total_Tagihan_RS",
               "Kelebihan satu digit nol", "Cek konsistensi dengan jumlah komponen biaya; hitung ulang")
    df.loc[idx, "total_out"] = df.loc[idx, "total"] * 10
    idx = mark(rmask(0.0015), "Outlier:Jarak 999 km (kode isian)", "Jarak_Lokasi_ke_RS_km",
               "Nilai sentinel", "Ubah 999 menjadi NaN lalu imputasi")
    df.loc[idx, "jarak_out"] = 999.0

    # tanggal salah entri
    idx = mark(rmask(0.006), "Tanggal:GL sebelum masuk RS (salah entri)", "Tanggal_Terbit_GL",
               "Salah ketik tanggal/tahun", "Tandai via Flag_GL_Sebelum_Masuk_RS; jangan dianggap anomali bisnis")
    for i in idx:
        if rng.random() < 0.2:
            df.at[i, "gl_out"] = df.at[i, "gl"] - pd.Timedelta(days=365)
        else:
            df.at[i, "gl_out"] = df.at[i, "masuk"] - pd.Timedelta(days=int(rng.integers(1, 31)))
    df["Data_Quality_Issue"] = ["; ".join(x) if x else np.nan for x in issues]
    return df, log


# ---------------------------------------------------------------------------
# 8. FITUR TURUNAN & RIWAYAT
# ---------------------------------------------------------------------------
def history_features(df):
    """Fitur riwayat yang hanya melihat ke belakang (berdasarkan urutan pengajuan)."""
    order = np.lexsort((df["rec_seq"].to_numpy(),))
    n_prev = np.zeros(len(df), dtype=int)
    ov_prev = np.zeros(len(df), dtype=int)
    for _, g in df.iloc[order].groupby("Synthetic_Victim_ID", sort=False):
        idxs = g.index.to_numpy()
        ms, ks = g["masuk"].to_numpy(), g["keluar"].to_numpy()
        for j in range(1, len(idxs)):
            n_prev[idxs[j]] = j
            best = 0
            for k in range(j):
                ov = (min(ks[j], ks[k]) - max(ms[j], ms[k])) / np.timedelta64(1, "D") + 1
                best = max(best, int(ov))
            ov_prev[idxs[j]] = max(best, 0)
    df["Jumlah_Klaim_Korban_Sebelumnya"] = n_prev
    df["Hari_Overlap_Klaim_Sebelumnya"] = ov_prev
    # volume klaim RS 30 hari sebelumnya
    vol = np.zeros(len(df), dtype=int)
    for _, g in df.groupby("rs_kode_true", sort=False):
        t = g["pengajuan"].to_numpy()
        srt = np.sort(t)
        lo = np.searchsorted(srt, t - np.timedelta64(30, "D"), side="left")
        hi = np.searchsorted(srt, t, side="left")
        vol[g.index.to_numpy()] = hi - lo
    df["Jumlah_Klaim_RS_30Hari"] = vol
    return df


def duplicate_groups(df):
    """Aturan bisnis kandidat duplikasi (bisa salah positif):
    (1) ID korban sama dengan periode rawat beririsan, atau
    (2) No LP sama, tanggal masuk sama, jenis kelamin sama, selisih usia <= 1, ID korban berbeda."""
    parent = list(range(len(df)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    linked = set()
    for _, g in df.groupby("Synthetic_Victim_ID", sort=False):
        if len(g) < 2:
            continue
        ix, ms, ks = g.index.to_numpy(), g["masuk"].to_numpy(), g["keluar"].to_numpy()
        for a in range(len(ix)):
            for b in range(a + 1, len(ix)):
                if min(ks[a], ks[b]) >= max(ms[a], ms[b]):
                    union(ix[a], ix[b])
                    linked.update((ix[a], ix[b]))
    for _, g in df.groupby(["No_LP_Fiktif", "masuk", "sex"], sort=False):
        if len(g) < 2:
            continue
        ix, ages, vids = g.index.to_numpy(), g["age"].to_numpy(), g["Synthetic_Victim_ID"].to_numpy()
        for a in range(len(ix)):
            for b in range(a + 1, len(ix)):
                if vids[a] != vids[b] and abs(ages[a] - ages[b]) <= 1:
                    union(ix[a], ix[b])
                    linked.update((ix[a], ix[b]))
    roots = {}
    out = [np.nan] * len(df)
    for i in sorted(linked, key=lambda x: df.at[x, "rec_seq"]):
        r = find(i)
        if r not in roots:
            roots[r] = f"DUP-G-{len(roots) + 1:05d}"
        out[i] = roots[r]
    return out


# ---------------------------------------------------------------------------
# 9. PIPELINE UTAMA
# ---------------------------------------------------------------------------
def build_dataset(seed, n_base):
    rng = np.random.default_rng(seed)
    rs, loket_of_w, polres_of_w = build_masters(rng)
    accidents, claims = generate_base(rng, rs, polres_of_w, n_base)
    n_dup = int(round(TARGET_POS_RATE * SHARE["A5"] * len(claims)))
    counts = plant_anomalies(rng, claims, accidents, rs, len(claims) + n_dup)
    price_all(rng, claims, rs)
    assign_dates(rng, claims, accidents)
    for i, c in enumerate(claims):
        c["gl_key"] = ("orig", i)
    dups = make_duplicates(rng, claims, rs, counts["A5"])
    allc = claims + dups
    for j, d in enumerate(dups):
        if d["gl_key"] is None:
            d["gl_key"] = ("dup", j)

    df = pd.DataFrame(allc)
    df = df[df["pengajuan"] <= SNAPSHOT].reset_index(drop=True)

    # ---- atribut RS, kecelakaan, ID fiktif
    rsdf = pd.DataFrame(rs).set_index("idx")
    df["rs_nama"] = df["rs"].map(rsdf["nama"])
    df["rs_kode"] = df["rs"].map(rsdf["kode"])
    df["rs_kode_true"] = df["rs_kode"]
    for col, src in [("tipe", "tipe"), ("kepemilikan", "kepemilikan"), ("pks", "pks"),
                     ("integrasi", "integrasi"), ("wilayah", "wilayah")]:
        df[col] = df["rs"].map(rsdf[src])
    lok = []
    for _, row in df.iterrows():
        r = rs[row["rs"]]
        lok.append(r["loket"] if rng.random() < 0.9 else pick(rng, loket_of_w[r["wilayah"]]))
    df["loket"] = lok
    accdf = pd.DataFrame(accidents).set_index("idx")
    df["jam"] = df["acc"].map(accdf["jam"])
    df["jenis"] = df["acc"].map(accdf["jenis"])
    df["polres"] = df["acc"].map(accdf["polres"])

    # Nomor LP: urut per polres per tahun menurut tanggal kecelakaan
    acc_used = accdf.loc[sorted(df["acc"].unique())].copy()
    acc_used["tie"] = rng.random(len(acc_used))
    acc_used = acc_used.sort_values(["date", "tie"], kind="mergesort")
    acc_used["yr"] = acc_used["date"].dt.year
    acc_used["seq"] = acc_used.groupby(["polres", "yr"]).cumcount() + 1
    acc_used["lp"] = [f"LP/SIM/{s:05d}/{ROMAN[d.month]}/{d.year}/LANTAS/{p.replace('POLRES SIMULASI ', 'POLRES-SIM-')}"
                      for s, d, p in zip(acc_used["seq"], acc_used["date"], acc_used["polres"])]
    df["No_LP_Fiktif"] = df["acc"].map(acc_used["lp"])

    # Urutkan menurut pengajuan, lalu hitung plafon kumulatif per korban
    df["tie"] = rng.random(len(df))
    df = df.sort_values(["pengajuan", "tie"], kind="mergesort").reset_index(drop=True)
    cum = {}
    sisa_l, diaj_l = [], []
    for v, tot in zip(df["victim"], df["total"]):
        sisa = PLAFON_RAWAT - cum.get(v, 0)
        diaj = int(min(tot, max(sisa, 0)))
        cum[v] = cum.get(v, 0) + diaj
        sisa_l.append(sisa)
        diaj_l.append(diaj)
    df["sisa_plafon"], df["diajukan"] = sisa_l, diaj_l
    # Klaim sah yang plafonnya sudah habis tidak diajukan ke penjamin (ditagihkan ke pihak lain) -> dibuang.
    # Klaim ganda A5 tetap ada (upaya penagihan ulang yang akan ditolak).
    df = df[~((df["sisa_plafon"] <= 0) & (df["atype"] != "A5"))].reset_index(drop=True)

    # Record ID menurut urutan pengajuan
    df["rec_seq"] = np.arange(1, len(df) + 1)
    df["Synthetic_Record_ID"] = [f"SYN-ROW-{i:07d}" for i in df["rec_seq"]]
    # Victim ID menurut tanggal masuk pertama
    first = df.groupby("victim")["masuk"].min().to_frame("m")
    first["tie"] = rng.random(len(first))
    first = first.sort_values(["m", "tie"], kind="mergesort")
    vmap = {v: f"SYN-VIC-{i + 1:07d}" for i, v in enumerate(first.index)}
    df["Synthetic_Victim_ID"] = df["victim"].map(vmap)
    # GL ID menurut tanggal terbit GL
    df["gl_key_s"] = df["gl_key"].astype(str)
    glf = df.groupby("gl_key_s")["gl"].min().to_frame("g")
    glf["tie"] = rng.random(len(glf))
    glf = glf.sort_values(["g", "tie"], kind="mergesort")
    gmap = {k: f"SYN-GL-{i + 1:07d}" for i, k in enumerate(glf.index)}
    df["ID Jaminan"] = df["gl_key_s"].map(gmap)

    df = post_outcome(rng, df)

    # ---- deskripsi tindakan
    df["desk"] = [pick(rng, PROC[t][3]) for t in df["tindakan"]]

    # ---- salinan kolom keluaran (yang akan dikotori)
    df["sex_out"] = df["sex"]
    df["kelas_out"] = np.where(df["inap"], df["kelas"], "TIDAK BERLAKU (RAWAT JALAN)")
    df["amb_out"] = df["amb"].astype(float)
    df["kelengkapan_out"] = df["kelengkapan"].astype(float)
    df["age_out"] = df["age"].astype(float)
    df["jarak_out"] = df["jarak"].astype(float)
    df["iss_out"] = df["iss"].astype(float)
    df["b_pen_out"] = df["b_pen"].astype(float)
    df["desk_out"] = df["desk"].astype(object)
    df["los_out"] = df["los"].astype(int)
    df["total_out"] = df["total"].astype(np.int64)
    df["gl_out"] = df["gl"]
    df["rs_nama"] = df["rs_nama"].astype(object)
    df["rs_kode"] = df["rs_kode"].astype(object)
    df["kelas_out"] = df["kelas_out"].astype(object)
    df["sex_out"] = df["sex_out"].astype(object)

    df, dirty_log = inject_dirty(rng, df)

    # ---- riwayat & duplikasi (dihitung sistem dari data yang tersimpan)
    df = history_features(df)
    df["Potensi_Duplikasi_Group"] = duplicate_groups(df)
    nk = df.groupby("No_LP_Fiktif")["Synthetic_Victim_ID"].nunique()
    df["Jumlah_Korban_dalam_LP"] = df["No_LP_Fiktif"].map(nk)

    # ---- susun kolom akhir
    out = pd.DataFrame(index=df.index)
    out["Synthetic_Record_ID"] = df["Synthetic_Record_ID"]
    out["ID Jaminan"] = df["ID Jaminan"]
    out["Nama Korban"] = df["name"]
    out["LOS"] = df["los_out"]
    out["Jenis Rawatan"] = np.where(df["inap"], "Rawat Inap", "Rawat Jalan")
    out["Nama Rumah Sakit"] = df["rs_nama"]
    out["Diagnosa Cedera"] = [DX[i]["label"] for i in df["dx"]]
    out["Kategori Cedera"] = df["kat"]
    out["Tindakan Operasi"] = df["tindakan"]
    out["Deskripsi Tindakan"] = df["desk_out"]
    out["Kelas Kamar"] = df["kelas_out"]
    out["Nilai Klaim Diajukan"] = df["diajukan"].astype(np.int64)
    out["Pengajuan P3K"] = df["p3k"].astype(np.int64)
    out["Pengajuan Ambulance"] = df["amb_out"]
    out["Nilai Klaim Dibayarkan"] = df["dibayar"]
    out["Wilayah"] = df["wilayah"]
    out["Loket"] = df["loket"]
    out["Synthetic_Victim_ID"] = df["Synthetic_Victim_ID"]
    out["Usia_Korban"] = df["age_out"]
    out["Jenis_Kelamin"] = df["sex_out"]
    out["Tanggal_Kecelakaan"] = df["laka"]
    out["Tanggal_Masuk_RS"] = df["masuk"]
    out["Tanggal_Terbit_GL"] = df["gl_out"]
    out["Tanggal_Keluar_RS"] = df["keluar"]
    out["Tanggal_Pengajuan_Klaim"] = df["pengajuan"]
    out["Tanggal_Verifikasi"] = df["verifikasi"]
    out["Tanggal_Pembayaran"] = df["bayar"]
    out["Hari_GL_dari_Masuk_RS"] = (out["Tanggal_Terbit_GL"] - out["Tanggal_Masuk_RS"]).dt.days
    out["Hari_Pengajuan_setelah_Pulang"] = (out["Tanggal_Pengajuan_Klaim"] - out["Tanggal_Keluar_RS"]).dt.days
    out["Durasi_Verifikasi_Hari"] = (out["Tanggal_Verifikasi"] - out["Tanggal_Pengajuan_Klaim"]).dt.days
    out["Durasi_Pembayaran_Hari"] = (out["Tanggal_Pembayaran"] - out["Tanggal_Verifikasi"]).dt.days
    out["Kode_ICD10"] = [DX[i]["kode"] for i in df["dx"]]
    out["Flag_Operasi"] = (df["tindakan"] != "Tidak Ada").astype(int)
    out["Estimasi_Biaya_Medis"] = df["estimasi"].astype(np.int64)
    total_ajuan = out["Nilai Klaim Diajukan"] + out["Pengajuan P3K"] + df["amb"]
    out["Selisih_Klaim_Diajukan_Dibayar"] = total_ajuan - out["Nilai Klaim Dibayarkan"]
    out["Rasio_Selisih_Klaim"] = (out["Selisih_Klaim_Diajukan_Dibayar"] / total_ajuan.where(total_ajuan > 0)).round(4)
    out["Nilai_Klaim_per_LOS"] = (out["Nilai Klaim Diajukan"] / out["LOS"].clip(lower=1)).round(0)
    out["Kelengkapan_Dokumen_Persen"] = df["kelengkapan_out"]
    out["Flag_Dokumen_Medis_Lengkap"] = np.where(df["kelengkapan_out"].isna(), np.nan,
                                                 (df["kelengkapan_out"] >= 90).astype(float))
    out["Flag_Diagnosis_Tindakan_Tidak_Selaras"] = [int(t not in DX[i]["allowed"])
                                                    for t, i in zip(df["tindakan"], df["dx"])]
    out["Flag_GL_Sebelum_Masuk_RS"] = (out["Tanggal_Terbit_GL"] < out["Tanggal_Masuk_RS"]).astype(int)
    out["Flag_Pengajuan_Tidak_Wajar"] = ((out["Hari_Pengajuan_setelah_Pulang"] < 0) |
                                         (out["Hari_Pengajuan_setelah_Pulang"] > 90)).astype(int)
    out["Potensi_Duplikasi_Group"] = df["Potensi_Duplikasi_Group"]
    out["Flag_Potensi_Duplikasi"] = out["Potensi_Duplikasi_Group"].notna().astype(int)
    out["Anomaly_Reference_Label"] = df["label"].astype(int)
    out["Anomaly_Reference_Type"] = df["atype"].map(lambda a: ATYPE_NAME.get(a, "Normal"))
    out["Synthetic_Data_Flag"] = 1
    out["Data_Quality_Issue"] = df["Data_Quality_Issue"]
    # kolom baru
    out["Kode_RS"] = df["rs_kode"]
    out["Tipe_RS"] = df["tipe"]
    out["Kepemilikan_RS"] = df["kepemilikan"]
    out["Status_PKS_RS"] = df["pks"]
    out["Integrasi_Sistem_RS"] = df["integrasi"]
    out["Kode_Polres_Fiktif"] = df["polres"]
    out["No_LP_Fiktif"] = df["No_LP_Fiktif"]
    out["Jumlah_Korban_dalam_LP"] = df["Jumlah_Korban_dalam_LP"].astype(int)
    out["Jenis_Kecelakaan"] = df["jenis"]
    out["Peran_Korban"] = df["peran"]
    out["Jenis_Kendaraan_Korban"] = df["kend"]
    out["Jam_Kecelakaan"] = df["jam"].astype(int)
    out["Jarak_Lokasi_ke_RS_km"] = df["jarak_out"]
    out["Flag_Rujukan"] = df["rujukan"].astype(int)
    out["Jeda_Laka_ke_Masuk_RS_Hari"] = (out["Tanggal_Masuk_RS"] - out["Tanggal_Kecelakaan"]).dt.days
    out["Skor_Keparahan_ISS"] = df["iss_out"]
    out["Jumlah_Hari_ICU"] = df["icu"].astype(int)
    out["Jumlah_Tindakan_Medis"] = df["ntind"].astype(int)
    out["Biaya_Kamar"] = df["b_kamar"].astype(np.int64)
    out["Biaya_Tindakan_Medis"] = df["b_tind"].astype(np.int64)
    out["Biaya_Obat_BHP"] = df["b_obat"].astype(np.int64)
    out["Biaya_Alkes_Implan"] = df["b_alkes"].astype(np.int64)
    out["Biaya_Penunjang_Diagnostik"] = df["b_pen_out"]
    out["Biaya_Administrasi"] = df["b_admin"].astype(np.int64)
    out["Total_Tagihan_RS"] = df["total_out"].astype(np.int64)
    out["Sisa_Plafon_Sebelum_Klaim"] = df["sisa_plafon"].astype(np.int64)
    out["Nilai_Melebihi_Plafon"] = (out["Total_Tagihan_RS"] - PLAFON_RAWAT).clip(lower=0)
    out["Rasio_Tagihan_thd_Estimasi"] = (out["Total_Tagihan_RS"] / out["Estimasi_Biaya_Medis"]).round(3)
    out["Porsi_Obat_Alkes"] = ((df["b_obat"] + df["b_alkes"]) / out["Total_Tagihan_RS"]).round(4)
    out["Jumlah_Klaim_Korban_Sebelumnya"] = df["Jumlah_Klaim_Korban_Sebelumnya"]
    out["Hari_Overlap_Klaim_Sebelumnya"] = df["Hari_Overlap_Klaim_Sebelumnya"]
    out["Jumlah_Klaim_RS_30Hari"] = df["Jumlah_Klaim_RS_30Hari"]
    out["Status_Klaim"] = df["status"]
    out["Periode_Pengajuan"] = out["Tanggal_Pengajuan_Klaim"].dt.strftime("%Y-%m")
    assert list(out.columns) == ALL_COLS

    # ---- baris duplikat persis (double load ETL) ~1%
    n_unique = len(out)
    dup_idx = np.sort(rng.choice(n_unique, size=int(round(0.01 * n_unique)), replace=False))
    copies = out.iloc[dup_idx].copy()
    tag = "Duplikat:Baris ganda (double load)"
    copies["Data_Quality_Issue"] = [tag if pd.isna(x) else f"{x}; {tag}" for x in copies["Data_Quality_Issue"]]
    out.loc[dup_idx, "Data_Quality_Issue"] = copies["Data_Quality_Issue"].to_numpy()
    out["_ord"] = np.arange(n_unique, dtype=float)
    copies["_ord"] = dup_idx + 0.5
    final = pd.concat([out, copies]).sort_values("_ord", kind="mergesort").drop(columns="_ord").reset_index(drop=True)
    dirty_log.append(dict(Isu=tag, Kolom="(seluruh baris)", Jumlah_Baris=len(dup_idx),
                          Persen_Baris=round(100 * len(dup_idx) / len(final), 2), Mekanisme="Double load ETL",
                          Saran_Penanganan="drop_duplicates() SEBELUM split data agar tidak bocor train-test"))

    meta = dict(rs=rs, counts=counts, n_unique=n_unique, df_internal=df, dirty_log=dirty_log)
    return final, meta


# ---------------------------------------------------------------------------
# 10. DOKUMENTASI (kamus data, kunci jawaban)
# ---------------------------------------------------------------------------
P_ID = "ID / identitas fiktif — bukan fitur"
P_FIT = "Fitur (tersedia saat pengajuan)"
P_TUR = "Fitur turunan (tersedia saat pengajuan)"
P_CTX = "Fitur/konteks & filter dashboard"
P_LEAK = "PASCA-KEPUTUSAN — jangan jadi fitur (bocor)"
P_LAB = "LABEL / kunci jawaban — jangan jadi fitur"
P_META = "Metadata — jangan jadi fitur"

COLUMN_DOCS = {
    "Synthetic_Record_ID": ("Identitas", "ID baris klaim fiktif, urut tanggal pengajuan. Baris duplikat persis memakai ID yang sama.", "Teks", P_ID),
    "ID Jaminan": ("Identitas", "Nomor Guarantee Letter (GL) fiktif. Klaim ganda A5 sebagian memakai nomor GL yang sama.", "Teks", P_ID),
    "Nama Korban": ("Identitas", "Nama fiktif hasil kombinasi acak nama depan-belakang umum; tidak merujuk orang nyata. Klaim ganda A5 'identitas diubah' memakai ejaan berbeda.", "Teks", P_ID),
    "LOS": ("Klinis", "Length of Stay (hari) = Tanggal_Keluar_RS - Tanggal_Masuk_RS. 0 untuk rawat jalan. Ada nilai negatif hasil salah entri.", "Bilangan bulat", P_FIT),
    "Jenis Rawatan": ("Klinis", "Rawat Inap / Rawat Jalan.", "Kategori", P_FIT),
    "Nama Rumah Sakit": ("Rumah sakit", "Nama RS fiktif (RS SIMULASI 01-30). Ada nilai kosong dan format tidak konsisten.", "Kategori", P_CTX),
    "Diagnosa Cedera": ("Klinis", "Nama diagnosis + kode ICD-10 (14 diagnosis cedera lalu lintas).", "Kategori", P_FIT),
    "Kategori Cedera": ("Klinis", "Ringan/Sedang/Berat sesuai pengodean RS. Bisa di-upcode pada A1 (tidak selaras dengan ISS).", "Kategori", P_FIT),
    "Tindakan Operasi": ("Klinis", "Tindakan utama: Tidak Ada, Penjahitan luka, Debridement, Reposisi, ORIF, Kraniotomi, Laparotomi, Lainnya.", "Kategori", P_FIT),
    "Deskripsi Tindakan": ("Klinis", "Uraian singkat tindakan (teks). 'Tidak ada tindakan operatif' bila tanpa tindakan.", "Teks", P_FIT),
    "Kelas Kamar": ("Klinis", "KELAS III/II/I/VIP untuk rawat inap; 'TIDAK BERLAKU (RAWAT JALAN)' untuk rawat jalan. Ada kosong & format tidak baku.", "Kategori", P_FIT),
    "Nilai Klaim Diajukan": ("Finansial", "Biaya perawatan yang diajukan ke penjamin = min(Total_Tagihan_RS, Sisa_Plafon_Sebelum_Klaim). Plafon perawatan Rp20 juta per korban.", "Rupiah", P_FIT),
    "Pengajuan P3K": ("Finansial", "Penggantian biaya P3K yang diajukan (plafon Rp1 juta).", "Rupiah", P_FIT),
    "Pengajuan Ambulance": ("Finansial", "Penggantian biaya ambulans yang diajukan (plafon Rp500 ribu); nilai >500 ribu = melebihi plafon.", "Rupiah", P_FIT),
    "Nilai Klaim Dibayarkan": ("Pasca-keputusan", "Nilai yang dibayar setelah verifikasi. Kosong bila belum diputus/dibayar. Klaim tidak wajar cenderung dikoreksi/ditolak.", "Rupiah", P_LEAK),
    "Wilayah": ("Organisasi", "Wilayah fiktif lokasi RS (WILAYAH SIMULASI A-F).", "Kategori", P_CTX),
    "Loket": ("Organisasi", "Loket fiktif penerima berkas (LOKET SIMULASI 01-18).", "Kategori", P_CTX),
    "Synthetic_Victim_ID": ("Identitas", "ID korban fiktif. Satu korban bisa punya >1 klaim (rujukan, kontrol, atau klaim ganda).", "Teks", P_ID),
    "Usia_Korban": ("Demografi", "Usia korban (tahun). Ada kosong dan salah entri 999/150.", "Numerik", P_FIT),
    "Jenis_Kelamin": ("Demografi", "Laki-laki/Perempuan; ada variasi penulisan (L, P, Pria, Wanita, dst.).", "Kategori", P_FIT),
    "Tanggal_Kecelakaan": ("Waktu", "Tanggal kejadian kecelakaan (2025-01-01 s.d. 2026-10-31).", "Tanggal", P_FIT),
    "Tanggal_Masuk_RS": ("Waktu", "Tanggal masuk RS/IGD.", "Tanggal", P_FIT),
    "Tanggal_Terbit_GL": ("Waktu", "Tanggal terbit Guarantee Letter. Ada salah entri (lebih awal dari masuk RS).", "Tanggal", P_FIT),
    "Tanggal_Keluar_RS": ("Waktu", "Tanggal pulang (rawat jalan = tanggal masuk).", "Tanggal", P_FIT),
    "Tanggal_Pengajuan_Klaim": ("Waktu", "Tanggal berkas klaim diajukan RS. Titik waktu prediksi model.", "Tanggal", P_FIT),
    "Tanggal_Verifikasi": ("Pasca-keputusan", "Tanggal keputusan verifikasi; kosong bila masih diproses per snapshot 2026-11-30.", "Tanggal", P_LEAK),
    "Tanggal_Pembayaran": ("Pasca-keputusan", "Tanggal pembayaran; kosong bila ditolak/belum dibayar (kosong struktural, bukan data kotor).", "Tanggal", P_LEAK),
    "Hari_GL_dari_Masuk_RS": ("Waktu", "Tanggal_Terbit_GL - Tanggal_Masuk_RS (hari).", "Bilangan bulat", P_TUR),
    "Hari_Pengajuan_setelah_Pulang": ("Waktu", "Tanggal_Pengajuan_Klaim - Tanggal_Keluar_RS (hari).", "Bilangan bulat", P_TUR),
    "Durasi_Verifikasi_Hari": ("Pasca-keputusan", "Tanggal_Verifikasi - Tanggal_Pengajuan_Klaim. Klaim bermasalah diverifikasi lebih lama -> bocor.", "Bilangan bulat", P_LEAK),
    "Durasi_Pembayaran_Hari": ("Pasca-keputusan", "Tanggal_Pembayaran - Tanggal_Verifikasi.", "Bilangan bulat", P_LEAK),
    "Kode_ICD10": ("Klinis", "Kode ICD-10 diagnosis cedera.", "Kategori", P_FIT),
    "Flag_Operasi": ("Klinis", "1 bila Tindakan Operasi bukan 'Tidak Ada'.", "Biner", P_TUR),
    "Estimasi_Biaya_Medis": ("Finansial", "Tarif acuan paket dummy (diagnosis x tindakan x kelas x tipe RS), TIDAK diturunkan dari tagihan. Lihat sheet Ref_Diagnosis_Tindakan.", "Rupiah", P_TUR),
    "Selisih_Klaim_Diajukan_Dibayar": ("Pasca-keputusan", "(Diajukan + P3K + Ambulans) - Dibayarkan.", "Rupiah", P_LEAK),
    "Rasio_Selisih_Klaim": ("Pasca-keputusan", "Selisih / total diajukan.", "Rasio", P_LEAK),
    "Nilai_Klaim_per_LOS": ("Finansial", "Nilai Klaim Diajukan / max(LOS, 1).", "Rupiah", P_TUR),
    "Kelengkapan_Dokumen_Persen": ("Dokumen", "Skor kelengkapan berkas (50-100). Sinyal lemah: klaim tidak wajar rata-rata lebih rendah. Kosong lebih sering di RS Manual (MAR).", "Numerik", P_FIT),
    "Flag_Dokumen_Medis_Lengkap": ("Dokumen", "1 bila Kelengkapan_Dokumen_Persen >= 90; kosong bila persentasenya kosong.", "Biner", P_TUR),
    "Flag_Diagnosis_Tindakan_Tidak_Selaras": ("Aturan bisnis", "Dihitung dari tabel kesesuaian diagnosis-tindakan (bukan dari label). Ada salah positif sah (multi-trauma) dan A3 varian 'Lainnya' yang lolos aturan.", "Biner", P_TUR),
    "Flag_GL_Sebelum_Masuk_RS": ("Aturan bisnis", "1 bila tanggal GL < tanggal masuk RS. Pada v2 ini murni salah entri, tidak terkait label.", "Biner", P_TUR),
    "Flag_Pengajuan_Tidak_Wajar": ("Aturan bisnis", "1 bila pengajuan sebelum pulang atau >90 hari setelah pulang.", "Biner", P_TUR),
    "Potensi_Duplikasi_Group": ("Aturan bisnis", "ID grup kandidat duplikasi dari aturan: ID korban sama & periode rawat beririsan, ATAU LP sama + tgl masuk sama + jenis kelamin sama + selisih usia <=1. Rujukan sah juga ikut tertangkap (salah positif).", "Teks", P_TUR),
    "Flag_Potensi_Duplikasi": ("Aturan bisnis", "1 bila Potensi_Duplikasi_Group terisi.", "Biner", P_TUR),
    "Anomaly_Reference_Label": ("Label", "Ground-truth skenario sintetis: 1 = klaim tidak wajar (perlu ditinjau), 0 = normal. Bukan label fraud.", "Biner", P_LAB),
    "Anomaly_Reference_Type": ("Label", "Jenis skenario A1-A6 atau Normal. Hanya untuk analisis kesalahan model.", "Kategori", P_LAB),
    "Synthetic_Data_Flag": ("Metadata", "Selalu 1 = DATA DUMMY.", "Biner", P_META),
    "Data_Quality_Issue": ("Metadata", "Daftar isu data kotor yang disisipkan pada baris tsb. Tidak memuat label.", "Teks", P_META),
    "Kode_RS": ("Rumah sakit", "Kode RS fiktif RS-SIM-01..30; kunci lookup ke Ref_Master_RS.", "Kategori", P_CTX),
    "Tipe_RS": ("Rumah sakit", "Kelas RS A/B/C/D (memengaruhi tarif).", "Kategori", P_FIT),
    "Kepemilikan_RS": ("Rumah sakit", "Pemerintah / Swasta.", "Kategori", P_FIT),
    "Status_PKS_RS": ("Rumah sakit", "Status perjanjian kerja sama fiktif: Aktif / Dalam Perpanjangan (sinyal lemah).", "Kategori", P_FIT),
    "Integrasi_Sistem_RS": ("Rumah sakit", "Terintegrasi / Manual (sinyal lemah; juga memengaruhi missing kelengkapan).", "Kategori", P_FIT),
    "Kode_Polres_Fiktif": ("Kecelakaan", "Polres fiktif penerbit LP (POLRES SIMULASI 01-24).", "Kategori", P_CTX),
    "No_LP_Fiktif": ("Kecelakaan", "Nomor Laporan Polisi fiktif. Satu LP bisa memuat beberapa korban (sah).", "Teks", P_ID),
    "Jumlah_Korban_dalam_LP": ("Kecelakaan", "Jumlah ID korban berbeda pada LP yang sama (A5 identitas-diubah menaikkan angka ini).", "Bilangan bulat", P_TUR),
    "Jenis_Kecelakaan": ("Kecelakaan", "Tabrakan Ganda / Pejalan Kaki Tertabrak / Penumpang Angkutan Umum / Tabrak Lari. Tabrak Lari lebih sering pada A6.", "Kategori", P_FIT),
    "Peran_Korban": ("Kecelakaan", "Pengemudi / Penumpang/Pembonceng / Penumpang / Pejalan Kaki.", "Kategori", P_FIT),
    "Jenis_Kendaraan_Korban": ("Kecelakaan", "Sepeda Motor / Mobil Pribadi / Angkutan Umum / Lainnya / Tidak Ada (Pejalan Kaki).", "Kategori", P_FIT),
    "Jam_Kecelakaan": ("Kecelakaan", "Jam kejadian 0-23. Malam hari (22-04) lebih sering pada A6.", "Bilangan bulat", P_FIT),
    "Jarak_Lokasi_ke_RS_km": ("Kecelakaan", "Jarak lokasi kejadian ke RS (km). Ada nilai sentinel 999 dan kosong (MAR, lebih sering pada Tabrak Lari).", "Numerik", P_FIT),
    "Flag_Rujukan": ("Klinis", "1 bila korban datang/dirujuk dari faskes lain (penjelas sah biaya & LOS tinggi).", "Biner", P_FIT),
    "Jeda_Laka_ke_Masuk_RS_Hari": ("Waktu", "Tanggal_Masuk_RS - Tanggal_Kecelakaan. Negatif = masuk RS sebelum kecelakaan.", "Bilangan bulat", P_TUR),
    "Skor_Keparahan_ISS": ("Klinis", "Injury Severity Score dummy (1-29). Ada kosong.", "Numerik", P_FIT),
    "Jumlah_Hari_ICU": ("Klinis", "Hari rawat ICU (bagian dari LOS).", "Bilangan bulat", P_FIT),
    "Jumlah_Tindakan_Medis": ("Klinis", "Jumlah item tindakan/layanan medis yang ditagihkan (unbundling menaikkan angka ini).", "Bilangan bulat", P_FIT),
    "Biaya_Kamar": ("Komponen biaya", "Biaya kamar + ICU.", "Rupiah", P_FIT),
    "Biaya_Tindakan_Medis": ("Komponen biaya", "Jasa tindakan, operasi, dan visite.", "Rupiah", P_FIT),
    "Biaya_Obat_BHP": ("Komponen biaya", "Obat dan bahan habis pakai.", "Rupiah", P_FIT),
    "Biaya_Alkes_Implan": ("Komponen biaya", "Alat kesehatan dan implan.", "Rupiah", P_FIT),
    "Biaya_Penunjang_Diagnostik": ("Komponen biaya", "Laboratorium & radiologi. Ada kosong (bisa dihitung ulang dari total).", "Rupiah", P_FIT),
    "Biaya_Administrasi": ("Komponen biaya", "Biaya administrasi.", "Rupiah", P_FIT),
    "Total_Tagihan_RS": ("Komponen biaya", "Jumlah seluruh komponen biaya (tagihan penuh RS). Ada salah entri x10.", "Rupiah", P_FIT),
    "Sisa_Plafon_Sebelum_Klaim": ("Finansial", "Rp20 juta dikurangi klaim perawatan korban yang sama yang diajukan lebih dulu.", "Rupiah", P_TUR),
    "Nilai_Melebihi_Plafon": ("Finansial", "max(Total_Tagihan_RS - 20.000.000, 0).", "Rupiah", P_TUR),
    "Rasio_Tagihan_thd_Estimasi": ("Finansial", "Total_Tagihan_RS / Estimasi_Biaya_Medis. Sinyal utama A1/A4.", "Rasio", P_TUR),
    "Porsi_Obat_Alkes": ("Finansial", "(Biaya_Obat_BHP + Biaya_Alkes_Implan) / Total_Tagihan_RS.", "Rasio", P_TUR),
    "Jumlah_Klaim_Korban_Sebelumnya": ("Riwayat", "Jumlah klaim korban (ID sama) yang diajukan lebih dulu. Hanya melihat ke belakang.", "Bilangan bulat", P_TUR),
    "Hari_Overlap_Klaim_Sebelumnya": ("Riwayat", "Hari irisan periode rawat dengan klaim korban yang sama sebelumnya (rujukan sah = 1 hari).", "Bilangan bulat", P_TUR),
    "Jumlah_Klaim_RS_30Hari": ("Riwayat", "Jumlah klaim RS yang sama dalam 30 hari sebelum tanggal pengajuan.", "Bilangan bulat", P_TUR),
    "Status_Klaim": ("Pasca-keputusan", "Dibayar Penuh / Dibayar dengan Koreksi / Ditolak / Disetujui - Menunggu Pembayaran / Dalam Proses Verifikasi.", "Kategori", P_LEAK),
    "Periode_Pengajuan": ("Waktu", "YYYY-MM dari Tanggal_Pengajuan_Klaim (untuk filter dashboard).", "Teks", P_CTX),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def doc_tables(final, meta):
    n = len(final)
    uniq = final.drop_duplicates()
    nu = len(uniq)
    # kamus data
    rows = []
    for i, col in enumerate(ALL_COLS, start=1):
        kel, definisi, tipe, peran = COLUMN_DOCS[col]
        rows.append({"No": i, "Kolom": col, "Status": "Asli v1" if col in ORIGINAL_COLS else "Baru v2",
                     "Kelompok": kel, "Definisi": definisi, "Tipe": tipe, "Peran dalam Pipeline": peran,
                     "Missing (%)": round(100 * final[col].isna().mean(), 2)})
    kamus = pd.DataFrame(rows)

    # kunci jawaban skenario
    lab = uniq[uniq["Anomaly_Reference_Label"] == 1]
    vc = lab["Anomaly_Reference_Type"].value_counts()
    mech = {
        "A1": ("Varian Kuat (60%): biaya tindakan x1,8-4,0, obat x1,6-3,0, penunjang x1,2-2,2. Varian Halus (40%): tindakan x1,15-1,5, obat x1,1-1,5. 50% juga unbundling (+2-8 item tindakan); 30% kategori cedera dinaikkan ke 'Berat' tanpa kenaikan ISS.",
               "Biaya_Tindakan_Medis, Biaya_Obat_BHP, Biaya_Penunjang_Diagnostik, Total_Tagihan_RS, Jumlah_Tindakan_Medis, Kategori Cedera",
               "Rasio_Tagihan_thd_Estimasi tinggi; Jumlah_Tindakan_Medis tinggi relatif LOS; Kategori 'Berat' dengan ISS rendah", "Sedang (varian Halus sulit, tumpang tindih dengan komplikasi sah)"),
        "A2": ("LOS ditambah 3-12 hari pada cedera Ringan/Sedang tanpa tindakan mayor; rawat jalan bisa diubah jadi rawat inap; 30% cedera Ringan diberi 1-3 hari ICU.",
               "LOS, Jenis Rawatan, Jumlah_Hari_ICU, Biaya_Kamar, Biaya_Obat_BHP",
               "LOS jauh di atas LOS harapan diagnosis; ICU pada cedera Ringan; ISS rendah", "Mudah-sedang (lansia & rujukan sah juga LOS panjang)"),
        "A3": ("Tindakan diganti tindakan mayor yang tidak sah untuk diagnosis (mis. ORIF pada concussion); 20% dikodekan 'Lainnya' dengan alkes Rp2-6 juta sehingga lolos aturan.",
               "Tindakan Operasi, Biaya_Alkes_Implan, Jenis Rawatan, LOS",
               "Flag_Diagnosis_Tindakan_Tidak_Selaras; kombinasi Kode_ICD10 x Tindakan Operasi; alkes tinggi pada 'Lainnya'", "Mudah (varian 'Lainnya' sedang)"),
        "A4": ("Biaya alkes/implan Rp1-8 juta ditagihkan pada rawat inap tanpa tindakan operatif.",
               "Biaya_Alkes_Implan, Porsi_Obat_Alkes, Total_Tagihan_RS",
               "Biaya_Alkes_Implan tinggi padahal Flag_Operasi = 0", "Mudah-sedang (3% rawat inap normal tanpa operasi memakai alat bantu sah Rp0,5-3 juta)"),
        "A5": ("Salinan klaim normal ditagihkan ulang 7-45 hari kemudian, nominal +-3%. Variasi: 40% di RS lain satu wilayah, 30% tanggal digeser 1 hari, 50% nomor GL sama, 30% ID korban baru + ejaan nama berubah.",
               "Synthetic_Victim_ID, Nama Korban, ID Jaminan, No_LP_Fiktif, tanggal rawat",
               "Hari_Overlap_Klaim_Sebelumnya > 0; Jumlah_Klaim_Korban_Sebelumnya; Flag_Potensi_Duplikasi; ID Jaminan berulang; Sisa_Plafon_Sebelum_Klaim rendah. Varian identitas-diubah butuh fuzzy matching nama + LP", "Sulit untuk model tabular murni (perlu fitur entity resolution)"),
        "A6": ("40% tanggal masuk RS 1-10 hari SEBELUM kecelakaan; 60% jeda 7-45 hari setelah kecelakaan. Hanya pada LP satu korban. 35% jenis kecelakaan diubah ke 'Tabrak Lari', 40% jam kejadian digeser ke malam (22-04).",
               "Tanggal_Masuk_RS, Jeda_Laka_ke_Masuk_RS_Hari, Jenis_Kecelakaan, Jam_Kecelakaan",
               "Jeda_Laka_ke_Masuk_RS_Hari negatif atau > 7 pada klaim pertama korban; Tabrak Lari; malam hari", "Mudah-sedang (kontrol rawat jalan sah juga berjeda panjang)"),
    }
    sk_rows = []
    for k in ["A1", "A2", "A3", "A4", "A5", "A6"]:
        cnt = int(vc.get(ATYPE_NAME[k], 0))
        m = mech[k]
        sk_rows.append({"Kode": k, "Skenario": ATYPE_NAME[k][3:], "Jumlah Klaim Unik": cnt,
                        "% dari Klaim Unik": round(100 * cnt / nu, 2), "Mekanisme Pembangkitan": m[0],
                        "Kolom Terdampak": m[1], "Sinyal yang Seharusnya Ditemukan Model": m[2],
                        "Tingkat Kesulitan": m[3]})
    sk_rows.append({"Kode": "TOTAL", "Skenario": "Kelas positif (Anomaly_Reference_Label = 1)", "Jumlah Klaim Unik": len(lab),
                    "% dari Klaim Unik": round(100 * len(lab) / nu, 2), "Mekanisme Pembangkitan": "Target 9% kelas positif (rentang tugas 5-15%).",
                    "Kolom Terdampak": "", "Sinyal yang Seharusnya Ditemukan Model": "", "Tingkat Kesulitan": ""})
    skenario = pd.DataFrame(sk_rows)

    sah = pd.DataFrame([
        ("Pola sah", "Kategori Berat -> ISS, LOS, biaya, peluang ICU lebih tinggi", "Bukan anomali; model tidak boleh menganggap semua biaya tinggi sebagai tidak wajar"),
        ("Pola sah", "Tindakan mayor (ORIF, kraniotomi, laparotomi) -> biaya alkes & tindakan tinggi", "Sudah tercermin di Estimasi_Biaya_Medis"),
        ("Pola sah", "Tipe RS A > B > C > D -> tarif lebih tinggi (pengali 1,35/1,15/1,00/0,85)", "Sudah tercermin di Estimasi_Biaya_Medis"),
        ("Pola sah", "Usia >= 60 tahun -> LOS x1,35; pejalan kaki & lansia lebih sering cedera berat", "Penjelas sah LOS panjang"),
        ("Pola sah", "Flag_Rujukan = 1 -> LOS x1,2 dan jarak lebih jauh", "Penjelas sah"),
        ("Pola sah", "Tiap RS punya pengali tarif khas 0,85-1,20 yang TIDAK masuk Estimasi_Biaya_Medis (lihat Ref_Master_RS)", "Rasio_Tagihan_thd_Estimasi normal bervariasi antar-RS; ambang tetap akan banyak salah positif"),
        ("Pola sah", "Plafon perawatan Rp20 juta per korban bersifat kumulatif; klaim sah yang plafonnya sudah habis tidak diajukan", "Sisa_Plafon_Sebelum_Klaim rendah wajar pada kontrol lanjutan"),
        ("Pola sah", "Rujukan antar-RS: klaim RS tipe C/D singkat lalu klaim RS tipe A/B pada hari yang sama", "Hari_Overlap_Klaim_Sebelumnya = 1 dan tertangkap aturan duplikasi (salah positif)"),
        ("Pola sah", "Kontrol rawat jalan lanjutan kasus fraktur 7-30 hari setelah pulang", "Jeda laka-masuk RS panjang tetapi sah (kasus sulit bagi A6)"),
        ("Kasus sulit", "4% rawat inap normal mengalami komplikasi: LOS +2-6 hari, biaya tindakan & obat x1,4-2,2", "Label 0 -> sumber salah positif yang realistis"),
        ("Kasus sulit", "3% rawat inap normal tanpa operasi memakai alat bantu sah (alkes Rp0,5-3 juta)", "Mirip A4 tetapi label 0"),
        ("Kasus sulit", "1,2% rawat inap normal punya tindakan di luar daftar sah (multi-trauma)", "Flag_Diagnosis_Tindakan_Tidak_Selaras = 1 tetapi label 0"),
        ("Sinyal lemah", "Kelengkapan_Dokumen_Persen: normal ~N(93,6), tidak wajar ~N(89,8)", "Pembeda lemah"),
        ("Sinyal lemah", "Integrasi_Sistem_RS = Manual (x1,25) dan Status_PKS_RS = Dalam Perpanjangan (x1,2) menaikkan peluang anomali", "Pembeda lemah"),
        ("Sinyal lemah", "Pengajuan P3K tepat Rp1 juta (~12% klaim tidak wajar vs ~1% normal); ambulans > plafon (~6% vs 0,5%)", "Pembeda lemah"),
        ("Sinyal lemah", "A1/A2/A4 di RS risiko Tinggi: 35% jarak 20-70 km (pasien diarahkan ke RS jauh)", "Pembeda lemah"),
        ("Sinyal level RS", "3 RS profil risiko Tinggi (pengali 4x untuk A1/A2/A4) dan 5 RS Sedang (2x). Lihat sheet Ref_Master_RS", "Dashboard 'RS dengan anomali tertinggi' seharusnya menampilkan RS ini di peringkat atas"),
        ("Fitur kontrol (tanpa sinyal)", "Jenis_Kelamin, Wilayah, Loket, Kode_Polres_Fiktif, Biaya_Administrasi, Jenis_Kendaraan_Korban", "Feature importance seharusnya rendah; bila tinggi, curigai overfitting"),
        ("Musiman (konteks)", "Volume kecelakaan naik ~50% pada H-7 s.d. H+7 Lebaran (31 Mar 2025, 20 Mar 2026), ~30% saat Nataru, ~12% akhir pekan, tren naik 8%", "Tidak terkait label; berguna untuk grafik tren"),
    ], columns=["Jenis Pola", "Pola yang Ditanam", "Implikasi untuk Model"])

    leak = pd.DataFrame([
        ("Anomaly_Reference_Label", "Target/label", "Hanya sebagai y"),
        ("Anomaly_Reference_Type", "Membuka jenis skenario = label", "Hanya untuk analisis kesalahan per skenario"),
        ("Data_Quality_Issue", "Metadata generator", "Pakai hanya untuk audit pembersihan data"),
        ("Nilai Klaim Dibayarkan", "Hasil verifikasi; klaim tidak wajar dikoreksi/ditolak", "Jangan dipakai; model berjalan saat pengajuan"),
        ("Selisih_Klaim_Diajukan_Dibayar, Rasio_Selisih_Klaim", "Turunan nilai dibayar", "Jangan dipakai"),
        ("Status_Klaim", "Hasil verifikasi", "Jangan dipakai; boleh untuk filter dashboard"),
        ("Tanggal_Verifikasi, Tanggal_Pembayaran", "Terjadi setelah keputusan", "Jangan dipakai"),
        ("Durasi_Verifikasi_Hari, Durasi_Pembayaran_Hari", "Klaim bermasalah diverifikasi lebih lama (sengaja ditanam sebagai jebakan)", "Jangan dipakai"),
        ("Synthetic_Record_ID, ID Jaminan, Synthetic_Victim_ID, Nama Korban, No_LP_Fiktif", "Identitas unik", "Jangan dipakai mentah; boleh dipakai untuk membangun fitur riwayat/duplikasi"),
        ("Synthetic_Data_Flag", "Konstan", "Tidak informatif"),
    ], columns=["Kolom", "Alasan Bocor/Tidak Layak", "Perlakuan"])

    # uji kewajaran (statistik deskriptif per skenario)
    u2 = uniq.copy()
    u2["Skenario"] = u2["Anomaly_Reference_Type"].str[:2].where(u2["Anomaly_Reference_Label"] == 1, "Normal")
    g = u2.groupby("Skenario")
    cek = pd.DataFrame({
        "Jumlah": g.size(),
        "Median Rasio_Tagihan_thd_Estimasi": g["Rasio_Tagihan_thd_Estimasi"].median().round(2),
        "Median LOS": g["LOS"].median(),
        "% Flag_Diagnosis_Tindakan_Tidak_Selaras": (100 * g["Flag_Diagnosis_Tindakan_Tidak_Selaras"].mean()).round(1),
        "Median Biaya_Alkes_Implan (Rp)": g["Biaya_Alkes_Implan"].median().round(0),
        "% Hari_Overlap > 0": (100 * g["Hari_Overlap_Klaim_Sebelumnya"].apply(lambda s: (s > 0).mean())).round(1),
        "% Jeda laka-masuk < 0 atau > 6": (100 * (g["Jeda_Laka_ke_Masuk_RS_Hari"].apply(lambda s: ((s < 0) | (s > 6)).mean()))).round(1),
        "Rata-rata Kelengkapan Dokumen": g["Kelengkapan_Dokumen_Persen"].mean().round(1),
        "% Tabrak Lari": (100 * g["Jenis_Kecelakaan"].apply(lambda s: (s == "Tabrak Lari").mean())).round(1),
    }).reset_index()
    order = ["Normal", "A1", "A2", "A3", "A4", "A5", "A6"]
    cek["_o"] = cek["Skenario"].map({k: i for i, k in enumerate(order)})
    cek = cek.sort_values("_o").drop(columns="_o")

    # master RS dengan laju anomali aktual
    rsm = pd.DataFrame(meta["rs"])
    rate = uniq.groupby("Kode_RS")["Anomaly_Reference_Label"].agg(["size", "mean"])
    rsm["Jumlah Klaim"] = rsm["kode"].map(rate["size"]).fillna(0).astype(int)
    rsm["Laju Anomali Aktual (%)"] = (100 * rsm["kode"].map(rate["mean"])).round(1)
    rsm = rsm.rename(columns={"kode": "Kode_RS", "nama": "Nama Rumah Sakit", "wilayah": "Wilayah", "tipe": "Tipe_RS",
                              "kepemilikan": "Kepemilikan_RS", "pks": "Status_PKS_RS", "integrasi": "Integrasi_Sistem_RS",
                              "loket": "Loket Utama", "tarif_mult": "Pengali Tarif Khas RS (tidak masuk estimasi)",
                              "risk": "Profil Risiko Tersembunyi (KUNCI JAWABAN)"})
    rsm = rsm.drop(columns=["idx"])

    dxt = pd.DataFrame([{
        "Kode_ICD10": d["kode"], "Diagnosa": d["nama"], "Kategori Bawaan": d["kat"],
        "ISS (min-modus-maks)": f"{d['iss'][0]}-{d['iss'][1]}-{d['iss'][2]}", "Peluang Rawat Inap": d["p_inap"],
        "LOS Harapan Non-operatif": d["los"][0], "LOS Harapan Operatif": d["los"][1] if d["los"][1] else d["los"][0] + 3,
        "Tindakan Sah": ", ".join(sorted(d["allowed"])), "Biaya Penunjang Dasar (Rp)": d["pen"],
        "Bobot Frekuensi": d["w"]} for d in DX])
    prt = pd.DataFrame([{"Tindakan Operasi": k, "Jasa Tindakan Dasar RS Tipe C (Rp)": v[0],
                         "Alkes Min (Rp)": v[1], "Alkes Maks (Rp)": v[2], "Tindakan Mayor": k in MAJOR_OPS}
                        for k, v in PROC.items()])
    return dict(kamus=kamus, skenario=skenario, sah=sah, leak=leak, cek=cek, rsm=rsm, dxt=dxt, prt=prt,
                n=n, nu=nu, npos=len(lab))


# ---------------------------------------------------------------------------
# 11. PENULISAN XLSX
# ---------------------------------------------------------------------------
def write_xlsx(path, final, meta, docs, seed, n_base, csv_sha):
    import xlsxwriter
    from xlsxwriter.utility import xl_col_to_name

    wb = xlsxwriter.Workbook(str(path), {"nan_inf_to_errors": False, "strings_to_numbers": False,
                                         "default_date_format": "yyyy-mm-dd"})
    F = "Arial"
    hdr = wb.add_format({"bold": True, "font_name": F, "font_size": 10, "bg_color": "#1F3864", "font_color": "#FFFFFF",
                         "text_wrap": True, "valign": "top", "border": 1})
    hdr_new = wb.add_format({"bold": True, "font_name": F, "font_size": 10, "bg_color": "#7F6000", "font_color": "#FFFFFF",
                             "text_wrap": True, "valign": "top", "border": 1})
    hdr_leak = wb.add_format({"bold": True, "font_name": F, "font_size": 10, "bg_color": "#C00000", "font_color": "#FFFFFF",
                              "text_wrap": True, "valign": "top", "border": 1})
    txt = wb.add_format({"font_name": F, "font_size": 10})
    wrap = wb.add_format({"font_name": F, "font_size": 10, "text_wrap": True, "valign": "top"})
    rp = wb.add_format({"font_name": F, "font_size": 10, "num_format": "#,##0"})
    dec = wb.add_format({"font_name": F, "font_size": 10, "num_format": "0.000"})
    pct = wb.add_format({"font_name": F, "font_size": 10, "num_format": "0.0%"})
    dt = wb.add_format({"font_name": F, "font_size": 10, "num_format": "yyyy-mm-dd"})
    title = wb.add_format({"bold": True, "font_name": F, "font_size": 13, "font_color": "#1F3864"})
    sub = wb.add_format({"bold": True, "font_name": F, "font_size": 11, "font_color": "#1F3864"})
    warn = wb.add_format({"bold": True, "font_name": F, "font_size": 10, "font_color": "#C00000"})
    note = wb.add_format({"italic": True, "font_name": F, "font_size": 9, "font_color": "#595959"})

    rupiah_cols = {"Nilai Klaim Diajukan", "Pengajuan P3K", "Pengajuan Ambulance", "Nilai Klaim Dibayarkan",
                   "Estimasi_Biaya_Medis", "Selisih_Klaim_Diajukan_Dibayar", "Nilai_Klaim_per_LOS", "Biaya_Kamar",
                   "Biaya_Tindakan_Medis", "Biaya_Obat_BHP", "Biaya_Alkes_Implan", "Biaya_Penunjang_Diagnostik",
                   "Biaya_Administrasi", "Total_Tagihan_RS", "Sisa_Plafon_Sebelum_Klaim", "Nilai_Melebihi_Plafon"}
    ratio_cols = {"Rasio_Selisih_Klaim", "Rasio_Tagihan_thd_Estimasi", "Porsi_Obat_Alkes"}
    date_cols = [c for c in ALL_COLS if c.startswith("Tanggal_")]
    leak_cols = {c for c, v in COLUMN_DOCS.items() if v[3] in (P_LEAK, P_LAB, P_META)}

    # --- Synthetic_Data
    ws = wb.add_worksheet("Synthetic_Data")
    for j, col in enumerate(ALL_COLS):
        f = hdr_leak if col in leak_cols else (hdr_new if col in NEW_COLS else hdr)
        ws.write(0, j, col, f)
        if col in rupiah_cols:
            ws.set_column(j, j, 14, rp)
        elif col in ratio_cols:
            ws.set_column(j, j, 11, dec)
        elif col in date_cols:
            ws.set_column(j, j, 12, dt)
        elif col in ("Nama Korban", "Diagnosa Cedera", "Data_Quality_Issue", "Anomaly_Reference_Type",
                     "No_LP_Fiktif", "Tindakan Operasi", "Deskripsi Tindakan"):
            ws.set_column(j, j, 28, txt)
        else:
            ws.set_column(j, j, 13, txt)
    ws.set_row(0, 45)
    ws.freeze_panes(1, 1)
    vals = final[ALL_COLS]
    is_date = [c in date_cols for c in ALL_COLS]
    for i, row in enumerate(vals.itertuples(index=False, name=None), start=1):
        for j, v in enumerate(row):
            if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT:
                continue
            if is_date[j]:
                ws.write_datetime(i, j, v.to_pydatetime(), dt)
            elif isinstance(v, (bool, np.bool_)):
                ws.write_number(i, j, int(v))
            elif isinstance(v, (int, np.integer)):
                ws.write_number(i, j, int(v))
            elif isinstance(v, (float, np.floating)):
                ws.write_number(i, j, float(v))
            else:
                ws.write_string(i, j, str(v))
    ws.autofilter(0, 0, len(vals), len(ALL_COLS) - 1)

    def write_table(ws, r0, df, widths=None, fmt_map=None):
        for j, c in enumerate(df.columns):
            ws.write(r0, j, c, hdr)
        for i, row in enumerate(df.itertuples(index=False, name=None), start=r0 + 1):
            for j, v in enumerate(row):
                f = (fmt_map or {}).get(df.columns[j], wrap)
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    continue
                if isinstance(v, (bool, np.bool_)):
                    ws.write_string(i, j, "Ya" if v else "Tidak", f)
                elif isinstance(v, (int, float, np.integer, np.floating)):
                    ws.write_number(i, j, float(v), f if f is not wrap else txt)
                else:
                    ws.write_string(i, j, str(v), f)
        if widths:
            for j, w in enumerate(widths):
                ws.set_column(j, j, w)
        return r0 + len(df) + 2

    # --- Data_Dictionary
    ws = wb.add_worksheet("Data_Dictionary")
    ws.write(0, 0, "KAMUS DATA — IMCADS v2 (DATA DUMMY)", title)
    ws.write(1, 0, "Header merah di sheet Synthetic_Data = kolom yang tidak boleh menjadi fitur model (label, pasca-keputusan, metadata). Header cokelat = kolom baru v2.", note)
    write_table(ws, 3, docs["kamus"], widths=[5, 34, 10, 16, 80, 14, 40, 11])
    ws.freeze_panes(4, 2)

    # --- Kunci_Jawaban
    ws = wb.add_worksheet("Kunci_Jawaban")
    ws.write(0, 0, "KUNCI JAWABAN GENERATOR — pola yang ditanam (untuk Bab 3 laporan & pemeriksaan model)", title)
    ws.write(1, 0, "Gunakan untuk memeriksa apakah model menemukan pola yang ditanam. Jangan dipakai sebagai fitur.", warn)
    r = 3
    ws.write(r, 0, "A. Skenario kelas positif (Anomaly_Reference_Label = 1)", sub)
    r = write_table(ws, r + 1, docs["skenario"], widths=[8, 34, 12, 11, 70, 40, 60, 28])
    ws.write(r, 0, "B. Pola sah, kasus sulit, sinyal lemah, dan fitur kontrol", sub)
    r = write_table(ws, r + 1, docs["sah"])
    ws.write(r, 0, "C. Kolom bocor / tidak layak menjadi fitur", sub)
    r = write_table(ws, r + 1, docs["leak"])
    ws.write(r, 0, "D. Uji kewajaran: statistik per skenario pada klaim unik (bukti sinyal tertanam)", sub)
    r = write_table(ws, r + 1, docs["cek"], fmt_map={"Median Biaya_Alkes_Implan (Rp)": rp})
    ws.write(r, 0, "Statistik D dihitung oleh skrip generator dari data akhir (setelah data kotor disisipkan).", note)

    # --- Data_Kotor
    ws = wb.add_worksheet("Data_Kotor")
    ws.write(0, 0, "LOG DATA KOTOR YANG DISISIPKAN — tangani di dalam pipeline (fit hanya pada data latih)", title)
    dk = pd.DataFrame(meta["dirty_log"])
    write_table(ws, 2, dk, widths=[44, 30, 13, 13, 34, 70])

    # --- Ref_Master_RS
    ws = wb.add_worksheet("Ref_Master_RS")
    ws.write(0, 0, "MASTER RUMAH SAKIT FIKTIF", title)
    ws.write(1, 0, "Kolom 'Profil Risiko Tersembunyi' adalah KUNCI JAWABAN, bukan fitur. Laju anomali aktual dihitung dari klaim unik.", warn)
    write_table(ws, 3, docs["rsm"], widths=[11, 18, 20, 8, 14, 18, 16, 18, 22, 12, 14])

    # --- Ref_Diagnosis_Tindakan
    ws = wb.add_worksheet("Ref_Diagnosis_Tindakan")
    ws.write(0, 0, "TABEL ACUAN DIAGNOSIS, TINDAKAN, DAN TARIF (dummy)", title)
    r = write_table(ws, 2, docs["dxt"], widths=[11, 30, 12, 14, 12, 14, 14, 60, 16, 10],
                    fmt_map={"Biaya Penunjang Dasar (Rp)": rp})
    r = write_table(ws, r, docs["prt"], fmt_map={"Jasa Tindakan Dasar RS Tipe C (Rp)": rp, "Alkes Min (Rp)": rp,
                                                 "Alkes Maks (Rp)": rp})
    ws.write(r, 0, "Tarif kamar per hari (RS tipe C): KELAS III 250.000; KELAS II 400.000; KELAS I 650.000; VIP 1.200.000; ICU 2.500.000. Pengali tipe RS: A 1,35; B 1,15; C 1,00; D 0,85.", note)
    ws.write(r + 1, 0, "Estimasi_Biaya_Medis (rawat inap) = [150rb + penunjang dasar + obat dasar + LOS harapan x (tarif kamar + obat/hari + visite 100rb) + jasa tindakan + rata-rata alkes] x pengali tipe RS.", note)

    # --- Quality_Summary (rumus Excel agar terhitung ulang)
    ws = wb.add_worksheet("Quality_Summary")
    ws.write(0, 0, "RINGKASAN KUALITAS DATA", title)
    ws.write(2, 0, "Metrik", hdr)
    ws.write(2, 1, "Nilai", hdr)
    ws.write(2, 2, "Keterangan", hdr)
    nrow = len(final) + 1
    cl = {c: xl_col_to_name(ALL_COLS.index(c)) for c in ALL_COLS}

    def rng_(c):
        return f"Synthetic_Data!${cl[c]}$2:${cl[c]}${nrow}"

    uniq = final.drop_duplicates()
    rows_q = [
        ("Jumlah baris (termasuk duplikat persis)", f"=COUNTA({rng_('Synthetic_Record_ID')})", len(final), rp, "Rumus"),
        ("Jumlah kolom", len(ALL_COLS), None, rp, "48 asli + 34 baru"),
        ("Jumlah klaim unik (setelah drop duplikat persis)", docs["nu"], None, rp, "Dihitung skrip generator"),
        ("Baris duplikat persis", "=B4-B6", len(final) - docs["nu"], rp, "Rumus"),
        ("Label positif (semua baris)", f"=SUM({rng_('Anomaly_Reference_Label')})", int(final["Anomaly_Reference_Label"].sum()), rp, "Rumus"),
        ("Proporsi positif (semua baris)", "=B8/B4", final["Anomaly_Reference_Label"].mean(), pct, "Rumus"),
        ("Label positif (klaim unik)", docs["npos"], None, rp, "Dihitung skrip generator"),
        ("Proporsi positif (klaim unik)", "=B10/B6", docs["npos"] / docs["nu"], pct, "Rumus; target 9% (rentang tugas 5-15%)"),
        ("Baris dengan isu data kotor", f"=COUNTA({rng_('Data_Quality_Issue')})", int(final["Data_Quality_Issue"].notna().sum()), rp, "Rumus"),
        ("Proporsi baris dengan isu data kotor", "=B12/B4", final["Data_Quality_Issue"].notna().mean(), pct, "Rumus"),
        ("Baris kandidat duplikasi (aturan)", f"=SUM({rng_('Flag_Potensi_Duplikasi')})", int(final["Flag_Potensi_Duplikasi"].sum()), rp, "Rumus"),
        ("Klaim dalam proses / belum dibayar (skor-able)", f'=COUNTIF({rng_("Status_Klaim")},"Dalam Proses Verifikasi")+COUNTIF({rng_("Status_Klaim")},"Disetujui - Menunggu Pembayaran")',
         int(final["Status_Klaim"].isin(["Dalam Proses Verifikasi", "Disetujui - Menunggu Pembayaran"]).sum()), rp, "Rumus; cocok untuk demo skoring klaim baru"),
        ("Jumlah rumah sakit", 30, None, rp, "Master fiktif"),
        ("Random seed", seed, None, txt, "Parameter generator"),
        ("Parameter --n-base", n_base, None, txt, "Parameter generator"),
        ("Tanggal snapshot data", "2026-11-30", None, txt, "Cut-off status verifikasi/pembayaran"),
        ("SHA-256 file CSV", csv_sha, None, txt, "Bukti keterulangan; harus sama bila skrip dijalankan ulang"),
    ]
    for i, (m, v, cached, f, ket) in enumerate(rows_q):
        rr = 3 + i
        ws.write_string(rr, 0, m, txt)
        if isinstance(v, str) and v.startswith("="):
            ws.write_formula(rr, 1, v, f, cached)
        elif isinstance(v, str):
            ws.write_string(rr, 1, v, f)
        else:
            ws.write_number(rr, 1, v, f)
        ws.write_string(rr, 2, ket, txt)
    ws.set_column(0, 0, 48)
    ws.set_column(1, 1, 22)
    ws.set_column(2, 2, 60)

    # --- README_Methodology
    ws = wb.add_worksheet("README_Methodology")
    ws.write(0, 0, "README & METODOLOGI — IMCADS Dataset Dummy Sintetis v2", title)
    ws.write(1, 0, "SELURUH DATA PADA WORKBOOK INI ADALAH DATA DUMMY (FIKTIF).", warn)
    readme = [
        ("Tujuan", "Dataset dummy untuk Projek Akhir Sistem Kecerdasan Buatan, use case UC-04 Deteksi anomali dan potensi kecurangan biaya rawatan (Pilar Pelayanan, Horizon H2)."),
        ("Tugas ML yang didukung", "(1) Deteksi anomali tanpa label: Isolation Forest/Autoencoder, evaluasi precision@k terhadap Anomaly_Reference_Label. (2) Klasifikasi dengan label dummy: Regresi Logistik vs Random Forest/XGBoost, metrik precision, recall, F1, PR-AUC, ROC-AUC."),
        ("Sumber skema", "Nama 48 kolom IMCADS v1 dipertahankan agar kode lama tetap jalan. Seluruh nilai dibangkitkan ulang oleh generate_imcads_dummy.py. Tidak ada nilai, nama, nomor, fasilitas, wilayah, atau baris dari data organisasi yang disalin/diturunkan."),
        ("Reproduksibilitas", f"python generate_imcads_dummy.py --seed {seed} --n-base {n_base} --out output. Seed dan versi pustaka yang sama menghasilkan CSV identik (cek SHA-256 di Quality_Summary/manifest.json)."),
        ("Unit observasi", "Satu baris = satu pengajuan klaim biaya perawatan dari RS untuk satu korban. Satu korban dapat memiliki >1 klaim (rujukan, kontrol, atau klaim ganda). Klaim sah yang plafon korbannya sudah habis tidak dimasukkan; klaim ganda A5 tetap ada walau plafon habis (Nilai Klaim Diajukan = 0 lalu ditolak)."),
        ("Periode", "Kecelakaan 2025-01-01 s.d. 2026-10-31; snapshot status 2026-11-30. Klaim berstatus 'Dalam Proses Verifikasi' dapat dipakai sebagai data skoring di dashboard."),
        ("Parameter publik", "Plafon perawatan Rp20 juta per korban, P3K Rp1 juta, ambulans Rp500 ribu (PMK 15 & 16/PMK.010/2017). Tarif RS, ISS, dan biaya lain adalah asumsi dummy."),
        ("Label", "Anomaly_Reference_Label = ground-truth skenario sintetis (1 = klaim tidak wajar/perlu ditinjau). Bukan label fraud: anomali tidak sama dengan kecurangan. Proporsi positif ~9% pada klaim unik."),
        ("Pola yang ditanam", "Enam skenario A1-A6 + pola sah, kasus sulit, sinyal lemah, dan fitur kontrol. Rincian di sheet Kunci_Jawaban."),
        ("Data kotor", "Nilai hilang (MCAR & MAR), format tidak konsisten, pencilan salah entri, tanggal salah entri, dan ~1% baris duplikat persis. Rincian di sheet Data_Kotor."),
        ("Urutan pipeline yang disarankan", "1) drop_duplicates() baris persis; 2) buang kolom bocor (sheet Kunci_Jawaban bagian C); 3) split stratified 80/20 (random_state tetap); 4) semua imputasi/encoding/scaling di dalam sklearn Pipeline/ColumnTransformer yang di-fit hanya pada data latih; 5) CV stratified 5-fold + tuning sederhana; 6) bandingkan dengan baseline (kelas mayoritas/DummyClassifier; untuk anomali: skor acak atau aturan tunggal)."),
        ("Pencegahan kebocoran", "Jangan pakai kolom pasca-keputusan (header merah). Fitur riwayat (Jumlah_Klaim_Korban_Sebelumnya, Hari_Overlap_Klaim_Sebelumnya, Jumlah_Klaim_RS_30Hari) hanya melihat ke belakang. Jangan hitung target encoding RS di luar fold CV."),
        ("Batasan", "Pola dibangkitkan dari asumsi penyusun, sehingga model yang bagus di sini hanya membuktikan pipeline berfungsi, bukan kinerja pada data nyata. Distribusi biaya, LOS, dan tarif tidak dikalibrasi terhadap data operasional."),
        ("Perubahan dari v1", "(a) Flag aturan kini dihitung dari data teramati, bukan dari label (v1: flag = label 1:1, bocor). (b) Estimasi_Biaya_Medis = tarif acuan independen (v1: diturunkan dari nilai klaim). (c) Urutan tanggal logis (v1: 73% GL terbit setelah pulang; 14% dibayar > diajukan). (d) Nilai klaim mengikuti plafon Rp20 juta. (e) Deskripsi Tindakan tidak lagi 81% kosong struktural. (f) 34 kolom baru: komponen biaya, ISS, ICU, rujukan, LP fiktif, atribut RS, fitur riwayat, status klaim."),
        ("Penanda", "Synthetic_Data_Flag = 1 pada semua baris. Cantumkan label 'DATA DUMMY' pada dashboard dan laporan."),
    ]
    for i, (a, b) in enumerate(readme):
        ws.write_string(3 + i, 0, a, wrap)
        ws.write_string(3 + i, 1, b, wrap)
    ws.write(2, 0, "Aspek", hdr)
    ws.write(2, 1, "Keterangan", hdr)
    ws.set_column(0, 0, 28)
    ws.set_column(1, 1, 120)
    wb.close()


# ---------------------------------------------------------------------------
# 12. MAIN
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Generator data dummy IMCADS v2 (UC-04)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--n-base", type=int, default=DEFAULT_N_BASE, help="perkiraan jumlah klaim normal dasar")
    ap.add_argument("--out", default="output")
    ap.add_argument("--no-xlsx", action="store_true", help="hanya tulis CSV + manifest")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    final, meta = build_dataset(args.seed, args.n_base)

    csv_path = out_dir / "imcads_dummy_v2.csv"
    final.to_csv(csv_path, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    csv_sha = sha256_file(csv_path)
    docs = doc_tables(final, meta)

    manifest = dict(dataset="IMCADS Dataset Dummy Sintetis", version=VERSION, use_case="UC-04", seed=args.seed,
                    n_base=args.n_base, rows=len(final), unique_claims=docs["nu"], columns=len(ALL_COLS),
                    positive_unique=docs["npos"], positive_rate_unique=round(docs["npos"] / docs["nu"], 4),
                    snapshot=str(SNAPSHOT.date()), csv_sha256=csv_sha,
                    python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                    note="DATA DUMMY - seluruh nilai fiktif")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.no_xlsx:
        try:
            write_xlsx(out_dir / "IMCADS_Dataset_Dummy_Sintetis_v2.xlsx", final, meta, docs, args.seed,
                       args.n_base, csv_sha)
        except ImportError:
            print("xlsxwriter tidak terpasang; XLSX dilewati (pip install xlsxwriter).")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
