# Dashboard Prediktif UC-04 — Deteksi Anomali dan Potensi Kecurangan Biaya Rawatan

> **DATA DUMMY.** Seluruh data, rumah sakit, wilayah, dan nilai rupiah dalam repositori ini bersifat fiktif dan dibangkitkan oleh skrip `generator/generate_imcads_dummy.py` (seed 20261209). Hasil model hanya membuktikan bahwa pipeline berfungsi, bukan kinerja pada data nyata.

Projek Akhir mata kuliah Sistem Kecerdasan Buatan, Magister Sistem Informasi.
**Use case:** UC-04, Pilar Pelayanan, Horizon H2.
**Pertanyaan bisnis:** klaim biaya perawatan mana yang paling perlu ditinjau verifikator sebelum dibayar?

## Struktur folder

```
.
├── app.py                         # titik masuk dashboard: navigasi atas 3 halaman + filter bersama di sidebar
├── halaman/
│   ├── ringkasan.py               # Ringkasan: KPI, sebaran tingkat risiko, pendorong utama, RS menonjol, tren
│   ├── antrean.py                 # Antrean Verifikasi: daftar prioritas + detail klaim (alasan SHAP, checklist)
│   └── kinerja.py                 # Kinerja Model: baseline, simulasi ambang, kurva PR, penjelasan, keterbatasan
├── dashboard_util.py              # memuat model & data, format Indonesia, tampilan (TIDAK melatih ulang)
├── ikon.py                        # ikon Material Design (SVG) untuk kartu
├── imcads_fitur.py                # pembersihan, rekayasa fitur, transformer kustom (dipakai notebook & dashboard)
├── artefak/                       # keluaran notebook 02
│   ├── model_klasifikasi.joblib   # pipeline Gradient Boosting + ambang + daftar fitur
│   ├── model_isolation_forest.joblib
│   ├── metrik_model.json, perbandingan_model.csv, feature_importance.csv
│   └── skor_klaim_dashboard.csv   # skor & alasan SHAP untuk data uji + klaim baru
├── data/imcads_dummy_v2.csv       # data dummy (16.232 baris × 82 kolom)
├── generator/generate_imcads_dummy.py
├── notebooks/
│   ├── 01_Memuat_Dataset_IMCADS_v2.ipynb
│   └── 02_Pipeline_ML_IMCADS.ipynb
├── requirements.txt
└── .streamlit/config.toml
```

## Menjalankan dashboard dari nol (lokal)

Prasyarat: **Python 3.11, 3.12, 3.13, atau 3.14** (sudah diuji di 3.13 dan 3.14).

```bash
# 1. masuk ke folder proyek
cd imcads-uc04

# 2. buat lingkungan virtual
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

# 3. pasang pustaka (versi dikunci)
pip install -r requirements.txt

# 4. jalankan
streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`. Pemuatan pertama butuh ±10 detik karena data dibersihkan dan diskor oleh model.

> **Penting:** `scikit-learn==1.7.2` wajib sama dengan versi saat model dilatih (notebook 02 memasang versi ini di Colab). Model joblib gagal dimuat oleh versi scikit-learn lain.

### Khusus Windows + VS Code (PowerShell)

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass   # izinkan skrip aktivasi, hanya untuk jendela ini
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```
Jika perintah `python` tidak dikenali tetapi `py --version` berhasil, ganti baris pertama dengan `py -m venv .venv`.

## Menjalankan di Streamlit Community Cloud (opsional, untuk tautan dashboard)

1. Unggah folder ini ke repositori GitHub (publik atau privat).
2. Buka share.streamlit.io, pilih **Create app → Deploy a public app from GitHub**.
3. Isi repositori, branch `main`, dan *Main file path* `app.py`. Di **Advanced settings**, pilih Python 3.12 atau lebih baru.
4. Klik **Deploy**. Tautan `https://<nama-app>.streamlit.app` dapat dicantumkan di laporan.

## Alur reproduksi lengkap

| Langkah | Berkas | Keluaran |
|---|---|---|
| 1. Bangkitkan data dummy | `python generator/generate_imcads_dummy.py --seed 20261209 --out data` | `imcads_dummy_v2.csv`, workbook dokumentasi (kamus data, kunci jawaban, log data kotor), `manifest.json` (SHA-256) |
| 2. Muat & cek data | `notebooks/01_...ipynb` (Google Colab) | Cek keterulangan (SHA-256), profil data |
| 3. Latih & evaluasi model | `notebooks/02_...ipynb` (Google Colab, Runtime → Run all, ±6 menit; sel pertama memasang scikit-learn 1.7.2) | `artefak_imcads.zip` → salin isinya ke folder `artefak/` |
| 4. Dashboard | `streamlit run app.py` | Memuat model dari `artefak/`, tidak melatih ulang |

Bila model dilatih ulang di Colab dengan versi scikit-learn yang berbeda, ubah baris `scikit-learn==` di `requirements.txt` agar sama dengan nilai `versi_sklearn` di model (`joblib.load("artefak/model_klasifikasi.joblib")["versi_sklearn"]`).

## Ringkasan isi dashboard

Navigasi ada di bagian atas; filter wilayah dan periode di panel kiri berlaku untuk halaman Ringkasan dan Antrean.
Setiap klaim diberi **tingkat risiko**: 🔴 Tinggi (skor ≥ ambang model 0,703, dari data latih), 🟠 Sedang (0,30–0,703),
🟢 Rendah (< 0,30). Batas 0,30 adalah konvensi tampilan, bukan hasil penyetelan pada data uji.

**1. Ringkasan** (untuk pimpinan/koordinator)
- Kartu KPI: klaim dinilai, klaim risiko tinggi, nilai klaim risiko tinggi, ketepatan model.
- Kotak "klaim baru menunggu verifikasi" dengan tautan ke antrean.
- Grafik sebaran tingkat risiko, pendorong utama skor (kategori SHAP), RS dengan proporsi risiko tinggi terbesar, tren bulanan.

**2. Antrean Verifikasi** (untuk verifikator)
- Pilih sumber (klaim baru / data uji), saring tingkat risiko, cari ID klaim, RS, atau diagnosis.
- Tabel berurut skor dengan kategori pendorong dan dua alasan teratas dalam bahasa awam; dapat diunduh (CSV).
- Klik satu baris untuk **detail klaim**: posisi skor, data pokok, linimasa (laka → masuk RS → keluar → pengajuan),
  rincian tagihan vs tarif acuan, grafik alasan SHAP khusus klaim itu, dan daftar hal yang perlu dicek verifikator.
- Sakelar **kunci jawaban** (khusus data uji) untuk demonstrasi: label dummy dan hasil model (benar/salah tandai/lolos).
- Unggah CSV berformat IMCADS untuk menilai klaim baru dengan model tersimpan.

**3. Kinerja Model** (untuk penilai teknis), dalam 5 tab
- Ringkasan: Precision, Recall, PR-AUC, Precision@100, CV PR-AUC, tabel baseline, dan penjelasan dalam bahasa sehari-hari.
- Simulasi ambang: geser ambang untuk melihat beban tinjau, precision, recall, dan confusion matrix (ambang resmi tidak berubah).
- Kurva & perbandingan: kurva Precision–Recall dan Precision@k (model berlabel vs Isolation Forest vs acak), hasil CV.
- Penjelasan model: permutation importance dan recall per pola yang ditanam.
- Keterbatasan: catatan data sintetis, jalur ke data nyata, dan sebaran tingkat risiko pada data uji.

## Pustaka pihak ketiga

scikit-learn, pandas, NumPy, SHAP, Streamlit, Plotly, joblib, Matplotlib (notebook). Seluruhnya berlisensi sumber terbuka.

## Catatan integritas

- Tidak ada data asli organisasi yang dipakai, disalin, atau diturunkan. Kolom identitas (nama, nomor GL, nomor LP, kode RS) berisi nilai fiktif.
- Skor model adalah **prioritas pemeriksaan**, bukan vonis kecurangan. Keputusan tetap berada di tangan verifikator.
