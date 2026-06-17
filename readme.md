# Prediksi Arus Kas Koperasi Menggunakan Algoritma XGBoost untuk Mendukung Pengambilan Keputusan Keuangan

Aplikasi *Machine Learning* berbasis web ini berfungsi untuk memprediksi arus kas bersih (*net cashflow*) koperasi pada periode berikutnya ($t+1$) dengan menganalisis riwayat transaksi keuangan mingguan menggunakan model **XGBoost Regressor**. Sistem ini dirancang untuk membantu pengurus koperasi dalam mengambil keputusan keuangan strategis seperti pengelolaan dana talangan, penyediaan likuiditas pinjaman anggota, dan perencanaan anggaran mingguan.

Proyek ini dipisah menjadi dua bagian yang berkomunikasi melalui **REST API**:
* **Backend** — server **FastAPI** yang memuat model dan melayani prediksi.
* **Frontend** — dashboard **Streamlit** yang menampilkan hasil dengan grafik interaktif Plotly.

---

## 📁 Struktur Folder

```text
Prediksi-Arus-Kas-Koperasi/
├── Backend/
│   ├── app.py                  # Server REST API (FastAPI)
│   ├── engine.py               # Logika ML: load model, rekayasa fitur, prediksi
│   ├── models/
│   │   ├── model.pkl           # Model XGBoost terlatih (serialized)
│   │   └── features.pkl        # Daftar kolom fitur
│   └── clean_transactions.csv  # Dataset transaksi bersih (default)
├── Frontend/
│   └── app.py                  # Dashboard Streamlit (memanggil API Backend)
├── run.py                      # Peluncur satu-perintah (Backend + Frontend)
├── requirements.txt
├── .gitignore
└── readme.md
```

---

## 🛠️ 1. Prasyarat (Prerequisites)

Sebelum menjalankan proyek ini di komputer lokal Anda, pastikan sistem Anda telah memenuhi prasyarat berikut:

* **Sistem Operasi**: Windows (disarankan), Linux, atau macOS.
* **Python**: Versi **Python 3.10** s/d **Python 3.13** (proyek ini diuji pada Python 3.12–3.13).
* **Pip**: Versi terbaru (manajer paket bawaan Python).
* **Git**: Digunakan untuk cloning repositori.

---

## ⚙️ 2. Cara Instalasi (Installation)

Ikuti langkah-langkah teknis berikut untuk memasang proyek di lingkungan lokal Anda:

### Langkah 1: Kloning Repositori
Buka terminal (PowerShell, Command Prompt, atau Git Bash) dan jalankan perintah:
```bash
git clone <url-repositori-anda>
cd Prediksi-Arus-Kas-Koperasi
```

### Langkah 2: Buat Lingkungan Virtual (Virtual Environment)
Untuk mencegah bentrok antar pustaka, buat lingkungan virtual terisolasi bernama `venv`:
```powershell
# Di Windows (PowerShell)
python -m venv venv

# Di macOS / Linux
python3 -m venv venv
```

### Langkah 3: Aktifkan Lingkungan Virtual
Aktifkan `venv` sebelum menginstal pustaka apa pun:
```powershell
# Di Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Di Windows (Command Prompt)
.\venv\Scripts\activate.bat

# Di macOS / Linux
source venv/bin/activate
```

### Langkah 4: Pasang Semua Dependensi Pustaka
Pasang pustaka yang tercantum pada berkas `requirements.txt`:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 📈 3. Aliran & Pipeline Data

Proyek ini mengikuti arsitektur alur data terstruktur. Tahap *training* (kiri) menghasilkan artefak biner, yang kemudian dilayani oleh arsitektur *Backend–Frontend* saat aplikasi berjalan (kanan):

```text
RAW DATA (JPNKAS & JPNGKAS)
    ↓ (clean_data.py)
CLEANED DATA (clean_transactions.csv)
    ↓ (build_features.py)
FEATURE DATASET & SPLITS (features.csv, train.csv, val.csv, test.csv)
    ↓ (train.py)
SERIALIZED BINARY (model.pkl, features.pkl)
    ↓ (evaluate.py)
EVALUATION METRICS (metrics.json)
    ↓
DISAJIKAN OLEH:  Backend/engine.py  →  Backend/app.py (FastAPI)  →  Frontend/app.py (Streamlit)
```

> Folder ini hanya menyertakan artefak yang dibutuhkan untuk **menjalankan** aplikasi, yaitu `model.pkl`, `features.pkl`, dan `clean_transactions.csv`. Script pipeline pelatihan (`clean_data.py`, `build_features.py`, `train.py`, `evaluate.py`) berada di repositori sumber bila model perlu dilatih ulang.

---

## 🧹 4. Data Cleaning (Pembersihan Data)
Tahap pembersihan data (`clean_data.py`) menghasilkan berkas `clean_transactions.csv` yang menjadi input utama Backend:
* **Pembersihan Kolom**: Kolom-kolom kosong (NaN) dan kolom teknis spreadsheet (`Unnamed`, `Column`) dihapus.
* **Pembersihan Baris TOTAL & String Kosong**: Baris berisi penjumlahan rekapitulasi `TOTAL` dideteksi secara dinamis dan dipotong. Seluruh sel string kosong atau spasi dibersihkan dan diubah menjadi `NaN`.
* **Konversi & Casting**: Data numerik dibersihkan dari format string (koma ribuan, simbol mata uang, teks placeholder) dan di-cast menjadi `float64`.
* **Output**: Jurnal kas penerimaan (`JPNKAS`) dan pengeluaran (`JPNGKAS`) digabungkan secara harian, lalu disimpan ke dalam berkas tunggal **`clean_transactions.csv`** (kolom: `TANGGAL`, `CASH_IN`, `CASH_OUT`, `NET_CASH`, `BULAN`).

---

## ⚙️ 5. Feature Engineering & Split (Rekayasa Fitur & Pembagian Data)
Rekayasa fitur mingguan dilakukan oleh `build_features.py` (saat training) dan direplikasi oleh **`Backend/engine.py`** (saat prediksi). Dataset memiliki fitur-fitur berikut:
* `week`: Periode minggu (format tanggal awal minggu `YYYY-MM-DD`).
* `cash_in`: Total kas masuk mingguan.
* `cash_out`: Total kas keluar mingguan.
* `net_cash`: Selisih kas mingguan (`cash_in - cash_out`).
* `lag_1`: Arus kas bersih minggu lalu ($t-1$).
* `lag_2`: Arus kas bersih 2 minggu lalu ($t-2$).
* `rolling_mean_3`: Rata-rata bergerak dari arus kas bersih 3 periode sebelumnya (lag 1, 2, dan 3).
* `growth_rate`: Tingkat pertumbuhan kas dari $t-2$ ke $t-1$: $(lag\_1 - lag\_2) / (|lag\_2| + 10^{-5})$.
* `target`: Arus kas bersih periode berikutnya $\rightarrow$ $\text{Target}(t) = \text{NetCash}(t+1)$.

*Catatan: Baris data awal yang memiliki nilai kosong akibat lagging (3 minggu pertama) dan baris akhir yang kosong akibat pergeseran target otomatis dibuang.*

**Pemisahan Temporal Otomatis (saat training)**:
Data dipisah secara kronologis dengan rasio **Train (70%)**, **Validation (15%)**, dan **Test (15%)** untuk menghindari kebocoran data (*data leakage*).

---

## 🏋️ 6. Pelatihan & Evaluasi Model
* **Pelatihan Model** (`train.py`): Melakukan komparasi model Baseline, Linear Regression, Random Forest, dan XGBoost menggunakan `TimeSeriesSplit` (n_splits=3) dan `GridSearchCV`. Hyperparameter model XGBoost terbaik disimpan secara serial ke **`Backend/models/model.pkl`** dan list fitur ke **`Backend/models/features.pkl`**.
* **Evaluasi Akhir** (`evaluate.py`): Melakukan pengujian pada Test Set dengan fitur `['lag_1', 'lag_2', 'rolling_mean_3', 'growth_rate']`.
* **Metrik Evaluasi Akhir (Test Set)**:
  * **MAE**: Rp 4,207,752.02
  * **RMSE**: Rp 8,723,658.63
  * **MAPE**: 133.99%
  * **R²**: 0.0601

---

## 🔌 7. Endpoint REST API (Backend)

Backend mengekspos prediksi melalui endpoint berikut. Dokumentasi interaktif otomatis tersedia di `http://localhost:8000/docs`.

| Method | Endpoint           | Fungsi                                                           |
|--------|--------------------|------------------------------------------------------------------|
| `GET`  | `/`                | Cek status server.                                               |
| `GET`  | `/predict`         | Prediksi memakai dataset bawaan + rekomendasi keputusan.         |
| `POST` | `/predict/upload`  | Prediksi dari file `clean_transactions.csv` yang diunggah.       |
| `POST` | `/predict/whatif`  | Simulasi "bagaimana jika" kas minggu ini bernilai berbeda.       |

Contoh respons `/predict`:
```json
{
  "last_week": "2026-05-25",
  "last_net_cash": 400000.0,
  "next_week": "2026-06-01",
  "predicted_net_cash": 290002.31,
  "history": [ { "week": "2025-01-20", "net_cash": 1809100.0 } ]
}
```

---

## 🚀 8. Cara Menjalankan Aplikasi

Pastikan prasyarat dan instalasi (`venv` aktif + `pip install -r requirements.txt`) telah selesai.

### Cara mudah — satu perintah (disarankan)
Dari folder root proyek, cukup jalankan:
```bash
python run.py
```
Script ini otomatis menyalakan **Backend** di `http://localhost:8000` dan **Frontend** di `http://localhost:8501` sekaligus. Tekan `Ctrl+C` sekali untuk menghentikan keduanya.

### Cara manual — dua terminal
Jika ingin melihat log masing-masing proses secara terpisah:
```bash
# Terminal 1 — Backend (API)
cd Backend
uvicorn app:app --reload --port 8000

# Terminal 2 — Frontend (Dashboard)
cd Frontend
streamlit run app.py
```

Setelah aplikasi berjalan, buka peramban ke alamat `http://localhost:8501`.

> ⚠️ Backend harus menyala **lebih dulu**. Frontend akan menampilkan pesan error jika tidak dapat terhubung ke API.

**Fitur Dashboard**:
1. **Pemuatan Otomatis**: Membaca dataset mingguan default melalui API secara otomatis.
2. **Unggah Berkas Baru**: Anda dapat mengunggah berkas `clean_transactions.csv` terbaru; Frontend mengirimnya ke Backend untuk diproses.
3. **Prediksi Arus Kas Bersih**: Model memproyeksikan arus kas bersih minggu depan secara otomatis.
4. **Grafik Interaktif**: Menggambarkan grafik historis dan titik hasil proyeksi minggu depan menggunakan Plotly.
5. **Rekomendasi Keputusan Otomatis**: Berdasarkan hasil prediksi, sistem menentukan status kas (AMAN / WASPADA / DEFISIT) dan menyarankan tindakan operasional yang spesifik.
6. **Simulasi "Bagaimana Jika"**: Pengurus dapat mengubah estimasi kas masuk dan kas keluar minggu ini untuk melihat dampaknya terhadap prediksi minggu depan secara real-time.
