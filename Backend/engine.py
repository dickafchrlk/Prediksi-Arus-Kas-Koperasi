"""
engine.py
=========
Mesin Machine Learning untuk Backend Prediksi Arus Kas Koperasi.

Berisi seluruh logika inti (tanpa kode web):
- Memuat model XGBoost terlatih (model.pkl) dan daftar fitur (features.pkl).
- Merekayasa fitur mingguan dari data transaksi bersih (clean_transactions.csv).
- Menghasilkan prediksi arus kas bersih (net cashflow) untuk minggu berikutnya (t+1).

File ini di-import oleh app.py (FastAPI). Tidak ada server di sini.
"""

from pathlib import Path
import pickle

import pandas as pd

# ---------------------------------------------------------------------------
# Definisi path (relatif terhadap folder Backend)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
FEATURES_PATH = BASE_DIR / "models" / "features.pkl"
DEFAULT_DATA_PATH = BASE_DIR / "clean_transactions.csv"

# Cache di level modul agar model hanya dibaca sekali (lebih cepat untuk API).
_MODEL = None
_FEATURE_COLS = None


# ---------------------------------------------------------------------------
# Pemuatan model
# ---------------------------------------------------------------------------
def load_model():
    """Muat model XGBoost dan daftar kolom fitur (di-cache di memori)."""
    global _MODEL, _FEATURE_COLS

    if _MODEL is not None and _FEATURE_COLS is not None:
        return _MODEL, _FEATURE_COLS

    if not MODEL_PATH.exists() or not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan. Pastikan '{MODEL_PATH.name}' dan "
            f"'{FEATURES_PATH.name}' ada di folder Backend/models/."
        )

    with open(MODEL_PATH, "rb") as f:
        _MODEL = pickle.load(f)
    with open(FEATURES_PATH, "rb") as f:
        _FEATURE_COLS = pickle.load(f)

    return _MODEL, _FEATURE_COLS


# ---------------------------------------------------------------------------
# Rekayasa fitur mingguan
# ---------------------------------------------------------------------------
def build_weekly_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    """
    Ubah data transaksi harian bersih menjadi fitur mingguan untuk model.

    Input  : DataFrame dengan kolom minimal TANGGAL, CASH_IN, CASH_OUT.
    Output : DataFrame mingguan dengan kolom week, cash_in, cash_out, net_cash,
             lag_1, lag_2, rolling_mean_3, growth_rate.
    """
    df = clean_df.copy()
    df["TANGGAL"] = pd.to_datetime(df["TANGGAL"])

    # Pastikan kolom kas bertipe numerik (bersihkan format string bila ada).
    for col in ["CASH_IN", "CASH_OUT"]:
        if col in df.columns:
            cleaned = df[col].astype(str).str.replace(r"[^\d\.\-]", "", regex=True)
            df[col] = pd.to_numeric(cleaned, errors="coerce").fillna(0.0)

    # Agregasi per minggu kalender.
    df["week_period"] = df["TANGGAL"].dt.to_period("W")
    weekly = (
        df.groupby("week_period")
        .agg({"CASH_IN": "sum", "CASH_OUT": "sum"})
        .reset_index()
        .rename(columns={"week_period": "week", "CASH_IN": "cash_in", "CASH_OUT": "cash_out"})
    )

    weekly["net_cash"] = weekly["cash_in"] - weekly["cash_out"]
    weekly = weekly.sort_values("week").reset_index(drop=True)

    # Fitur time-series (lag & rolling) - konsisten dengan build_features.py.
    weekly["lag_1"] = weekly["net_cash"].shift(1)
    weekly["lag_2"] = weekly["net_cash"].shift(2)
    weekly["rolling_mean_3"] = weekly["net_cash"].shift(1).rolling(window=3).mean()
    weekly["growth_rate"] = (weekly["lag_1"] - weekly["lag_2"]) / (weekly["lag_2"].abs() + 1e-5)

    # Ubah week ke string tanggal awal minggu (YYYY-MM-DD).
    weekly["week"] = weekly["week"].apply(lambda r: r.start_time.strftime("%Y-%m-%d"))
    return weekly


# ---------------------------------------------------------------------------
# Prediksi minggu berikutnya (t+1)
# ---------------------------------------------------------------------------
def predict_next_week(clean_df: pd.DataFrame) -> dict:
    """
    Hasilkan prediksi net cashflow minggu depan dari data transaksi bersih.

    Mengembalikan dict berisi:
      - last_week          : tanggal awal minggu data terakhir
      - last_net_cash      : net cashflow minggu terakhir
      - next_week          : tanggal awal minggu yang diprediksi
      - predicted_net_cash : hasil prediksi model
      - history            : list {week, net_cash} untuk plotting di Frontend
    """
    model, feature_cols = load_model()
    weekly = build_weekly_features(clean_df)

    # Ambil baris valid terakhir (yang punya lag lengkap).
    valid = weekly.dropna(subset=["lag_1", "lag_2", "rolling_mean_3"])
    if valid.empty:
        raise ValueError("Data tidak cukup untuk membentuk fitur (minimal 4 minggu).")

    latest = valid.iloc[-1]

    # Hitung tanggal minggu berikutnya.
    next_week = pd.to_datetime(latest["week"]) + pd.Timedelta(weeks=1)
    next_week_str = next_week.strftime("%Y-%m-%d")

    # Bangun vektor fitur untuk memprediksi NetCash(t+1).
    pred_vector = pd.DataFrame([{
        "lag_1": latest["net_cash"],
        "lag_2": latest["lag_1"],
        "rolling_mean_3": (latest["net_cash"] + latest["lag_1"] + latest["lag_2"]) / 3.0,
        "growth_rate": (latest["net_cash"] - latest["lag_1"]) / (abs(latest["lag_1"]) + 1e-5),
    }])

    predicted = float(model.predict(pred_vector[feature_cols])[0])

    history = (
        weekly.dropna(subset=["net_cash"])[["week", "net_cash"]]
        .to_dict(orient="records")
    )

    history_values = [r["net_cash"] for r in history]

    return {
        "last_week": str(latest["week"]),
        "last_cash_in": float(latest["cash_in"]),
        "last_cash_out": float(latest["cash_out"]),
        "last_net_cash": float(latest["net_cash"]),
        "next_week": next_week_str,
        "predicted_net_cash": predicted,
        "history": history,
        "recommendation": get_recommendation(predicted, history_values),
    }


# ---------------------------------------------------------------------------
# Simulasi What-If
# ---------------------------------------------------------------------------
def predict_whatif(clean_df: pd.DataFrame, whatif_cash_in: float, whatif_cash_out: float) -> dict:
    """
    Prediksi dengan skenario kas minggu terakhir diubah manual.

    Pengguna memberikan nilai kas_masuk dan kas_keluar hipotetis untuk
    minggu terakhir. Engine menghitung ulang net_cash dan semua fitur
    turunannya, lalu memprediksi minggu berikutnya.

    Mengembalikan dict yang sama dengan predict_next_week, ditambah:
      - whatif_cash_in   : nilai kas masuk skenario
      - whatif_cash_out  : nilai kas keluar skenario
      - whatif_net_cash  : net cashflow skenario (cash_in - cash_out)
    """
    model, feature_cols = load_model()
    weekly = build_weekly_features(clean_df)

    valid = weekly.dropna(subset=["lag_1", "lag_2", "rolling_mean_3"])
    if valid.empty:
        raise ValueError("Data tidak cukup untuk membentuk fitur (minimal 4 minggu).")

    latest = valid.iloc[-1]
    whatif_net = whatif_cash_in - whatif_cash_out

    # Hitung ulang fitur berdasarkan net_cash skenario (menggantikan latest["net_cash"]).
    # lag_1 skenario = whatif_net, lag_2 = net_cash minggu sebelumnya (tidak berubah).
    pred_vector = pd.DataFrame([{
        "lag_1": whatif_net,
        "lag_2": latest["net_cash"],
        "rolling_mean_3": (whatif_net + latest["net_cash"] + latest["lag_1"]) / 3.0,
        "growth_rate": (whatif_net - latest["net_cash"]) / (abs(latest["net_cash"]) + 1e-5),
    }])

    next_week = pd.to_datetime(latest["week"]) + pd.Timedelta(weeks=1)
    predicted = float(model.predict(pred_vector[feature_cols])[0])

    return {
        "last_week": str(latest["week"]),
        "whatif_cash_in": whatif_cash_in,
        "whatif_cash_out": whatif_cash_out,
        "whatif_net_cash": whatif_net,
        "next_week": next_week.strftime("%Y-%m-%d"),
        "predicted_net_cash": predicted,
    }


# ---------------------------------------------------------------------------
# Rekomendasi keputusan
# ---------------------------------------------------------------------------
def get_recommendation(predicted_net_cash: float, history_values: list) -> dict:
    """
    Hasilkan rekomendasi keputusan berdasarkan prediksi dan konteks historis.

    Threshold ditentukan secara adaptif dari median & standar deviasi historis
    agar relevan dengan skala keuangan koperasi yang bersangkutan.

    Mengembalikan dict berisi:
      - status  : "AMAN", "WASPADA", atau "DEFISIT"
      - color   : warna indikator (#hex) untuk UI
      - summary : kalimat ringkas kondisi kas
      - actions : list rekomendasi tindakan spesifik
    """
    import statistics

    if len(history_values) >= 2:
        median_cash = statistics.median(history_values)
        stdev_cash = statistics.stdev(history_values)
        threshold_waspada = median_cash - 0.5 * stdev_cash
    else:
        threshold_waspada = 0.0

    if predicted_net_cash < 0:
        return {
            "status": "DEFISIT",
            "color": "#c62828",
            "summary": (
                f"Kas diprediksi DEFISIT sebesar Rp {abs(predicted_net_cash):,.0f}. "
                "Koperasi perlu mengambil tindakan segera untuk menutup kekurangan likuiditas."
            ),
            "actions": [
                "Tunda sementara pencairan pinjaman baru hingga kas pulih.",
                "Percepat penagihan angsuran atau simpanan sukarela anggota.",
                "Pertimbangkan penggunaan dana talangan (bridging fund) dari cadangan.",
                "Lakukan rapat darurat pengurus untuk evaluasi arus kas mingguan.",
            ],
        }
    elif predicted_net_cash < threshold_waspada:
        return {
            "status": "WASPADA",
            "color": "#e65100",
            "summary": (
                f"Kas diprediksi positif namun tipis (Rp {predicted_net_cash:,.0f}), "
                "di bawah rata-rata historis. Perlu kehati-hatian dalam pengeluaran minggu ini."
            ),
            "actions": [
                "Prioritaskan pengeluaran operasional wajib; tunda yang bersifat opsional.",
                "Pantau realisasi kas masuk harian lebih ketat dari biasanya.",
                "Siapkan opsi dana cadangan jika realisasi lebih rendah dari prediksi.",
                "Informasikan pengurus tentang kondisi kas sebelum menyetujui pengeluaran besar.",
            ],
        }
    else:
        return {
            "status": "AMAN",
            "color": "#2e7d32",
            "summary": (
                f"Kas diprediksi SURPLUS sebesar Rp {predicted_net_cash:,.0f}. "
                "Kondisi keuangan koperasi dalam keadaan sehat untuk minggu depan."
            ),
            "actions": [
                "Manfaatkan surplus untuk memperkuat cadangan likuiditas jangka pendek.",
                "Pertimbangkan pencairan pinjaman anggota yang tertunda.",
                "Evaluasi peluang penempatan dana idle ke instrumen simpanan berbunga.",
                "Gunakan momentum ini untuk merencanakan program keuangan bulan berikutnya.",
            ],
        }


def load_default_data() -> pd.DataFrame:
    """Muat dataset transaksi bersih bawaan."""
    if not DEFAULT_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset default tidak ditemukan: {DEFAULT_DATA_PATH}")
    return pd.read_csv(DEFAULT_DATA_PATH)
