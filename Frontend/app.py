"""
app.py (Frontend)
=================
Dashboard Streamlit untuk Prediksi Arus Kas Koperasi.

Frontend ini TIDAK memuat model sendiri. Semua prediksi diminta ke
Backend REST API (FastAPI) melalui HTTP. Pastikan Backend berjalan lebih dulu:

    cd Backend
    uvicorn app:app --reload --port 8000

Lalu jalankan Frontend:
    cd Frontend
    streamlit run app.py
"""

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Prediksi Arus Kas Koperasi",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .header-container {
        background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
        padding: 2.5rem; border-radius: 10px; color: white;
        margin-bottom: 2rem; box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .header-title { font-size: 2.2rem; font-weight: 700; margin-bottom: 0.5rem; }
    .header-subtitle { font-size: 1.1rem; opacity: 0.8; }
    .metric-card {
        background-color: #f8f9fa; border-left: 5px solid #2c5364;
        padding: 1.2rem; border-radius: 5px; box-shadow: 0 2px 5px rgba(0,0,0,0.05);
    }
    .metric-value { font-size: 1.8rem; font-weight: 700; color: #2c5364; margin-top: 0.3rem; }
    .metric-label {
        font-size: 0.9rem; color: #6c757d;
        text-transform: uppercase; letter-spacing: 1px;
    }
    .rec-box {
        border-radius: 5px; padding: 1rem 1.2rem;
        margin-bottom: 1.2rem; background: #fafafa;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper API
# ---------------------------------------------------------------------------
def fetch_prediction_default():
    resp = requests.get(f"{API_BASE_URL}/predict", timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_prediction_upload(file_obj):
    files = {"file": (file_obj.name, file_obj.getvalue(), "text/csv")}
    resp = requests.post(f"{API_BASE_URL}/predict/upload", files=files, timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_prediction_merge(manual_rows: list):
    """Kirim data manual ke backend — digabung dengan dataset default di sana."""
    resp = requests.post(
        f"{API_BASE_URL}/predict/merge",
        json=manual_rows,
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


def fetch_whatif(cash_in: float, cash_out: float):
    resp = requests.post(
        f"{API_BASE_URL}/predict/whatif",
        json={"cash_in": cash_in, "cash_out": cash_out},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="header-container">
    <div class="header-title">Dashboard Prediksi Arus Kas Mingguan Koperasi</div>
    <div class="header-subtitle">Peramalan arus kas bersih minggu depan menggunakan XGBoost Regressor (via REST API).</div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("Konfigurasi & Input")

# --- Mode upload CSV ---
upload_mode = st.sidebar.checkbox(
    "Unggah Dataset Baru (CSV)",
    value=False,
    help="Centang untuk mengunggah berkas clean_transactions.csv terbaru.",
)

# --- Input manual ---
st.sidebar.markdown("---")
st.sidebar.subheader("Input Manual Transaksi")
st.sidebar.caption("Data manual akan digabung dengan dataset default sebelum diprediksi.")

if "manual_rows" not in st.session_state:
    st.session_state["manual_rows"] = []
if "manual_prediction_result" not in st.session_state:
    st.session_state["manual_prediction_result"] = None

with st.sidebar.expander("Tambah data transaksi harian", expanded=False):
    with st.form("manual_input_form", clear_on_submit=True):
        tgl = st.date_input("Tanggal")
        m_in = st.number_input(
            "Kas Masuk (Rp)", min_value=0.0, step=500_000.0, format="%.0f", key="m_in_manual"
        )
        m_out = st.number_input(
            "Kas Keluar (Rp)", min_value=0.0, step=500_000.0, format="%.0f", key="m_out_manual"
        )
        tambah = st.form_submit_button("Tambah baris")
        
        if tambah:
            st.session_state["manual_rows"].append({
                "TANGGAL": str(tgl),
                "CASH_IN": float(m_in),
                "CASH_OUT": float(m_out),
            })
            st.success(f"Ditambahkan: {tgl}")

if st.session_state["manual_rows"]:
    st.sidebar.markdown(f"**{len(st.session_state['manual_rows'])} baris tersimpan**")
    df_preview = pd.DataFrame(st.session_state["manual_rows"])
    st.sidebar.dataframe(df_preview, use_container_width=True, hide_index=True)

    col_pred, col_reset = st.sidebar.columns(2)
    run_manual = col_pred.button("Prediksi ▶", use_container_width=True)
    reset_manual = col_reset.button("Reset", use_container_width=True)

    if reset_manual:
        st.session_state["manual_rows"] = []
        st.session_state["manual_prediction_result"] = None
        st.rerun()
else:
    run_manual = False

st.sidebar.markdown("---")
with st.sidebar.expander("ℹ️ Spesifikasi & Akurasi Model", expanded=True):
    st.markdown("""
    * **Model**: XGBoost Regressor
    * **Skala Waktu**: Mingguan (Weekly)
    * **Target**: Net Cashflow minggu depan ($t+1$)
    * **Akurasi Model (Test Set)**:
      * **MAE**: Rp 4,207,752
      * **RMSE**: Rp 8,723,659
    """)


# ---------------------------------------------------------------------------
# Ambil hasil prediksi
# ---------------------------------------------------------------------------
result = None

try:
    # Hitung prediksi jika tombol "Prediksi ▶" ditekan
    if run_manual and st.session_state["manual_rows"]:
        st.session_state["manual_prediction_result"] = fetch_prediction_merge(st.session_state["manual_rows"])
        st.sidebar.success("Prediksi dari gabungan data default + manual berhasil!")

    # Tentukan data yang disajikan di dashboard
    if st.session_state["manual_prediction_result"] is not None and st.session_state["manual_rows"]:
        result = st.session_state["manual_prediction_result"]
    elif upload_mode:
        st.sidebar.subheader("Unggah clean_transactions.csv")
        uploaded_file = st.sidebar.file_uploader("Pilih file CSV bersih", type="csv")
        if uploaded_file:
            result = fetch_prediction_upload(uploaded_file)
            st.sidebar.success("Prediksi berhasil dihitung dari file unggahan!")
        else:
            st.sidebar.warning("Silakan unggah file clean_transactions.csv untuk memulai.")
    else:
        result = fetch_prediction_default()

except requests.exceptions.ConnectionError:
    st.error(
        f"Tidak dapat terhubung ke Backend API. "
        f"Pastikan server berjalan di {API_BASE_URL} "
        "(`cd Backend` lalu `uvicorn app:app --reload --port 8000`)."
    )
    st.stop()
except requests.exceptions.HTTPError as e:
    detail = e.response.json().get("detail", str(e)) if e.response is not None else str(e)
    st.error(f"Backend mengembalikan error: {detail}")
    st.stop()


# ---------------------------------------------------------------------------
# Tampilkan hasil
# ---------------------------------------------------------------------------
if result is not None:
    last_week     = result["last_week"]
    last_cash_in  = result.get("last_cash_in", 0.0)
    last_cash_out = result.get("last_cash_out", 0.0)
    last_net      = result["last_net_cash"]
    next_week     = result["next_week"]
    predicted     = result["predicted_net_cash"]
    history       = pd.DataFrame(result["history"])
    rec           = result.get("recommendation", {})

    # --- KPI Cards ---
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Minggu Data Terakhir</div>
            <div class="metric-value">{last_week}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        net_col = "#2e7d32" if last_net >= 0 else "#c62828"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Kas Bersih Terakhir</div>
            <div class="metric-value" style="color:{net_col};">Rp {last_net:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        pred_color = rec.get("color", "#2e7d32" if predicted >= 0 else "#c62828")
        st.markdown(f"""
        <div class="metric-card" style="border-left-color:{pred_color};">
            <div class="metric-label">Proyeksi Minggu Depan ({next_week})</div>
            <div class="metric-value" style="color:{pred_color};">Rp {predicted:,.0f}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Tren & Proyeksi Mingguan",
        "Tabel Data Mingguan",
        "Simulasi & Rekomendasi",
        "Kinerja & Akurasi Model",
    ])

    # ---- Tab 1: Chart ----
    with tab1:
        # Hitung saldo kumulatif untuk grafik saldo masa depan
        history_cum = history.copy()
        history_cum["balance"] = history_cum["net_cash"].cumsum()
        
        plot_df = history_cum.tail(15)
        
        chart_type = st.radio(
            "Pilih Jenis Grafik:",
            ["Arus Kas Bersih (Net Cashflow)", "Akumulasi Saldo Kas (Future Balance)"],
            horizontal=True,
            key="chart_type_selector"
        )
        
        fig = go.Figure()
        
        if chart_type == "Arus Kas Bersih (Net Cashflow)":
            st.subheader("Kurva Historis vs Proyeksi Arus Kas Bersih")
            fig.add_trace(go.Scatter(
                x=plot_df["week"], y=plot_df["net_cash"],
                mode="lines+markers", name="Net Cashflow Historis",
                line=dict(color="#2c5364", width=3), marker=dict(size=8),
            ))
            fig.add_trace(go.Scatter(
                x=[plot_df["week"].iloc[-1], next_week],
                y=[plot_df["net_cash"].iloc[-1], predicted],
                mode="lines+markers", name="Proyeksi Minggu Depan (XGBoost)",
                line=dict(color="#e74c3c", width=3, dash="dash"),
                marker=dict(size=8, symbol="x"),
            ))
            fig.update_layout(
                title="Tren Mingguan Arus Kas Bersih Koperasi (Rupiah)",
                xaxis_title="Minggu (Tanggal Mulai)", yaxis_title="Nominal (Rp)",
                legend_title="Kategori", hovermode="x unified",
                margin=dict(l=20, r=20, t=50, b=20), height=500,
            )
        else:
            st.subheader("Kurva Historis vs Proyeksi Akumulasi Saldo Kas")
            last_balance = plot_df["balance"].iloc[-1]
            predicted_balance = last_balance + predicted
            
            fig.add_trace(go.Scatter(
                x=plot_df["week"], y=plot_df["balance"],
                mode="lines+markers", name="Saldo Kas Historis",
                line=dict(color="#1b5e20", width=3), marker=dict(size=8),
            ))
            fig.add_trace(go.Scatter(
                x=[plot_df["week"].iloc[-1], next_week],
                y=[last_balance, predicted_balance],
                mode="lines+markers", name="Proyeksi Saldo Minggu Depan (XGBoost)",
                line=dict(color="#e74c3c", width=3, dash="dash"),
                marker=dict(size=8, symbol="x"),
            ))
            fig.update_layout(
                title="Tren Akumulasi Saldo Kas Koperasi (Rupiah)",
                xaxis_title="Minggu (Tanggal Mulai)", yaxis_title="Saldo Kas (Rp)",
                legend_title="Kategori", hovermode="x unified",
                margin=dict(l=20, r=20, t=50, b=20), height=500,
            )
            
        st.plotly_chart(fig, use_container_width=True)

    # ---- Tab 2: Tabel ----
    with tab2:
        st.subheader("Riwayat Arus Kas Bersih Mingguan")
        display_df = history.copy()
        display_df["net_cash"] = display_df["net_cash"].apply(lambda x: f"Rp {x:,.0f}")
        display_df = display_df.rename(columns={"week": "Minggu", "net_cash": "Net Cashflow"})
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        if st.session_state["manual_rows"]:
            st.markdown("---")
            st.subheader("Data Manual yang Tersimpan")
            df_m = pd.DataFrame(st.session_state["manual_rows"])
            df_m["NET_CASH"] = df_m["CASH_IN"] - df_m["CASH_OUT"]
            df_m["NET_CASH"] = df_m["NET_CASH"].apply(lambda x: f"Rp {x:,.0f}")
            df_m["CASH_IN"]  = df_m["CASH_IN"].apply(lambda x: f"Rp {x:,.0f}")
            df_m["CASH_OUT"] = df_m["CASH_OUT"].apply(lambda x: f"Rp {x:,.0f}")
            st.dataframe(df_m, use_container_width=True, hide_index=True)

    # ---- Tab 3: Simulasi & Rekomendasi ----
    with tab3:
        st.subheader("Rekomendasi Keputusan")
        if rec:
            status_color = rec.get("color", "#333")
            status_label = rec.get("status", "-")

            st.markdown(f"""
            <div class="rec-box" style="border-left: 6px solid {status_color};">
                <strong style="color:{status_color}; font-size:1.1rem;">
                    Status Kas: {status_label}
                </strong><br><br>
                {rec.get("summary", "")}
            </div>
            """, unsafe_allow_html=True)

            st.markdown("**Tindakan yang Disarankan:**")
            for action in rec.get("actions", []):
                st.markdown(f"- {action}")

        st.markdown("---")

        st.subheader('Simulasi "Bagaimana Jika" (What-If)')
        st.caption(
            "Ubah estimasi kas masuk dan kas keluar minggu ini untuk melihat "
            "dampaknya terhadap prediksi minggu depan."
        )

        # Inisialisasi state untuk menyimpan hasil simulasi agar tidak hilang saat rerun
        if "whatif_result" not in st.session_state:
            st.session_state["whatif_result"] = None
        if "whatif_inputs" not in st.session_state:
            st.session_state["whatif_inputs"] = (float(last_cash_in), float(last_cash_out))
        if "last_predicted" not in st.session_state:
            st.session_state["last_predicted"] = predicted

        # Reset jika data utama berubah
        if st.session_state["last_predicted"] != predicted:
            st.session_state["last_predicted"] = predicted
            st.session_state["whatif_result"] = None
            st.session_state["whatif_inputs"] = (float(last_cash_in), float(last_cash_out))

        # Menggunakan st.form agar input tidak memicu re-run dan kalkulasi otomatis setiap kali nilainya berubah
        with st.form("whatif_form"):
            col_in, col_out = st.columns(2)
            with col_in:
                whatif_in = st.number_input(
                    "Estimasi Kas Masuk Minggu Ini (Rp)",
                    min_value=0.0, value=st.session_state["whatif_inputs"][0],
                    step=500_000.0, format="%.0f",
                )
            with col_out:
                whatif_out = st.number_input(
                    "Estimasi Kas Keluar Minggu Ini (Rp)",
                    min_value=0.0, value=st.session_state["whatif_inputs"][1],
                    step=500_000.0, format="%.0f",
                )
            submit_button = st.form_submit_button("Hitung Simulasi", type="primary")

        if submit_button:
            try:
                wi = fetch_whatif(whatif_in, whatif_out)
                st.session_state["whatif_result"] = wi
                st.session_state["whatif_inputs"] = (whatif_in, whatif_out)
            except requests.exceptions.HTTPError as e:
                detail = e.response.json().get("detail", str(e)) if e.response is not None else str(e)
                st.error(f"Error dari Backend: {detail}")
                st.session_state["whatif_result"] = None

        # Tampilkan hasil simulasi jika sudah pernah dihitung
        if st.session_state["whatif_result"] is not None:
            wi = st.session_state["whatif_result"]
            wi_in, wi_out = st.session_state["whatif_inputs"]
            wi_pred = wi["predicted_net_cash"]
            wi_rec  = wi.get("recommendation", {})
            delta   = wi_pred - predicted

            whatif_net_preview = wi_in - wi_out
            net_color = "#2e7d32" if whatif_net_preview >= 0 else "#c62828"
            st.markdown(
                f"**Net Cashflow Skenario:** "
                f"<span style='color:{net_color}; font-weight:700;'>Rp {whatif_net_preview:,.0f}</span>",
                unsafe_allow_html=True,
            )

            st.markdown("#### Hasil Simulasi")
            c1, c2, c3 = st.columns(3)
            c1.metric("Prediksi Awal (Rp)", f"{predicted:,.0f}")
            c2.metric(
                "Prediksi Skenario (Rp)", f"{wi_pred:,.0f}",
                delta=f"{delta:+,.0f}", delta_color="normal",
            )
            c3.metric(
                "Selisih", f"{abs(delta):,.0f}",
                delta="naik" if delta >= 0 else "turun",
                delta_color="normal" if delta >= 0 else "inverse",
            )

            if wi_rec:
                wi_color = wi_rec.get("color", "#333")
                st.markdown(f"""
                <div class="rec-box" style="border-left: 6px solid {wi_color}; margin-top:1rem;">
                    <strong style="color:{wi_color};">
                        Status Skenario: {wi_rec.get("status", "-")}
                    </strong><br><br>
                    {wi_rec.get("summary", "")}
                </div>
                """, unsafe_allow_html=True)
                st.markdown("**Tindakan yang Disarankan:**")
                for action in wi_rec.get("actions", []):
                    st.markdown(f"- {action}")

    # ---- Tab 4: Kinerja & Akurasi Model ----
    with tab4:
        st.subheader("Metrik Kinerja & Akurasi Model (XGBoost)")
        st.markdown(
            "Berikut adalah hasil evaluasi model XGBoost Regressor pada *test set* "
            "(data historis independen yang tidak digunakan saat pelatihan model):"
        )
        
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            label="MAE (Mean Absolute Error)",
            value="Rp 4,207,752",
            help="Rata-rata selisih absolut antara prediksi dan nilai kas aktual."
        )
        m2.metric(
            label="RMSE (Root Mean Squared Error)",
            value="Rp 8,723,659",
            help="Akurasi dengan sensitivitas lebih tinggi terhadap kesalahan besar."
        )
        m3.metric(
            label="MAPE (Mean Abs. Percentage Error)",
            value="133.99%",
            help="Rata-rata persentase kesalahan relatif terhadap nilai aktual."
        )
        m4.metric(
            label="R² Score (Koefisien Determinasi)",
            value="0.0601",
            help="Proporsi varians data target yang dapat dijelaskan oleh fitur model."
        )
        
        st.info(
            "💡 **Interpretasi untuk Pengurus Koperasi:**\n\n"
            "- **Mean Absolute Error (MAE) sebesar Rp 4,2 Juta** mengindikasikan bahwa rata-rata "
            "penyimpangan prediksi model terhadap realisasi arus kas bersih mingguan berkisar +/- Rp 4.207.752.\n"
            "- Nilai RMSE lebih tinggi dibanding MAE menunjukkan adanya beberapa minggu dengan "
            "fluktuasi transaksi ekstrem (anomali kas masuk/keluar besar mendadak) yang menantang bagi model."
        )

else:
    st.info("Aktifkan mode unggah atau gunakan input manual di sidebar untuk memulai.")