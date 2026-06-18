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

import requests
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# URL Backend API. Ubah bila Backend berjalan di host/port berbeda.
API_BASE_URL = "http://localhost:8000"

# ---------------------------------------------------------------------------
# Konfigurasi halaman
# ---------------------------------------------------------------------------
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
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Pemanggilan API Backend
# ---------------------------------------------------------------------------
def fetch_prediction_default():
    """Minta prediksi dari dataset default Backend (GET /predict)."""
    resp = requests.get(f"{API_BASE_URL}/predict", timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_prediction_upload(uploaded_file):
    """Kirim file CSV ke Backend untuk diprediksi (POST /predict/upload)."""
    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "text/csv")}
    resp = requests.post(f"{API_BASE_URL}/predict/upload", files=files, timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_whatif(cash_in: float, cash_out: float):
    """Kirim skenario what-if ke Backend (POST /predict/whatif)."""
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

upload_mode = st.sidebar.checkbox(
    "Unggah Dataset Baru (CSV)",
    value=False,
    help="Centang untuk mengunggah berkas clean_transactions.csv terbaru.",
)

st.sidebar.markdown("---")
with st.sidebar.expander("ℹ️ Spesifikasi Model", expanded=True):
    st.markdown("""
    * **Model**: XGBoost Regressor
    * **Skala Waktu**: Mingguan (Weekly)
    * **Target**: Net Cashflow minggu depan (t+1)
    """)

# ---------------------------------------------------------------------------
# Ambil hasil prediksi dari Backend
# ---------------------------------------------------------------------------
result = None
try:
    if upload_mode:
        st.sidebar.subheader("Unggah clean_transactions.csv")
        uploaded_file = st.sidebar.file_uploader("Pilih file CSV bersih", type="csv")
        if uploaded_file:
            result = fetch_prediction_upload(uploaded_file)
            st.sidebar.success("✅ Prediksi berhasil dihitung dari file unggahan!")
        else:
            st.sidebar.warning("Silakan unggah file clean_transactions.csv untuk memulai.")
    else:
        result = fetch_prediction_default()
except requests.exceptions.ConnectionError:
    st.error(
        "❌ Tidak dapat terhubung ke Backend API. "
        f"Pastikan server berjalan di {API_BASE_URL} "
        "(`cd Backend` lalu `uvicorn app:app --reload --port 8000`)."
    )
    st.stop()
except requests.exceptions.HTTPError as e:
    detail = e.response.json().get("detail", str(e)) if e.response is not None else str(e)
    st.error(f"❌ Backend mengembalikan error: {detail}")
    st.stop()

# ---------------------------------------------------------------------------
# Tampilkan hasil
# ---------------------------------------------------------------------------
if result is not None:
    last_week = result["last_week"]
    last_cash_in = result.get("last_cash_in", 0.0)
    last_cash_out = result.get("last_cash_out", 0.0)
    last_net = result["last_net_cash"]
    next_week = result["next_week"]
    predicted = result["predicted_net_cash"]
    history = pd.DataFrame(result["history"])
    rec = result.get("recommendation", {})

    # --- KPI Cards ---
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">📅 Minggu Data Terakhir</div>
            <div class="metric-value">{last_week}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">📥 Kas Bersih Terakhir</div>
            <div class="metric-value" style="color: {'#2e7d32' if last_net >= 0 else '#c62828'}">
                Rp {last_net:,.2f}
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        pred_color = rec.get("color", "#2e7d32" if predicted >= 0 else "#c62828")
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: {pred_color};">
            <div class="metric-label">🔮 Proyeksi Minggu Depan ({next_week})</div>
            <div class="metric-value" style="color: {pred_color};">
                Rp {predicted:,.2f}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    tab1, tab2, tab3 = st.tabs([
        "📊 Tren & Proyeksi Mingguan",
        "📋 Tabel Data Mingguan",
        "🧪 Simulasi & Rekomendasi",
    ])

    with tab1:
        st.subheader("Kurva Historis vs Proyeksi Arus Kas Bersih")
        plot_df = history.tail(15)

        fig = go.Figure()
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
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Riwayat Arus Kas Bersih Mingguan")
        display_df = history.copy()
        display_df["net_cash"] = display_df["net_cash"].apply(lambda x: f"Rp {x:,.2f}")
        display_df = display_df.rename(columns={"week": "Minggu", "net_cash": "Net Cashflow"})
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Rekomendasi Keputusan Berdasarkan Prediksi")

        # --- Rekomendasi dari prediksi utama ---
        if rec:
            status_color = rec.get("color", "#333")
            st.markdown(f"""
            <div style="border-left: 6px solid {status_color}; padding: 1rem 1.2rem;
                        background: #fafafa; border-radius: 5px; margin-bottom: 1.2rem;">
                <strong style="color: {status_color}; font-size: 1.1rem;">
                    Status Kas: {rec.get('status', '-')}
                </strong><br><br>
                {rec.get('summary', '')}
            </div>
            """, unsafe_allow_html=True)
            st.markdown("**Tindakan yang Disarankan:**")
            for action in rec.get("actions", []):
                st.markdown(f"- {action}")

        st.markdown("---")

        # --- Simulasi What-If ---
        st.subheader("Simulasi \"Bagaimana Jika\" (What-If)")
        st.caption(
            "Ubah estimasi kas masuk dan kas keluar minggu ini untuk melihat "
            "dampaknya terhadap prediksi minggu depan."
        )

        with st.form("what_if_form"):
            col_in, col_out = st.columns(2)
            with col_in:
                whatif_in = st.number_input(
                    "Estimasi Kas Masuk Minggu Ini (Rp)",
                    min_value=0.0,
                    value=float(last_cash_in),
                    step=500_000.0,
                    format="%.0f",
                )
            with col_out:
                whatif_out = st.number_input(
                    "Estimasi Kas Keluar Minggu Ini (Rp)",
                    min_value=0.0,
                    value=float(last_cash_out),
                    step=500_000.0,
                    format="%.0f",
                )
            
            submit_button = st.form_submit_button("Hitung Simulasi", type="primary")

        if submit_button:
            try:
                # Hitung net cashflow skenario hanya saat tombol ditekan
                whatif_net_preview = whatif_in - whatif_out
                net_color = "#2e7d32" if whatif_net_preview >= 0 else "#c62828"
                st.markdown(
                    f"**Net Cashflow Skenario:** "
                    f"<span style='color:{net_color}; font-weight:700;'>Rp {whatif_net_preview:,.0f}</span>",
                    unsafe_allow_html=True,
                )

                wi = fetch_whatif(whatif_in, whatif_out)
                wi_pred = wi["predicted_net_cash"]
                wi_rec = wi.get("recommendation", {})
                delta = wi_pred - predicted

                st.markdown("#### Hasil Simulasi")
                c1, c2, c3 = st.columns(3)
                c1.metric("Prediksi Awal (Rp)", f"{predicted:,.0f}")
                c2.metric(
                    "Prediksi Skenario (Rp)",
                    f"{wi_pred:,.0f}",
                    delta=f"{delta:+,.0f}",
                    delta_color="normal",
                )
                c3.metric(
                    "Selisih",
                    f"{abs(delta):,.0f}",
                    delta="naik" if delta >= 0 else "turun",
                    delta_color="normal" if delta >= 0 else "inverse",
                )

                if wi_rec:
                    wi_color = wi_rec.get("color", "#333")
                    st.markdown(f"""
                    <div style="border-left: 6px solid {wi_color}; padding: 1rem 1.2rem;
                                background: #fafafa; border-radius: 5px; margin-top: 1rem;">
                        <strong style="color: {wi_color};">
                            Status Skenario: {wi_rec.get('status', '-')}
                        </strong><br><br>
                        {wi_rec.get('summary', '')}
                    </div>
                    """, unsafe_allow_html=True)
                    st.markdown("**Tindakan yang Disarankan:**")
                    for action in wi_rec.get("actions", []):
                        st.markdown(f"- {action}")

            except requests.exceptions.HTTPError as e:
                detail = e.response.json().get("detail", str(e)) if e.response is not None else str(e)
                st.error(f"❌ Error dari Backend: {detail}")
else:
    st.info("💡 Aktifkan mode unggah dan pilih berkas clean_transactions.csv untuk memulai.")
