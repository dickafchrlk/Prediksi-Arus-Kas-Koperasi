"""
app.py (Backend)
================
REST API (FastAPI) untuk Backend Prediksi Arus Kas Koperasi.

Endpoint:
- GET  /              : cek status server.
- GET  /predict       : prediksi memakai dataset default (clean_transactions.csv).
- POST /predict/upload: prediksi dari file CSV yang diunggah.
- POST /predict/whatif: simulasi skenario what-if.
- POST /predict/merge : prediksi dari gabungan dataset default + data manual.

Jalankan dengan:
    uvicorn app:app --reload --port 8000
(dari dalam folder Backend/)
"""

import io
from typing import List

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import engine

app = FastAPI(
    title="API Prediksi Arus Kas Koperasi",
    description="Backend XGBoost untuk memprediksi net cashflow mingguan (t+1).",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
class WhatIfRequest(BaseModel):
    cash_in: float
    cash_out: float


class TransaksiItem(BaseModel):
    TANGGAL: str
    CASH_IN: float
    CASH_OUT: float


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    """Cek kesehatan server."""
    return {"status": "ok", "message": "API Prediksi Arus Kas Koperasi siap."}


@app.get("/predict")
def predict_default():
    """Prediksi net cashflow minggu depan dari dataset bawaan."""
    try:
        clean_df = engine.load_default_data()
        return engine.predict_next_week(clean_df)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/predict/upload")
async def predict_upload(file: UploadFile = File(...)):
    """Prediksi dari file clean_transactions.csv yang diunggah pengguna."""
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="File harus berformat .csv")
    try:
        content = await file.read()
        clean_df = pd.read_csv(io.BytesIO(content))
        return engine.predict_next_week(clean_df)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Gagal memproses file: {e}")


@app.post("/predict/whatif")
def predict_whatif(body: WhatIfRequest):
    """Simulasi skenario: prediksi jika kas minggu ini bernilai berbeda."""
    try:
        clean_df = engine.load_default_data()
        result = engine.predict_whatif(clean_df, body.cash_in, body.cash_out)
        history_values = [
            r["net_cash"] for r in engine.predict_next_week(clean_df)["history"]
        ]
        result["recommendation"] = engine.get_recommendation(
            result["predicted_net_cash"], history_values
        )
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/predict/merge")
def predict_merge(rows: List[TransaksiItem]):
    """Prediksi dari gabungan dataset default + data manual yang dikirim frontend."""
    try:
        clean_df = engine.load_default_data()
        manual_df = pd.DataFrame([r.dict() for r in rows])
        combined_df = pd.concat([clean_df, manual_df], ignore_index=True)
        return engine.predict_next_week(combined_df)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))