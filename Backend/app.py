"""
app.py
======
REST API (FastAPI) untuk Backend Prediksi Arus Kas Koperasi.

Menyediakan endpoint:
- GET  /              : cek status server.
- GET  /predict       : prediksi memakai dataset default (clean_transactions.csv).
- POST /predict/upload: prediksi dari file clean_transactions.csv yang diunggah.
- POST /predict/whatif: simulasi skenario "bagaimana jika" kas minggu ini berbeda.

Jalankan dengan:
    uvicorn app:app --reload --port 8000
(dari dalam folder Backend/)
"""

import io

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

import engine

app = FastAPI(
    title="API Prediksi Arus Kas Koperasi",
    description="Backend XGBoost untuk memprediksi net cashflow mingguan (t+1).",
    version="1.0.0",
)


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


class WhatIfRequest(BaseModel):
    cash_in: float
    cash_out: float


@app.post("/predict/whatif")
def predict_whatif(body: WhatIfRequest):
    """Simulasi skenario: prediksi jika kas minggu ini bernilai berbeda."""
    try:
        clean_df = engine.load_default_data()
        result = engine.predict_whatif(clean_df, body.cash_in, body.cash_out)
        history_values = [r["net_cash"] for r in engine.predict_next_week(clean_df)["history"]]
        result["recommendation"] = engine.get_recommendation(result["predicted_net_cash"], history_values)
        return result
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
