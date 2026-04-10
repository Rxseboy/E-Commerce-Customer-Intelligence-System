"""
api/main.py
FastAPI — Customer Intelligence System
Endpoints: /health, /predict/churn, /predict/segment, /customers/top, /insights
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
from typing import Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.back_end.ml.data_loader import get_engine, load_orders
from src.back_end.ml.features    import create_rfm, create_churn_label

# ── APP SETUP ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Customer Intelligence System API",
    description="""
## 🛒 End-to-End Customer Intelligence System

REST API untuk:
- **Churn Prediction** — Prediksi apakah customer akan churn
- **Customer Segmentation** — Klasifikasi RFM segment
- **Business Insights** — Key metrics dari data warehouse

**Data Source**: BigQuery → PostgreSQL (thelook eCommerce)
**Model**: XGBoost Churn + KMeans Segmentation
    """,
    version="1.0.0",
    contact={"name": "Rizqi Fajar", "email": "rizqyfajar99@gmail.com"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── SCHEMAS ───────────────────────────────────────────────────────────────────
class CustomerRFM(BaseModel):
    recency:         float = Field(..., description="Days since last purchase", example=45)
    frequency:       float = Field(..., description="Number of orders", example=3)
    monetary:        float = Field(..., description="Total spend ($)", example=250.0)
    avg_order_value: Optional[float] = Field(None, description="Average order value ($)", example=83.3)


class ChurnResponse(BaseModel):
    churn_probability: float
    risk_level:        str
    prediction:        str
    recency_days:      float
    message:           str


class SegmentResponse(BaseModel):
    segment:   str
    rfm_score: float
    r_score:   int
    f_score:   int
    m_score:   int
    action:    str


class InsightResponse(BaseModel):
    total_customers:    int
    total_revenue:      float
    avg_monetary:       float
    avg_recency_days:   float
    churn_rate_pct:     float
    pareto_top20_pct:   float
    generated_at:       str


# ── GLOBAL STATE ──────────────────────────────────────────────────────────────
_rfm_cache: Optional[pd.DataFrame] = None
_churn_model = None

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "churn_model.pkl")

def load_rfm_cache():
    """Load or compute RFM data."""
    global _rfm_cache
    if _rfm_cache is not None:
        return _rfm_cache

    csv_path = os.path.join(PROJECT_ROOT, "data", "processed", "customer_scores.csv")
    if os.path.exists(csv_path):
        _rfm_cache = pd.read_csv(csv_path)
        return _rfm_cache

    # Recompute from DB
    engine = get_engine()
    df = load_orders(engine)
    rfm = create_rfm(df)
    rfm = create_churn_label(rfm)
    _rfm_cache = rfm
    return _rfm_cache


def get_churn_model():
    """Load churn model from disk."""
    global _churn_model
    if _churn_model is not None:
        return _churn_model
    if os.path.exists(MODEL_PATH):
        _churn_model = joblib.load(MODEL_PATH)
        return _churn_model
    return None


# ── ENDPOINTS ─────────────────────────────────────────────────────────────────
@app.get("/", tags=["Root"])
def root():
    return {
        "message": "E-Commerce Customer Intelligence System API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "endpoints": ["/health", "/predict/churn", "/predict/segment", "/customers/top", "/insights"],
    }


@app.get("/health", tags=["Health"])
def health():
    model_ready = os.path.exists(MODEL_PATH)
    data_ready  = os.path.exists(
        os.path.join(os.path.dirname(__file__), "..", "outputs", "customer_scores.csv")
    )
    return {
        "status":      "healthy",
        "model_ready": model_ready,
        "data_ready":  data_ready,
        "timestamp":   datetime.utcnow().isoformat(),
    }


@app.post("/predict/churn", response_model=ChurnResponse, tags=["Predictions"])
def predict_churn(customer: CustomerRFM):
    """
    Prediksi churn probability untuk satu customer.

    - **recency**: Hari sejak terakhir beli (makin tinggi = makin berisiko)
    - **frequency**: Jumlah total order
    - **monetary**: Total spend ($)
    """
    model = get_churn_model()

    if model is None:
        # Fallback: rule-based prediction
        churn_prob = min(1.0, customer.recency / 365)
    else:
        aov = customer.avg_order_value or (customer.monetary / max(customer.frequency, 1))
        features = np.array([[customer.recency, customer.frequency, customer.monetary, aov]])
        churn_prob = float(model.predict_proba(features)[0][1])

    if churn_prob >= 0.6:
        risk = "🔴 High"
        prediction = "CHURN"
        message = "Customer berisiko tinggi churn. Kirim promo re-engagement segera."
    elif churn_prob >= 0.3:
        risk = "🟡 Medium"
        prediction = "AT RISK"
        message = "Customer menunjukkan tanda-tanda penurunan. Monitor closely."
    else:
        risk = "🟢 Low"
        prediction = "RETAINED"
        message = "Customer aktif dan cenderung tetap loyal."

    return ChurnResponse(
        churn_probability=round(churn_prob, 4),
        risk_level=risk,
        prediction=prediction,
        recency_days=customer.recency,
        message=message,
    )


@app.post("/predict/segment", response_model=SegmentResponse, tags=["Predictions"])
def predict_segment(customer: CustomerRFM):
    """
    Tentukan RFM segment untuk satu customer berdasarkan scoring kuantil.
    """
    # Load RFM untuk mendapat distribusi referensi
    rfm = load_rfm_cache()

    # Hitung skor relatif terhadap distribusi
    r_score = int(pd.qcut(
        [customer.recency] + rfm["recency"].tolist(), q=5, labels=[5,4,3,2,1], duplicates="drop"
    )[0])
    f_score = int(pd.qcut(
        [customer.frequency] + rfm["frequency"].tolist(), q=5, labels=[1,2,3,4,5], duplicates="drop"
    )[0])
    m_score = int(pd.qcut(
        [customer.monetary] + rfm["monetary"].tolist(), q=5, labels=[1,2,3,4,5], duplicates="drop"
    )[0])
    rfm_score = r_score + f_score + m_score

    if rfm_score >= 13:
        segment = "🏆 Champion"
        action  = "VIP treatment, early access, loyalty rewards"
    elif rfm_score >= 10:
        segment = "💚 Loyal"
        action  = "Upsell & cross-sell, referral program"
    elif rfm_score >= 7:
        segment = "🌱 Potential"
        action  = "Nurture with personalized offers, free shipping threshold"
    elif rfm_score >= 4:
        segment = "⚠️ At Risk"
        action  = "Win-back campaign, discount voucher, personal outreach"
    else:
        segment = "❌ Lost"
        action  = "Last-chance promotion or deprioritize marketing spend"

    return SegmentResponse(
        segment=segment,
        rfm_score=float(rfm_score),
        r_score=r_score, f_score=f_score, m_score=m_score,
        action=action,
    )


@app.get("/customers/top", tags=["Analytics"])
def get_top_customers(limit: int = 10):
    """Top N customers berdasarkan total revenue."""
    rfm = load_rfm_cache()
    cols = ["customer_id", "recency", "frequency", "monetary"]
    if "segment" in rfm.columns:
        cols.append("segment")
    if "churn_probability" in rfm.columns:
        cols.append("churn_probability")

    top = rfm.nlargest(limit, "monetary")[cols].copy()
    top["monetary"] = top["monetary"].round(2)
    return {"count": limit, "customers": top.to_dict(orient="records")}


@app.get("/insights", response_model=InsightResponse, tags=["Analytics"])
def get_insights():
    """Key business metrics dari seluruh customer base."""
    rfm = load_rfm_cache()
    n   = len(rfm)
    top20n = max(1, int(n * 0.2))
    top20_rev = rfm.nlargest(top20n, "monetary")["monetary"].sum()
    pareto_pct = top20_rev / rfm["monetary"].sum() * 100

    churn_rate = rfm["churn"].mean() * 100 if "churn" in rfm.columns else 0.0

    return InsightResponse(
        total_customers=n,
        total_revenue=round(float(rfm["monetary"].sum()), 2),
        avg_monetary=round(float(rfm["monetary"].mean()), 2),
        avg_recency_days=round(float(rfm["recency"].mean()), 1),
        churn_rate_pct=round(churn_rate, 1),
        pareto_top20_pct=round(pareto_pct, 1),
        generated_at=datetime.utcnow().isoformat(),
    )


@app.get("/segments/summary", tags=["Analytics"])
def get_segment_summary():
    """Distribusi customer per segment."""
    rfm = load_rfm_cache()
    if "segment" not in rfm.columns:
        raise HTTPException(status_code=404, detail="Run ML pipeline first: python models/run_all.py")

    summary = (
        rfm.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_revenue=("monetary", "sum"),
        )
        .round(2)
        .reset_index()
    )
    summary["revenue_share_pct"] = (summary["total_revenue"] / rfm["monetary"].sum() * 100).round(1)
    return {"segments": summary.to_dict(orient="records")}


# ── SAVE MODEL ON STARTUP (if CSV exists but model not saved) ─────────────────
@app.on_event("startup")
def startup():
    """Pre-load RFM cache on startup."""
    try:
        load_rfm_cache()
        print("[API] RFM cache loaded successfully")
    except Exception as e:
        print(f"[API] Warning: {e}")
