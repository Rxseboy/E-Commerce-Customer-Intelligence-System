"""
save_model.py — Simpan churn model ke disk untuk dipakai API.
Jalankan sekali setelah models/run_all.py selesai.
"""

import os, sys
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.back_end.ml.data_loader  import get_engine, load_orders, load_full
from src.back_end.ml.features     import create_rfm, create_churn_label, add_product_features
from src.back_end.ml.segmentation import run_kmeans
from src.back_end.ml.churn        import train_churn_model

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Loading data...")
engine      = get_engine()
orders      = load_orders(engine)
orders_full = load_full(engine)

print("Building RFM...")
rfm = create_rfm(orders)
rfm = add_product_features(rfm, orders_full)
rfm = create_churn_label(rfm)

print("Training segmentation model...")
rfm, kmeans, scaler = run_kmeans(rfm)

print("Training churn model...")
churn_model, metrics = train_churn_model(rfm, output_dir=OUTPUT_DIR)

# Save models
joblib.dump(churn_model, os.path.join(OUTPUT_DIR, "churn_model.pkl"))
joblib.dump(kmeans,      os.path.join(OUTPUT_DIR, "kmeans_model.pkl"))
joblib.dump(scaler,      os.path.join(OUTPUT_DIR, "scaler.pkl"))

# Save full customer scores
from src.back_end.ml.churn import predict_churn_risk
rfm = predict_churn_risk(churn_model, rfm)
rfm.to_csv(os.path.join(OUTPUT_DIR, "customer_scores.csv"), index=False)

print(f"\n✅ Models saved:")
print(f"  outputs/churn_model.pkl")
print(f"  outputs/kmeans_model.pkl")
print(f"  outputs/scaler.pkl")
print(f"  outputs/customer_scores.csv")
print(f"\nChurn AUC: {metrics['auc']:.4f}")
