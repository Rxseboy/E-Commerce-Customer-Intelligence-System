"""
models/run_all.py
=================
Master ML Pipeline — Customer Intelligence System
Load → Feature Engineering → Segmentation → Churn → Insights → Save

Jalankan: python models/run_all.py [--threshold 90] [--log-level INFO]
"""

import os
import sys
import time
import logging
import argparse
import joblib

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
LOG_DIR    = os.path.join(PROJECT_ROOT, "models", "logs")
MODEL_DIR  = os.path.join(PROJECT_ROOT, "models")
FIG_DIR    = os.path.join(PROJECT_ROOT, "reports", "figures")


def setup_logging(level: str = "INFO") -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, "ml_pipeline.log")

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, mode="a", encoding="utf-8"),
        ],
    )


logger = logging.getLogger("run_all")


def run(churn_threshold: int = 90) -> tuple:
    """
    Jalankan pipeline ML lengkap.

    Args:
        churn_threshold: hari untuk label churn (default 90, bukan 30 untuk
                         menghindari data leakage dengan feature recency)
    Returns:
        (rfm, churn_model, metrics, insights)
    """
    from src.back_end.ml.data_loader   import get_engine, load_orders, load_full
    from src.back_end.ml.features      import build_all_features
    from src.back_end.ml.segmentation  import run_kmeans, plot_segments
    from src.back_end.ml.churn         import train_churn_model, predict_churn_risk
    from src.front_end.insights        import generate_insights

    start = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    logger.info("=" * 65)
    logger.info("  CUSTOMER INTELLIGENCE — ML PIPELINE")
    logger.info(f"  Churn threshold: {churn_threshold} days")
    logger.info("=" * 65)

    # ── 1. Load Data ──────────────────────────────────────────────────────────
    logger.info("\n[1/6] Loading data dari PostgreSQL...")
    t0 = time.time()
    engine      = get_engine()
    orders      = load_orders(engine)
    orders_full = load_full(engine)
    logger.info(f"  orders: {len(orders):,} rows | full_join: {len(orders_full):,} rows "
                f"[{time.time()-t0:.1f}s]")

    # ── 2. Feature Engineering ────────────────────────────────────────────────
    logger.info(f"\n[2/6] Feature Engineering (churn_threshold={churn_threshold}d)...")
    t0 = time.time()
    rfm = build_all_features(orders, orders_full, churn_threshold=churn_threshold)
    rfm_path = os.path.join(OUTPUT_DIR, "rfm_data.csv")
    rfm.to_csv(rfm_path, index=False)
    logger.info(f"  {len(rfm):,} customers | {len(rfm.columns)} features [{time.time()-t0:.1f}s]")
    logger.info(f"  Saved → {rfm_path}")

    # ── 3. Customer Segmentation ──────────────────────────────────────────────
    logger.info("\n[3/6] Customer Segmentation (KMeans)...")
    t0 = time.time()
    rfm, kmeans, scaler = run_kmeans(rfm, n_clusters=4)
    plot_segments(rfm, output_dir=FIG_DIR)
    logger.info(f"  Segments: {rfm['segment'].value_counts().to_dict()} [{time.time()-t0:.1f}s]")

    # ── 4. Churn Prediction ───────────────────────────────────────────────────
    logger.info("\n[4/6] Churn Prediction (LogReg baseline vs XGBoost)...")
    t0 = time.time()
    churn_model, metrics = train_churn_model(
        rfm, output_dir=OUTPUT_DIR, compare_models=True
    )
    logger.info(
        f"  Best: {metrics['best_model_name']} | "
        f"AUC: {metrics['auc']:.4f} | "
        f"F1: {metrics['f1']:.4f} [{time.time()-t0:.1f}s]"
    )

    # ── 5. Score All Customers ────────────────────────────────────────────────
    logger.info("\n[5/6] Scoring semua customer...")
    t0 = time.time()
    rfm = predict_churn_risk(churn_model, rfm)
    result_path = os.path.join(OUTPUT_DIR, "customer_scores.csv")
    rfm.to_csv(result_path, index=False)
    logger.info(f"  Risk distribution: {rfm['risk_level'].value_counts().to_dict()} [{time.time()-t0:.1f}s]")
    logger.info(f"  Saved → {result_path}")

    # ── 6. Business Insights ──────────────────────────────────────────────────
    logger.info("\n[6/6] Business Insights...")
    insights = generate_insights(rfm, output_dir=FIG_DIR)

    # ── Save Models ───────────────────────────────────────────────────────────
    logger.info("\nSaving models...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(churn_model, os.path.join(MODEL_DIR, "churn_model.pkl"))
    joblib.dump(kmeans,      os.path.join(MODEL_DIR, "kmeans_model.pkl"))
    joblib.dump(scaler,      os.path.join(MODEL_DIR, "scaler.pkl"))

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = time.time() - start
    logger.info("\n" + "=" * 65)
    logger.info(f"  PIPELINE SELESAI dalam {elapsed:.1f}s")
    logger.info("=" * 65)
    logger.info(f"  outputs/rfm_data.csv           ← {len(rfm):,} customers, RFM features")
    logger.info(f"  outputs/customer_scores.csv    ← + segment + churn probability")
    logger.info(f"  outputs/churn_model.pkl        ← {metrics['best_model_name']}")
    logger.info(f"  outputs/segmentation.png       ← Cluster scatter")
    logger.info(f"  outputs/roc_comparison.png     ← LogReg vs XGBoost ROC")
    logger.info(f"  outputs/feature_importance.png ← XGBoost importances")
    logger.info(f"  outputs/confusion_matrix.png   ← Confusion matrix")
    logger.info(f"  outputs/pareto.png             ← Pareto curve")
    logger.info(f"  logs/ml_pipeline.log           ← Full log")

    return rfm, churn_model, metrics, insights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Customer Intelligence ML Pipeline")
    parser.add_argument("--threshold", type=int, default=90,
                        help="Churn recency threshold in days (default: 90)")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()

    setup_logging(args.log_level)
    run(churn_threshold=args.threshold)
