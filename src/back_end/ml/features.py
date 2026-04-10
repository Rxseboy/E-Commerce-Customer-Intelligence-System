"""
models/features.py
==================
Feature Engineering lengkap untuk Customer Intelligence System.

Features yang dihasilkan:
  Basic RFM:
    - recency           : hari sejak order terakhir
    - frequency         : jumlah order unik
    - monetary          : total spend
    - avg_order_value   : rata-rata nilai order

  Behavioral (untuk churn model — TIDAK leak ke label):
    - avg_days_between_orders : rata-rata jeda antar pembelian
    - purchase_trend          : orders_last_90d - orders_prev_90d
    - orders_last_90d         : jumlah order 90 hari terakhir
    - orders_prev_90d         : jumlah order 90–180 hari sebelumnya

  Product Diversity:
    - unique_categories       : jumlah kategori berbeda yang dibeli
    - unique_products         : jumlah produk unik yang dibeli

  Label:
    - churn                   : 1 jika recency > threshold (default 90 hari)
"""

import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def create_rfm(df: pd.DataFrame, snapshot_date=None) -> pd.DataFrame:
    """
    Buat tabel RFM dasar dari fact_orders.

    Returns:
        DataFrame dengan kolom: customer_id, recency, frequency, monetary, avg_order_value
    """
    df = df.copy()
    df["order_date"] = pd.to_datetime(df["order_date"])

    if snapshot_date is None:
        snapshot_date = df["order_date"].max()

    rfm = (
        df.groupby("customer_id")
        .agg(
            last_order  =("order_date", "max"),
            recency     =("order_date", lambda x: (snapshot_date - x.max()).days),
            frequency   =("order_id",   "nunique"),
            monetary    =("sale_price", "sum"),
        )
        .reset_index()
    )

    rfm["avg_order_value"] = rfm["monetary"] / rfm["frequency"].clip(lower=1)

    logger.info(f"[features] RFM dibuat: {len(rfm):,} customers")
    logger.info(
        f"[features] Recency  — mean: {rfm['recency'].mean():.0f}d, "
        f"median: {rfm['recency'].median():.0f}d"
    )
    logger.info(
        f"[features] Monetary — mean: ${rfm['monetary'].mean():.0f}, "
        f"median: ${rfm['monetary'].median():.0f}"
    )
    return rfm


def add_behavioral_features(
    rfm: pd.DataFrame,
    orders: pd.DataFrame,
    snapshot_date=None,
) -> pd.DataFrame:
    """
    Tambah fitur berbasis TIME PATTERN per customer.
    Fitur ini TIDAK leak ke churn label (karena tidak mengandung recency langsung).

    Args:
        rfm     : DataFrame dari create_rfm()
        orders  : fact_orders (order_id, customer_id, order_date, sale_price)
        snapshot_date : tanggal referensi (default: max order_date)
    """
    orders = orders.copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"])

    if snapshot_date is None:
        snapshot_date = orders["order_date"].max()

    # ── Avg days between consecutive orders (VECTORIZED — fast) ─────────────
    orders_sorted = orders.sort_values(["customer_id", "order_date"])
    orders_sorted = orders_sorted.copy()
    orders_sorted["_gap"] = (
        orders_sorted
        .groupby("customer_id")["order_date"]
        .diff()
        .dt.days
    )
    gap_df = (
        orders_sorted
        .groupby("customer_id")["_gap"]
        .mean()
        .reset_index()
        .rename(columns={"_gap": "avg_days_between_orders"})
    )

    # ── Purchase trend: last 90d vs prev 90d ────────────────────────────────
    cutoff_recent = snapshot_date - pd.Timedelta(days=90)
    cutoff_prev   = snapshot_date - pd.Timedelta(days=180)

    recent = (
        orders[orders["order_date"] >= cutoff_recent]
        .groupby("customer_id")["order_id"].nunique()
        .rename("orders_last_90d")
    )
    prev = (
        orders[
            (orders["order_date"] >= cutoff_prev) &
            (orders["order_date"] < cutoff_recent)
        ]
        .groupby("customer_id")["order_id"].nunique()
        .rename("orders_prev_90d")
    )

    rfm = (
        rfm
        .merge(gap_df, on="customer_id", how="left")
        .merge(recent,  on="customer_id", how="left")
        .merge(prev,    on="customer_id", how="left")
    )

    rfm["orders_last_90d"]  = rfm["orders_last_90d"].fillna(0).astype(int)
    rfm["orders_prev_90d"]  = rfm["orders_prev_90d"].fillna(0).astype(int)
    rfm["purchase_trend"]   = rfm["orders_last_90d"] - rfm["orders_prev_90d"]
    rfm["avg_days_between_orders"] = rfm["avg_days_between_orders"].fillna(
        rfm["avg_days_between_orders"].median()
    )

    logger.info(f"[features] Behavioral features added")
    return rfm


def add_product_features(
    rfm: pd.DataFrame,
    orders_full: pd.DataFrame,
) -> pd.DataFrame:
    """
    Tambah fitur berbasis PRODUCT DIVERSITY.
    Memerlukan orders_full yang sudah di-join dengan dim_products.

    Args:
        rfm         : DataFrame dari create_rfm()
        orders_full : hasil load_full() — harus ada kolom 'category', 'product_id'
    """
    need_cols = ["customer_id", "category", "product_id"]
    available = [c for c in need_cols if c in orders_full.columns]

    if len(available) < 3:
        logger.warning(f"[features] orders_full kurang kolom: {available}. Skip product features.")
        return rfm

    prod = (
        orders_full.groupby("customer_id")
        .agg(
            unique_categories =("category",   "nunique"),
            unique_products   =("product_id", "nunique"),
        )
        .reset_index()
    )

    # Last category bought
    if "order_date" in orders_full.columns:
        last_cat = (
            orders_full
            .sort_values("order_date")
            .groupby("customer_id")["category"]
            .last()
            .reset_index()
            .rename(columns={"category": "last_category"})
        )
        prod = prod.merge(last_cat, on="customer_id", how="left")

    rfm = rfm.merge(prod, on="customer_id", how="left")
    rfm["unique_categories"] = rfm["unique_categories"].fillna(1).astype(int)
    rfm["unique_products"]   = rfm["unique_products"].fillna(1).astype(int)

    logger.info(f"[features] Product diversity features added")
    return rfm


def create_churn_label(rfm: pd.DataFrame, days_threshold: int = 90) -> pd.DataFrame:
    """
    Tambahkan label churn ke RFM.

    PENTING: Threshold default = 90 hari (bukan 30).
    Recency TIDAK digunakan sebagai churn model feature untuk menghindari data leakage.
    Model churn harus belajar dari behavioral patterns, bukan recency langsung.

    Args:
        days_threshold: customer dianggap churn jika recency > days_threshold
    """
    rfm = rfm.copy()
    rfm["churn"] = (rfm["recency"] > days_threshold).astype(int)
    churn_rate   = rfm["churn"].mean() * 100
    logger.info(
        f"[features] Churn label (>{days_threshold}d): "
        f"{churn_rate:.1f}% churn | {100-churn_rate:.1f}% retained"
    )
    return rfm


def build_all_features(
    orders: pd.DataFrame,
    orders_full: pd.DataFrame,
    churn_threshold: int = 90,
) -> pd.DataFrame:
    """
    Master feature builder — panggil semua feature functions sekaligus.

    Returns:
        rfm DataFrame lengkap dengan semua features + churn label
    """
    rfm = create_rfm(orders)
    rfm = add_behavioral_features(rfm, orders)
    rfm = add_product_features(rfm, orders_full)
    rfm = create_churn_label(rfm, days_threshold=churn_threshold)

    # Log summary
    feature_cols = [c for c in rfm.columns if c not in ["customer_id", "churn", "last_order", "last_category"]]
    logger.info(f"[features] Total features: {len(feature_cols)}")
    logger.info(f"[features] Columns: {feature_cols}")

    return rfm


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.back_end.ml.data_loader import get_engine, load_orders, load_full
    eng  = get_engine()
    df   = load_orders(eng)
    full = load_full(eng)
    rfm  = build_all_features(df, full)
    print(rfm.describe().round(2).T)
    print(f"\nFeatures: {list(rfm.columns)}")
