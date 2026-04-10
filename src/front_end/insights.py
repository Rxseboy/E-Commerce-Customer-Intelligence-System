"""
models/insights.py
Generate business insights dari RFM + cluster + churn.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_insights(rfm: pd.DataFrame, output_dir: str = "outputs") -> dict:
    """
    Hitung semua key metrics dan generate insight text.
    Returns dict berisi angka-angka penting untuk laporan.
    """
    os.makedirs(output_dir, exist_ok=True)

    n_customers = len(rfm)

    # ── Pareto ────────────────────────────────────────────────────────────────
    top20n    = max(1, int(n_customers * 0.2))
    top20_rev = rfm.nlargest(top20n, "monetary")["monetary"].sum()
    pareto_pct= top20_rev / rfm["monetary"].sum() * 100

    # ── Churn ─────────────────────────────────────────────────────────────────
    churn_rate   = rfm["churn"].mean() * 100 if "churn" in rfm.columns else None
    churn_rev    = rfm[rfm["churn"] == 1]["monetary"].sum() if "churn" in rfm.columns else 0
    at_risk_rev_pct = churn_rev / rfm["monetary"].sum() * 100 if rfm["monetary"].sum() > 0 else 0

    # ── Segment ───────────────────────────────────────────────────────────────
    seg_stats = None
    if "segment" in rfm.columns:
        seg_stats = (
            rfm.groupby("segment")
            .agg(
                customers=("customer_id", "count"),
                avg_recency=("recency", "mean"),
                avg_frequency=("frequency", "mean"),
                avg_monetary=("monetary", "mean"),
                total_revenue=("monetary", "sum"),
            )
            .round(2)
        )
        seg_stats["revenue_share_%"] = (seg_stats["total_revenue"] / rfm["monetary"].sum() * 100).round(1)
        print("\n[insights] Segment Statistics:")
        print(seg_stats.to_string())

    # ── Churn risk per segment ─────────────────────────────────────────────────
    if "segment" in rfm.columns and "churn_probability" in rfm.columns:
        churn_by_seg = rfm.groupby("segment")["churn_probability"].mean().sort_values(ascending=False)
        print("\n[insights] Avg Churn Probability by Segment:")
        print(churn_by_seg.round(3).to_string())

    # ── Print key insights ─────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  💡 KEY BUSINESS INSIGHTS")
    print("="*60)
    print(f"\n🎯 PARETO EFFECT")
    print(f"   Top 20% customers ({top20n:,}人) → {pareto_pct:.1f}% revenue")

    if churn_rate is not None:
        print(f"\n⚠️  CHURN RISK")
        print(f"   {churn_rate:.1f}% customers berisiko churn")
        print(f"   Revenue at risk: {at_risk_rev_pct:.1f}% dari total")

    print(f"\n📊 SUMMARY")
    print(f"   Total customers : {n_customers:,}")
    print(f"   Total revenue   : ${rfm['monetary'].sum():,.0f}")
    print(f"   Avg monetary    : ${rfm['monetary'].mean():,.0f}")
    print(f"   Avg recency     : {rfm['recency'].mean():.0f} hari")
    print(f"   Avg frequency   : {rfm['frequency'].mean():.1f} orders")
    print("="*60)

    # ── Pareto plot ───────────────────────────────────────────────────────────
    _plot_pareto(rfm, output_dir)

    return {
        "n_customers": n_customers,
        "pareto_pct": round(pareto_pct, 1),
        "churn_rate": round(churn_rate, 1) if churn_rate else None,
        "at_risk_rev_pct": round(at_risk_rev_pct, 1),
        "seg_stats": seg_stats,
        "total_revenue": rfm["monetary"].sum(),
    }


def _plot_pareto(rfm: pd.DataFrame, output_dir: str):
    rs = rfm.sort_values("monetary", ascending=False).reset_index(drop=True)
    rs["x"] = (rs.index + 1) / len(rs) * 100
    rs["y"] = rs["monetary"].cumsum() / rs["monetary"].sum() * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#161B22")
    ax.fill_between(rs["x"], rs["y"], alpha=0.3, color="#00B4D8")
    ax.plot(rs["x"], rs["y"], color="#00B4D8", lw=2)
    ax.axhline(80, ls="--", color="#F77F00", lw=1.5, label="80% Revenue")
    ax.axvline(20, ls="--", color="#06D6A0", lw=1.5, label="Top 20% Customers")
    ax.set_xlabel("% Customers", color="#E6EDF3")
    ax.set_ylabel("% Cumulative Revenue", color="#E6EDF3")
    ax.set_title("Pareto Analysis — Customer Revenue Concentration", color="#E6EDF3")
    ax.tick_params(colors="#8B949E")
    ax.legend(facecolor="#21262D", labelcolor="#E6EDF3")
    for sp in ax.spines.values(): sp.set_color("#21262D")
    plt.tight_layout()
    path = os.path.join(output_dir, "pareto.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0D1117")
    plt.close()
    print(f"[insights] Pareto plot → {path}")
