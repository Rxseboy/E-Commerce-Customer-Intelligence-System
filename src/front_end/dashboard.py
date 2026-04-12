"""
dashboard.py — Customer Intelligence Dashboard
Streamlit + PostgreSQL + Plotly
"""

import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from datetime import date

load_dotenv()

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Intelligence | thelook",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

C = {
    "primary":   "#00B4D8",
    "secondary": "#7B2FBE",
    "accent":    "#F77F00",
    "success":   "#06D6A0",
    "danger":    "#EF233C",
    "bg":        "#0D1117",
    "card":      "#161B22",
    "border":    "#21262D",
    "text":      "#E6EDF3",
    "muted":     "#8B949E",
}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
.stApp {{ background: {C['bg']}; color: {C['text']}; }}
section[data-testid="stSidebar"] {{ background: {C['card']}; border-right: 1px solid {C['border']}; }}
#MainMenu, footer, header {{ visibility: hidden; }}
.kpi-card {{
    background: linear-gradient(135deg, {C['card']} 0%, #1a2332 100%);
    border: 1px solid {C['border']}; border-radius: 16px;
    padding: 22px 16px; text-align: center; position: relative; overflow: hidden;
}}
.kpi-card::before {{
    content:''; position:absolute; top:0; left:0; right:0; height:3px;
    background: linear-gradient(90deg, {C['primary']}, {C['secondary']});
}}
.kpi-value {{ font-size:1.9rem; font-weight:700; color:{C['primary']}; }}
.kpi-label {{ font-size:0.78rem; color:{C['muted']}; margin-top:4px;
    text-transform:uppercase; letter-spacing:0.06em; }}
.section-hdr {{
    font-size:1.1rem; font-weight:600; color:{C['text']};
    padding:14px 0 8px; border-bottom:2px solid {C['primary']}; margin-bottom:14px;
}}
.ins-card {{
    background:{C['card']}; border-left:4px solid {C['primary']};
    border-radius:8px; padding:14px 18px; margin:8px 0;
}}
.ins-title {{ font-weight:600; color:{C['primary']}; font-size:0.92rem; }}
.ins-text {{ color:{C['muted']}; font-size:0.84rem; margin-top:5px; line-height:1.6; }}
</style>
""", unsafe_allow_html=True)


# ── DATABASE ─────────────────────────────────────────────────────────────────
@st.cache_resource
def get_engine():
    u = os.getenv("DB_USER", "postgres")
    p = os.getenv("DB_PASSWORD", "")
    h = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "5432")
    db = os.getenv("DB_NAME", "thelook_ecommerce")
    return create_engine(f"postgresql://{u}:{p}@{h}:{port}/{db}", pool_pre_ping=True)


# ── DATA LOADERS ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600)
def load_kpis(_eng, d1, d2):
    q = text("""
        SELECT
            ROUND(CAST(SUM(sale_price) AS numeric), 2)                                    AS revenue,
            COUNT(DISTINCT order_id)                                                        AS orders,
            COUNT(DISTINCT customer_id)                                                     AS customers,
            ROUND(CAST(SUM(sale_price)/NULLIF(COUNT(DISTINCT order_id),0) AS numeric), 2)  AS aov
        FROM fact_orders
        WHERE order_date >= CAST(:d1 AS DATE) AND order_date < (CAST(:d2 AS DATE) + INTERVAL '1 day')
          AND status NOT IN ('Cancelled','Returned')
    """)
    with _eng.connect() as conn:
        res = conn.execute(q, {"d1": d1, "d2": d2})
        return pd.DataFrame(res.fetchall(), columns=res.keys()).iloc[0]


@st.cache_data(ttl=3600)
def load_trend(_eng, d1, d2, gran):
    trunc = "month" if gran == "Monthly" else "week"
    q = text(f"""
        SELECT DATE_TRUNC('{trunc}', order_date) AS period,
               ROUND(SUM(sale_price)::numeric,2) AS revenue,
               COUNT(DISTINCT order_id)           AS orders
        FROM fact_orders
        WHERE order_date >= CAST(:d1 AS DATE) AND order_date < (CAST(:d2 AS DATE) + INTERVAL '1 day')
          AND status NOT IN ('Cancelled','Returned')
        GROUP BY 1 ORDER BY 1
    """)
    with _eng.connect() as conn:
        res = conn.execute(q, {"d1": d1, "d2": d2})
        return pd.DataFrame(res.fetchall(), columns=res.keys())


@st.cache_data(ttl=3600)
def load_status(_eng, d1, d2):
    q = text("""
        SELECT status, COUNT(*) AS cnt,
               ROUND(SUM(sale_price)::numeric,2) AS revenue
        FROM fact_orders WHERE order_date >= CAST(:d1 AS DATE) AND order_date < (CAST(:d2 AS DATE) + INTERVAL '1 day')
        GROUP BY status ORDER BY revenue DESC
    """)
    with _eng.connect() as conn:
        res = conn.execute(q, {"d1": d1, "d2": d2})
        return pd.DataFrame(res.fetchall(), columns=res.keys())


@st.cache_data(ttl=3600)
def load_rfm(_eng, d1, d2):
    q = text("""
        WITH base AS (
            SELECT customer_id,
                   MAX(order_date)::date               AS last_order,
                   COUNT(DISTINCT order_id)             AS frequency,
                   ROUND(SUM(sale_price)::numeric,2)   AS monetary
            FROM fact_orders
            WHERE order_date >= CAST(:d1 AS DATE) AND order_date < (CAST(:d2 AS DATE) + INTERVAL '1 day')
              AND status NOT IN ('Cancelled','Returned')
            GROUP BY customer_id
        )
        SELECT b.*, CURRENT_DATE - b.last_order AS recency,
               dc.gender, dc.country
        FROM base b
        LEFT JOIN dim_customers dc ON b.customer_id = dc.customer_id
    """)
    with _eng.connect() as conn:
        res = conn.execute(q, {"d1": d1, "d2": d2})
        df = pd.DataFrame(res.fetchall(), columns=res.keys())
    if df.empty:
        return df
    
    df["monetary"] = df["monetary"].astype(float)
    df["frequency"] = df["frequency"].astype(float)
    df["recency"] = df["recency"].astype(float)

    df["r_score"] = pd.qcut(df["recency"], q=5, labels=[5,4,3,2,1], duplicates="drop").astype(float).astype(int)
    df["f_score"] = pd.qcut(df["frequency"].rank(method="first"), q=5, labels=[1,2,3,4,5], duplicates="drop").astype(float).astype(int)
    df["m_score"] = pd.qcut(df["monetary"].rank(method="first"), q=5, labels=[1,2,3,4,5], duplicates="drop").astype(float).astype(int)
    df["rfm"]     = df["r_score"] + df["f_score"] + df["m_score"]

    def seg(s):
        if s >= 13: return "🏆 Champion"
        if s >= 10: return "💚 Loyal"
        if s >= 7:  return "🌱 Potential"
        if s >= 4:  return "⚠️ At Risk"
        return "❌ Lost"

    df["segment"] = df["rfm"].apply(seg)
    return df


@st.cache_data(ttl=3600)
def load_products(_eng, d1, d2):
    q = text("""
        SELECT dp.name AS product, dp.category, dp.brand,
               ROUND(SUM(fo.sale_price)::numeric,2) AS revenue,
               COUNT(*)                               AS units
        FROM fact_orders fo
        JOIN dim_products dp ON fo.product_id = dp.product_id
        WHERE fo.order_date >= CAST(:d1 AS DATE) AND fo.order_date < (CAST(:d2 AS DATE) + INTERVAL '1 day')
          AND fo.status NOT IN ('Cancelled','Returned')
        GROUP BY dp.name, dp.category, dp.brand
        ORDER BY revenue DESC LIMIT 25
    """)
    with _eng.connect() as conn:
        res = conn.execute(q, {"d1": d1, "d2": d2})
        return pd.DataFrame(res.fetchall(), columns=res.keys())


@st.cache_data(ttl=3600)
def load_categories(_eng, d1, d2):
    q = text("""
        SELECT dp.category,
               ROUND(SUM(fo.sale_price)::numeric,2) AS revenue,
               COUNT(*) AS orders,
               ROUND(AVG(fo.sale_price)::numeric,2) AS avg_price
        FROM fact_orders fo
        JOIN dim_products dp ON fo.product_id = dp.product_id
        WHERE fo.order_date >= CAST(:d1 AS DATE) AND fo.order_date < (CAST(:d2 AS DATE) + INTERVAL '1 day')
          AND fo.status NOT IN ('Cancelled','Returned')
        GROUP BY dp.category ORDER BY revenue DESC
    """)
    with _eng.connect() as conn:
        res = conn.execute(q, {"d1": d1, "d2": d2})
        return pd.DataFrame(res.fetchall(), columns=res.keys())


# ── HELPERS ───────────────────────────────────────────────────────────────────
def theme(fig, h=None):
    kw = dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color=C["text"]),
        legend=dict(bgcolor="rgba(22,27,34,.8)", bordercolor=C["border"], borderwidth=1),
        xaxis=dict(gridcolor=C["border"], zerolinecolor=C["border"]),
        yaxis=dict(gridcolor=C["border"], zerolinecolor=C["border"]),
        margin=dict(t=50, b=30, l=10, r=10),
    )
    if h: kw["height"] = h
    fig.update_layout(**kw)
    return fig


def fmt_money(v):
    if pd.isna(v) or v is None: return "$0"
    v = float(v)
    if v >= 1e6: return f"${v/1e6:.1f}M"
    if v >= 1e3: return f"${v/1e3:.1f}K"
    return f"${v:.0f}"


def fmt_num(v):
    if pd.isna(v) or v is None: return "0"
    v = float(v)
    if v >= 1e6: return f"{v/1e6:.1f}M"
    if v >= 1e3: return f"{v/1e3:.1f}K"
    return str(int(v))


def kpi(label, value):
    return f'<div class="kpi-card"><div class="kpi-value">{value}</div><div class="kpi-label">{label}</div></div>'


def ins(icon, title, text, color=None):
    c = color or C["primary"]
    return f'<div class="ins-card" style="border-left-color:{c}"><div class="ins-title">{icon} {title}</div><div class="ins-text">{text}</div></div>'


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
# ── ENGINE & DATE BOUNDS ─────────────────────────────────────────────────────
try:
    engine = get_engine()
except Exception as e:
    st.error(f"❌ DB connection failed: {e}")
    st.stop()

@st.cache_data(ttl=3600)
def get_date_bounds(_eng):
    try:
        with _eng.connect() as conn:
            res = conn.execute(text("SELECT MIN(order_date)::date, MAX(order_date)::date FROM fact_orders"))
            bd = res.fetchone()
            if bd and bd[0] and bd[1]:
                return bd[0], bd[1]
    except Exception:
        pass
    return date(2022, 1, 1), date.today()

min_dt, max_dt = get_date_bounds(engine)

st.sidebar.markdown("""
<div style='text-align:center;margin-bottom:16px'>
  <span style='font-size:2.5rem'>🛍️</span>
  <div style='font-size:1.05rem;font-weight:700;color:#00B4D8;margin-top:8px'>Customer Intelligence</div>
  <div style='font-size:0.75rem;color:#8B949E'>thelook eCommerce Analytics</div>
</div><hr style='border-color:#21262D;margin:12px 0'>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("**📅 Date Range**")
    c1, c2 = st.columns(2)
    with c1: d_from = st.date_input("From", value=min_dt, label_visibility="collapsed")
    with c2: d_to   = st.date_input("To",   value=max_dt, label_visibility="collapsed")

    gran = st.radio("Granularity", ["Monthly", "Weekly"], horizontal=True)

    all_segs = ["🏆 Champion", "💚 Loyal", "🌱 Potential", "⚠️ At Risk", "❌ Lost"]
    sel_segs = st.multiselect("RFM Segments", all_segs, default=all_segs)

    st.markdown("""<hr style='border-color:#21262D'>
    <div style='font-size:0.72rem;color:#8B949E;text-align:center'>
    📡 PostgreSQL · thelook_ecommerce</div>""", unsafe_allow_html=True)

# ── HEADER ───────────────────────────────────────────────────────────────────
st.markdown(f"""
<div style='padding:16px 0 8px'>
  <h1 style='font-size:1.9rem;font-weight:700;
    background:linear-gradient(90deg,{C["primary"]},{C["secondary"]});
    -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:0'>
    Customer Intelligence Dashboard</h1>
  <p style='color:{C["muted"]};margin:4px 0 0;font-size:0.88rem'>
    BigQuery → ETL Pipeline → PostgreSQL → Streamlit</p>
</div><hr style='border-color:{C["border"]};margin-bottom:20px'>
""", unsafe_allow_html=True)

# ── LOAD DATA ────────────────────────────────────────────────────────────────
d1, d2 = str(d_from), str(d_to)
with st.spinner("Loading data..."):
    kpis     = load_kpis(engine, d1, d2)
    trend    = load_trend(engine, d1, d2, gran)
    status   = load_status(engine, d1, d2)
    rfm      = load_rfm(engine, d1, d2)
    products = load_products(engine, d1, d2)
    cats     = load_categories(engine, d1, d2)

# ── KPI CARDS ────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
k1.markdown(kpi("Total Revenue",      fmt_money(kpis["revenue"])),   unsafe_allow_html=True)
k2.markdown(kpi("Total Orders",       fmt_num(kpis["orders"])),      unsafe_allow_html=True)
k3.markdown(kpi("Avg Order Value",    fmt_money(kpis["aov"])),       unsafe_allow_html=True)
k4.markdown(kpi("Unique Customers",   fmt_num(kpis["customers"])),   unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ── TABS ─────────────────────────────────────────────────────────────────────
t1, t2, t3, t4 = st.tabs(["📈 Revenue Overview", "👥 Customer RFM", "📦 Products", "💡 Insights"])

# ── TAB 1: REVENUE ───────────────────────────────────────────────────────────
with t1:
    st.markdown('<div class="section-hdr">Revenue & Order Trend</div>', unsafe_allow_html=True)
    if not trend.empty:
        ca, cb = st.columns([3, 1])
        with ca:
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(go.Bar(x=trend["period"], y=trend["revenue"], name="Revenue",
                                 marker_color=C["primary"], opacity=0.85), secondary_y=False)
            fig.add_trace(go.Scatter(x=trend["period"], y=trend["orders"], name="Orders",
                                     line=dict(color=C["accent"], width=2), mode="lines+markers"), secondary_y=True)
            fig.update_yaxes(title_text="Revenue ($)", secondary_y=False)
            fig.update_yaxes(title_text="Orders",      secondary_y=True)
            fig.update_layout(hovermode="x unified")
            theme(fig)
            st.plotly_chart(fig, width="stretch")
        with cb:
            if not status.empty:
                fig_d = px.pie(status, values="revenue", names="status", hole=0.5,
                               color_discrete_sequence=[C["primary"],C["success"],C["accent"],C["secondary"],C["danger"]])
                fig_d.update_traces(textposition="inside", textinfo="percent+label")
                fig_d.update_layout(title="Revenue by Status", showlegend=False)
                theme(fig_d)
                st.plotly_chart(fig_d, width="stretch")

        st.markdown('<div class="section-hdr">Period Summary</div>', unsafe_allow_html=True)
        tbl = trend.copy()
        tbl["period"]  = pd.to_datetime(tbl["period"]).dt.strftime("%b %Y")
        tbl["revenue"] = tbl["revenue"].apply(lambda x: f"${x:,.0f}")
        tbl.columns    = ["Period", "Revenue", "Orders"]
        st.dataframe(tbl, width="stretch", hide_index=True)

# ── TAB 2: RFM ───────────────────────────────────────────────────────────────
with t2:
    if not rfm.empty:
        rfm_f = rfm[rfm["segment"].isin(sel_segs)]

        ca, cb = st.columns(2)
        with ca:
            st.markdown('<div class="section-hdr">Customer Segments</div>', unsafe_allow_html=True)
            sc = rfm["segment"].value_counts().reset_index()
            sc.columns = ["Segment", "Customers"]
            fig_s = px.bar(sc, x="Customers", y="Segment", orientation="h", text="Customers",
                           color="Customers", color_continuous_scale=["#21262D", C["primary"]])
            fig_s.update_traces(textposition="outside")
            theme(fig_s, 320)
            st.plotly_chart(fig_s, width="stretch")

        with cb:
            st.markdown('<div class="section-hdr">Revenue by Segment</div>', unsafe_allow_html=True)
            sr = rfm.groupby("segment")["monetary"].sum().reset_index()
            sr.columns = ["Segment", "Revenue"]
            fig_r = px.pie(sr, values="Revenue", names="Segment", hole=0.45,
                           color_discrete_sequence=[C["primary"],C["success"],C["accent"],C["secondary"],C["danger"]])
            theme(fig_r, 320)
            st.plotly_chart(fig_r, width="stretch")

        st.markdown('<div class="section-hdr">RFM Scatter — Frequency vs Monetary</div>', unsafe_allow_html=True)
        fig_sc = px.scatter(
            rfm_f, x="frequency", y="monetary", size="recency", color="segment",
            hover_data=["customer_id", "recency", "last_order"],
            color_discrete_map={"🏆 Champion":C["primary"],"💚 Loyal":C["success"],
                                 "🌱 Potential":C["accent"],"⚠️ At Risk":"#FF9F1C","❌ Lost":C["danger"]},
            labels={"frequency":"Purchase Frequency","monetary":"Total Spend ($)"},
        )
        theme(fig_sc, 420)
        st.plotly_chart(fig_sc, width="stretch")

        # Pareto
        st.markdown('<div class="section-hdr">Pareto — Customer Revenue Contribution</div>', unsafe_allow_html=True)
        rs = rfm.sort_values("monetary", ascending=False).reset_index(drop=True)
        rs["x"] = (rs.index + 1) / len(rs) * 100
        rs["y"] = rs["monetary"].cumsum() / rs["monetary"].sum() * 100
        fig_p = go.Figure()
        fig_p.add_trace(go.Scatter(x=rs["x"], y=rs["y"], mode="lines", fill="tozeroy",
                                   line=dict(color=C["primary"], width=2)))
        fig_p.add_hline(y=80, line_dash="dash", line_color=C["accent"],
                        annotation_text="80% Revenue", annotation_position="right")
        fig_p.add_vline(x=20, line_dash="dash", line_color=C["success"],
                        annotation_text="Top 20%", annotation_position="top")
        fig_p.update_layout(title="Pareto Curve", xaxis_title="% Customers", yaxis_title="% Revenue")
        theme(fig_p, 320)
        st.plotly_chart(fig_p, width="stretch")

        # Top Customers
        st.markdown('<div class="section-hdr">Top 10 Customers</div>', unsafe_allow_html=True)
        top = rfm.nlargest(10, "monetary")[["customer_id","frequency","monetary","recency","segment"]].copy()
        top.columns = ["Customer ID","Orders","Total Revenue ($)","Days Since Last Order","Segment"]
        top["Total Revenue ($)"] = top["Total Revenue ($)"].apply(lambda x: f"${x:,.2f}")
        st.dataframe(top, width="stretch", hide_index=True)

# ── TAB 3: PRODUCTS ──────────────────────────────────────────────────────────
with t3:
    if not products.empty:
        ca, cb = st.columns([3, 2])
        with ca:
            st.markdown('<div class="section-hdr">Top 20 Products by Revenue</div>', unsafe_allow_html=True)
            fig_p = px.bar(products.head(20), x="revenue", y="product", orientation="h",
                           color="revenue", color_continuous_scale=["#21262D", C["primary"]],
                           hover_data=["brand","category","units"],
                           labels={"revenue":"Revenue ($)","product":""})
            fig_p.update_layout(yaxis=dict(autorange="reversed"))
            theme(fig_p, 520)
            st.plotly_chart(fig_p, width="stretch")

        with cb:
            if not cats.empty:
                st.markdown('<div class="section-hdr">Revenue by Category</div>', unsafe_allow_html=True)
                fig_c = px.treemap(cats, path=["category"], values="revenue", color="avg_price",
                                   color_continuous_scale=["#0D1117", C["primary"]])
                theme(fig_c, 520)
                st.plotly_chart(fig_c, width="stretch")

        st.markdown('<div class="section-hdr">Brand Performance</div>', unsafe_allow_html=True)
        brands = (products.groupby("brand")
                  .agg(revenue=("revenue","sum"), units=("units","sum"))
                  .reset_index().sort_values("revenue", ascending=False).head(15))
        fig_b = px.bar(brands, x="brand", y="revenue", color="units",
                       color_continuous_scale=["#21262D", C["secondary"]],
                       labels={"revenue":"Revenue ($)","units":"Units Sold"})
        theme(fig_b)
        st.plotly_chart(fig_b, width="stretch")

# ── TAB 4: INSIGHTS ──────────────────────────────────────────────────────────
with t4:
    st.markdown('<div class="section-hdr">💡 Key Business Insights</div>', unsafe_allow_html=True)

    if not rfm.empty:
        top20n   = max(1, int(len(rfm) * 0.2))
        top20rev = rfm.nlargest(top20n, "monetary")["monetary"].sum()
        p80      = top20rev / rfm["monetary"].sum() * 100
        churn    = rfm[rfm["recency"] > 30]
        churn_p  = len(churn) / len(rfm) * 100
        champs   = rfm[rfm["segment"] == "🏆 Champion"]
        ch_rev_p = champs["monetary"].sum() / rfm["monetary"].sum() * 100

        insights_data = [
            ("🎯", "Pareto Effect",
             f"Top 20% of customers ({top20n:,}) generate <b>{p80:.1f}%</b> of total revenue. Focus acquisition & retention efforts here.",
             C["primary"]),
            ("⚠️", "Churn Risk Alert",
             f"<b>{churn_p:.1f}%</b> of customers ({len(churn):,}) haven't ordered in 30+ days. Immediate re-engagement campaigns recommended.",
             C["accent"]),
            ("🏆", "Champion Contribution",
             f"Champion segment ({len(champs):,} customers) drives <b>{ch_rev_p:.1f}%</b> of revenue. Average spend: ${champs['monetary'].mean():,.0f}/customer.",
             C["success"]),
            ("📊", "Behavioral Pattern",
             f"Avg customer purchases <b>{rfm['frequency'].mean():.1f}x</b> and spends <b>${rfm['monetary'].mean():,.0f}</b> total. High frequency = lower AOV (discount-driven).",
             C["secondary"]),
        ]

        for icon, title, text, color in insights_data:
            st.markdown(ins(icon, title, text, color), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-hdr">📋 Strategic Recommendations</div>', unsafe_allow_html=True)

    recs = [
        ("🛡️", "Retain Champions",   "VIP loyalty tier, early product access, dedicated account managers for 🏆 Champions."),
        ("🔄", "Re-engage At-Risk",   "Personalized email campaigns with discount codes to ⚠️ At Risk (no purchase 14–30 days)."),
        ("📈", "Upsell Potentials",   "Bundled product recommendations + free shipping thresholds for 🌱 Potential customers."),
        ("🤖", "Predict Churn (ML)",  "Next: XGBoost churn model on RFM features, retrained weekly via Airflow DAG."),
    ]
    cols = st.columns(2)
    for i, (icon, title, text) in enumerate(recs):
        with cols[i % 2]:
            st.markdown(ins(icon, title, text), unsafe_allow_html=True)

st.markdown(f"""
<hr style='border-color:{C["border"]};margin:28px 0 12px'>
<div style='text-align:center;color:{C["muted"]};font-size:0.78rem;padding-bottom:16px'>
  Customer Intelligence System · Streamlit + PostgreSQL + Apache Airflow + BigQuery
</div>
""", unsafe_allow_html=True)
