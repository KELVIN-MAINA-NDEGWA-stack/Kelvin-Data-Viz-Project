"""
Credit Card Fraud Detection — Interactive Dashboard
Data Visualization · Summer 2026 · Kelvin Maina Ndegwa (41974337)

Run locally:   streamlit run app.py
Deploy:        push this folder to a public GitHub repo, then deploy on
                Streamlit Community Cloud pointing at app.py
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------
# Page config & palette (CVD-safe navy / steel / alert-red, matches deck)
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAVY = "#13213D"
STEEL = "#3D5A80"
ICE = "#6FA8FF"
ALERT = "#E63946"
LEGIT = "#636EFA"
MUTED = "#5B6B82"
TEMPLATE = "plotly_white"

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: #FFFFFF; }}
    div[data-testid="stMetric"] {{
        background-color: {NAVY};
        border-radius: 10px;
        padding: 14px 16px 10px 16px;
    }}
    div[data-testid="stMetric"] label {{ color: #CADCFC !important; }}
    div[data-testid="stMetric"] div {{ color: #FFFFFF !important; }}
    h1, h2, h3 {{ color: {NAVY}; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------
# Data loading (cached)
# ----------------------------------------------------------------------
@st.cache_data
def load_data():
    d = {}
    d["numeric"] = pd.read_csv("data/transactions_numeric.csv")
    d["merchant_volume"] = pd.read_csv("data/merchant_volume.csv")
    d["q1_foreign"] = pd.read_csv("data/q1_foreign.csv")
    d["q2_merchant"] = pd.read_csv("data/q2_merchant_fraud.csv")
    d["q3_auth_card"] = pd.read_csv("data/q3_auth_card.csv")
    d["q4_channel_device"] = pd.read_csv("data/q4_channel_device.csv")
    d["q5_vpn_ip"] = pd.read_csv("data/q5_vpn_ip.csv")
    d["q7_hourly"] = pd.read_csv("data/q7_hourly.csv")
    d["q10_sample"] = pd.read_csv("data/q10_sample.csv")
    return d


data = load_data()
numeric = data["numeric"]

# ----------------------------------------------------------------------
# Sidebar — global filters
# ----------------------------------------------------------------------
st.sidebar.markdown("## 💳 Fraud Explorer")
st.sidebar.caption("Data Visualization · Summer 2026")
st.sidebar.markdown("---")

fraud_view = st.sidebar.radio(
    "Transaction scope",
    ["All transactions", "Legitimate only", "Fraud only"],
    index=0,
)
amount_range = st.sidebar.slider(
    "Transaction amount (USD)",
    float(numeric.amount_usd.min()), float(numeric.amount_usd.max()),
    (float(numeric.amount_usd.min()), float(numeric.amount_usd.max())),
)
age_range = st.sidebar.slider(
    "Customer age",
    int(numeric.customer_age.min()), int(numeric.customer_age.max()),
    (int(numeric.customer_age.min()), int(numeric.customer_age.max())),
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Built with Plotly + Streamlit. Numeric fields are reconstructed "
    "directly from the analysis notebook's chart data (20,000 real "
    "transactions); category-level charts use the notebook's exact "
    "aggregated statistics."
)

filtered = numeric[
    (numeric.amount_usd.between(*amount_range))
    & (numeric.customer_age.between(*age_range))
]
if fraud_view == "Legitimate only":
    filtered = filtered[filtered.is_fraud == 0]
elif fraud_view == "Fraud only":
    filtered = filtered[filtered.is_fraud == 1]

# ----------------------------------------------------------------------
# Header + KPIs
# ----------------------------------------------------------------------
st.title("Credit Card Fraud Detection")
st.caption(
    "An interactive companion to the analysis notebook — explore the "
    "transaction, behavioral, and geographic patterns behind fraud."
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Transactions in view", f"{len(filtered):,}")
fraud_n = int(filtered.is_fraud.sum())
fraud_rate = (fraud_n / len(filtered) * 100) if len(filtered) else 0
k2.metric("Fraudulent", f"{fraud_n:,}", f"{fraud_rate:.2f}% of view")
k3.metric("Avg. transaction amount", f"${filtered.amount_usd.mean():,.2f}" if len(filtered) else "—")
k4.metric("Avg. merchant risk score", f"{filtered.merchant_risk_score.mean():,.1f}" if len(filtered) else "—")

st.markdown("---")

# ----------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------
tab_overview, tab_geo, tab_behavior, tab_merchant, tab_explore = st.tabs(
    ["📊 Overview", "🌍 Geography & Auth", "⚡ Behavior & Timing",
     "🏬 Merchant Risk", "🔎 Explore Transactions"]
)

# ============================== OVERVIEW ===============================
with tab_overview:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Class balance")
        vc = numeric.is_fraud.value_counts().rename({0: "Legitimate", 1: "Fraud"})
        fig = px.bar(
            x=vc.index, y=vc.values, color=vc.index,
            color_discrete_map={"Legitimate": LEGIT, "Fraud": ALERT},
            text=vc.values, template=TEMPLATE,
            labels={"x": "", "y": "Count"},
            title="Most transactions are legitimate — fraud is the minority class",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Transaction amount distribution")
        fig = px.histogram(
            filtered, x="amount_usd", nbins=40, template=TEMPLATE,
            color_discrete_sequence=[STEEL],
            title="Amounts are right-skewed with a long high-value tail",
            labels={"amount_usd": "Amount (USD)"},
        )
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Transaction volume by merchant category")
    mv = data["merchant_volume"].sort_values("transactions", ascending=False)
    fig = px.bar(
        mv, x="merchant_category", y="transactions", text="transactions",
        template=TEMPLATE, color_discrete_sequence=[STEEL],
        title="Online Retail, Groceries, and Restaurants drive the bulk of activity",
        labels={"merchant_category": "", "transactions": "Transactions"},
    )
    fig.update_layout(height=380)
    st.plotly_chart(fig, use_container_width=True)

# ============================ GEOGRAPHY & AUTH ==========================
with tab_geo:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Foreign vs. domestic transactions")
        q1 = data["q1_foreign"]
        fig = px.bar(
            q1, x="transaction_type", y="fraud_rate_pct", text="fraud_rate_pct",
            color="transaction_type",
            color_discrete_map={"Domestic": LEGIT, "Foreign": ALERT},
            template=TEMPLATE,
            title="Foreign transactions are ~4x more likely to be fraudulent",
            labels={"transaction_type": "", "fraud_rate_pct": "Fraud rate (%)"},
        )
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("VPN use × IP-country mismatch")
        q5 = data["q5_vpn_ip"].copy()
        q5["used_vpn"] = q5["used_vpn"].map({True: "VPN", False: "No VPN", "True": "VPN", "False": "No VPN"})
        fig = px.bar(
            q5, x="used_vpn", y="fraud_rate_pct", color="ip_country_mismatch",
            barmode="group", text="fraud_rate_pct", template=TEMPLATE,
            color_discrete_sequence=[LEGIT, ALERT],
            title="VPN use + IP mismatch compound fraud risk sharply",
            labels={"used_vpn": "", "fraud_rate_pct": "Fraud rate (%)", "ip_country_mismatch": "IP mismatch"},
        )
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Authentication method × card type")
    card_pick = st.multiselect(
        "Filter card types", options=sorted(data["q3_auth_card"].card_type.unique()),
        default=sorted(data["q3_auth_card"].card_type.unique()),
    )
    q3 = data["q3_auth_card"][data["q3_auth_card"].card_type.isin(card_pick)]
    fig = px.bar(
        q3, x="card_type", y="fraud_rate_pct", color="auth_method", barmode="group",
        text="fraud_rate_pct", template=TEMPLATE,
        title="No Authentication carries the highest fraud rate across every card type",
        labels={"card_type": "", "fraud_rate_pct": "Fraud rate (%)", "auth_method": "Auth method"},
    )
    fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

# =========================== BEHAVIOR & TIMING ===========================
with tab_behavior:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Velocity vs. transaction frequency")
        fig = px.scatter(
            filtered, x="txn_count_last_24h", y="velocity_score", color="is_fraud",
            color_continuous_scale=[[0, LEGIT], [1, ALERT]], template=TEMPLATE,
            title="Higher velocity is associated with greater fraud risk",
            labels={"txn_count_last_24h": "Transactions in last 24h", "velocity_score": "Velocity score", "is_fraud": "Fraud"},
            opacity=0.55,
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Fraud rate by hour of day")
        fig = px.line(
            data["q7_hourly"], x="hour", y="fraud_rate_pct", markers=True,
            template=TEMPLATE, color_discrete_sequence=[ALERT],
            title="Fraud peaks in the early-morning hours",
            labels={"hour": "Hour of day", "fraud_rate_pct": "Fraud rate (%)"},
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Channel × device type")
    q4 = data["q4_channel_device"]
    device_pick = st.multiselect(
        "Filter device types", options=sorted(q4.device_type.unique()),
        default=sorted(q4.device_type.unique()),
    )
    q4f = q4[q4.device_type.isin(device_pick)]
    fig = px.bar(
        q4f, x="channel", y="fraud_rate_pct", color="device_type", barmode="group",
        template=TEMPLATE, title="Fraud risk depends on the channel + device combination",
        labels={"channel": "", "fraud_rate_pct": "Fraud rate (%)", "device_type": "Device"},
    )
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

# ============================= MERCHANT RISK ==============================
with tab_merchant:
    st.subheader("Fraud rate by merchant category")
    q2 = data["q2_merchant"].sort_values("fraud_rate_pct", ascending=False)
    highlight = st.selectbox("Highlight a category", ["(none)"] + q2.merchant_category.tolist())
    colors = [ALERT if (highlight != "(none)" and c == highlight) else STEEL for c in q2.merchant_category]
    fig = px.bar(
        q2, x="merchant_category", y="fraud_rate_pct", text="fraud_rate_pct",
        template=TEMPLATE,
        title="Crypto Exchange, Gift Cards, and Gaming carry the highest fraud rates",
        labels={"merchant_category": "", "fraud_rate_pct": "Fraud rate (%)"},
    )
    fig.update_traces(marker_color=colors, texttemplate="%{text:.2f}%", textposition="outside")
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Merchant risk score by fraud status")
        fig = px.box(
            filtered, x="is_fraud", y="merchant_risk_score", color="is_fraud",
            color_discrete_map={0: LEGIT, 1: ALERT}, template=TEMPLATE,
            title="Fraudulent transactions skew toward higher-risk merchants",
            labels={"is_fraud": "Fraud (0=No, 1=Yes)", "merchant_risk_score": "Merchant risk score"},
        )
        fig.update_layout(showlegend=False, height=380)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Customer age vs. card age")
        fig = px.scatter(
            filtered, x="customer_age", y="card_age_months", size="amount_usd",
            color="is_fraud", color_continuous_scale=[[0, LEGIT], [1, ALERT]],
            template=TEMPLATE, opacity=0.6,
            title="Age alone does not clearly separate fraud from legitimate activity",
            labels={"customer_age": "Customer age", "card_age_months": "Card age (months)", "is_fraud": "Fraud"},
        )
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)

# ============================== EXPLORE ===============================
with tab_explore:
    st.subheader("Multi-variable view: what distinguishes fraud?")
    st.caption("A 1,000-transaction sample across six risk factors — drag any axis to brush a range.")
    q10 = data["q10_sample"]
    fig = go.Figure(
        data=go.Parcoords(
            line=dict(
                color=q10.is_fraud,
                colorscale=[[0, LEGIT], [1, ALERT]],
                showscale=True,
                colorbar=dict(title="Fraud"),
            ),
            dimensions=[
                dict(label="Amount (USD)", values=q10.amount_usd),
                dict(label="Velocity score", values=q10.velocity_score),
                dict(label="Merchant risk score", values=q10.merchant_risk_score),
                dict(label="Txns last 24h", values=q10.txn_count_last_24h),
                dict(label="Customer age", values=q10.customer_age),
                dict(label="Prior disputes", values=q10.prior_disputes),
            ],
        )
    )
    fig.update_layout(template=TEMPLATE, height=460,
                       title="Fraud tracks high amount, high velocity, and high merchant risk together")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Filtered transaction table")
    st.dataframe(
        filtered.sort_values("amount_usd", ascending=False).reset_index(drop=True),
        use_container_width=True, height=320,
    )
    st.download_button(
        "Download filtered data as CSV",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_transactions.csv",
        mime="text/csv",
    )

st.markdown("---")
st.caption(
    "Credit Card Fraud Detection · Data Visualization · Summer 2026 · "
    "Kelvin Maina Ndegwa (41974337) — companion dashboard to the analysis notebook."
)
