"""
FinRaksha AI — Employee Attrition Risk Dashboard
Palo Alto Networks · Unified Mentor Pvt. Ltd.
Author: A. Reddy Prakash
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="FinRaksha AI — Attrition Risk",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background-color: #f4f7fb; }
    .metric-card {
        background: white; border-radius: 12px;
        padding: 18px 22px;
        box-shadow: 0 2px 12px rgba(26,43,95,0.08);
        border-left: 5px solid #0e9aa7; margin-bottom: 12px;
    }
    .metric-card h3 { margin:0; font-size:13px; color:#6b7280; font-weight:600; }
    .metric-card h1 { margin:4px 0 0; font-size:28px; color:#1a2b5f; font-weight:700; }
    .metric-card.danger  { border-left-color: #e74c3c; }
    .metric-card.danger h1 { color: #e74c3c; }
    .metric-card.warning { border-left-color: #f39c12; }
    .metric-card.warning h1 { color: #f39c12; }
    .metric-card.success { border-left-color: #27ae60; }
    .metric-card.success h1 { color: #27ae60; }
    .section-title {
        font-size:18px; font-weight:700; color:#1a2b5f;
        margin:28px 0 12px; padding-bottom:8px;
        border-bottom:2px solid #0e9aa7;
    }
    div[data-testid="stSidebar"] { background-color: #1a2b5f; }
    div[data-testid="stSidebar"] * { color: white !important; }
</style>
""", unsafe_allow_html=True)

COLORS = {
    "primary": "#1a2b5f", "teal": "#0e9aa7",
    "red": "#e74c3c", "green": "#27ae60",
    "orange": "#f39c12", "purple": "#8e44ad"
}

# ─────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────
@st.cache_data
def load_data():
    try:
       df = pd.read_csv("https://raw.githubusercontent.com/reddyprakash-finraksha/employee-attrition-finraksha/main/WA_Fn-UseC_-HR-Employee-Attrition.csv")
    except FileNotFoundError:
        st.error("Dataset not found! Place 'WA_Fn-UseC_-HR-Employee-Attrition.csv' in the project folder.")
        st.stop()

    # Drop constant columns
    drop_cols = [c for c in ["EmployeeCount", "Over18", "StandardHours"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    # Risk scoring using simple heuristic (no model needed)
    df["AttritionProb"] = 0.15
    df.loc[df["OverTime"] == "Yes",        "AttritionProb"] += 0.20
    df.loc[df["JobSatisfaction"] <= 2,     "AttritionProb"] += 0.15
    df.loc[df["WorkLifeBalance"] <= 2,     "AttritionProb"] += 0.10
    df.loc[df["YearsSinceLastPromotion"] >= 5, "AttritionProb"] += 0.10
    df.loc[df["EnvironmentSatisfaction"] <= 2, "AttritionProb"] += 0.10
    df.loc[df["JobInvolvement"] <= 2,      "AttritionProb"] += 0.08
    df["AttritionProb"] = df["AttritionProb"].clip(0.05, 0.95)

    def risk_label(p):
        if p < 0.30:   return "🟢 Low Risk"
        elif p < 0.60: return "🟡 Medium Risk"
        else:          return "🔴 High Risk"

    df["RiskCategory"] = df["AttritionProb"].apply(risk_label)
    return df

# Load data
df = load_data()

# ─────────────────────────────────────────
# SIDEBAR FILTERS
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## 👥 FinRaksha AI")
    st.markdown("**Employee Attrition Risk**")
    st.markdown("*Palo Alto Networks*")
    st.markdown("---")
    st.markdown("### 🔍 Filters")

    sel_dept = st.multiselect(
        "Department",
        options=df["Department"].unique().tolist(),
        default=df["Department"].unique().tolist()
    )
    sel_role = st.multiselect(
        "Job Role",
        options=df["JobRole"].unique().tolist(),
        default=df["JobRole"].unique().tolist()
    )
    sel_gender = st.multiselect(
        "Gender",
        options=df["Gender"].unique().tolist(),
        default=df["Gender"].unique().tolist()
    )
    risk_thresh = st.slider("High-Risk Threshold (%)", 40, 80, 60, 5)

    st.markdown("---")
    st.markdown("*IBM HR Analytics Dataset*")
    st.markdown(f"*{len(df):,} employees*")

# ─────────────────────────────────────────
# APPLY FILTERS
# ─────────────────────────────────────────
fdf = df[
    df["Department"].isin(sel_dept) &
    df["JobRole"].isin(sel_role) &
    df["Gender"].isin(sel_gender)
].copy()

if fdf.empty:
    st.warning("No data matches filters. Please adjust sidebar selections.")
    st.stop()

# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────
st.markdown("""
<div style='background:linear-gradient(135deg,#1a2b5f,#0e9aa7);
            padding:28px 32px; border-radius:14px; margin-bottom:24px;'>
    <h1 style='color:white;margin:0;font-size:26px;'>
        👥 FinRaksha AI — Employee Attrition Risk Dashboard
    </h1>
    <p style='color:#b2e8ec;margin:6px 0 0;font-size:14px;'>
        Palo Alto Networks · ML-Based Predictive Attrition Intelligence
    </p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# MODULE 1: ATTRITION RISK DASHBOARD
# ─────────────────────────────────────────
st.markdown('<div class="section-title">📊 Attrition Risk Dashboard</div>',
            unsafe_allow_html=True)

total           = len(fdf)
attrited        = (fdf["Attrition"].astype(str) == "Yes").sum()
att_rate        = round(attrited / total * 100, 2)
retained        = total - attrited
ret_rate        = round(retained / total * 100, 2)
high_risk_count = (fdf["AttritionProb"] >= risk_thresh / 100).sum()
med_risk_count  = ((fdf["AttritionProb"] >= 0.30) & (fdf["AttritionProb"] < risk_thresh / 100)).sum()
low_risk_count  = (fdf["AttritionProb"] < 0.30).sum()

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(f"""<div class="metric-card danger">
        <h3>Actual Attrition Rate</h3><h1>{att_rate}%</h1></div>""",
        unsafe_allow_html=True)
with c2:
    st.markdown(f"""<div class="metric-card success">
        <h3>Retention Rate</h3><h1>{ret_rate}%</h1></div>""",
        unsafe_allow_html=True)
with c3:
    st.markdown(f"""<div class="metric-card">
        <h3>Total Employees</h3><h1>{total:,}</h1></div>""",
        unsafe_allow_html=True)
with c4:
    st.markdown(f"""<div class="metric-card danger">
        <h3>🔴 High Risk</h3><h1>{high_risk_count}</h1></div>""",
        unsafe_allow_html=True)
with c5:
    st.markdown(f"""<div class="metric-card warning">
        <h3>🟡 Medium Risk</h3><h1>{med_risk_count}</h1></div>""",
        unsafe_allow_html=True)

# Risk Distribution Charts
col1, col2 = st.columns(2)

with col1:
    risk_counts = fdf["RiskCategory"].value_counts().reset_index()
    risk_counts.columns = ["Risk", "Count"]
    fig = px.pie(risk_counts, values="Count", names="Risk",
                 color="Risk",
                 color_discrete_map={
                     "🔴 High Risk":  COLORS["red"],
                     "🟡 Medium Risk": COLORS["orange"],
                     "🟢 Low Risk":   COLORS["green"]
                 },
                 title="Overall Risk Distribution")
    fig.update_layout(height=350)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = px.histogram(fdf, x="AttritionProb", nbins=30,
                       color_discrete_sequence=[COLORS["teal"]],
                       title="Attrition Probability Distribution",
                       labels={"AttritionProb": "Attrition Probability"})
    fig.add_vline(x=risk_thresh / 100, line_dash="dash",
                  line_color=COLORS["red"],
                  annotation_text=f"High-Risk Threshold ({risk_thresh}%)")
    fig.update_layout(height=350, plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────
# MODULE 2: EMPLOYEE RISK PROFILE
# ─────────────────────────────────────────
st.markdown('<div class="section-title">🔎 Employee Risk Profile</div>',
            unsafe_allow_html=True)

if "EmployeeNumber" in fdf.columns:
    emp_ids = fdf["EmployeeNumber"].tolist()
    sel_emp = st.selectbox("Select Employee ID", emp_ids)
    emp_row = fdf[fdf["EmployeeNumber"] == sel_emp].iloc[0]
else:
    sel_idx = st.selectbox("Select Employee (Index)", list(range(len(fdf))))
    emp_row = fdf.iloc[sel_idx]

prob = float(emp_row["AttritionProb"])
risk = str(emp_row["RiskCategory"])
risk_class = "danger" if "High" in risk else ("warning" if "Medium" in risk else "success")

col_a, col_b = st.columns([1, 2])

with col_a:
    st.markdown(f"""
    <div class="metric-card {risk_class}">
        <h3>Attrition Probability</h3>
        <h1>{round(prob * 100, 1)}%</h1>
    </div>
    <div class="metric-card">
        <h3>Risk Category</h3>
        <h1 style='font-size:20px'>{risk}</h1>
    </div>
    """, unsafe_allow_html=True)

    gauge_color = COLORS["red"] if prob > 0.6 else (COLORS["orange"] if prob > 0.3 else COLORS["green"])
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(prob * 100, 1),
        title={"text": "Attrition Risk %"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar":  {"color": gauge_color},
            "steps": [
                {"range": [0, 30],   "color": "#e8f5e9"},
                {"range": [30, 60],  "color": "#fff8e1"},
                {"range": [60, 100], "color": "#fdecea"}
            ]
        }
    ))
    fig_gauge.update_layout(height=280)
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_b:
    st.markdown("**📋 Employee Profile**")
    profile_fields = ["Age", "Department", "JobRole", "MonthlyIncome",
                      "JobSatisfaction", "WorkLifeBalance", "OverTime",
                      "YearsAtCompany", "YearsInCurrentRole",
                      "YearsSinceLastPromotion", "EnvironmentSatisfaction",
                      "JobInvolvement"]
    profile_fields = [f for f in profile_fields if f in emp_row.index]
    profile_df = pd.DataFrame({
        "Field": profile_fields,
        "Value": [str(emp_row[f]) for f in profile_fields]
    })
    st.dataframe(profile_df, use_container_width=True, hide_index=True)

    st.markdown("**⚠️ Key Risk Drivers**")
    reasons = []
    if str(emp_row.get("OverTime", "No")) == "Yes":
        reasons.append("🔴 Works Overtime")
    if int(emp_row.get("JobSatisfaction", 4)) <= 2:
        reasons.append("🔴 Low Job Satisfaction")
    if int(emp_row.get("WorkLifeBalance", 4)) <= 2:
        reasons.append("🟡 Poor Work-Life Balance")
    if int(emp_row.get("YearsSinceLastPromotion", 0)) >= 4:
        reasons.append("🟡 No Promotion in 4+ Years")
    if int(emp_row.get("EnvironmentSatisfaction", 4)) <= 2:
        reasons.append("🔴 Low Environment Satisfaction")
    if not reasons:
        reasons.append("🟢 No major red flags detected")
    for r in reasons:
        st.markdown(f"- {r}")

# ─────────────────────────────────────────
# MODULE 3: DEPARTMENT-LEVEL RISK VIEW
# ─────────────────────────────────────────
st.markdown('<div class="section-title">🏢 Department-Level Risk View</div>',
            unsafe_allow_html=True)

col3, col4 = st.columns(2)

with col3:
    dept_risk = fdf.groupby("Department").agg(
        AvgRisk=("AttritionProb", "mean"),
        HighRiskCount=("AttritionProb", lambda x: (x >= risk_thresh / 100).sum()),
        Total=("AttritionProb", "count")
    ).reset_index()
    dept_risk["AvgRisk"] = (dept_risk["AvgRisk"] * 100).round(2)

    fig = px.bar(dept_risk, x="Department", y="AvgRisk",
                 color="AvgRisk",
                 color_continuous_scale=["#27ae60", "#f39c12", "#e74c3c"],
                 title="Average Attrition Risk by Department (%)",
                 text="AvgRisk")
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(height=350, plot_bgcolor="white", coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

with col4:
    role_risk = fdf.groupby("JobRole")["AttritionProb"].mean().mul(100).round(2).reset_index()
    role_risk.columns = ["JobRole", "AvgRisk"]
    role_risk = role_risk.sort_values("AvgRisk", ascending=True)
    fig = px.bar(role_risk, x="AvgRisk", y="JobRole", orientation="h",
                 color="AvgRisk",
                 color_continuous_scale=["#27ae60", "#f39c12", "#e74c3c"],
                 title="Average Attrition Risk by Job Role (%)",
                 text="AvgRisk")
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(height=400, plot_bgcolor="white", coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

st.markdown("**📋 Department Risk Summary**")
dept_risk["RiskLevel"] = pd.cut(
    dept_risk["AvgRisk"],
    bins=[0, 30, 60, 100],
    labels=["🟢 Low", "🟡 Medium", "🔴 High"]
)
st.dataframe(dept_risk, use_container_width=True, hide_index=True)

# ─────────────────────────────────────────
# MODULE 4: EXPLAINABILITY PANEL
# ─────────────────────────────────────────
st.markdown('<div class="section-title">🧠 Explainability Panel</div>',
            unsafe_allow_html=True)

col5, col6 = st.columns(2)

with col5:
    ot_df = fdf.groupby("OverTime")["Attrition"].apply(
        lambda x: (x.astype(str) == "Yes").mean() * 100
    ).round(2).reset_index()
    ot_df.columns = ["OverTime", "Attrition Rate"]
    fig = px.bar(ot_df, x="OverTime", y="Attrition Rate",
                 color="OverTime",
                 color_discrete_map={"No": COLORS["green"], "Yes": COLORS["red"]},
                 title="Attrition Rate by OverTime (%)", text="Attrition Rate")
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(height=300, plot_bgcolor="white", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

with col6:
    js_df = fdf.groupby("JobSatisfaction")["Attrition"].apply(
        lambda x: (x.astype(str) == "Yes").mean() * 100
    ).round(2).reset_index()
    js_df.columns = ["JobSatisfaction", "Attrition Rate"]
    fig = px.bar(js_df, x="JobSatisfaction", y="Attrition Rate",
                 color="Attrition Rate",
                 color_continuous_scale=["#27ae60", "#e74c3c"],
                 title="Attrition by Job Satisfaction (1=Low, 4=High)",
                 text="Attrition Rate")
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(height=300, plot_bgcolor="white", coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

# What-If Explorer
st.markdown("**🔮 What-If Scenario Explorer**")
st.info("Adjust parameters to estimate attrition risk.")

w1, w2, w3, w4 = st.columns(4)
with w1: wi_overtime    = st.selectbox("OverTime", ["No", "Yes"])
with w2: wi_jobsat      = st.slider("Job Satisfaction", 1, 4, 3)
with w3: wi_wlb         = st.slider("Work-Life Balance", 1, 4, 3)
with w4: wi_promo_years = st.slider("Years Since Promotion", 0, 15, 2)

base_risk = 0.15
if wi_overtime == "Yes": base_risk += 0.20
if wi_jobsat <= 2:       base_risk += 0.15
if wi_wlb <= 2:          base_risk += 0.10
if wi_promo_years >= 5:  base_risk += 0.10
base_risk = min(base_risk, 0.95)

risk_color = COLORS["red"] if base_risk > 0.6 else (COLORS["orange"] if base_risk > 0.3 else COLORS["green"])
risk_label_str = "🔴 High Risk" if base_risk > 0.6 else ("🟡 Medium Risk" if base_risk > 0.3 else "🟢 Low Risk")

st.markdown(f"""
<div style='background:{risk_color}22; border-left:5px solid {risk_color};
            padding:16px; border-radius:8px; margin-top:8px;'>
    <b style='color:{risk_color}; font-size:18px;'>
        Estimated Attrition Risk: {round(base_risk * 100, 1)}% — {risk_label_str}
    </b>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# HIGH-RISK EMPLOYEE TABLE
# ─────────────────────────────────────────
st.markdown('<div class="section-title">🚨 High-Risk Employee List</div>',
            unsafe_allow_html=True)

display_cols = ["Department", "JobRole", "Age", "MonthlyIncome", "OverTime",
                "JobSatisfaction", "YearsAtCompany", "AttritionProb", "RiskCategory"]
display_cols = [c for c in display_cols if c in fdf.columns]

high_risk_df = fdf[fdf["AttritionProb"] >= risk_thresh / 100].sort_values(
    "AttritionProb", ascending=False
)[display_cols].copy()
high_risk_df["AttritionProb"] = (high_risk_df["AttritionProb"] * 100).round(1).astype(str) + "%"

st.warning(f"⚠️ {len(high_risk_df)} employees above {risk_thresh}% risk threshold")
st.dataframe(high_risk_df, use_container_width=True, hide_index=True)

# Raw Data
with st.expander("🔍 View Filtered Raw Data"):
    st.dataframe(fdf, use_container_width=True)
    st.caption(f"Showing {len(fdf):,} employees")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#6b7280; font-size:13px;'>
    👥 FinRaksha AI · Built by A. Reddy Prakash · Unified Mentor Pvt. Ltd. · Palo Alto Networks
</div>
""", unsafe_allow_html=True)