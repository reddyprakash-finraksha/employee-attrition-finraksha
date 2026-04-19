"""
FinRaksha AI — ML-Based Employee Attrition Prediction & Risk Scoring
Palo Alto Networks · Unified Mentor Pvt. Ltd.
Author: A. Reddy Prakash
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

PALETTE = ["#1a2b5f", "#0e9aa7", "#e74c3c", "#f39c12", "#27ae60", "#8e44ad"]

# ─────────────────────────────────────────
# 1. DATA INGESTION & VALIDATION
# ─────────────────────────────────────────

def load_and_validate(filepath="WA_Fn-UseC_-HR-Employee-Attrition.csv"):
    df = pd.read_csv(filepath)
    print("=" * 60)
    print("  FinRaksha AI — Employee Attrition Analytics")
    print("=" * 60)
    print(f"\n[INFO] Shape       : {df.shape}")
    print(f"[INFO] Null values :\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"\n[INFO] Attrition distribution:\n{df['Attrition'].value_counts()}")

    # Drop useless constant columns
    drop_cols = [c for c in ["EmployeeCount","Over18","StandardHours"] if c in df.columns]
    df = df.drop(columns=drop_cols)
    print(f"[INFO] Dropped constant columns: {drop_cols}")
    return df


# ─────────────────────────────────────────
# 2. DATA CLEANING & PREPROCESSING
# ─────────────────────────────────────────

def preprocess(df):
    df = df.copy()
    df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})
    df["OverTime"]  = df["OverTime"].map({"Yes": 1, "No": 0})
    df["Gender"]    = df["Gender"].map({"Male": 1, "Female": 0})

    cat_cols = ["BusinessTravel","Department","EducationField","JobRole","MaritalStatus"]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    print(f"\n[INFO] After encoding — Shape: {df.shape}")
    return df


# ─────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────

def engineer_features(df):
    df["IncomeExperienceRatio"] = df["MonthlyIncome"] / (df["TotalWorkingYears"] + 1)
    df["PromotionDelay"]        = df["YearsSinceLastPromotion"] - df["YearsInCurrentRole"]
    df["EngagementScore"]       = (
        df["JobSatisfaction"] + df["EnvironmentSatisfaction"] +
        df["RelationshipSatisfaction"] + df["JobInvolvement"]
    ) / 4
    df["WorkloadStress"] = ((df["OverTime"] == 1) & (df["WorkLifeBalance"] <= 2)).astype(int)
    print("\n[INFO] Feature Engineering complete: IncomeExperienceRatio, PromotionDelay, EngagementScore, WorkloadStress")
    return df


# ─────────────────────────────────────────
# 4. EDA VISUALIZATION
# ─────────────────────────────────────────

def plot_eda(df_raw, save=True):
    fig, axes = plt.subplots(3, 3, figsize=(20, 16))
    fig.suptitle("FinRaksha AI — Employee Attrition EDA · Palo Alto Networks",
                 fontsize=16, fontweight="bold", color="#1a2b5f", y=1.01)
    fig.patch.set_facecolor("#f9fbfc")

    def att_rate(series):
        return (series == "Yes").mean() * 100

    # 1. Overall attrition pie
    ax = axes[0,0]
    counts = df_raw["Attrition"].value_counts()
    ax.pie(counts, labels=["Retained","Attrited"],
           colors=["#0e9aa7","#e74c3c"], autopct="%1.1f%%",
           startangle=90, textprops={"fontsize":12})
    ax.set_title("Overall Attrition", fontweight="bold")

    # 2. By Department
    ax = axes[0,1]
    dept = df_raw.groupby("Department")["Attrition"].apply(att_rate).round(2)
    ax.bar(dept.index, dept.values, color=PALETTE[:3], edgecolor="white")
    ax.set_title("Attrition by Department (%)", fontweight="bold")
    for i,v in enumerate(dept.values): ax.text(i, v+0.3, f"{v}%", ha="center", fontweight="bold")

    # 3. OverTime
    ax = axes[0,2]
    ot = df_raw.groupby("OverTime")["Attrition"].apply(att_rate).round(2)
    ax.bar(ot.index, ot.values, color=["#27ae60","#e74c3c"])
    ax.set_title("Attrition by OverTime (%)", fontweight="bold")
    for i,v in enumerate(ot.values): ax.text(i, v+0.3, f"{v}%", ha="center", fontweight="bold")

    # 4. Age distribution
    ax = axes[1,0]
    for label, grp in df_raw.groupby("Attrition"):
        ax.hist(grp["Age"], bins=20, alpha=0.6,
                color="#e74c3c" if label=="Yes" else "#0e9aa7", label=label)
    ax.set_title("Age Distribution by Attrition", fontweight="bold")
    ax.set_xlabel("Age"); ax.legend()

    # 5. Monthly Income
    ax = axes[1,1]
    for label, grp in df_raw.groupby("Attrition"):
        ax.hist(grp["MonthlyIncome"], bins=20, alpha=0.6,
                color="#e74c3c" if label=="Yes" else "#0e9aa7", label=label)
    ax.set_title("Monthly Income by Attrition", fontweight="bold")
    ax.set_xlabel("Monthly Income"); ax.legend()

    # 6. Job Satisfaction
    ax = axes[1,2]
    js = df_raw.groupby("JobSatisfaction")["Attrition"].apply(att_rate).round(2)
    ax.bar(js.index.astype(str), js.values, color=PALETTE[2:6])
    ax.set_title("Attrition by Job Satisfaction", fontweight="bold")
    ax.set_xlabel("1=Low → 4=High")
    for i,v in enumerate(js.values): ax.text(i, v+0.3, f"{v}%", ha="center", fontweight="bold")

    # 7. Work-Life Balance
    ax = axes[2,0]
    wlb = df_raw.groupby("WorkLifeBalance")["Attrition"].apply(att_rate).round(2)
    ax.bar(wlb.index.astype(str), wlb.values, color="#8e44ad")
    ax.set_title("Attrition by Work-Life Balance", fontweight="bold")
    ax.set_xlabel("1=Poor → 4=Excellent")
    for i,v in enumerate(wlb.values): ax.text(i, v+0.3, f"{v}%", ha="center", fontweight="bold")

    # 8. Years at Company
    ax = axes[2,1]
    for label, grp in df_raw.groupby("Attrition"):
        ax.hist(grp["YearsAtCompany"], bins=15, alpha=0.6,
                color="#e74c3c" if label=="Yes" else "#0e9aa7", label=label)
    ax.set_title("Years at Company by Attrition", fontweight="bold")
    ax.legend()

    # 9. Marital Status
    ax = axes[2,2]
    ms = df_raw.groupby("MaritalStatus")["Attrition"].apply(att_rate).round(2)
    ax.bar(ms.index, ms.values, color=PALETTE[:3])
    ax.set_title("Attrition by Marital Status (%)", fontweight="bold")
    for i,v in enumerate(ms.values): ax.text(i, v+0.3, f"{v}%", ha="center", fontweight="bold")

    plt.tight_layout()
    if save:
        plt.savefig("attrition_eda.png", dpi=150, bbox_inches="tight")
        print("[SAVED] attrition_eda.png")
    plt.show()


def plot_correlation(df, save=True):
    num_cols = df.select_dtypes(include=[np.number]).columns[:15]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn",
                linewidths=0.5, ax=ax, center=0)
    ax.set_title("Feature Correlation Matrix", fontweight="bold", fontsize=14, color="#1a2b5f")
    plt.tight_layout()
    if save:
        plt.savefig("correlation_heatmap.png", dpi=150, bbox_inches="tight")
        print("[SAVED] correlation_heatmap.png")
    plt.show()


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

if __name__ == "__main__":
    df_raw = load_and_validate()
    plot_eda(df_raw)

    df = preprocess(df_raw.copy())
    df = engineer_features(df)
    plot_correlation(df)

    df.to_csv("attrition_cleaned.csv", index=False)
    print("\n[SAVED] attrition_cleaned.csv")
    print("[DONE] Run: python train_model.py")
