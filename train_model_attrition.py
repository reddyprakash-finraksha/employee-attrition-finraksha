"""
FinRaksha AI — Employee Attrition: Model Training
Logistic Regression + Random Forest + XGBoost + SMOTE + SHAP + Risk Scoring
Author: A. Reddy Prakash
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score,
    ConfusionMatrixDisplay, roc_curve
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import shap
import joblib

from analysis import load_and_validate, preprocess, engineer_features

# ─────────────────────────────────────────
# 1. LOAD & PREPARE
# ─────────────────────────────────────────
print("=" * 60)
print("  FinRaksha AI — Employee Attrition Model Training")
print("=" * 60)

df_raw = load_and_validate()
df     = preprocess(df_raw.copy())
df     = engineer_features(df)

X = df.drop("Attrition", axis=1)
y = df["Attrition"]

print(f"\n[INFO] Features  : {X.shape[1]}")
print(f"[INFO] Class dist: {y.value_counts().to_dict()}")

# ─────────────────────────────────────────
# 2. TRAIN / TEST SPLIT
# ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ─────────────────────────────────────────
# 3. SMOTE
# ─────────────────────────────────────────
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"\n[INFO] After SMOTE: {pd.Series(y_train_sm).value_counts().to_dict()}")

# ─────────────────────────────────────────
# 4. FEATURE SCALING (for Logistic Regression)
# ─────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_sm)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────
# 5. MODEL TRAINING
# ─────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=8,
                                                   random_state=42, n_jobs=-1),
    "XGBoost":             XGBClassifier(n_estimators=300, max_depth=5,
                                          learning_rate=0.05, subsample=0.8,
                                          colsample_bytree=0.8,
                                          use_label_encoder=False,
                                          eval_metric="auc", random_state=42)
}

results = {}
print("\n" + "=" * 60)
print("  MODEL EVALUATION RESULTS")
print("=" * 60)

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_sc, y_train_sm)
        y_pred      = model.predict(X_test_sc)
        y_pred_prob = model.predict_proba(X_test_sc)[:, 1]
    else:
        model.fit(X_train_sm, y_train_sm)
        y_pred      = model.predict(X_test)
        y_pred_prob = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_pred_prob)
    results[name] = {"model": model, "auc": auc,
                     "y_pred": y_pred, "y_pred_prob": y_pred_prob}

    print(f"\n  [{name}]")
    print(f"  ROC-AUC : {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Retained","Attrited"]))

# ─────────────────────────────────────────
# 6. BEST MODEL = XGBoost
# ─────────────────────────────────────────
best_name  = max(results, key=lambda k: results[k]["auc"])
best       = results[best_name]
best_model = best["model"]
print(f"\n[BEST MODEL] {best_name} — AUC: {best['auc']:.4f}")

# ─────────────────────────────────────────
# 7. EVALUATION PLOTS
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(20, 5))
fig.suptitle("FinRaksha AI — Model Evaluation · Employee Attrition",
             fontsize=14, fontweight="bold", color="#1a2b5f")

# Confusion Matrix
ConfusionMatrixDisplay.from_predictions(
    y_test, best["y_pred"],
    display_labels=["Retained","Attrited"],
    cmap="Blues", ax=axes[0]
)
axes[0].set_title(f"Confusion Matrix — {best_name}", fontweight="bold")

# ROC Curves — all models
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_pred_prob"])
    axes[1].plot(fpr, tpr, lw=2, label=f"{name} (AUC={res['auc']:.3f})")
axes[1].plot([0,1],[0,1],"k--",lw=1)
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].set_title("ROC Curves — All Models", fontweight="bold")
axes[1].legend(loc="lower right")
axes[1].grid(True, alpha=0.3)

# AUC Comparison Bar
names = list(results.keys())
aucs  = [results[n]["auc"] for n in names]
colors = ["#0e9aa7","#1a2b5f","#e74c3c"]
axes[2].bar(names, aucs, color=colors, edgecolor="white")
axes[2].set_title("ROC-AUC Comparison", fontweight="bold")
axes[2].set_ylabel("AUC Score")
axes[2].set_ylim(0.5, 1.0)
for i,v in enumerate(aucs):
    axes[2].text(i, v+0.005, f"{v:.3f}", ha="center", fontweight="bold")

plt.tight_layout()
plt.savefig("model_evaluation.png", dpi=150, bbox_inches="tight")
print("[SAVED] model_evaluation.png")
plt.show()

# ─────────────────────────────────────────
# 8. FEATURE IMPORTANCE (Random Forest)
# ─────────────────────────────────────────
rf_model  = results["Random Forest"]["model"]
feat_imp  = pd.Series(rf_model.feature_importances_,
                       index=X_train_sm.columns).sort_values(ascending=False)[:20]

fig2, ax2 = plt.subplots(figsize=(12, 6))
feat_imp.plot(kind="bar", color="#0e9aa7", edgecolor="white", ax=ax2)
ax2.set_title("Random Forest — Top 20 Feature Importances",
              fontweight="bold", color="#1a2b5f")
ax2.set_ylabel("Importance Score")
ax2.set_xticklabels(ax2.get_xticklabels(), rotation=40, ha="right")
ax2.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
print("[SAVED] feature_importance.png")
plt.show()

# ─────────────────────────────────────────
# 9. SHAP EXPLAINABILITY (XGBoost)
# ─────────────────────────────────────────
print("\n[INFO] Computing SHAP values...")
xgb_model   = results["XGBoost"]["model"]
explainer   = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test)

shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.title("SHAP — Global Feature Impact on Attrition", fontweight="bold", color="#1a2b5f")
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150, bbox_inches="tight")
print("[SAVED] shap_summary.png")
plt.show()

shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.savefig("shap_beeswarm.png", dpi=150, bbox_inches="tight")
print("[SAVED] shap_beeswarm.png")
plt.show()

# ─────────────────────────────────────────
# 10. RISK SCORING FRAMEWORK
# ─────────────────────────────────────────
print("\n[INFO] Generating Risk Scores...")

risk_df = X_test.copy()
risk_df["AttritionProbability"] = results["XGBoost"]["y_pred_prob"]
risk_df["ActualAttrition"]      = y_test.values
risk_df["EmployeeID"]           = range(1, len(risk_df)+1)

def assign_risk(prob):
    if prob < 0.30:   return "🟢 Low Risk"
    elif prob < 0.60: return "🟡 Medium Risk"
    else:             return "🔴 High Risk"

risk_df["RiskCategory"] = risk_df["AttritionProbability"].apply(assign_risk)

print(f"\n[RISK DISTRIBUTION]:\n{risk_df['RiskCategory'].value_counts()}")
print(f"\nTop 10 High-Risk Employees:")
print(risk_df.nlargest(10, "AttritionProbability")[
    ["EmployeeID","AttritionProbability","RiskCategory","ActualAttrition"]
])

risk_df.to_csv("employee_risk_scores.csv", index=False)
print("\n[SAVED] employee_risk_scores.csv")

# ─────────────────────────────────────────
# 11. SAVE MODELS
# ─────────────────────────────────────────
joblib.dump(xgb_model, "attrition_xgb_model.pkl")
joblib.dump(rf_model,  "attrition_rf_model.pkl")
joblib.dump(scaler,    "attrition_scaler.pkl")
joblib.dump(list(X.columns), "feature_columns.pkl")

print("\n[SAVED] attrition_xgb_model.pkl")
print("[SAVED] attrition_rf_model.pkl")
print("[SAVED] attrition_scaler.pkl")
print("[SAVED] feature_columns.pkl")
print(f"\n[DONE] Best Model: {best_name} | AUC: {best['auc']:.4f}")
print("[DONE] Run: streamlit run app.py")
