# 👥 FinRaksha AI — Employee Attrition Prediction & Risk Scoring
### Palo Alto Networks · Unified Mentor Pvt. Ltd. Internship Project
### Author: A. Reddy Prakash · B.Tech AI & ML · Jain University

---

## 📁 Project Structure

```
attrition_project/
├── WA_Fn-UseC_-HR-Employee-Attrition.csv  ← Dataset (IBM HR - Kaggle)
├── analysis.py       ← EDA, Preprocessing, Feature Engineering
├── train_model.py    ← Logistic Regression + Random Forest + XGBoost + SMOTE + SHAP
├── app.py            ← Streamlit Dashboard (4 Modules)
├── requirements.txt  ← Dependencies
└── README.md         ← This file
```

---

## 🚀 How to Run

```bash
# Step 1 - Install
pip install -r requirements.txt

# Step 2 - EDA
python analysis.py

# Step 3 - Train Models
python train_model.py

# Step 4 - Dashboard
streamlit run app.py
```

---

## 📊 Dashboard Modules
| Module | Content |
|--------|---------|
| Module 1 | Attrition Risk Dashboard — KPIs, Risk Distribution |
| Module 2 | Employee Risk Profile — Individual Gauge + Reason Codes |
| Module 3 | Department-Level Risk View — By Dept & Role |
| Module 4 | Explainability Panel — Feature Impact + What-If Explorer |

---

## 🤖 Models
| Model | Purpose |
|-------|---------|
| Logistic Regression | Interpretability baseline |
| Random Forest | Feature importance |
| XGBoost | Best AUC — used for risk scoring |
| SMOTE | Class imbalance handling |
| SHAP | Explainability |

---

## 🎯 Risk Scoring
| Category | Threshold |
|----------|-----------|
| 🟢 Low Risk | < 30% |
| 🟡 Medium Risk | 30–60% |
| 🔴 High Risk | > 60% |

---

## Dataset
IBM HR Analytics — Kaggle
Search: "IBM HR Analytics Employee Attrition"
File: WA_Fn-UseC_-HR-Employee-Attrition.csv
