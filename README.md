# 👥 HR Analytics — Attrition Dashboard

An interactive Streamlit dashboard for HR attrition analysis using the IBM HR Analytics dataset.

## Features
- **Overview** — KPI cards + attrition by department and job role
- **EDA** — Key driver charts, income distribution, correlation heatmap
- **ML Model** — Random Forest with ROC curve, confusion matrix, feature importances
- **Risk Scores** — Per-employee risk scoring with downloadable high-risk list

---

## 🚀 Deploy to Streamlit Cloud (Free)

### Step 1 — Push to GitHub
```bash
git init
git add .
git commit -m "Initial HR Analytics dashboard"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/hr-analytics-dashboard.git
git push -u origin main
```

### Step 2 — Connect to Streamlit Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io)
2. Sign in with GitHub
3. Click **"New app"**
4. Select your repository and set:
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Click **"Deploy"** — done! 🎉

---

## 🖥️ Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📂 Project Structure

```
hr-analytics-dashboard/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## 📊 Dataset

Upload the **IBM HR Analytics Employee Attrition & Performance** CSV.
Download it from [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset).
