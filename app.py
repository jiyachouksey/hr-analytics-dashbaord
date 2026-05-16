import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="HR Analytics Dashboard",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Theme Colors ──────────────────────────────────────────────
DARK_BG = "#1C1C2E"
CARD_BG = "#252542"
BLUE    = "#4F8EF7"
PINK    = "#E05C97"
TEAL    = "#2EC4B6"
GOLD    = "#FFD166"
TEXT    = "#E0E0E0"
GRID    = "#3A3A5C"

plt.rcParams.update({
    'figure.facecolor': DARK_BG, 'axes.facecolor': CARD_BG,
    'axes.edgecolor': GRID, 'axes.labelcolor': TEXT,
    'xtick.color': TEXT, 'ytick.color': TEXT,
    'text.color': TEXT, 'grid.color': GRID,
    'grid.linestyle': '--', 'grid.alpha': 0.4,
    'font.family': 'DejaVu Sans',
})

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #1C1C2E; }
    .block-container { padding-top: 1.5rem; }
    .metric-card {
        background: #252542; border-radius: 12px;
        padding: 20px; text-align: center;
        border: 1px solid #3A3A5C;
    }
    .metric-value { font-size: 2.2rem; font-weight: 700; }
    .metric-label { font-size: 0.85rem; color: #A0A0C0; margin-top: 4px; }
    h1, h2, h3 { color: #E0E0E0 !important; }
    .stSelectbox label, .stFileUploader label { color: #E0E0E0 !important; }
    .stTabs [data-baseweb="tab"] { color: #A0A0C0; }
    .stTabs [aria-selected="true"] { color: #4F8EF7 !important; }
    section[data-testid="stSidebar"] { background: #252542; }
</style>
""", unsafe_allow_html=True)

# ── Data Loading ──────────────────────────────────────────────
@st.cache_data
def load_and_process(file):
    df = pd.read_csv(file)

    # Drop constant columns
    drop_cols = [c for c in ["EmployeeCount","Over18","StandardHours","EmployeeNumber"] if c in df.columns]
    df.drop(columns=drop_cols, inplace=True)

    # Ordinal label maps
    sat_map  = {1:'Low',2:'Medium',3:'High',4:'Very High'}
    wlb_map  = {1:'Bad',2:'Good',3:'Better',4:'Best'}
    edu_map  = {1:'Below College',2:'College',3:'Bachelor',4:'Master',5:'Doctor'}
    perf_map = {1:'Low',2:'Good',3:'Excellent',4:'Outstanding'}

    df['JobSatisfaction_Label']        = df['JobSatisfaction'].map(sat_map)
    df['EnvironmentSatisfaction_Label']= df['EnvironmentSatisfaction'].map(sat_map)
    df['WorkLifeBalance_Label']        = df['WorkLifeBalance'].map(wlb_map)
    df['Education_Label']              = df['Education'].map(edu_map)
    df['PerformanceRating_Label']      = df['PerformanceRating'].map(perf_map)

    # Feature engineering
    df['AttritionBinary']  = (df['Attrition'] == 'Yes').astype(int)
    df['IncomePerYearExp'] = (df['MonthlyIncome'] / (df['TotalWorkingYears'] + 1)).round(2)
    df['OverTimeFlag']     = (df['OverTime'] == 'Yes').astype(int)
    df['TenureGroup']      = pd.cut(df['YearsAtCompany'],
                                    bins=[-1,1,3,7,15,100],
                                    labels=['0–1 yr','2–3 yr','4–7 yr','8–15 yr','15+ yr'])
    df['AgeGroup']         = pd.cut(df['Age'],
                                    bins=[17,25,35,45,60],
                                    labels=['18–25','26–35','36–45','46–60'])
    df['IncomeGroup']      = pd.cut(df['MonthlyIncome'],
                                    bins=[0,3000,6000,10000,25000],
                                    labels=['Low','Medium','High','Very High'])
    return df

@st.cache_resource
def train_model(df):
    df_ml = df.copy()
    drop_label = ['JobSatisfaction_Label','EnvironmentSatisfaction_Label',
                  'WorkLifeBalance_Label','Education_Label','PerformanceRating_Label',
                  'TenureGroup','AgeGroup','IncomeGroup','Attrition','IncomePerYearExp']
    df_ml.drop(columns=[c for c in drop_label if c in df_ml.columns], inplace=True)

    le = LabelEncoder()
    for col in df_ml.select_dtypes('object').columns:
        df_ml[col] = le.fit_transform(df_ml[col].astype(str))

    X = df_ml.drop('AttritionBinary', axis=1)
    y = df_ml['AttritionBinary']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=5,
        class_weight='balanced', random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(rf, X, y, cv=cv, scoring='roc_auc')

    return rf, X, y, X_test, y_test, y_pred, y_prob, cv_scores

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 👥 HR Analytics")
    st.markdown("---")
    uploaded = st.file_uploader("Upload IBM HR CSV", type=["csv"])
    st.markdown("---")
    st.markdown("**Filters** (apply to EDA tab)")

# ── Main Content ──────────────────────────────────────────────
st.markdown("# 👥 HR Analytics — Attrition Dashboard")

if uploaded is None:
    st.info("👈 Upload the IBM HR Analytics CSV file from the sidebar to get started.")
    st.markdown("""
    **Expected columns include:** `Age`, `Attrition`, `Department`, `JobRole`, `MonthlyIncome`,
    `OverTime`, `YearsAtCompany`, `JobSatisfaction`, `PerformanceRating`, etc.

    You can download a sample dataset from
    [Kaggle — IBM HR Analytics](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset).
    """)
    st.stop()

df = load_and_process(uploaded)

# Sidebar filters
with st.sidebar:
    depts = st.multiselect("Department", df['Department'].unique(), default=list(df['Department'].unique()))
    genders = st.multiselect("Gender", df['Gender'].unique(), default=list(df['Gender'].unique()))

dff = df[df['Department'].isin(depts) & df['Gender'].isin(genders)]

# ── TABS ──────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🔍 EDA", "🤖 ML Model", "⚠️ Risk Scores"])

# ════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Key Metrics")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:{BLUE}">{len(dff):,}</div>
            <div class="metric-label">Total Employees</div></div>""", unsafe_allow_html=True)
    with c2:
        rate = dff['AttritionBinary'].mean()
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:{PINK}">{rate:.1%}</div>
            <div class="metric-label">Attrition Rate</div></div>""", unsafe_allow_html=True)
    with c3:
        avg_inc = dff['MonthlyIncome'].mean()
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:{TEAL}">${avg_inc:,.0f}</div>
            <div class="metric-label">Avg Monthly Income</div></div>""", unsafe_allow_html=True)
    with c4:
        avg_ten = dff['YearsAtCompany'].mean()
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:{GOLD}">{avg_ten:.1f} yrs</div>
            <div class="metric-label">Avg Tenure</div></div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Attrition by Department & Job Role")

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.patch.set_facecolor(DARK_BG)

    dept_attr = dff.groupby('Department')['AttritionBinary'].mean().sort_values()
    colors_d = [PINK if v == dept_attr.max() else BLUE for v in dept_attr.values]
    bars = axes[0].barh(dept_attr.index, dept_attr.values * 100, color=colors_d, edgecolor='none', height=0.55)
    axes[0].set_xlabel('Attrition Rate (%)')
    axes[0].set_title('By Department', fontweight='bold')
    axes[0].axvline(dff['AttritionBinary'].mean()*100, color=GOLD, linestyle='--', lw=1.5, label='Avg')
    axes[0].legend(facecolor=CARD_BG, edgecolor=GRID)
    axes[0].grid(axis='x')
    for bar, val in zip(bars, dept_attr.values):
        axes[0].text(val*100+0.3, bar.get_y()+bar.get_height()/2, f'{val:.1%}', va='center', fontsize=10)

    role_attr = dff.groupby('JobRole')['AttritionBinary'].mean().sort_values()
    colors_r = [PINK if v >= 0.20 else BLUE for v in role_attr.values]
    axes[1].barh(role_attr.index, role_attr.values*100, color=colors_r, edgecolor='none', height=0.55)
    axes[1].set_xlabel('Attrition Rate (%)')
    axes[1].set_title('By Job Role', fontweight='bold')
    axes[1].axvline(dff['AttritionBinary'].mean()*100, color=GOLD, linestyle='--', lw=1.5)
    axes[1].grid(axis='x')
    hp = mpatches.Patch(color=PINK, label='High Risk (≥20%)')
    np_ = mpatches.Patch(color=BLUE, label='Normal Risk')
    axes[1].legend(handles=[hp, np_], facecolor=CARD_BG, edgecolor=GRID)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════════════════════════
# TAB 2 — EDA
# ════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Key Attrition Drivers")

    def plot_cat_attrition(ax, col, title, data, colors=None):
        grp = data.groupby(col)['AttritionBinary'].mean().sort_values(ascending=False)
        if colors is None:
            colors = [PINK if v == grp.max() else BLUE for v in grp.values]
        bars = ax.bar(grp.index, grp.values*100, color=colors, edgecolor='none', width=0.6)
        ax.set_title(title, fontweight='bold', pad=10)
        ax.set_ylabel('Attrition Rate (%)')
        ax.axhline(data['AttritionBinary'].mean()*100, color=GOLD, linestyle='--', lw=1.5)
        ax.grid(axis='y')
        for bar, val in zip(bars, grp.values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,
                    f'{val:.0%}', ha='center', va='bottom', fontsize=9)
        ax.set_xticklabels(grp.index, rotation=20, ha='right', fontsize=9)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.patch.set_facecolor(DARK_BG)
    fig.suptitle("Key Attrition Drivers", fontsize=16, fontweight='bold', y=1.01)

    plot_cat_attrition(axes[0][0], 'OverTime', 'Overtime vs Attrition', dff)
    plot_cat_attrition(axes[0][1], 'MaritalStatus', 'Marital Status vs Attrition', dff)
    plot_cat_attrition(axes[0][2], 'BusinessTravel', 'Business Travel vs Attrition', dff)
    plot_cat_attrition(axes[1][0], 'JobSatisfaction_Label', 'Job Satisfaction vs Attrition', dff,
                       colors=[PINK, PINK, BLUE, BLUE])
    plot_cat_attrition(axes[1][1], 'WorkLifeBalance_Label', 'Work-Life Balance vs Attrition', dff)
    plot_cat_attrition(axes[1][2], 'TenureGroup', 'Tenure Group vs Attrition', dff)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.markdown("### Income Distribution")

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.patch.set_facecolor(DARK_BG)

    for label, color in [('No', BLUE), ('Yes', PINK)]:
        subset = dff[dff['Attrition'] == label]['MonthlyIncome']
        axes[0].hist(subset, bins=40, color=color, alpha=0.65,
                     label=f'Attrition: {label}', edgecolor='none', density=True)
    axes[0].set_title('Monthly Income by Attrition', fontweight='bold')
    axes[0].set_xlabel('Monthly Income ($)')
    axes[0].set_ylabel('Density')
    axes[0].legend(facecolor=CARD_BG, edgecolor=GRID)
    axes[0].grid(axis='y')

    dept_jl = dff.groupby(['Department','JobLevel'])['MonthlyIncome'].mean().unstack()
    dept_jl.plot(kind='bar', ax=axes[1], colormap='cool', edgecolor='none', width=0.7)
    axes[1].set_title('Avg Income by Dept & Job Level', fontweight='bold')
    axes[1].set_xlabel('Department')
    axes[1].set_ylabel('Avg Monthly Income ($)')
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=15, ha='right')
    axes[1].legend(title='Job Level', facecolor=CARD_BG, edgecolor=GRID)
    axes[1].grid(axis='y')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.markdown("### Correlation Heatmap")

    num_features = ['Age','MonthlyIncome','YearsAtCompany','YearsInCurrentRole',
                    'TotalWorkingYears','JobSatisfaction','EnvironmentSatisfaction',
                    'WorkLifeBalance','JobInvolvement','PercentSalaryHike',
                    'TrainingTimesLastYear','DistanceFromHome','AttritionBinary',
                    'OverTimeFlag','JobLevel','StockOptionLevel']
    num_features = [f for f in num_features if f in dff.columns]

    fig, ax = plt.subplots(figsize=(14, 10))
    fig.patch.set_facecolor(DARK_BG)
    corr = dff[num_features].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0, annot=True,
                fmt='.2f', annot_kws={'size': 8}, linewidths=0.5,
                linecolor=DARK_BG, ax=ax, vmin=-1, vmax=1)
    ax.set_title('Feature Correlation Matrix', fontweight='bold', fontsize=14)
    ax.set_facecolor(CARD_BG)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════════════════════════
# TAB 3 — ML MODEL
# ════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Random Forest — Attrition Prediction")

    with st.spinner("Training model..."):
        rf, X, y, X_test, y_test, y_pred, y_prob, cv_scores = train_model(df)

    auc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred,
                                   target_names=['Retained','Attrited'],
                                   output_dict=True)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:{BLUE}">{auc:.3f}</div>
            <div class="metric-label">ROC-AUC (Test)</div></div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:{TEAL}">{cv_scores.mean():.3f}</div>
            <div class="metric-label">CV AUC (Mean)</div></div>""", unsafe_allow_html=True)
    with m3:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:{GOLD}">{report['Attrited']['precision']:.3f}</div>
            <div class="metric-label">Precision (Attrited)</div></div>""", unsafe_allow_html=True)
    with m4:
        st.markdown(f"""<div class="metric-card">
            <div class="metric-value" style="color:{PINK}">{report['Attrited']['recall']:.3f}</div>
            <div class="metric-label">Recall (Attrited)</div></div>""", unsafe_allow_html=True)

    st.markdown("---")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor(DARK_BG)
    fig.suptitle("Random Forest — Model Performance", fontsize=16, fontweight='bold', y=1.02)

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    axes[0].plot(fpr, tpr, color=BLUE, lw=2.5, label=f'RF (AUC={auc:.3f})')
    axes[0].plot([0,1],[0,1], color=GRID, lw=1.5, linestyle='--', label='Random')
    axes[0].fill_between(fpr, tpr, alpha=0.15, color=BLUE)
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curve', fontweight='bold')
    axes[0].legend(facecolor=CARD_BG, edgecolor=GRID)
    axes[0].grid()

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=['Retained','Attrited'])
    disp.plot(ax=axes[1], cmap='Blues', colorbar=False)
    axes[1].set_title('Confusion Matrix', fontweight='bold')
    axes[1].set_facecolor(CARD_BG)

    # Feature Importance
    importances = pd.Series(rf.feature_importances_, index=X.columns)
    top15 = importances.nlargest(15).sort_values()
    colors_fi = [PINK if v >= top15.quantile(0.75) else BLUE for v in top15.values]
    axes[2].barh(top15.index, top15.values, color=colors_fi, edgecolor='none', height=0.65)
    axes[2].set_title('Top 15 Feature Importances', fontweight='bold')
    axes[2].set_xlabel('Importance Score')
    axes[2].grid(axis='x')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ════════════════════════════════════════════════════════════════
# TAB 4 — RISK SCORES
# ════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### Employee Risk Scores")

    with st.spinner("Scoring employees..."):
        rf_model, X_all, y_all, _, _, _, _, _ = train_model(df)

    df_ml_full = df.copy()
    drop_label = ['JobSatisfaction_Label','EnvironmentSatisfaction_Label',
                  'WorkLifeBalance_Label','Education_Label','PerformanceRating_Label',
                  'TenureGroup','AgeGroup','IncomeGroup','Attrition','IncomePerYearExp']
    df_ml_full.drop(columns=[c for c in drop_label if c in df_ml_full.columns], inplace=True)
    le2 = LabelEncoder()
    for col in df_ml_full.select_dtypes('object').columns:
        df_ml_full[col] = le2.fit_transform(df_ml_full[col].astype(str))

    X_score = df_ml_full.drop('AttritionBinary', axis=1)
    df['AttritionRiskScore'] = rf_model.predict_proba(X_score)[:,1].round(3)
    df['RiskTier'] = pd.cut(df['AttritionRiskScore'],
                             bins=[0,0.25,0.50,1.0],
                             labels=['Low Risk','Medium Risk','High Risk'])

    risk_summary = df.groupby('RiskTier', observed=True).agg(
        Count=('AttritionBinary','count'),
        ActualAttrition=('AttritionBinary','sum'),
        AvgIncome=('MonthlyIncome','mean'),
        AvgTenure=('YearsAtCompany','mean')
    ).round(1)

    st.dataframe(risk_summary.style.background_gradient(cmap='RdYlGn_r', subset=['Count']),
                 use_container_width=True)

    st.markdown("---")

    # Risk tier distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(DARK_BG)

    tier_counts = df['RiskTier'].value_counts().sort_index()
    tier_colors = [TEAL, GOLD, PINK]
    axes[0].bar(tier_counts.index, tier_counts.values, color=tier_colors, edgecolor='none', width=0.55)
    axes[0].set_title('Employees by Risk Tier', fontweight='bold')
    axes[0].set_ylabel('Count')
    axes[0].grid(axis='y')
    for i, (idx, val) in enumerate(tier_counts.items()):
        axes[0].text(i, val+5, str(val), ha='center', fontweight='bold')

    # Risk score distribution
    for tier, color in [('Low Risk', TEAL), ('Medium Risk', GOLD), ('High Risk', PINK)]:
        subset = df[df['RiskTier']==tier]['AttritionRiskScore']
        if len(subset):
            axes[1].hist(subset, bins=25, color=color, alpha=0.7, label=tier, edgecolor='none')
    axes[1].set_title('Risk Score Distribution', fontweight='bold')
    axes[1].set_xlabel('Attrition Risk Score')
    axes[1].set_ylabel('Count')
    axes[1].legend(facecolor=CARD_BG, edgecolor=GRID)
    axes[1].grid(axis='y')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.markdown("### 🔎 High-Risk Employee Explorer")

    threshold = st.slider("Risk Score Threshold", 0.0, 1.0, 0.5, 0.05)
    high_risk_df = df[df['AttritionRiskScore'] >= threshold][
        ['Department','JobRole','Gender','Age','MonthlyIncome',
         'YearsAtCompany','OverTime','AttritionRiskScore','RiskTier','Attrition']
    ].sort_values('AttritionRiskScore', ascending=False)

    st.write(f"**{len(high_risk_df)} employees** above threshold {threshold}")
    st.dataframe(high_risk_df.reset_index(drop=True), use_container_width=True, height=400)

    csv = high_risk_df.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download High-Risk List", csv, "high_risk_employees.csv", "text/csv")
