import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, recall_score, accuracy_score, confusion_matrix

st.set_page_config(page_title="Diabetes Risk Screening", page_icon="🩺", layout="wide")

FEATURES = ['Pregnancies', 'Glucose', 'BloodPressure', 'BMI', 'DiabetesPedigreeFunction', 'Age']
ZERO_COLS = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
TARGET_RECALL = 0.80


@st.cache_data
def load_data():
    return pd.read_csv('diabetes.csv')


def make_pipeline():
    return Pipeline([('impute', SimpleImputer(strategy='median')),
                     ('scale', StandardScaler()),
                     ('model', LogisticRegression(max_iter=1000))])


@st.cache_resource
def train_model(df):
    X = df[FEATURES].copy()
    X[['Glucose', 'BloodPressure', 'BMI']] = X[['Glucose', 'BloodPressure', 'BMI']].replace(0, np.nan)
    y = df['Outcome']

    # Cross-validated probabilities: every patient is scored by a model that never saw them
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_probs = cross_val_predict(make_pipeline(), X, y, cv=cv, method='predict_proba')[:, 1]

    # Highest cutoff (in steps of 0.05) that still finds at least 80% of diabetics
    threshold = 0.5
    for t in np.arange(0.60, 0.19, -0.05):
        if recall_score(y, (cv_probs >= t).astype(int)) >= TARGET_RECALL:
            threshold = round(float(t), 2)
            break

    model = make_pipeline().fit(X, y)
    return model, threshold, cv_probs


df = load_data()
model, threshold, cv_probs = train_model(df)
y = df['Outcome']

st.title("🩺 Diabetes Risk Screening")
st.caption("Logistic regression trained on 768 Pima women aged 21 and older. "
           "For learning purposes only. Not a diagnostic tool.")

tab_check, tab_model, tab_data = st.tabs(["Patient risk check", "Model performance", "Data quality"])

# ---------------- Patient risk check ----------------
with tab_check:
    st.subheader("Enter patient measurements")
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age (years)", min_value=21, max_value=100, value=33, step=1)
        pregnancies = st.number_input("Number of pregnancies", min_value=0, max_value=20, value=1, step=1)
    with c2:
        glucose = st.number_input("2-hour glucose, OGTT (mg/dL)", min_value=40, max_value=300, value=120, step=1)
        bp = st.number_input("Diastolic blood pressure (mm Hg)", min_value=30, max_value=140, value=72, step=1)
    with c3:
        bmi = st.number_input("BMI (kg/m²)", min_value=12.0, max_value=70.0, value=32.0, step=0.1)
        dpf = st.number_input("Diabetes pedigree function", min_value=0.05, max_value=2.50, value=0.37,
                              step=0.01, help="A score of family history of diabetes. The dataset median is 0.37.")

    st.caption("Inputs are limited to realistic ranges, so values such as a BMI or blood pressure of 0 "
               "cannot be entered.")

    if age < 21:
        st.warning("The model was trained on adults 21 and older.")

    if st.button("Estimate risk", type="primary"):
        patient = pd.DataFrame([{'Pregnancies': pregnancies, 'Glucose': glucose, 'BloodPressure': bp,
                                 'BMI': bmi, 'DiabetesPedigreeFunction': dpf, 'Age': age}])[FEATURES]
        prob = model.predict_proba(patient)[0, 1]

        m1, m2 = st.columns(2)
        m1.metric("Estimated probability of diabetes", f"{prob:.1%}")
        m2.metric("Screening cutoff", f"{threshold:.0%}")

        if prob >= threshold:
            st.error("Higher risk. Recommend confirmatory testing, such as a fasting glucose or HbA1c.")
        else:
            st.success("Lower risk at the screening cutoff.")

        notes = []
        if glucose >= 200:
            notes.append("A 2-hour glucose of 200 mg/dL or more meets the diagnostic threshold for diabetes on "
                         "its own. No patient in the training data had a value this high, so the model is "
                         "extrapolating.")
        elif glucose >= 140:
            notes.append("A 2-hour glucose of 140 to 199 mg/dL indicates impaired glucose tolerance.")
        if bmi >= 30:
            notes.append("BMI of 30 or more is in the obese range for adults.")
        for n in notes:
            st.info(n)

        st.caption("The cutoff is set low on purpose so the tool finds at least 80% of diabetics. "
                   "The trade-off is more false alarms.")

# ---------------- Model performance ----------------
with tab_model:
    st.subheader("How well does the model screen?")
    st.write("All figures use 5-fold cross-validation, so each patient was scored by a model that never saw them.")

    default_pred = (cv_probs >= 0.5).astype(int)
    screen_pred = (cv_probs >= threshold).astype(int)
    rule_pred = (df['Glucose'] >= 140).astype(int)

    def summarize(name, pred):
        tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
        return {'Approach': name,
                'Accuracy': f"{accuracy_score(y, pred):.1%}",
                'Diabetics found (recall)': f"{tp / (tp + fn):.1%}",
                'Diabetics missed': int(fn),
                'False alarms': int(fp)}

    k1, k2, k3 = st.columns(3)
    k1.metric("ROC AUC", f"{roc_auc_score(y, cv_probs):.3f}")
    k2.metric("Always guess non-diabetic", f"{(y == 0).mean():.1%}", help="Accuracy with no model at all")
    k3.metric("Glucose ≥ 140 rule accuracy", f"{accuracy_score(y, rule_pred):.1%}")

    st.dataframe(pd.DataFrame([
        summarize("Glucose ≥ 140 rule", rule_pred),
        summarize("Model at default cutoff (50%)", default_pred),
        summarize(f"Model at screening cutoff ({threshold:.0%})", screen_pred),
    ]), hide_index=True)

    st.subheader("Choose your own cutoff")
    custom = st.slider("Probability cutoff", 0.10, 0.90, float(threshold), 0.05)
    tn, fp, fn, tp = confusion_matrix(y, (cv_probs >= custom).astype(int)).ravel()
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Diabetics found", f"{tp} of {tp + fn}")
    s2.metric("Diabetics missed", int(fn))
    s3.metric("False alarms", int(fp))
    s4.metric("Specificity", f"{tn / (tn + fp):.1%}")

    coefs = pd.Series(model.named_steps['model'].coef_[0], index=FEATURES).sort_values()
    fig = px.bar(coefs, orientation='h', labels={'value': 'Coefficient (per 1 SD increase)', 'index': ''},
                 title="Which measurements push risk up")
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig)
    st.caption("Insulin and skin thickness were left out. They were missing for 48.7% and 29.6% of patients, "
               "and removing them did not lower cross-validated AUC.")

# ---------------- Data quality ----------------
with tab_data:
    st.subheader("Clinical plausibility check")
    st.write("A living patient cannot have a glucose, blood pressure, skin fold, insulin, or BMI of 0. "
             "In this dataset, 0 means the measurement was not recorded.")

    audit = pd.DataFrame({'Measurement': ZERO_COLS,
                          'Recorded as 0': [(df[c] == 0).sum() for c in ZERO_COLS],
                          'Percent': [round((df[c] == 0).mean() * 100, 1) for c in ZERO_COLS]})
    fig2 = px.bar(audit, x='Percent', y='Measurement', orientation='h', text='Percent',
                  title="Impossible zeros by measurement")
    fig2.update_traces(texttemplate='%{text}%', marker_color='#e67e22')
    st.plotly_chart(fig2)
    st.dataframe(audit, hide_index=True)

    core_missing = (df[['Glucose', 'BloodPressure', 'BMI']] == 0).any(axis=1).sum()
    d1, d2, d3 = st.columns(3)
    d1.metric("Patients", len(df))
    d2.metric("Zero glucose, BP, or BMI", int(core_missing))
    d3.metric("Highest glucose recorded", f"{df['Glucose'].max()} mg/dL")

    st.subheader("Limitations")
    st.markdown("- Only Pima women aged 21 and older. Results may not apply to men or other populations.\n"
                "- 768 patients is a small sample.\n"
                "- No patient had a 2-hour glucose of 200 mg/dL or more.\n"
                "- For learning purposes only. Not a clinical tool.")