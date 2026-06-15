# ============================================================
# CREDIT RISK ASSESSMENT APP (SVM + LR + XGBoost - STREAMLIT)
# ============================================================

import streamlit as st
import pandas as pd
import pickle
import numpy as np
import os

# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------
st.set_page_config(
    page_title="Credit Risk Assessment",
    page_icon="💳",
    layout="centered"
)

st.title("💳 Credit Risk Assessment System")
st.markdown(
    "AI-powered decision support system for evaluating loan applicants "
    "using a trained SVM + LR + XGBoost model."
)

# ------------------------------------------------------------
# CENTERED UI STYLE
# ------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        max-width: 800px;
        padding-top: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ------------------------------------------------------------
# LOAD MODEL
# ------------------------------------------------------------
MODEL_PATH = "xgb_credit_risk_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model file not found. Ensure 'xgb_credit_risk_model.pkl' is in the folder.")
    st.stop()

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

st.success("✅ Model loaded successfully")

# ------------------------------------------------------------
# INPUT SECTION (SINGLE COLUMN)
# ------------------------------------------------------------
st.subheader("Applicant Information")

person_age = st.number_input("Applicant Age", 18, 100, 30)

person_income = st.number_input("Annual Income", 0.0, 1e7, 50000.0, step=1000.0)

person_home_ownership = st.selectbox(
    "Home Ownership",
    ["OWN", "RENT", "MORTGAGE", "OTHER"]
)

person_emp_length = st.slider("Employment Length (Years)", 0, 40, 5)

loan_intent = st.selectbox(
    "Loan Purpose",
    ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
)

loan_grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])

loan_amnt = st.number_input("Loan Amount", 0.0, 1e7, 15000.0, step=500.0)

loan_int_rate = st.slider("Interest Rate (%)", 0.0, 30.0, 10.0)

cb_person_default_on_file = st.selectbox("Previous Default?", ["Yes", "No"])

cb_person_cred_hist_length = st.slider("Credit History Length (Years)", 0, 50, 10)

loan_percent_income = (
    loan_amnt / person_income if person_income > 0 else 0.0
)

# ------------------------------------------------------------
# CREATE DATAFRAME
# ------------------------------------------------------------
input_df = pd.DataFrame([{
    "person_age": person_age,
    "person_income": person_income,
    "person_home_ownership": person_home_ownership,
    "person_emp_length": person_emp_length,
    "loan_intent": loan_intent,
    "loan_grade": loan_grade,
    "loan_amnt": loan_amnt,
    "loan_int_rate": loan_int_rate,
    "loan_percent_income": loan_percent_income,
    "cb_person_default_on_file": cb_person_default_on_file,
    "cb_person_cred_hist_length": cb_person_cred_hist_length,
}])

# ------------------------------------------------------------
# ENCODING
# ------------------------------------------------------------
encoding_dicts = {
    "person_home_ownership": {"OWN": 0, "RENT": 1, "MORTGAGE": 2, "OTHER": 3},
    "loan_intent": {
        "EDUCATION": 0,
        "MEDICAL": 1,
        "VENTURE": 2,
        "PERSONAL": 3,
        "HOMEIMPROVEMENT": 4,
        "DEBTCONSOLIDATION": 5
    },
    "loan_grade": {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6},
    "cb_person_default_on_file": {"Yes": 1, "No": 0},
}

for col, mapping in encoding_dicts.items():
    input_df[col] = input_df[col].map(mapping)

# ------------------------------------------------------------
# PREDICTION + BUSINESS DECISION
# ------------------------------------------------------------
if st.button("🔍 Evaluate Loan Application"):

    try:
        prediction = model.predict(input_df)[0]

        prob = (
            model.predict_proba(input_df)[0][1]
            if hasattr(model, "predict_proba")
            else 0.5
        )

        confidence = prob * 100 if prediction == 1 else (1 - prob) * 100

        st.markdown("---")
        st.subheader("📊 Credit Decision Result")

        if prediction == 0:
            st.success("APPROVED - GOOD CREDIT RISK")

            st.markdown(f"""
### Loan Decision: APPROVED

The applicant is classified as a **low-risk borrower**.  
Loan approval is recommended based on the model output.

**Confidence Score:** {confidence:.2f}%
""")

        else:
            st.error("REJECTED - HIGH CREDIT RISK")

            st.markdown(f"""
### Loan Decision: NOT APPROVED

The applicant is classified as a **high-risk borrower**.  
Loan approval is not recommended.

**Confidence Score:** {confidence:.2f}%
""")

    except Exception as e:
        st.error(f"Prediction failed: {e}")