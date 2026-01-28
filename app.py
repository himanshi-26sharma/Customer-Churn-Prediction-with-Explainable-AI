import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# ---------------------------
# Page config
# ---------------------------
st.set_page_config(
    page_title="Customer Churn Prediction (Explainable AI)",
    layout="wide"
)

st.title("📉 Customer Churn Prediction with Explainable AI")

# ---------------------------
# Load model
# ---------------------------
model = joblib.load("models/churn_model.pkl")

# Feature names directly from model (NO feature_names.pkl needed)
feature_names = model.feature_names_in_

# ---------------------------
# Sidebar Inputs
# ---------------------------
st.sidebar.header("Customer Details")

def user_input_features():
    tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
    monthly = st.sidebar.slider("Monthly Charges", 0.0, 200.0, 70.0)
    total = st.sidebar.slider("Total Charges", 0.0, 10000.0, 1000.0)

    contract = st.sidebar.selectbox(
        "Contract Type",
        ["Month-to-month", "One year", "Two year"]
    )

    dependents = st.sidebar.selectbox(
        "Dependents",
        ["Yes", "No"]
    )

    # Initialize input with zeros
    X = pd.DataFrame(0, index=[0], columns=feature_names)

    # Numerical features
    if "tenure" in X.columns:
        X["tenure"] = tenure
    if "MonthlyCharges" in X.columns:
        X["MonthlyCharges"] = monthly
    if "TotalCharges" in X.columns:
        X["TotalCharges"] = total

    # One-hot encoded features
    if f"Contract_{contract}" in X.columns:
        X[f"Contract_{contract}"] = 1

    if f"Dependents_{dependents}" in X.columns:
        X[f"Dependents_{dependents}"] = 1

    return X

X_input = user_input_features()

# ---------------------------
# Prediction
# ---------------------------
prediction = model.predict(X_input)[0]
probability = model.predict_proba(X_input)[0][1]

st.subheader("📊 Prediction Result")

st.metric(
    label="Churn Prediction",
    value="Churn" if prediction == 1 else "Not Churn"
)

st.metric(
    label="Churn Probability",
    value=f"{probability:.2%}"
)

# ---------------------------
# SHAP Explainability
# ---------------------------
st.subheader("🧠 Model Explainability (SHAP)")

explainer = shap.TreeExplainer(model)
shap_values = explainer(X_input)

# Handle binary classification  
if shap_values.values.ndim == 3:
    shap_expl = shap.Explanation(
        values=shap_values.values[0, :, 1],
        base_values=shap_values.base_values[0, 1],
        data=X_input.iloc[0],
        feature_names=X_input.columns
    )
else:
    shap_expl = shap_values[0]

fig = plt.figure()
shap.plots.bar(shap_expl, max_display=10, show=False)
st.pyplot(fig)

# ---------------------------
# Debug View
# ---------------------------
with st.expander("🔍 View Model Input Vector"):
    st.dataframe(X_input)
