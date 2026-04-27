import streamlit as st
import pandas as pd
import joblib

# --------------------
# Load trained model
# --------------------
model = joblib.load("logistic_heart2.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

# --------------------
# Page UI
# --------------------
st.set_page_config(page_title="Heart Disease App", page_icon="❤️", layout="wide")

st.title("❤️ Heart Disease Prediction")
st.caption("⚠️ This tool is for educational purposes only and not a medical diagnosis.")

st.markdown("### Enter Patient Details")

c1, c2, c3 = st.columns(3)

with c1:
    age = st.slider("Age", 18, 100, 45)
    resting_bp = st.slider("Resting BP", 80, 200, 120)
    cholesterol = st.slider("Cholesterol", 100, 600, 200)

with c2:
    max_hr = st.slider("Max HR", 60, 220, 150)
    oldpeak = st.slider("Oldpeak", 0.0, 6.0, 1.0)
    fasting = st.selectbox("FastingBS (>120)", [0, 1])

with c3:
    sex = st.selectbox("Sex", ["Female", "Male"])
    chest = st.selectbox("Chest Pain", ["ATA","NAP","TA","ASY"])
    ecg = st.selectbox("Rest ECG", ["Normal","ST","LVH"])
    angina = st.selectbox("Exercise Angina", ["No","Yes"])
    slope = st.selectbox("ST Slope", ["Flat","Up","Down"])

# --------------------
# Helper Functions
# --------------------
def get_risk_level(prob):
    if prob < 0.3:
        return "Low Risk"
    elif prob < 0.6:
        return "Moderate Risk"
    else:
        return "High Risk"

def suggest_conditions(prob):
    if prob >= 0.75:
        return [
            "Coronary Artery Disease (CAD)",
            "Myocardial Infarction (Heart Attack)"
        ]
    elif prob >= 0.5:
        return [
            "Angina (Chest Pain)",
            "Early Stage Heart Disease"
        ]
    elif prob >= 0.3:
        return [
            "Mild Cardiovascular Risk",
            "Possible Lifestyle-related Heart Issues"
        ]
    else:
        return [
            "Very Low likelihood of major heart disease"
        ]

def give_advice(prob):
    if prob >= 0.6:
        return "Consult a cardiologist immediately and consider tests like ECG or stress test."
    elif prob >= 0.3:
        return "Maintain a healthy lifestyle and monitor regularly. Consult a doctor if symptoms appear."
    else:
        return "Maintain a healthy lifestyle with regular exercise and a balanced diet."

# --------------------
# Prediction
# --------------------
if st.button("Predict"):

    row = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,

        "Sex_M": 1 if sex=="Male" else 0,

        "ChestPainType_ATA": 1 if chest=="ATA" else 0,
        "ChestPainType_NAP": 1 if chest=="NAP" else 0,
        "ChestPainType_TA": 1 if chest=="TA" else 0,

        "RestingECG_Normal": 1 if ecg=="Normal" else 0,
        "RestingECG_ST": 1 if ecg=="ST" else 0,

        "ExerciseAngina_Y": 1 if angina=="Yes" else 0,

        "ST_Slope_Flat": 1 if slope=="Flat" else 0,
        "ST_Slope_Up": 1 if slope=="Up" else 0
    }

    df = pd.DataFrame([row])

    # Match training column order
    df = df.reindex(columns=columns, fill_value=0)

    # Scale input
    df_scaled = scaler.transform(df)

    # Predictions
    pred = model.predict(df_scaled)[0]
    prob = model.predict_proba(df_scaled)[0][1]

    st.subheader("🧾 Result")

    risk_level = get_risk_level(prob)
    conditions = suggest_conditions(prob)
    advice = give_advice(prob)

    # --------------------
    # Display Result
    # --------------------
    if pred == 1:
        st.error(f"⚠️ {risk_level} — Probability: {prob:.2%}")
    else:
        st.success(f"✅ {risk_level} — Probability: {prob:.2%}")

    # --------------------
    # Conditions
    # --------------------
    st.markdown("### 🩺 Possible Conditions (Not a Diagnosis)")
    for cond in conditions:
        st.write(f"- {cond}")

    # --------------------
    # Advice
    # --------------------
    st.markdown("### 💡 Advice")
    st.info(advice)