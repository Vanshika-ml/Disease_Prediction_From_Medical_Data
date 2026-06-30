import streamlit as st
import pandas as pd
import joblib
import io

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# Load trained model
model = joblib.load("heart_disease_model.pkl")
scaler = joblib.load("scaler.pkl")

st.sidebar.title("📌 Project Information")

st.sidebar.write("### Dataset")
st.sidebar.write("UCI Heart Disease Dataset")

st.sidebar.write("### Best Model")
st.sidebar.write("Random Forest Classifier")

st.sidebar.write("### Accuracy")
st.sidebar.success("86.88%")

st.title("❤️ Heart Disease Prediction System")

st.info(
    "This application predicts the possibility of Heart Disease using Machine Learning."
)

st.write("Enter patient details to predict the risk of heart disease.")

# Input fields
age = st.number_input("Age", 1, 100, 45)
sex = st.selectbox("Sex", ["Female", "Male"])
cp = st.selectbox("Chest Pain Type (0-3)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure", 80, 250, 120)
chol = st.number_input("Cholesterol", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
restecg = st.selectbox("Resting ECG", [0, 1, 2])
thalach = st.number_input("Maximum Heart Rate", 60, 250, 150)
exang = st.selectbox("Exercise Induced Angina", [0, 1])
oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
slope = st.selectbox("Slope", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels", [0, 1, 2, 3, 4])
thal = st.selectbox("Thal", [0, 1, 2, 3])

sex = 1 if sex == "Male" else 0

if st.button("Predict"):
    input_data = pd.DataFrame([[age, sex, cp, trestbps, chol,
                                fbs, restecg, thalach, exang,
                                oldpeak, slope, ca, thal]],
                              columns=[
                                  "age", "sex", "cp", "trestbps", "chol",
                                  "fbs", "restecg", "thalach", "exang",
                                  "oldpeak", "slope", "ca", "thal"
                              ])
    st.subheader("📋 Patient Details")
    st.dataframe(input_data)
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)
    result = input_data.copy()
    result["Prediction"] = prediction

    csv = result.to_csv(index=False)

    st.download_button(
    label="📥 Download Prediction Report",
    data=csv,
    file_name="prediction_report.csv",
    mime="text/csv"
    )

    probability = model.predict_proba(input_scaled)

    st.write(f"### Probability of Heart Disease: {probability[0][1]*100:.2f}%")

    
    if prediction[0] == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")
        st.balloons()
    st.markdown("---")

    st.write("Developed by Vanshika Varshney")

    st.write("Machine Learning Project | Heart Disease Prediction")