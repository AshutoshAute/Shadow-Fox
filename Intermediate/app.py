import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("rf_auto_log_model.pkl")

st.title("🌍 PM2.5 Prediction System")
st.write("Enter pollutant levels to predict PM2.5 concentration")

# AQI level function
def aqi_level(pm25):
    if pm25 <= 50:
        return "Low"
    elif pm25 <= 100:
        return "Mid"
    elif pm25 <= 200:
        return "High"
    else:
        return "Very High"

# User inputs
co = st.number_input("CO", min_value=0.0, value=200.0)
no = st.number_input("NO", min_value=0.0, value=5.0)
no2 = st.number_input("NO2", min_value=0.0, value=20.0)
o3 = st.number_input("O3", min_value=0.0, value=30.0)
so2 = st.number_input("SO2", min_value=0.0, value=10.0)
nh3 = st.number_input("NH3", min_value=0.0, value=5.0)

if st.button("Predict AQI"):
    
    # Arrange inputs
    input_data = np.array([[co, no, no2, o3, so2, nh3]])
    
    # Apply same log transform to FEATURES only
    input_data = np.log1p(input_data)

    # Predict (already real value because TransformedTargetRegressor handles reverse)
    prediction = model.predict(input_data)[0]
    
    # Determine AQI level
    level = aqi_level(prediction)

    st.success(f"Predicted AQI: {prediction:.2f}")
    st.info(f"AQI Level: {level}")
