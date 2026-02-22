import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

# Page Config
st.set_page_config(page_title="Mobile Price Predictor", page_icon="📱", layout="centered")

# Beautiful Title
st.markdown(
    """
    <h1 style='text-align:center; color:#4CAF50;'>📱 Mobile Price Prediction</h1>
    <h3 style='text-align:center; color:#888;'>Predict Launched Price (USA)</h3>
    <br>
    """,
    unsafe_allow_html=True
)

st.write("### Select Mobile Features:")

# ### DROPDOWNS FOR ALL FEATURES ###

mobile_weight = st.selectbox(
    "Mobile Weight (grams)",
    [130, 150, 160, 170, 180, 190, 200, 220, 250, 280, 300, 320, 350, 380]
)

ram = st.selectbox(
    "RAM (GB)",
    [2, 3, 4, 6, 8, 12, 16]
)

front_camera = st.selectbox(
    "Front Camera (MP)",
    [5, 8, 12, 16, 20, 32, 50]
)

back_camera = st.selectbox(
    "Back Camera (MP)",
    [12, 24, 48, 50, 64, 108, 200]
)

battery = st.selectbox(
    "Battery Capacity (mAh)",
    [3000, 3500, 4000, 4500, 5000, 5500, 6000]
)

screen_size = st.selectbox(
    "Screen Size (Inches)",
    [5.5, 6.0, 6.2, 6.4, 6.5, 6.7, 6.8, 7.0]
)

launch_year = st.selectbox(
    "Launched Year",
    [2018, 2019, 2020, 2021, 2022, 2023, 2024]
)


   # Predict Button
if st.button("✨ Predict Price"):
    input_data = np.array([[mobile_weight, ram, front_camera, back_camera,
                            battery, screen_size, launch_year]])

    scaled = scaler.transform(input_data)
    price = model.predict(scaled)[0]

    # Animated Result Box
    st.markdown(
        f"<div class='result-box'>💲 Predicted Price (USA): <br><b>${price:.2f}</b></div>",
        unsafe_allow_html=True
    )