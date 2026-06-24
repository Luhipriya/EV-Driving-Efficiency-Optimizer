import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("models/efficiency_model.pkl")
encoder = joblib.load("models/terrain_encoder.pkl")

st.set_page_config(page_title="EV Driving Efficiency Optimizer")

st.title("🚗 AI-Powered Driving Efficiency Optimizer")

st.write("Predict EV energy consumption based on driving behavior.")

speed = st.slider(
    "Speed (km/h)",
    20,
    120,
    60
)

acceleration = st.slider(
    "Acceleration (m/s²)",
    0.5,
    4.0,
    1.5
)

terrain = st.selectbox(
    "Terrain",
    ["Flat", "Uphill", "Downhill"]
)

braking = st.slider(
    "Braking Frequency",
    0,
    25,
    5
)

distance = st.slider(
    "Trip Distance (km)",
    5,
    100,
    20
)

electric_range = st.slider(
    "Electric Range (km)",
    50,
    600,
    300
)

if st.button("Predict Efficiency"):

    terrain_encoded = encoder.transform([terrain])[0]

    input_data = pd.DataFrame({
        "speed": [speed],
        "acceleration": [acceleration],
        "terrain_encoded": [terrain_encoded],
        "braking": [braking],
        "distance": [distance],
        "Electric Range": [electric_range]
    })

    prediction = model.predict(input_data)[0]

    st.subheader(
        f"Predicted Energy Consumption: {prediction:.2f} kWh"
    )

    if prediction < 20:
        st.success("Driving Style: Efficient")
    elif prediction < 35:
        st.warning("Driving Style: Moderate")
    else:
        st.error("Driving Style: Aggressive")

    st.subheader("Driving Tips")

    if speed > 90:
        st.write("• Reduce speed to improve battery efficiency.")

    if acceleration > 2.5:
        st.write("• Avoid rapid acceleration.")

    if braking > 15:
        st.write("• Use regenerative braking techniques.")

    if terrain == "Uphill":
        st.write("• Avoid steep climbs when possible.")

    if prediction < 20:
        st.write("• Excellent driving efficiency!")