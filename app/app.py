import streamlit as st
import pandas as pd
import pickle

# Load Model
with open("saved_model/random_forest.pkl", "rb") as f:
    model = pickle.load(f)

# Load Encoder
with open("saved_model/company_encoder.pkl", "rb") as f:
    encoder = pickle.load(f)

# App Title
st.title("📈 Stock Market Prediction App")

st.write("Predict Next Day Closing Price")

# Company Selection
company = st.selectbox(
    "Select Company",
    list(encoder.classes_)
)

# Inputs
open_price = st.number_input(
    "Open Price",
    min_value=0.0,
    format="%.2f"
)

high_price = st.number_input(
    "High Price",
    min_value=0.0,
    format="%.2f"
)

low_price = st.number_input(
    "Low Price",
    min_value=0.0,
    format="%.2f"
)

# Predict Button
if st.button("Predict"):

    company_encoded = encoder.transform([company])[0]

    input_data = pd.DataFrame({
        "Open": [open_price],
        "High": [high_price],
        "Low": [low_price],
        "Company_Name_Encoded": [company_encoded]
    })

    prediction = model.predict(input_data)

    st.success(
        f"Predicted Next Day Close Price: ₹{prediction[0]:.2f}"
    )