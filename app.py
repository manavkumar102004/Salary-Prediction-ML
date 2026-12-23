
import streamlit as st
import pandas as pd
import joblib

# Load ML Model
model = joblib.load("salary_prediction_model.pkl")

# Page Configuration
st.set_page_config(
    page_title="Salary Prediction System",
    page_icon="💰",
    layout="centered"
)

# Main Heading
st.title("💰 Salary Prediction System")

st.write(
    "Predict your estimated salary using "
    "Machine Learning and Linear Regression."
)

st.divider()

# User Input
st.subheader("Enter Your Details")

experience = st.number_input(
    "Years of Experience",
    min_value=0.0,
    max_value=50.0,
    value=2.0,
    step=0.5
)

# Prediction Button
if st.button("Predict Salary", use_container_width=True):

    input_data = pd.DataFrame({
        "YearsExperience": [experience]
    })

    prediction = model.predict(input_data)

    st.success("Salary Prediction Completed!")

    st.metric(
        label="Predicted Salary",
        value=f"{prediction[0]:,.2f}"
    )

    st.info(
        f"Your experience: {experience} years"
    )

st.divider()

# About Section
st.subheader("About This Project")

st.write("""
This project uses Simple Linear Regression
to predict salary based on years of experience.

Machine Learning Algorithm:
Linear Regression

Project Type:
Supervised Machine Learning - Regression

Technology:
Python, Pandas, Scikit-learn and Streamlit
""")

st.caption(
    "Note: The prediction uses the salary units "
    "of the original training dataset."
)
