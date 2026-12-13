import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Iris Species Classifier", page_icon="🌸", layout="centered")

@st.cache_resource
def load_iris_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "model", "iris_model.joblib")
    return joblib.load(model_path)

model = load_iris_model()
CLASS_NAMES = ["Setosa", "Versicolor", "Virginica"]

st.title("🌸 Iris Flower Species Classifier")
st.write("Enter the four flower measurements in centimeters (cm) below to predict the Iris species.")

with st.form("iris_form"):
    col1, col2 = st.columns(2)
    with col1:
        sepal_length_str = st.text_input("Sepal Length (cm)", placeholder="e.g. 5.1")
        sepal_width_str = st.text_input("Sepal Width (cm)", placeholder="e.g. 3.5")
    with col2:
        petal_length_str = st.text_input("Petal Length (cm)", placeholder="e.g. 1.4")
        petal_width_str = st.text_input("Petal Width (cm)", placeholder="e.g. 0.2")

    submitted = st.form_submit_button("Predict Species")

def validate_inputs(raw_values):
    field_names = ["Sepal Length", "Sepal Width", "Petal Length", "Petal Width"]
    parsed = []

    for name, val in zip(field_names, raw_values):
        cleaned = val.strip()
        if not cleaned:
            return None, f"⚠️ **{name}** cannot be empty. Please enter a positive number in cm (e.g., `5.1`)."
        try:
            num = float(cleaned)
        except ValueError:
            return None, f"❌ Invalid input for **{name}**: `'{val}'` is not a valid number. Please enter numeric values only."

        if np.isnan(num) or np.isinf(num):
            return None, f"❌ Invalid numeric value entered for **{name}**."
        if num <= 0:
            return None, f"⚠️ **{name}** must be greater than `0 cm` (received `{num}`). Negative or zero measurements are invalid."
        if num > 30:
            return None, f"⚠️ **{name}** (`{num} cm`) is unrealistically large for an Iris flower. Please enter a value between `0.1` and `30.0 cm`."

        parsed.append(num)

    return np.array([parsed], dtype=float), None

if submitted:
    features, error_msg = validate_inputs([
        sepal_length_str, sepal_width_str, petal_length_str, petal_width_str
    ])

    if error_msg:
        st.error(error_msg)
    else:
        pred_idx = int(model.predict(features)[0])
        predicted_species = CLASS_NAMES[pred_idx]

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features)[0]
            confidence = float(np.max(probs)) * 100
            st.success(f"✅ Predicted Species: **{predicted_species}** (Confidence: **{confidence:.2f}%**)")

            prob_df = pd.DataFrame({"Probability": probs}, index=CLASS_NAMES)
            st.bar_chart(prob_df)
        else:
            st.success(f"✅ Predicted Species: **{predicted_species}**")