
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "health_insurance_best_model_bundle.pkl"

st.set_page_config(
    page_title="Health Insurance Premium Predictor",
    page_icon="🩺",
    layout="wide"
)

st.title("🏥 Health Insurance Premium Prediction")
st.caption("Machine Learning Based Premium Estimation")

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()


@st.cache_resource
def load_model():
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["preprocessor"], bundle["model_name"]


model, preprocessor, model_name = load_model()

st.success(f"Model loaded successfully: {model_name}")

st.subheader("Enter Customer Details")

with st.form("premium_form"):

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 18, 80, 30)

        sex = st.selectbox(
            "Sex", ["female", "male"]
        )

        bmi = st.number_input(
            "BMI",
            min_value=12.0,
            max_value=60.0,
            value=26.0,
            step=0.1
        )

        children = st.number_input(
            "Number of Children",
            min_value=0,
            max_value=10,
            value=0
        )

    with col2:
        smoker = st.selectbox(
            "Smoker", ["no", "yes"]
        )

        region = st.selectbox(
            "Region", ["north", "south", "east", "west"]
        )

        coverage = st.selectbox(
            "Coverage", ["basic", "standard", "premium"]
        )

        plan_type = st.selectbox(
            "Plan Type", ["individual", "family"]
        )

    submitted = st.form_submit_button(
        "Predict Insurance Premium",
        use_container_width=True
    )


if submitted:

    row = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region,
        "coverage": coverage,
        "plan_type": plan_type
    }])

    # Feature engineering
    row["age_group"] = pd.cut(
        row["age"],
        bins=[0, 20, 30, 40, 50, 60, 100],
        labels=["0-20", "21-30", "31-40",
                "41-50", "51-60", "60+"]
    )

    row["bmi_category"] = pd.cut(
        row["bmi"],
        bins=[0, 18.5, 25, 30, float("inf")],
        labels=["Underweight", "Normal",
                "Overweight", "Obese"]
    )

    row["family_size"] = row["children"] + 1

    row["has_children"] = (
        row["children"] > 0
    ).astype(int)

    row["age_bmi_interaction"] = (
        row["age"] * row["bmi"]
    )

    try:
        processed_data = preprocessor.transform(row)

        annual = float(model.predict(processed_data)[0])
        monthly = annual / 12

        st.success("Prediction completed successfully!")

        c1, c2 = st.columns(2)

        c1.metric(
            "Estimated Annual Premium",
            f"₹{annual:,.2f}"
        )

        c2.metric(
            "Estimated Monthly Equivalent",
            f"₹{monthly:,.2f}"
        )

        st.info(
            "Educational ML estimate only. "
            "This is not an actual insurance quote."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")
