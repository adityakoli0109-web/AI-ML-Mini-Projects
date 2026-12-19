import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "house_price_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

# Representative California locations
locations = {
    "Los Angeles": (34.05, -118.24),
    "San Francisco": (37.77, -122.42),
    "San Diego": (32.72, -117.16),
    "Sacramento": (38.58, -121.49),
    "San Jose": (37.34, -121.89),
    "Fresno": (36.74, -119.79)
}

st.title("🏠 California House Price Predictor")
st.write("Estimate house values using Machine Learning.")

try:
    model = load_model()
    st.success("ML Model Loaded Successfully!")

    st.subheader("Enter House Details")

    col1, col2 = st.columns(2)

    with col1:
        income = st.slider(
            "Median Income (in $10,000 units)",
            0.5, 15.0, 5.0, 0.5
        )

        age = st.slider(
            "House Age (Years)",
            1, 52, 20
        )

    with col2:
        city = st.selectbox(
            "Select California City",
            list(locations.keys())
        )

    if st.button("🔮 Predict House Price", use_container_width=True):

        latitude, longitude = locations[city]

        # Assumed census-area characteristics
        ave_rooms = 5.0
        ave_bedrms = 1.0
        population = 1000.0
        ave_occup = 3.0

        input_data = pd.DataFrame([{
            "MedInc": income,
            "HouseAge": age,
            "AveRooms": ave_rooms,
            "AveBedrms": ave_bedrms,
            "Population": population,
            "AveOccup": ave_occup,
            "Latitude": latitude,
            "Longitude": longitude,
            "RoomsPerHousehold": ave_rooms / ave_occup,
            "BedroomsRatio": ave_bedrms / ave_rooms,
            "PopulationPerHousehold": population / ave_occup
        }])

        prediction = model.predict(input_data)[0]

        st.divider()
        st.subheader("🏡 Prediction Result")

        st.metric(
            "Estimated House Value",
            f"${prediction * 100000:,.2f}"
        )

        st.info(
            "This is an approximate census-area-based estimate. "
            "City coordinates are representative, not exact property locations. "
            "Other census features use assumed values."
        )

except Exception as e:
    st.error("Something went wrong!")
    st.exception(e)