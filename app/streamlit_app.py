import sys 
from pathlib import Path
import streamlit as st
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))
from src.predict import load_model, load_feature_columns
st.set_page_config(page_title="AI Growth Index predictor", page_icon = "🤖")
st.title("AI Growth Index Predicator")
st.write("Estimate a country's AI Growth Index (0 to 100) from a few key indicators")
st.caption("Built on a simulated (synthetic) dataset, for learning purposes.")
model = load_model()
features = load_feature_columns()
st.success(f"Model Loaded. It uses {len(features)} features.")

st.header("Enter the country's details")
col1, col2 = st.columns(2)
with col1:
    region = st.selectbox("Region", ["Africa", "Asia","Europe", "Middle East", "North America", "Oceania", "South America"], index = 2)
    income_group = st.selectbox("income group", ["Low", "Lower-Middle", "Upper-Middle", "High"], index = 3)
with col2:
    regulation_stage = st.selectbox("Ai regulation stage", ["No policy", "Draft", "Enacted"], index = 1)
    year = st.slider("Year", min_value = 1996, max_value = 2024, value = 2024)
st.subheader("key indicators")
open_source = st.number_input("Open-source AI contributions", min_value = 0, max_value = 20000, value = 1600, step = 100)
engineers = st.number_input("AI enginner per 100,000 people", min_value = 0.0, max_value = 400.0, value = 150.0, step = 5.0)

cloud = st.slider("Cloud adoption (%)", 0, 100, 55)
fiber = st.slider("Fiber coverage (%)", 0, 100, 53)
internet = st.slider("Internet penetration (%)", 0, 100, 87)

user_values = {
    "open_source_ai_contributions": open_source,
    "ai_engineers_per_100k" : engineers,
    "cloud_adoption_pct" : cloud,
    "fiber_coverage_pct" : fiber,
    "internet_penetration_pct" : internet,
}

#st.write("What the app has collected so far: ")
#st.write({"year": year, "region": region, "income_group": income_group, "regulation_stage": regulation_stage, **user_values})

from src.predict import predict_index, get_year_defaults

@st.cache_resource
def load_defaults():
    return get_year_defaults(features)
defaults = load_defaults()
if st.button("Predict AI Growth Index"):
    result = predict_index(
        user_values, year, region, income_group, regulation_stage, 
        model = model, feature_cols = features, defaults = defaults,
    )
    st.metric("predicted AI Growth Index", f"{result}/100")
    st.progress(result / 100)
    if result < 20:
        stage = "Early stage"
    elif result < 40:
        stage = "Emerging"
    elif result <60:
        stage = "Developing"
    elif result < 80:
        stage = "Advanced"
    else:
        stage = "Leading"
    st.write(f"Stage: **{stage}**") 

    st.divider()
    with st.expander("About this model"):
        st.write(
            "This app uses an XGBoost model trained on a **simulated** dataset of 157 countries "
            "(1996-2024). It predicts a 0-100 AI Growth Index from 65 indicators. "
            "You enter 5 key indicators; the other 60 are set to typical values for the chosen year. "
        )
    st.write("**Test scores** (trained on 1996-2018, tested on 2019 - 2024): "
             "RMSE 7.53, MAE 6.18, R² 0.66.")
    st.warning("The data is synthetic, so results show how the method works, not real-world facts.")
    figures_folder = ROOT / "reports" / "figures"
    pictures = [
        ("feature_importance.png", "Which indicators the model relies on most"),
        ("actual_vs_predicted.png", "Actual vs predicted values on the test years"),
    ]
    for filename, caption in pictures:
        path = figures_folder / filename
        if path.exists():
            st.image(str(path), caption = caption)