import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Big Mart Sales Predictor", page_icon="🛒")

# Paths are relative to this file, so the app works from a subfolder of a repo
BASE_DIR = Path(__file__).parent


@st.cache_resource
def load_artifacts():
    with open(BASE_DIR / "bigmart_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(BASE_DIR / "bigmart_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    return model, encoders


model, encoders = load_artifacts()

# Same column order as X in the notebook
FEATURE_ORDER = [
    "Item_Identifier", "Item_Weight", "Item_Fat_Content", "Item_Visibility",
    "Item_Type", "Item_MRP", "Outlet_Identifier", "Outlet_Establishment_Year",
    "Outlet_Size", "Outlet_Location_Type", "Outlet_Type",
]

st.title("🛒 Big Mart Sales Prediction")
st.caption("Predicts the sales of a product at a store outlet.")

with st.form("input_form"):
    st.subheader("Product")
    c1, c2 = st.columns(2)
    item_id = c1.selectbox("Item identifier", encoders["Item_Identifier"].classes_)
    item_type = c2.selectbox("Item type", encoders["Item_Type"].classes_)
    fat = c1.selectbox("Fat content", encoders["Item_Fat_Content"].classes_)
    weight = c2.number_input("Item weight", min_value=0.0, value=9.3, step=0.1)
    visibility = c1.number_input(
        "Item visibility", min_value=0.0, max_value=1.0,
        value=0.016047, step=0.001, format="%.6f",
    )
    mrp = c2.number_input("Item MRP (price)", min_value=0.0, value=249.81, step=1.0)

    st.subheader("Outlet")
    c3, c4 = st.columns(2)
    outlet_id = c3.selectbox("Outlet identifier", encoders["Outlet_Identifier"].classes_)
    year = c4.number_input("Establishment year", min_value=1950, max_value=2026, value=1999)
    size = c3.selectbox("Outlet size", encoders["Outlet_Size"].classes_)
    location = c4.selectbox("Outlet location type", encoders["Outlet_Location_Type"].classes_)
    outlet_type = c3.selectbox("Outlet type", encoders["Outlet_Type"].classes_)

    submitted = st.form_submit_button("Predict sales")

if submitted:
    row = {
        "Item_Identifier": item_id,
        "Item_Weight": weight,
        "Item_Fat_Content": fat,
        "Item_Visibility": visibility,
        "Item_Type": item_type,
        "Item_MRP": mrp,
        "Outlet_Identifier": outlet_id,
        "Outlet_Establishment_Year": year,
        "Outlet_Size": size,
        "Outlet_Location_Type": location,
        "Outlet_Type": outlet_type,
    }
    df = pd.DataFrame([row])[FEATURE_ORDER]

    # Convert the text columns to the numbers the model was trained on
    for col, enc in encoders.items():
        if col in df.columns:
            df[col] = enc.transform(df[col])

    prediction = float(model.predict(df)[0])
    prediction = max(prediction, 0.0)  # sales can't be negative

    st.divider()
    st.metric("Predicted item outlet sales", f"{prediction:,.2f}")
    st.caption("An estimate from a machine learning model, not a guarantee.")
