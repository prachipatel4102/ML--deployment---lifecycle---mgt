import os

import joblib
import pandas as pd
import sklearn  # noqa: F401
import streamlit as st

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'bike_price_v1.joblib')
FEATURES = ['age_years', 'km_driven', 'engine_cc', 'owner_count', 'brand_tier']

st.set_page_config(page_title='Ahmedabad Two-Wheeler Price Predictor', page_icon='🛵')


@st.cache_resource
def load_model():
    """Load the serialized RandomForestRegressor model once and cache it."""
    return joblib.load(MODEL_PATH)


st.title('Ahmedabad Used Two-Wheeler Price Predictor')
st.write('Estimate resale value in INR directly from the trained `v1` RandomForest model.')

age_years = st.number_input('Age (years)', min_value=0, max_value=30, value=4, step=1)
km_driven = st.number_input('Kilometers driven', min_value=0, max_value=500000, value=32000, step=500)
engine_cc = st.selectbox('Engine CC', options=[100, 110, 125, 150, 160, 200, 350], index=3)
owner_count = st.selectbox('Owner count', options=[1, 2, 3], index=0)
brand_tier = st.selectbox('Brand tier', options=[1, 2, 3], index=1)

if st.button('Predict'):
    model = load_model()
    row_df = pd.DataFrame(
        [{
            'age_years': int(age_years),
            'km_driven': int(km_driven),
            'engine_cc': int(engine_cc),
            'owner_count': int(owner_count),
            'brand_tier': int(brand_tier),
        }],
        columns=FEATURES,
    )
    pred_inr = int(round(float(model.predict(row_df)[0])))
    st.metric(label='Estimated Price (INR)', value=f'₹ {pred_inr:,}')
