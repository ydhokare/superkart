
import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title='SuperKart Sales Forecast', layout='wide')

@st.cache_resource
def load_model():
    return joblib.load('superkart_project/deployment/best_model.joblib')

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    st.error(f"Could not load the model: {e}")
    model_loaded = False

st.title("🛒 SuperKart Sales Prediction App")
st.markdown("Enter product and store characteristics below to obtain a real-time sales revenue forecast.")

st.sidebar.header("Product & Store Attributes")

def user_inputs():
    product_category = st.sidebar.selectbox('Product Category', ['FD', 'NC', 'DR'])
    product_sugar = st.sidebar.selectbox('Sugar Content', ['Low Sugar', 'Regular', 'No Sugar'])
    product_type = st.sidebar.selectbox('Product Type', [
        'Fruits and Vegetables', 'Snack Foods', 'Household', 'Frozen Foods',
        'Dairy', 'Canned', 'Baking Goods', 'Health and Hygiene', 'Soft Drinks',
        'Meat', 'Breads', 'Hard Drinks', 'Others', 'Starchy Foods', 'Breakfast', 'Seafood'
    ])
    product_weight = st.sidebar.slider('Product Weight (lbs)', 4.0, 22.0, 12.0)
    product_mrp = st.sidebar.slider('Product MRP ($)', 31.0, 266.0, 140.0)
    product_area = st.sidebar.slider('Allocated Area Ratio', 0.004, 0.3, 0.06)

    store_id = st.sidebar.selectbox('Store ID', ['OUT001', 'OUT002', 'OUT003', 'OUT004'])
    store_age = st.sidebar.number_input('Store Age (Years)', 17, 40, 20)
    store_size = st.sidebar.selectbox('Store Size', ['Medium', 'High', 'Small'])
    city_type = st.sidebar.selectbox('City Type', ['Tier 1', 'Tier 2', 'Tier 3'])
    store_type = st.sidebar.selectbox('Store Type', ['Supermarket Type1', 'Supermarket Type2', 'Departmental Store', 'Food Mart'])

    data = {
        'product_category': product_category,
        'Product_Weight': product_weight,
        'Product_Sugar_Content': product_sugar,
        'Product_Allocated_Area': product_area,
        'Product_Type': product_type,
        'Product_MRP': product_mrp,
        'Store_Id': store_id,
        'Store_Age': store_age,
        'Store_Size': store_size,
        'Store_Location_City_Type': city_type,
        'Store_Type': store_type
    }
    return pd.DataFrame(data, index=[0])

input_df = user_inputs()

st.subheader('Selected Parameters')
st.dataframe(input_df)

if st.button('Generate Forecast'):
    if model_loaded:
        prediction = model.predict(input_df)[0]
        st.subheader('Predicted Sales')
        st.success(f"Forecasted Revenue: ${prediction:,.2f}")
    else:
        st.error("Prediction unavailable because the model failed to load.")
