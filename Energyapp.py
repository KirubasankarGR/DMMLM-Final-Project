import streamlit as st
import joblib
import pandas as pd
import numpy as np

# Load the saved scaler and models
scaler_energy = joblib.load('scaler_energy.pkl')
lr_energy_model = joblib.load('lr_energy_model.pkl')
svr_energy_model = joblib.load('svr_energy_model.pkl')
knn_energy_model = joblib.load('knn_energy_model.pkl')

# Streamlit app title
st.title('Energy Consumption Prediction')

# Input fields for features
st.header('Enter Building Features')

square_footage = st.number_input('Square Footage', min_value=0.0)
number_of_occupants = st.number_input('Number of Occupants', min_value=0)
appliances_used = st.number_input('Appliances Used', min_value=0)
average_temperature = st.number_input('Average Temperature (°C)', min_value=-50.0, max_value=50.0)

building_type = st.selectbox('Building Type', ['Commercial', 'Industrial', 'Residential'])

# Map building type to one-hot encoded columns (matching training data)
building_type_industrial = 0
building_type_residential = 0

if building_type == 'Industrial':
    building_type_industrial = 1
elif building_type == 'Residential':
    building_type_residential = 1

# Prediction button
if st.button('Predict Energy Consumption'):
    # Create a DataFrame from input values
    input_data = pd.DataFrame([[
        square_footage,
        number_of_occupants,
        appliances_used,
        average_temperature,
        building_type_industrial,
        building_type_residential
    ]], columns=['Square Footage', 'Number of Occupants', 'Appliances Used', 'Average Temperature', 'Building Type_Industrial', 'Building Type_Residential'])

    # Scale the input data
    input_data_scaled = scaler_energy.transform(input_data)

    # Make predictions using each model
    pred_lr = lr_energy_model.predict(input_data_scaled)[0]
    pred_svr = svr_energy_model.predict(input_data_scaled)[0]
    pred_knn = knn_energy_model.predict(input_data_scaled)[0]

    # Display predictions
    st.header('Predicted Energy Consumption')
    st.write(f'Linear Regression Prediction: {pred_lr:.2f} kWh')
    st.write(f'SVR Prediction: {pred_svr:.2f} kWh')
    st.write(f'KNN Regressor Prediction: {pred_knn:.2f} kWh')
