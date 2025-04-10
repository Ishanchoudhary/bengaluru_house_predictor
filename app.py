import streamlit as st
import joblib
import numpy as np

# Load the trained model and columns
try:
    model = joblib.load('bangalore_house_price_model.pkl')
    columns = joblib.load('bangalore_house_price_columns.pkl')
except FileNotFoundError:
    st.error("Model or columns file not found. Please ensure 'bangalore_house_price_model.pkl' and 'bangalore_house_price_columns.pkl' are in the same directory.")
    st.stop()

st.title("Bangalore House Price Predictor")
st.write("Enter the details of the house to get an estimated price.")

# Input fields for the user
location = st.selectbox("Location", sorted(list(columns[3:]))) # Exclude 'total_sqft', 'bath', 'bhk'
sqft = st.number_input("Total Square Feet", min_value=500, max_value=10000, value=1200)
bath = st.slider("Number of Bathrooms", min_value=1, max_value=10, value=2)
bhk = st.slider("Number of BHK", min_value=1, max_value=10, value=2)

# Prediction button
if st.button("Predict Price"):
    try:
        # Create input array for prediction
        x = np.zeros(len(columns))
        x[0] = sqft
        x[1] = bath
        x[2] = bhk

        # Find the index of the selected location
        loc_index = np.where(columns == location)[0]
        if len(loc_index) > 0:
            x[loc_index[0]] = 1
        # If location is not in trained data, it defaults to all zeros for location dummies,
        # effectively predicting for the 'other' category if 'other' was in training data.
        # Ensure 'other' is part of `columns` during training if handling unseen locations.

        predicted_price = model.predict([x])[0]
        st.success(f"Estimated Price: {predicted_price:.2f} Lakhs")

    except Exception as e:
        st.error(f"An error occurred during prediction: {e}")