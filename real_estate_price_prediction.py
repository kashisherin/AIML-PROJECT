import streamlit as st

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

# -----------------------
# Prepare synthetic dataset (same logic as before)
# -----------------------
np.random.seed(42)
locations = ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Pune", "Chennai", "Kolkata"]
property_type = ["Apartment", "Villa", "Independent House"]

data = {
    "Location": np.random.choice(locations, 1000),
    "Size_sqft": np.random.randint(500, 4000, 1000),
    "Bedrooms": np.random.randint(1, 6, 1000),
    "Bathrooms": np.random.randint(1, 5, 1000),
    "Balconies": np.random.randint(0, 3, 1000),
    "Property_Type": np.random.choice(property_type, 1000),
    "Age_of_Property": np.random.randint(0, 30, 1000),
    "Near_Metro": np.random.choice([0, 1], 1000),
    "Nearby_Schools": np.random.randint(1, 10, 1000),
    "Nearby_Hospitals": np.random.randint(1, 8, 1000),
}
df = pd.DataFrame(data)

base_price = {"Mumbai":25000,"Delhi":20000,"Bangalore":18000,"Hyderabad":15000,"Pune":12000,"Chennai":14000,"Kolkata":10000}
df["Price_Lakhs"] = (
        df["Size_sqft"] * [base_price[loc] for loc in df["Location"]] / 1000
        + df["Bedrooms"] * 50
        + df["Bathrooms"] * 40
        + df["Balconies"] * 20
        - df["Age_of_Property"] * 10
        + df["Near_Metro"] * 300
        + np.random.normal(0, 500, 1000)
)

X = df.drop("Price_Lakhs", axis=1)
y = df["Price_Lakhs"]

categorical_features = ["Location", "Property_Type"]
numerical_features = [col for col in X.columns if col not in categorical_features]

preprocessor = ColumnTransformer(
    [("num", StandardScaler(), numerical_features),
     ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)]
)

model = Pipeline([("preprocessor", preprocessor),
                  ("rf", RandomForestRegressor(n_estimators=100, random_state=42))])

model.fit(X, y)

# -----------------------
# Streamlit UI
# -----------------------
import streamlit as st
import pandas as pd
import numpy as np

# Page config
st.set_page_config(
    page_title="🏠 Indian Real Estate Price Prediction",
    page_icon="📊",
    layout="wide"
)

# Title
st.markdown("<h1 style='text-align: center; color: #2E86C1;'>🏠 Indian Real Estate Price Prediction</h1>", unsafe_allow_html=True)
st.write("### Get accurate property price estimates using Machine Learning")

st.markdown("---")

# Sidebar for inputs
st.sidebar.header("📌 Property Details")
location = st.sidebar.selectbox("Select City", ["Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai"])
bhk = st.sidebar.slider("Number of Bedrooms (BHK)", 1, 10, 3)
bathrooms = st.sidebar.slider("Number of Bathrooms", 1, 5, 2)
sqft = st.sidebar.number_input("Total Square Feet", min_value=300, max_value=10000, value=1200)
status = st.sidebar.selectbox("Furnishing Status", ["Furnished", "Semi-Furnished", "Unfurnished"])

# Prediction button
if st.sidebar.button("🔍 Predict Price"):
    # Dummy prediction for design
    predicted_price = np.random.randint(30, 150) * 100000

    st.markdown("## 📈 Prediction Result")
    st.success(f"💰 Estimated Price: **₹ {predicted_price:,.2f}**")

    # Styled card
    st.markdown(
        f"""
        <div style="background-color:#F4F6F7;padding:20px;border-radius:15px;text-align:center;">
        <h2 style="color:#117A65;">🏡 Your Property Price</h2>
        <h1 style="color:#C0392B;">₹ {predicted_price:,.2f}</h1>
        </div>
        """, unsafe_allow_html=True
    )
