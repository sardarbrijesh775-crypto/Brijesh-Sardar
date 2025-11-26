
import streamlit as st
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


st.set_page_config(page_title="🏡 House Price Prediction App", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")   

@st.cache_data
def load_data():
    try:
        return pd.read_csv("data.csv") 
    except FileNotFoundError:
        return pd.DataFrame()  

model = load_model()
data = load_data()


st.sidebar.title("🏠 Navigation Menu")
page = st.sidebar.radio("List:", ["🏡 Predict", "📊 Explore", "ℹ️ About Project"])


if page == "🏡 Predict":
    st.title("🏡 House Price Prediction Web App")
    st.write("This app uses machine learning to predict house prices based on several input features.")
    st.divider()

    st.header("Enter House Details")

    Bedrooms = st.number_input("Number of Bedrooms", min_value=0, value=3)
    Bathrooms = st.number_input("Number of Bathrooms", min_value=0, value=2)
    LivingArea = st.number_input("Living Area (sq ft)", min_value=200, value=1500)
    Condition = st.number_input("Renovation Year", min_value=0, value=2010)
    numberofschool = st.number_input("Number of Nearby Schools", min_value=0, value=4)

    st.divider()
    x = [[Bedrooms, Bathrooms, LivingArea, Condition, numberofschool]]

    predict_button = st.button("🔮 Predict Price")

    if predict_button:
        x_array = np.array(x)
        prediction = model.predict(x_array)[0]
        st.balloons()
        st.success(f"🏠 **Predicted House Price:** ${prediction:,.2f}")
        st.info("Prediction generated using your trained ML model.")
    else:
        st.info("Enter all details and click **Predict Price** to get an estimated value.")

# ===============================
# EXPLORE PAGE
# ===============================
elif page == "📊 Explore":
    st.title("📊 Explore the Dataset")
    if data.empty:
        st.warning("⚠️ No data.csv found. Please add your dataset in the app folder to enable exploration.")
    else:
        st.subheader("Dataset Overview")
        st.dataframe(data.head())

        st.subheader("Summary Statistics")
        st.dataframe(data.describe())

        st.subheader("Correlation Heatmap")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(data.corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)


# ===============================
# ABOUT PAGE
# ===============================
elif page == "ℹ️ About Project":
    st.title("📘 About This Project")
    st.write("""
    ### 🧠 Project: House Price Prediction
    - **Duration:** 45 Days Python + ML Training Project  
    - **Goal:** Predict house prices based on input features using a trained machine learning model.  
    - **Technology Stack:**  
      - Python 🐍  
      - Scikit-learn 🤖  
      - Streamlit 🌐  
      - Pandas & Numpy 📊  

    ---
    ### 🔍 Features:
    - Interactive UI for entering house details  
    - On-click prediction of house price  
    - Data exploration page with visualizations  
    - Reusable trained model via `joblib`
    ---
    """)

    st.subheader("👨‍💻 Developed By:")
    st.write("""
    - **Student / Developer:** Brijesh Sardar Tharu 
    - **Training Duration:** 45 Days  
    - **Mentor / Instructor:** Hemant Kaur  
    - **Institute:** Future Finders
    """)
