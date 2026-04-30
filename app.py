import streamlit as st
import pandas as pd
import numpy as np
import pickle

st.set_page_config(page_title="Customer Travel Target Prediction", page_icon="✈️", layout="wide")

# Custom CSS for premium UI
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stApp {
        background-image: radial-gradient(circle at 50% 0%, #1e293b, #0f172a);
    }
    h1, h2, h3 {
        color: #e2e8f0 !important;
        font-family: 'Inter', sans-serif;
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        border: 1px solid rgba(255,255,255,0.1);
        backdrop-filter: blur(10px);
        margin-bottom: 20px;
    }
    .stButton>button {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 15px rgba(59, 130, 246, 0.4);
    }
    div[data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.95);
        border-right: 1px solid rgba(255,255,255,0.05);
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 style='text-align: center; margin-bottom: 2rem;'>✈️ Intelligent Customer Prediction App</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #94a3b8; font-size: 1.1rem;'>Leveraging Random Forest Machine Learning to accurately predict customer targeting based on travel and profile data.</p>", unsafe_allow_html=True)

st.markdown("<hr style='border: 1px solid rgba(255,255,255,0.1); margin-bottom: 2rem;'/>", unsafe_allow_html=True)

# Main UI layout
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 👤 Demographics & Income")
    st.markdown("Please configure the customer's demographics.")
    
    with st.expander("Demographics", expanded=True):
        age = st.slider('Age', 18, 100, 30)
        annual_income = st.selectbox('Annual Income Class', ('Low Income', 'Middle Income', 'High Income'))
        account_synced = st.selectbox('Account Synced To Social Media', ('No', 'Yes'))

with col2:
    st.markdown("### ✈️ Travel Behavior")
    st.markdown("Configure travel specific inputs.")
    
    with st.expander("Travel Details", expanded=True):
        frequent_flyer = st.selectbox('Frequent Flyer', ('No', 'Yes', 'No Record'))
        services_opted = st.slider('Services Opted', 1, 10, 2)
        booked_hotel = st.selectbox('Booked Hotel Or Not', ('No', 'Yes'))

# Assemble input dictionary
data = {
    'Age': age,
    'FrequentFlyer': frequent_flyer,
    'AnnualIncomeClass': annual_income,
    'ServicesOpted': services_opted,
    'AccountSyncedToSocialMedia': account_synced,
    'BookedHotelOrNot': booked_hotel
}
df = pd.DataFrame(data, index=[0])

st.markdown("<br><hr style='border: 1px solid rgba(255,255,255,0.1);'/>", unsafe_allow_html=True)
st.markdown("### 📊 Prediction Results")

# Predict button
if st.button("Generate Prediction", use_container_width=True):
    with st.spinner("Analyzing customer data..."):
        try:
            # Load training data to fit encoders
            churn_df = pd.read_csv('customer_churn.csv')
            
            from sklearn.preprocessing import LabelEncoder
            encoders = {}
            for col in churn_df.select_dtypes(include=['object']).columns:
                if col != 'Target':
                    le = LabelEncoder()
                    le.fit(churn_df[col].astype(str))
                    encoders[col] = le
                    
            # Encode user input safely
            for col in df.columns:
                if col in encoders:
                    df[col] = df[col].astype(str).map(lambda s: encoders[col].transform([s])[0] if s in encoders[col].classes_ else 0)
            
            # Load the model
            with open('model.pkl', 'rb') as f:
                model = pickle.load(f)
                
            prediction = model.predict(df)
            prediction_proba = model.predict_proba(df)
            
            res_col1, res_col2 = st.columns(2)
            
            if prediction[0] == 1:
                with res_col1:
                    st.error("🎯 TARGET EVENT: YES")
                    st.write("This customer is predicted to hit the target.")
                with res_col2:
                    st.metric("Probability of Target", f"{prediction_proba[0][1]*100:.1f}%")
            else:
                with res_col1:
                    st.success("🛑 TARGET EVENT: NO")
                    st.write("This customer is predicted NOT to hit the target.")
                with res_col2:
                    st.metric("Probability of Target", f"{prediction_proba[0][1]*100:.1f}%")
                    
            st.progress(float(prediction_proba[0][1]))
            st.caption("Probability Meter (0% = No Target, 100% = Target)")

        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")
