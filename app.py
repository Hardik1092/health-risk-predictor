import streamlit as st
import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# --- 1. SETUP THE PAGE (Title & Layout) ---
st.set_page_config(
    page_title="Health Risk Predictor",
    page_icon="🩺",
    layout="wide"
)

# --- 2. LOAD DATA & TRAIN BRAIN (Hidden from user) ---
@st.cache_data
def load_data_and_train():
    # Load the fake data we created
    try:
        df = pd.read_csv('medical_data_advanced.csv')
    except FileNotFoundError:
        return None, None, None
    
    # Convert text to numbers (e.g., "Male" -> 1)
    encoders = {}
    for col in ['Gender', 'Smoking', 'Alcohol', 'PhysicalActivity', 'DietQuality']:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    # Separate Inputs (X) and Output (y)
    X = df.drop('HighRiskLabel', axis=1)
    y = df['HighRiskLabel']
    
    # Train the AI
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = GradientBoostingClassifier(n_estimators=150, max_depth=4)
    model.fit(X_train, y_train)
    
    return model, encoders

# Load the model
model, encoders = load_data_and_train()

# Check if data exists
if model is None:
    st.error("⚠️ ERROR: Data file missing.")
    st.info("Please run 'python generate_data.py' in your terminal first!")
    st.stop()

# --- 3. THE SIDEBAR (Navigation) ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3004/3004458.png", width=80)
    st.title("MediCheck AI")
    st.write("This tool helps NGOs screen people for **Diabetes & Hypertension risk** without blood tests.")
    st.markdown("---")
    st.write("**How to use:**")
    st.write("1. Enter patient details on the left.")
    st.write("2. Click 'Check Health Risk'.")
    st.write("3. Read the advice.")

# --- 4. THE MAIN SCREEN ---
st.title("🩺 Early Disease Detection System")
st.markdown("### Enter Patient Information")

# Create two big columns: Left for Inputs, Right for Results
left_column, right_column = st.columns([1, 1.5], gap="large")

with left_column:
    st.info("📝 **Step 1: Fill Details**")
    
    # Group 1: Basic Body Stats
    st.markdown("**Personal Details**")
    age = st.slider("Patient Age", 18, 90, 45, help="Age of the patient in years")
    gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
    
    # Tooltip helps explain what BMI is
    bmi = st.number_input("BMI Score", 15.0, 50.0, 24.0, help="Body Mass Index. Normal is 18-25. Overweight is 25+.")
    
    st.markdown("---")
    
    # Group 2: Lifestyle Habits
    st.markdown("**Lifestyle & Habits**")
    sleep = st.slider("Average Sleep (Hours)", 3, 12, 7)
    smoking = st.selectbox("Do they smoke?", ["No", "Yes"], help="Regular smoking increases risk significantly")
    alcohol = st.selectbox("Alcohol Consumption", ["No", "Occasional", "Frequent"])
    activity = st.select_slider("Physical Activity Level", options=["Sedentary", "Moderate", "Active"], help="Sedentary means mostly sitting. Active means daily exercise.")
    diet = st.select_slider("Diet Quality", options=["Poor", "Average", "Good"], help="Poor = High sugar/junk food. Good = Fruits/Veg.")
    
    # The Big Button
    check_btn = st.button("🏥 Check Health Risk", type="primary")

with right_column:
    st.info("📊 **Step 2: View Results**")
    
    if check_btn:
        # Show a loading spinner to make it look professional
        with st.spinner("AI is analyzing lifestyle patterns..."):
            time.sleep(1.5) # Fake delay for effect
            
            # Prepare the data for the AI
            input_data = pd.DataFrame([[
                age,
                encoders['Gender'].transform([gender])[0],
                bmi,
                encoders['Smoking'].transform([smoking])[0],
                encoders['Alcohol'].transform([alcohol])[0],
                encoders['PhysicalActivity'].transform([activity])[0],
                encoders['DietQuality'].transform([diet])[0],
                sleep
            ]], columns=['Age', 'Gender', 'BMI', 'Smoking', 'Alcohol', 'PhysicalActivity', 'DietQuality', 'SleepHours'])
            
            # Get Prediction
            probability = model.predict_proba(input_data)[0][1] # Risk Score (0.0 to 1.0)
            
            # --- DISPLAY THE RESULT ---
            st.markdown("### Risk Assessment Report")
            
            # Visual Progress Bar
            st.progress(probability)
            
            if probability > 0.6:
                # RED ZONE
                st.error(f"🔴 **HIGH RISK DETECTED** ({int(probability*100)}% Chance)")
                st.write("This patient's lifestyle strongly indicates a risk of Hypertension or Diabetes.")
                st.warning("👉 **Recommendation:** Please refer this patient to a doctor for a Blood Sugar & BP Check immediately.")
                
            elif probability > 0.35:
                # YELLOW ZONE
                st.warning(f"🟡 **MODERATE RISK** ({int(probability*100)}% Chance)")
                st.write("The patient is borderline. They are not sick yet, but their habits need to change.")
                st.info("👉 **Recommendation:** Advise them to improve their diet and walk daily.")
                
            else:
                # GREEN ZONE
                st.success(f"🟢 **LOW RISK / HEALTHY** ({int(probability*100)}% Chance)")
                st.write("Great news! This patient has healthy lifestyle markers.")
                st.success("👉 **Recommendation:** No action needed. Encourage them to keep it up!")
            
            # Simple Chart
            st.markdown("---")
            st.write("**What is contributing to this risk?**")
            # Show simple bar chart of importance
            factors = pd.DataFrame({
                'Factor': ['Age', 'BMI', 'Smoking', 'Alcohol', 'Activity', 'Diet', 'Sleep'],
                'Importance': model.feature_importances_[:7] # Just top 7 for simplicity
            })
            st.bar_chart(factors.set_index("Factor"))

    else:
        # Default state when app opens
        st.write("👈 **Waiting for input...**")
        st.write("Please enter the details on the left and click the button.")
        st.image("https://img.freepik.com/free-vector/health-check-concept-illustration_114360-2459.jpg?w=800", caption="AI Health Assistant")