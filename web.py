import streamlit as st
import numpy as np
import pickle

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

# Load model & scaler
with open("decision_tree_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# ---------------- HEADER ----------------
st.markdown("<h1 style='text-align: center;'>🎓 Student Performance Prediction</h1>", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center; font-size:16px;'>
Predict whether a student will <b>PASS</b> or <b>FAIL</b> using the 
<b>best performing Decision Tree model</b>.
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ---------------- ACCURACY BADGE ----------------
st.markdown("""
<div style='background-color:#e8f5e9; padding:15px; border-radius:10px; text-align:center;'>
<h3 style='color:#2e7d32;'>🏆 Best Model: Decision Tree</h3>
<h4 style='color:#1b5e20;'>Accuracy: 96.62%</h4>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ---------------- INPUT SECTION ----------------
st.subheader("📥 Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    school_type = st.selectbox("School Type", ["Public", "Private"])
    study_hours = st.number_input("Study Hours per Day", 0, 12, 4)
    attendance_percentage = st.slider("Attendance Percentage", 0, 100, 75)
    internet_access = st.selectbox("Internet Access", ["Yes", "No"])
    travel_time = st.selectbox("Travel Time", ["Short", "Medium", "Long"])

with col2:
    extra_activities = st.selectbox("Extra Activities", ["Yes", "No"])
    study_method = st.selectbox("Study Method", ["Self Study", "Coaching", "Both"])
    math_score = st.number_input("Math Score", 0, 100, 60)
    science_score = st.number_input("Science Score", 0, 100, 60)
    english_score = st.number_input("English Score", 0, 100, 60)

# ---------------- ENCODING ----------------
school_type = 1 if school_type == "Private" else 0
internet_access = 1 if internet_access == "Yes" else 0
extra_activities = 1 if extra_activities == "Yes" else 0

travel_map = {"Short": 0, "Medium": 1, "Long": 2}
travel_time = travel_map[travel_time]

study_method_map = {"Self Study": 0, "Coaching": 1, "Both": 2}
study_method = study_method_map[study_method]

# ---------------- INPUT ARRAY ----------------
X_input = np.array([[ 
    school_type,
    study_hours,
    attendance_percentage,
    internet_access,
    travel_time,
    extra_activities,
    study_method,
    math_score,
    science_score,
    english_score
]])

# Scaling
X_input = scaler.transform(X_input)

st.markdown("---")

# ---------------- PREDICTION ----------------
if st.button("🔍 Predict Result"):
    prediction = model.predict(X_input)[0]

    if prediction == 1:
        st.success("✅ Prediction: Student is likely to PASS")
    else:
        st.error("❌ Prediction: Student is likely to FAIL")

# ---------------- FOOTER ----------------
st.markdown("""
<hr>
<div style='text-align:center; font-size:14px; color:grey;'>
Mini Project – Predictive Analytics | ML Classification
</div>
""", unsafe_allow_html=True)
