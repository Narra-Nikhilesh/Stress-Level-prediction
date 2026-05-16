import streamlit as st
import pandas as pd
import pickle

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Stress Level Predictor",
    page_icon="🧠",
    layout="centered"
)

# =========================
# LOAD MODEL FILES
# =========================
model = pickle.load(open("stress_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

# =========================
# CUSTOM CSS
# =========================
st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

h1 {
    text-align: center;
    color: #2c3e50;
}

.stButton>button {
    width: 100%;
    background-color: #4CAF50;
    color: white;
    font-size: 20px;
    border-radius: 10px;
    height: 50px;
    border: none;
    font-weight: bold;
}

.stButton>button:hover {
    background-color: #45a049;
}

.result-box {
    padding: 20px;
    border-radius: 12px;
    font-size: 24px;
    text-align: center;
    font-weight: bold;
    margin-top: 20px;
}

.low {
    background-color: #d4edda;
    color: #155724;
}

.medium {
    background-color: #fff3cd;
    color: #856404;
}

.high {
    background-color: #f8d7da;
    color: #721c24;
}

.suggestion-box {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    margin-top: 20px;
    box-shadow: 0px 0px 10px rgba(0,0,0,0.1);
}

</style>
""", unsafe_allow_html=True)

# =========================
# TITLE
# =========================
st.title("🧠 Stress Level Predictor")

st.markdown(
    "<h4 style='text-align:center;'>Predict student stress level using Machine Learning</h4>",
    unsafe_allow_html=True
)

st.write("")

# =========================
# INPUTS
# =========================

col1, col2 = st.columns(2)

with col1:

    anxiety_level = st.selectbox("Anxiety Level", list(range(0, 11)))
    self_esteem = st.selectbox("Self Esteem", list(range(0, 31)))
    mental_health_history = st.selectbox("Mental Health History", [0, 1])
    depression = st.selectbox("Depression", list(range(0, 11)))
    headache = st.selectbox("Headache", list(range(0, 6)))
    blood_pressure = st.selectbox("Blood Pressure", list(range(0, 6)))
    sleep_quality = st.selectbox("Sleep Quality", list(range(0, 6)))
    breathing_problem = st.selectbox("Breathing Problem", list(range(0, 6)))
    noise_level = st.selectbox("Noise Level", list(range(0, 6)))
    living_conditions = st.selectbox("Living Conditions", list(range(0, 6)))

with col2:

    safety = st.selectbox("Safety", list(range(0, 6)))
    basic_needs = st.selectbox("Basic Needs", list(range(0, 6)))
    academic_performance = st.selectbox("Academic Performance", list(range(0, 6)))
    study_load = st.selectbox("Study Load", list(range(0, 6)))
    teacher_student_relationship = st.selectbox("Teacher Student Relationship", list(range(0, 6)))
    future_career_concerns = st.selectbox("Future Career Concerns", list(range(0, 6)))
    social_support = st.selectbox("Social Support", list(range(0, 6)))
    peer_pressure = st.selectbox("Peer Pressure", list(range(0, 6)))
    extracurricular_activities = st.selectbox("Extracurricular Activities", list(range(0, 6)))
    bullying = st.selectbox("Bullying", list(range(0, 6)))

# =========================
# PREDICTION
# =========================

st.write("")

if st.button("Predict Stress Level"):

    input_data = pd.DataFrame([[
        anxiety_level,
        self_esteem,
        mental_health_history,
        depression,
        headache,
        blood_pressure,
        sleep_quality,
        breathing_problem,
        noise_level,
        living_conditions,
        safety,
        basic_needs,
        academic_performance,
        study_load,
        teacher_student_relationship,
        future_career_concerns,
        social_support,
        peer_pressure,
        extracurricular_activities,
        bullying
    ]], columns=features)

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)[0]

    # =========================
    # LOW STRESS
    # =========================

    if prediction == 0:

        st.markdown(
            """
            <div class='result-box low'>
            😊 Predicted Stress Level: LOW
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class='suggestion-box'>
        
        <h3>✅ Suggestions for Low Stress</h3>

        ✔ Maintain your healthy routine<br>
        ✔ Continue regular exercise and good sleep<br>
        ✔ Stay socially connected with friends and family<br>
        ✔ Keep balancing academics and relaxation<br>
        ✔ Practice meditation or mindfulness regularly<br>

        </div>
        """, unsafe_allow_html=True)

    # =========================
    # MODERATE STRESS
    # =========================

    elif prediction == 1:

        st.markdown(
            """
            <div class='result-box medium'>
            😐 Predicted Stress Level: MODERATE
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class='suggestion-box'>

        <h3>⚠ Suggestions for Moderate Stress</h3>

        ✔ Create a proper study timetable<br>
        ✔ Take short breaks during study hours<br>
        ✔ Avoid overthinking and procrastination<br>
        ✔ Talk with friends, teachers, or mentors<br>
        ✔ Improve sleep schedule and reduce screen time<br>
        ✔ Spend time on hobbies and extracurricular activities<br>

        </div>
        """, unsafe_allow_html=True)

    # =========================
    # HIGH STRESS
    # =========================

    else:

        st.markdown(
            """
            <div class='result-box high'>
            😟 Predicted Stress Level: HIGH
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class='suggestion-box'>

        <h3>🚨 Suggestions for High Stress</h3>

        ✔ Take proper rest and avoid excessive workload<br>
        ✔ Speak with parents, teachers, or counselors<br>
        ✔ Practice deep breathing and meditation daily<br>
        ✔ Reduce academic pressure with proper planning<br>
        ✔ Avoid isolation and connect with supportive people<br>
        ✔ Maintain healthy eating and sleeping habits<br>
        ✔ Seek professional mental health support if needed<br>

        </div>
        """, unsafe_allow_html=True)

# =========================
# FOOTER
# =========================

st.write("")
st.markdown("---")
st.markdown(
    "<center>Developed using Machine Learning and Streamlit</center>",
    unsafe_allow_html=True
)
# python -m streamlit run app.py