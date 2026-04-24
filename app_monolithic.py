import streamlit as st
import pandas as pd
import pickle

# --- 1. KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Student Placement Predictor", layout="wide")

# --- 2. LOAD MODEL ---
@st.cache_resource
def load_model():
    # Mengambil model .pkl hasil pengerjaan nomor 2
    try:
        with open('model_placement.pkl', 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        st.error("File 'model_placement.pkl' tidak ditemukan. Jalankan pipeline_training.py dulu!")
        return None

model = load_model()

# --- 3. SIDEBAR (Informasi Mahasiswa) ---
st.sidebar.header("Developer Info")
st.sidebar.write("**Nama:** [Nama Anda]")
st.sidebar.write("**NIM:** 2802499453")
st.sidebar.write("**Tugas:** Monolithic Deployment")

st.sidebar.divider()
st.sidebar.info("""
Aplikasi ini memprediksi peluang penempatan kerja mahasiswa menggunakan model **Random Forest**.
""")

# --- 4. MAIN UI ---
st.title("Student Placement Prediction System")
st.write("Gunakan formulir di bawah ini untuk memasukkan data mahasiswa dan melihat hasil prediksi.")
st.divider()

# --- 5. FORM INPUT DATA ---
if model is not None:
    with st.form("main_form"):
        st.subheader("📋 Data Profil Mahasiswa")
        
        # Grid layout (3 kolom)
        col1, col2, col3 = st.columns(3)
        
        with col1:
            cgpa = st.number_input("CGPA", 0.0, 10.0, 8.0)
            branch = st.selectbox("Major Branch", ["CSE", "IT", "ECE", "ME", "CE"])
            gender = st.selectbox("Gender", ["Male", "Female"])
            tenth = st.number_input("Tenth Percentage (%)", 0.0, 100.0, 75.0)
            twelfth = st.number_input("Twelfth Percentage (%)", 0.0, 100.0, 75.0)
            attendance = st.slider("Attendance (%)", 0, 100, 90)
        
        with col2:
            coding = st.slider("Coding Skill (1-5)", 1, 5, 3)
            aptitude = st.slider("Aptitude Skill (1-5)", 1, 5, 3)
            comm = st.slider("Communication Skill (1-5)", 1, 5, 3)
            projects = st.number_input("Projects Completed", 0, 15, 2)
            internships = st.number_input("Internships Done", 0, 5, 1)
            backlogs = st.number_input("Backlogs", 0, 10, 0)
            
        with col3:
            study_h = st.number_input("Study Hours/Day", 0, 15, 5)
            sleep_h = st.number_input("Sleep Hours/Day", 1, 12, 7)
            stress = st.slider("Stress Level (1-10)", 1, 10, 5)
            part_time = st.selectbox("Part-time Job?", ["Yes", "No"])
            income = st.selectbox("Income Level", ["Low", "Medium", "High"])
            city = st.selectbox("City Tier", ["Tier 1", "Tier 2", "Tier 3"])

        # Hidden/Default values for other features to match model input
        internet = "Yes"
        hackathons = 1
        certs = 2
        extra = "Medium"

        # Submit button
        submit_btn = st.form_submit_button("PROSES PREDIKSI")

    # --- 6. INFERENCE LOGIC (Logika Prediksi) ---
    if submit_btn:
        # Menyiapkan data untuk diprediksi
        input_data = pd.DataFrame([{
            'gender': gender, 'branch': branch, 'cgpa': cgpa, 
            'tenth_percentage': tenth, 'twelfth_percentage': twelfth,
            'backlogs': backlogs, 'study_hours_per_day': study_h, 
            'attendance_percentage': attendance, 'projects_completed': projects, 
            'internships_completed': internships, 'coding_skill_rating': coding, 
            'communication_skill_rating': comm, 'aptitude_skill_rating': aptitude, 
            'hackathons_participated': hackathons, 'certifications_count': certs, 
            'sleep_hours': sleep_h, 'stress_level': stress, 'part_time_job': part_time, 
            'family_income_level': income, 'city_tier': city, 
            'internet_access': internet, 'extracurricular_involvement': extra
        }])

        # Lakukan prediksi
        prediction = model.predict(input_data)[0]
        prob = model.predict_proba(input_data)[0]

        # --- 7. TAMPILKAN HASIL & VISUALISASI ---
        st.divider()
        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            st.subheader("Prediction Result")
            if prediction == 1:
                st.success("✅ **Status: PLACED**")
                st.balloons()
            else:
                st.error("❌ **Status: NOT PLACED**")
            
            st.metric("Confidence Score", f"{max(prob)*100:.2f}%")

        with res_col2:
            st.subheader("Probability Distribution")
            chart_df = pd.DataFrame({
                'Outcome': ['Not Placed', 'Placed'],
                'Probability': prob
            })
            st.bar_chart(chart_df.set_index('Outcome'))

else:
    st.warning("Menunggu model dimuat...")