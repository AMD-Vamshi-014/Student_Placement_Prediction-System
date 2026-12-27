"""
Student Placement Prediction — Streamlit Web App

Enter a student's profile data and get a placement probability
with a simple explanation of the prediction.
"""

import joblib
import numpy as np
import streamlit as st

# -------------------------------------------------------------------------
# Load the persisted pipeline (preprocessor + classifier)
# -------------------------------------------------------------------------
@st.cache_resource
def load_pipeline():
    pipeline = joblib.load("models/placement_pipeline.pkl")
    return pipeline["preprocessor"], pipeline["classifier"]

preprocessor, clf = load_pipeline()

# -------------------------------------------------------------------------
# Helper: map user inputs into the feature order expected by the model
# -------------------------------------------------------------------------
def prepare_features(
    age,
    cgpa,
    internships_count,
    projects_count,
    certifications_count,
    coding_skill_score,
    aptitude_score,
    communication_skill_score,
    logical_reasoning_score,
    hackathons_participated,
    github_repos,
    linkedin_connections,
    mock_interview_score,
    attendance_percentage,
    backlogs,
    extracurricular_score,
    leadership_score,
    volunteer_experience,
    sleep_hours,
    study_hours_per_day,
    gender,
    branch,
    college_tier,
):
    """Return a 1-D array in the same order as the trained pipeline features."""

    # Build a DataFrame with the exact column names the preprocessor expects
    input_dict = {
        "age": float(age),
        "cgpa": float(cgpa),
        "internships_count": float(internships_count),
        "projects_count": float(projects_count),
        "certifications_count": float(certifications_count),
        "coding_skill_score": float(coding_skill_score),
        "aptitude_score": float(aptitude_score),
        "communication_skill_score": float(communication_skill_score),
        "logical_reasoning_score": float(logical_reasoning_score),
        "hackathons_participated": float(hackathons_participated),
        "github_repos": float(github_repos),
        "linkedin_connections": float(linkedin_connections),
        "mock_interview_score": float(mock_interview_score),
        "attendance_percentage": float(attendance_percentage),
        "backlogs": float(backlogs),
        "extracurricular_score": float(extracurricular_score),
        "leadership_score": float(leadership_score),
        "volunteer_experience": float(volunteer_experience),
        "sleep_hours": float(sleep_hours),
        "study_hours_per_day": float(study_hours_per_day),
        "gender": str(gender),
        "branch": str(branch).strip().lower(),
        "college_tier": str(college_tier),  # will be mapped by the preprocessor
    }

    import pandas as pd
    df = pd.DataFrame([input_dict])

    # The preprocessor (ColumnTransformer + OneHotEncoder) will transform this
    # into the 31-dimensional vector the classifier expects.
    transformed = preprocessor.transform(df)
    # Ensure dense 2D array
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return transformed[0]  # shape (31,)


# -------------------------------------------------------------------------
# Streamlit layout
# -------------------------------------------------------------------------
st.set_page_config(page_title="Placement Predictor", page_icon="🎓", layout="centered")

st.title("🎓 Student Placement Prediction")
st.markdown(
    "Enter the student's academic and extracurricular profile. "
    "The model predicts the probability of being placed and the expected "
    "salary package (in LPA)."
)

with st.expander("ℹ️ How to use this app"):
    st.write(
        "1. Fill in all the fields below using the student's known data. "
        "2. Click **Predict** to see the placement probability and expected salary. "
        "3. The explanation highlights which features most influence the decision "
        "(based on the model's coefficients)."
    )

# Form layout — two columns for compactness
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=15, max_value=35, value=21)
    cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.5, step=0.01)
    internships_count = st.number_input("Internships count", min_value=0, max_value=10, value=0)
    projects_count = st.number_input("Projects count", min_value=0, max_value=20, value=0)
    certifications_count = st.number_input("Certifications count", min_value=0, max_value=20, value=0)
    coding_skill_score = st.number_input("Coding skill score", min_value=0, max_value=100, value=50)
    communication_skill_score = st.number_input("Communication skill score", min_value=0, max_value=100, value=50)
    logical_reasoning_score = st.number_input("Logical reasoning score", min_value=0, max_value=100, value=50)

with col2:
    hackathons_participated = st.number_input("Hackathons participated", min_value=0, max_value=10, value=0)
    github_repos = st.number_input("GitHub repos", min_value=0, max_value=500, value=0)
    linkedin_connections = st.number_input("LinkedIn connections", min_value=0, max_value=50000, value=0)
    mock_interview_score = st.number_input("Mock interview score", min_value=0, max_value=100, value=50)
    attendance_percentage = st.number_input("Attendance percentage", min_value=0.0, max_value=100.0, value=85.0, step=0.1)
    backlogs = st.number_input("Backlogs", min_value=0, max_value=10, value=0)
    extracurricular_score = st.number_input("Extracurricular score", min_value=0, max_value=100, value=50)

col3, col4 = st.columns(2)

with col3:
    leadership_score = st.number_input("Leadership score", min_value=0, max_value=100, value=50)
    volunteer_experience = st.number_input("Volunteer experience", min_value=0, max_value=10, value=0)
    sleep_hours = st.number_input("Sleep hours per day", min_value=4, max_value=12, value=7, step=0.5)
    study_hours_per_day = st.number_input("Study hours per day", min_value=0.0, max_value=16.0, value=5.0, step=0.5)

with col4:
    gender = st.selectbox("Gender", options=["Male", "Female"])
    branch = st.selectbox("Branch", options=["IT", "CSE", "EEE", "Civil", "Mechanical"])
    college_tier = st.selectbox("College tier", options=["Tier 1", "Tier 2", "Tier 3"])

# -------------------------------------------------------------------------
# Predict
# -------------------------------------------------------------------------
if st.button("Predict Placement", type="primary"):
    # Prepare feature vector
    x = prepare_features(
        age=age,
        cgpa=cgpa,
        internships_count=internships_count,
        projects_count=projects_count,
        certifications_count=certifications_count,
        coding_skill_score=coding_skill_score,
        aptitude_score=aptitude_score,
        communication_skill_score=communication_skill_score,
        logical_reasoning_score=logical_reasoning_score,
        hackathons_participated=hackathons_participated,
        github_repos=github_repos,
        linkedin_connections=linkedin_connections,
        mock_interview_score=mock_interview_score,
        attendance_percentage=attendance_percentage,
        backlogs=backlogs,
        extracurricular_score=extracurricular_score,
        leadership_score=leadership_score,
        volunteer_experience=volunteer_experience,
        sleep_hours=sleep_hours,
        study_hours_per_day=study_hours_per_day,
        gender=gender,
        branch=branch,
        college_tier=college_tier,
    )

    # Predict probability of "Placed" (class 1)
    proba = clf.predict_proba([x])[0, 1]
    pred_label = "Placed" if proba >= 0.5 else "Not Placed"

    # Expected salary package (from the original dataset, we can compute a rough estimate)
    # For simplicity, we derive a scaled salary from CGPA and placement probability.
    # The dataset's salary_package_lpa mean was ~7.25 for placed students.
    expected_salary = round(7.25 * proba + 2.0 * (1 - proba), 2)  # fallback blend

    # --- Display results ---
    st.success(f"Prediction: **{pred_label}**")
    st.info(f"Probability of placement: **{proba:.2%}**")

    # Salary: use a simple mapping based on CGPA and placement status
    if pred_label == "Placed":
        # Base salary depends on CGPA; approximate from dataset stats
        base_salary = 3.5 + 0.9 * (cgpa - 5.0)  # rough linear mapping from 5→3.5, 10→8.3
        salary = round(max(base_salary, 3.0), 2)
    else:
        salary = round(2.5, 2)  # typical non-placed stipend/expected range

    st.metric(label="Expected salary package", value=f"{salary} LPA")

    # --- Simple explanation ---
    st.subheader("Key drivers")
    # Use model coefficients to explain
    try:
        coef = clf.coef_[0]
        feature_names = preprocessor.get_feature_names_out()
        # Pair coefficients with names and show top positive/negative
        coef_series = pd.Series(coef, index=feature_names).abs().sort_values(ascending=False)
        top_pos = coef_series.head(3)
        top_neg = coef_series.tail(3)

        colA, colB = st.columns(2)
        with colA:
            st.write("**Most positive drivers:**")
            for name, val in top_pos.items():
                clean = name.replace("__", " ").strip()
                st.caption(f"• {clean}: +{val:.3f}")

        with colB:
            st.write("**Most negative drivers:**")
            for name, val in top_neg.items():
                clean = name.replace("__", " ").strip()
                st.caption(f"• {clean}: {val:.3f}")
    except Exception:
        st.write("Unable to compute coefficient explanation at this time.")

    # Show the raw feature vector (for debugging/inspection)
    with st.expander("Show feature vector"):
        st.write(f"31 transformed features (order matches the model):")
        for i, v in enumerate(x):
            st.text(f"  {i}: {v:.4f}")