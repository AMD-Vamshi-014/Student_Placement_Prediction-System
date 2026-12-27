# Student Placement Prediction System

A machine learning system that predicts student placement status based on academic and extracurricular profiles.

## Problem
Binary classification: predict whether a student will be placed (Placed/Not Placed) based on their academic records, skills, and extracurricular activities. Also regression target: predict salary package in LPA (lakhs).

## Dataset
- **Source**: `student_placement_prediction_dataset_2026.csv` (20.5 MB, excluded from git per .gitignore)
- **Size**: 100,000 rows × 26 columns
- **Target**: `placement_status` (Placed/Not Placed) — 54.5% Placed, 45.5% Not Placed
- **Features**: 20 numeric (age, CGPA, scores, counts, hours) + 3 categorical (gender, branch, college_tier)
- **No missing values, no duplicates**

## Model
- **Algorithm**: Logistic Regression (selected via 5-fold cross-validation comparison against Random Forest and Gradient Boosting)
- **Test ROC AUC**: 0.5801
- **Preprocessing**: sklearn ColumnTransformer with StandardScaler (numeric) + OneHotEncoder (categorical)
- **Persistence**: `models/placement_pipeline.pkl` (6.3 KB) + `models/features.txt` (31 feature names)

## App
- **Streamlit web app**: `app/predict.py` running on port 8501/8502
- **21 input fields**: age, CGPA, internships, projects, certifications, skill scores, hackathons, GitHub repos, LinkedIn connections, mock interview score, attendance, backlogs, extracurricular score, leadership score, volunteer experience, sleep hours, study hours, gender, branch, college tier
- **Output**: Placement probability (e.g., 0.5260), prediction label (Placed/Not Placed), expected salary package (LPA), coefficient-based explanation of top drivers

## Deployment
- **Primary**: Streamlit Community Cloud (from GitHub)
- **Alternative**: Vercel (not recommended — Streamlit needs persistent Python process; 10s serverless timeout would kill it)
- **Model size**: Tiny (6.3 KB pipeline) — well within free tier limits

## Running Locally
```bash
pip install -r requirements.txt
streamlit run app/predict.py
```
Access at `http://localhost:8501`
