import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Page configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Prediction")
st.write("Decision Tree Algorithm का उपयोग करके छात्र के प्रदर्शन का अनुमान लगाएं।")

# Load saved model if available, otherwise train a sample Decision Tree model
MODEL_FILE = "student_performance_model.pkl"

@st.cache_resource
def load_or_train_model():
    try:
        saved = joblib.load(MODEL_FILE)
        if isinstance(saved, dict) and "model" in saved:
            return saved["model"], saved.get("accuracy", None), True
        return saved, None, True
    except Exception:
        # Fallback sample dataset so the app runs cleanly if .pkl is not yet in the repo
        rng = np.random.default_rng(42)
        n_samples = 200
        study_hours = rng.uniform(0.5, 10.0, n_samples)
        attendance = rng.uniform(40.0, 100.0, n_samples)
        previous_score = rng.uniform(30.0, 100.0, n_samples)
        sleep_hours = rng.uniform(4.0, 10.0, n_samples)

        # Target: 1 = Pass / Good Performance, 0 = Needs Improvement
        score_index = (
            study_hours * 6.0
            + attendance * 0.35
            + previous_score * 0.45
            + sleep_hours * 1.5
        )
        target = (score_index >= 85).astype(int)

        X = pd.DataFrame({
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_score": previous_score,
            "sleep_hours": sleep_hours,
        })
        y = target

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        dt_model = DecisionTreeClassifier(max_depth=4, random_state=42)
        dt_model.fit(X_train, y_train)
        acc = accuracy_score(y_test, dt_model.predict(X_test))
        return dt_model, acc, False

model, accuracy, loaded_from_file = load_or_train_model()

if accuracy is not None:
    st.caption(
        f"Model: Decision Tree | Accuracy: {accuracy * 100:.2f}% | "
        f"Source: {'Saved .pkl File' if loaded_from_file else 'Built-in Demo Model'}"
    )

st.divider()

# User Inputs
study_hours = st.slider("Daily Study Hours (पढ़ाई के घंटे)", min_value=0.0, max_value=14.0, value=4.0, step=0.5)
attendance = st.slider("Attendance Percentage (उपस्थिति %)", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
previous_score = st.slider("Previous Exam Score (पिछले अंक %)", min_value=0.0, max_value=100.0, value=65.0, step=1.0)
sleep_hours = st.slider("Sleep Hours (नींद के घंटे)", min_value=3.0, max_value=12.0, value=7.0, step=0.5)

# Prediction Button
if st.button("Predict Performance", type="primary"):
    input_df = pd.DataFrame({
        "study_hours": [study_hours],
        "attendance": [attendance],
        "previous_score": [previous_score],
        "sleep_hours": [sleep_hours],
    })

    try:
        prediction = model.predict(input_df)[0]
        if prediction == 1:
            st.success("✅ Prediction: **Good Performance / Pass** (अच्छा प्रदर्शन)")
        else:
            st.warning("⚠️ Prediction: **Needs Improvement** (सुधार की ज़रूरत है)")
    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.info(
            "यदि आपके सेव किए गए .pkl मॉडल में इनपुट कॉलम्स के नाम या संख्या अलग है, "
            "तो `input_df` के कॉलम्स को अपने ट्रेनिंग डेटा के कॉलम्स से मैच करें।"
        )
