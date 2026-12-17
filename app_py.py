import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="centered",
)

st.title("🎓 Student Performance Prediction")
st.write("Predict student performance using a Decision Tree model.")


def assign_performance_label(score):
    if score < 30.0:
        return "Fail"
    elif score <= 80.0:
        return "Needs Improvement"
    else:
        return "Pass"


@st.cache_resource
def load_or_train_model():
    model_files = ["model.pkl", "decision_tree_model.joblib", "student_model.pkl"]
    for file_name in model_files:
        if os.path.exists(file_name):
            return joblib.load(file_name), None, file_name

    rng = np.random.default_rng(42)
    n_samples = 600

    study_hours = np.round(rng.uniform(0.0, 10.0, n_samples), 1)
    attendance = np.round(rng.uniform(0.0, 100.0, n_samples), 1)
    prev_score = np.round(rng.uniform(0.0, 100.0, n_samples), 1)
    sleep_hours = np.round(rng.uniform(0.0, 12.0, n_samples), 1)

    # Composite performance score (0 to 100 scale)
    performance_score = (
        study_hours * 2.5
        + attendance * 0.30
        + prev_score * 0.40
        + sleep_hours * 1.5
    )

    target = [assign_performance_label(s) for s in performance_score]

    df = pd.DataFrame({
        "Daily Study Hours": study_hours,
        "Attendance Percentage": attendance,
        "Previous Exam Score": prev_score,
        "Sleep Hours": sleep_hours,
        "Performance": target,
    })

    X = df[
        [
            "Daily Study Hours",
            "Attendance Percentage",
            "Previous Exam Score",
            "Sleep Hours",
        ]
    ]
    y = df["Performance"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = DecisionTreeClassifier(max_depth=6, random_state=42)
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    return clf, acc, "Built-in Sample Dataset"


model, accuracy, source = load_or_train_model()

st.subheader("Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    daily_study_hours = st.number_input(
        "Daily Study Hours",
        min_value=0.0,
        max_value=16.0,
        value=3.0,
        step=0.5,
    )
    attendance_percentage = st.number_input(
        "Attendance Percentage",
        min_value=0.0,
        max_value=100.0,
        value=75.0,
        step=1.0,
    )

with col2:
    previous_exam_score = st.number_input(
        "Previous Exam Score",
        min_value=0.0,
        max_value=100.0,
        value=70.0,
        step=1.0,
    )
    sleep_hours = st.number_input(
        "Sleep Hours",
        min_value=0.0,
        max_value=14.0,
        value=7.0,
        step=0.5,
    )

if st.button("Predict Performance", type="primary"):
    input_data = np.array(
        [[daily_study_hours, attendance_percentage, previous_exam_score, sleep_hours]]
    )
    prediction = model.predict(input_data)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == "Pass":
        st.success(f"Predicted Student Performance: **{prediction}**")
    elif prediction == "Needs Improvement":
        st.warning(f"Predicted Student Performance: **{prediction}**")
    else:
        st.error(f"Predicted Student Performance: **{prediction}**")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_data)[0]
        prob_df = pd.DataFrame(
            {"Category": model.classes_, "Probability": np.round(probs, 3)}
        )
        st.dataframe(prob_df, hide_index=True, use_container_width=True)

    st.caption(f"Model Source: {source}")
    if accuracy is not None:
        st.caption(f"Test Accuracy on Sample Data: {accuracy:.2%}")
