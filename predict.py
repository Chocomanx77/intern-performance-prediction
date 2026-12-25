"""Predict one intern's final score from their first 4 weeks."""
import joblib
import pandas as pd

bundle = joblib.load("model.joblib")

intern = {
    "attendance_rate": 70,        # percent
    "task_completion_rate": 55,   # percent
    "avg_completion_days": 5.5,   # days per task
    "avg_feedback_rating": 2.9,   # out of 5
}

score = bundle["model"].predict(pd.DataFrame([intern])[bundle["features"]])[0]
label = "Excel" if score >= 75 else "Struggle" if score < 55 else "On track"
print(f"Predicted final score: {score:.1f} -> {label}")
