import pandas as pd
import joblib

print("=" * 70)
print("STUDENT ACADEMIC PERFORMANCE PREDICTION")
print("=" * 70)

# ======================================================
# LOAD MODEL
# ======================================================

model = joblib.load("models/student_performance_pipeline.pkl")

default_values = joblib.load("models/default_values.pkl")

# ======================================================
# SAMPLE INPUT
# ======================================================

student_name = "Rahul Sharma"

user_data = default_values.copy()

user_data["Age"] = 20
user_data["Gender"] = "Male"
user_data["Attendance (%)"] = 92
user_data["Midterm_Score"] = 84
user_data["Final_Score"] = 88
user_data["Assignments_Avg"] = 90
user_data["Projects_Score"] = 91
user_data["Study_Hours_per_Week"] = 18
user_data["Parent_Education_Level"] = "Graduate"
user_data["Internet_Access_at_Home"] = "Yes"

# ======================================================
# PREDICTION
# ======================================================

input_df = pd.DataFrame([user_data])

prediction = model.predict(input_df)[0]

confidence = round(
    model.predict_proba(input_df).max() * 100,
    2
)

print("\nStudent Name :", student_name)

print("Prediction   :", prediction)

print("Confidence   :", confidence, "%")

print("\nRecommendation")

if prediction == "Excellent":

    print("- Maintain your excellent performance.")
    print("- Continue your current study routine.")
    print("- Aim for advanced academic goals.")

elif prediction == "Average":

    print("- Increase study hours.")
    print("- Practice previous exam papers.")
    print("- Improve assignment performance.")

else:

    print("- Seek academic guidance.")
    print("- Improve attendance.")
    print("- Focus on assignments and projects.")
    print("- Follow a regular study schedule.")

print("\n" + "=" * 70)