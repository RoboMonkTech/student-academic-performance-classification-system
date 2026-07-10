from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# ======================================================
# LOAD MODEL
# ======================================================

model = joblib.load("models/student_performance_pipeline.pkl")
default_values = joblib.load("models/default_values.pkl")

# ======================================================
# HOME
# ======================================================

@app.route("/")
def home():

    return render_template("index.html")


# ======================================================
# PREDICT
# ======================================================

@app.route("/predict", methods=["POST"])
def predict():

    student_name = request.form["student_name"]

    user_data = default_values.copy()

    user_data["Age"] = int(request.form["age"])
    user_data["Gender"] = request.form["gender"]
    user_data["Attendance (%)"] = float(request.form["attendance"])
    user_data["Midterm_Score"] = float(request.form["midterm"])
    user_data["Final_Score"] = float(request.form["final"])
    user_data["Assignments_Avg"] = float(request.form["assignments"])
    user_data["Projects_Score"] = float(request.form["projects"])
    user_data["Study_Hours_per_Week"] = float(request.form["study_hours"])
    user_data["Parent_Education_Level"] = request.form["parent_education"]
    user_data["Internet_Access_at_Home"] = request.form["internet"]

    input_df = pd.DataFrame([user_data])

    prediction = model.predict(input_df)[0]

    confidence = round(

        model.predict_proba(input_df).max() * 100,

        2

    )

    # ======================================================
    # RESULT
    # ======================================================

    if prediction == "Excellent":

        prediction_color = "green"

        performance = "Excellent Performance"

        recommendation = [

            "Maintain your excellent academic performance.",

            "Continue consistent study habits.",

            "Participate in advanced academic activities.",

            "Help classmates through peer learning.",

            "Prepare for higher education opportunities."

        ]

    elif prediction == "Average":

        prediction_color = "orange"

        performance = "Average Performance"

        recommendation = [

            "Increase study hours every week.",

            "Practice previous examination papers.",

            "Improve assignment quality.",

            "Participate actively in classroom activities.",

            "Seek guidance from teachers."

        ]

    else:

        prediction_color = "red"

        performance = "Poor Performance"

        recommendation = [

            "Improve attendance percentage.",

            "Follow a regular study schedule.",

            "Complete assignments on time.",

            "Seek academic mentoring.",

            "Reduce distractions during study."

        ]

    return render_template(

        "result.html",

        student_name=student_name,

        prediction=performance,

        prediction_color=prediction_color,

        confidence=confidence,

        recommendation=recommendation

    )


# ======================================================
# RUN APPLICATION
# ======================================================

if __name__ == "__main__":

    app.run(debug=True)