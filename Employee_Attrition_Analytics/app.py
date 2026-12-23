
from flask import Flask, render_template, request, send_file
import pandas as pd
import os
import plotly.express as px
import joblib

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

app = Flask(__name__)

# Load trained Logistic Regression model
model = joblib.load("data/processed/employee_attrition_model.pkl")

DATA_PATH = "data/processed"


# Home Page
@app.route("/")
def home():
    return render_template("index.html")


# Dashboard Page
@app.route("/dashboard")
def dashboard():

    # Load cleaned employee dataset
    df = pd.read_csv(
        os.path.join(DATA_PATH, "employee_attrition_cleaned.csv")
    )

    # Calculate employee statistics
    total_employees = len(df)
    employees_left = (df["Attrition"] == "Yes").sum()
    employees_stayed = (df["Attrition"] == "No").sum()

    attrition_rate = round(
        (employees_left / total_employees) * 100, 2
    )

    # Load analysis CSV files
    department = pd.read_csv(
        os.path.join(DATA_PATH, "department_attrition.csv")
    )

    job_role = pd.read_csv(
        os.path.join(DATA_PATH, "job_role_attrition.csv")
    )

    age = pd.read_csv(
        os.path.join(DATA_PATH, "age_attrition.csv")
    )

    salary = pd.read_csv(
        os.path.join(DATA_PATH, "salary_attrition.csv")
    )

    # Department-wise Bar Chart
    fig_department = px.bar(
        department,
        x="Department",
        y="Attrition_Rate",
        title="Department-wise Attrition Rate",
        text="Attrition_Rate",
        labels={"Attrition_Rate": "Attrition Rate (%)"}
    )

    department_chart = fig_department.to_html(
        full_html=False,
        include_plotlyjs="cdn"
    )

    # Job Role-wise Bar Chart
    fig_job = px.bar(
        job_role,
        x="JobRole",
        y="Attrition_Rate",
        title="Job Role-wise Attrition Rate",
        text="Attrition_Rate",
        labels={"Attrition_Rate": "Attrition Rate (%)"}
    )

    job_chart = fig_job.to_html(
        full_html=False,
        include_plotlyjs=False
    )

    # Age-wise Pie Chart
    fig_age = px.pie(
        age,
        names="Age_Group",
        values="Employees_Left",
        title="Employees Left by Age Group"
    )

    age_chart = fig_age.to_html(
        full_html=False,
        include_plotlyjs=False
    )

    # Salary-wise Bar Chart
    fig_salary = px.bar(
        salary,
        x="Salary_Band",
        y="Attrition_Rate",
        title="Salary-wise Attrition Rate",
        text="Attrition_Rate",
        labels={"Attrition_Rate": "Attrition Rate (%)"}
    )

    salary_chart = fig_salary.to_html(
        full_html=False,
        include_plotlyjs=False
    )

    # Display dashboard and charts
    return render_template(
        "dashboard.html",
        total_employees=total_employees,
        employees_left=employees_left,
        employees_stayed=employees_stayed,
        attrition_rate=attrition_rate,
        department=department.to_dict("records"),
        job_role=job_role.to_dict("records"),
        age=age.to_dict("records"),
        salary=salary.to_dict("records"),
        department_chart=department_chart,
        job_chart=job_chart,
        age_chart=age_chart,
        salary_chart=salary_chart
    )


# Prediction Page
@app.route("/prediction")
def prediction():
    return render_template("prediction.html")



@app.route("/model-results")
def model_results():

    # Load saved model predictions
    results = pd.read_csv(
        os.path.join(DATA_PATH, "model_predictions.csv")
    )

    # Calculate model accuracy
    actual = results["Actual_Attrition"].map(
        {"No": 0, "Yes": 1}
    )

    predicted = results["Predicted_Attrition"].map(
        {"No": 0, "Yes": 1}
    )

    probability = results["Attrition_Probability"]

    accuracy = round(
        accuracy_score(actual, predicted) * 100, 2
    )

    matrix = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    report = classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["Stayed", "Left"],
        output_dict=True,
        zero_division=0
    )

    roc_score = round(
        roc_auc_score(actual, probability), 4
    )

    return render_template(
        "model_results.html",
        accuracy=accuracy,
        matrix=matrix.tolist(),
        report=report,
        roc_score=roc_score
    )

@app.route("/download-predictions")
def download_predictions():

    file_path = os.path.join(DATA_PATH, "model_predictions.csv")

    return send_file(
        file_path,
        as_attachment=True,
        download_name="Employee_Attrition_Predictions.csv",
        mimetype="text/csv"
    )

@app.route("/prediction-history")
def prediction_history():

    history_path = os.path.join(
        DATA_PATH, "prediction_history.csv"
    )

    if os.path.exists(history_path):
        history_df = pd.read_csv(history_path)
        records = history_df.to_dict(orient="records")
    else:
        records = []

    return render_template(
        "prediction_history.html",
        records=records
    )




# Employee Attrition Prediction


@app.route("/predict", methods=["POST"])
def predict():
    try:
        numerical_columns = [
            "Age", "DailyRate", "DistanceFromHome", "Education",
            "EnvironmentSatisfaction", "HourlyRate", "JobInvolvement",
            "JobLevel", "JobSatisfaction", "MonthlyIncome", "MonthlyRate",
            "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
            "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
            "TrainingTimesLastYear", "WorkLifeBalance", "YearsAtCompany",
            "YearsInCurrentRole", "YearsSinceLastPromotion",
            "YearsWithCurrManager"
        ]

        categorical_columns = [
            "BusinessTravel", "Department", "EducationField",
            "Gender", "JobRole", "MaritalStatus", "OverTime"
        ]

        employee_data = {}

        for column in numerical_columns:
            employee_data[column] = int(request.form[column])

        for column in categorical_columns:
            employee_data[column] = request.form[column]

        input_data = pd.DataFrame([employee_data])

        input_data = input_data[
            numerical_columns + categorical_columns
        ]

        prediction_result = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]

        if prediction_result == 1:
            result = "Likely to Leave"
        else:
            result = "Likely to Stay"

        # Save prediction history
        history_path = os.path.join(
            DATA_PATH, "prediction_history.csv"
        )

        history_data = input_data.copy()
        history_data["Prediction"] = result
        history_data["Attrition_Probability"] = probability
        history_data["Prediction_Date"] = pd.Timestamp.now()

        history_data.to_csv(
            history_path,
            mode="a",
            header=not os.path.exists(history_path),
            index=False
        )

        return render_template(
            "prediction.html",
            result=result
        )

    except Exception as e:
        return f"Prediction Error: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True)