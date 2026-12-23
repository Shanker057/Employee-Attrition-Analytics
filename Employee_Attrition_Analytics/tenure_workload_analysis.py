
import pandas as pd
import plotly.express as px
import os

# Load cleaned dataset
df = pd.read_csv(
    "data/processed/employee_attrition_cleaned.csv"
)

os.makedirs("data/processed", exist_ok=True)

print("========== TENURE AND WORKLOAD ANALYSIS ==========")

# Function to calculate attrition rate
def calculate_attrition(data, column):

    result = data.groupby(column).agg(
        Total_Employees=("Attrition", "count"),
        Employees_Left=(
            "Attrition",
            lambda x: (x == "Yes").sum()
        )
    ).reset_index()

    result["Attrition_Rate"] = (
        result["Employees_Left"] /
        result["Total_Employees"] * 100
    )

    return result


# 1. Tenure Analysis
df["Tenure_Group"] = pd.cut(
    df["YearsAtCompany"],
    bins=[-1, 2, 5, 10, 20, float("inf")],
    labels=[
        "0-2 Years",
        "3-5 Years",
        "6-10 Years",
        "11-20 Years",
        "Above 20 Years"
    ]
)

tenure_analysis = calculate_attrition(
    df, "Tenure_Group"
)

print("\n1. TENURE-WISE ATTRITION")
print(tenure_analysis.to_string(index=False))

tenure_analysis.to_csv(
    "data/processed/tenure_attrition.csv",
    index=False
)

fig1 = px.bar(
    tenure_analysis,
    x="Tenure_Group",
    y="Attrition_Rate",
    text="Attrition_Rate",
    title="Attrition Rate by Years at Company"
)

fig1.update_traces(texttemplate="%{text:.2f}%")

fig1.write_html("tenure_attrition.html")


# 2. Early-Tenure Attrition
early_employees = df[df["YearsAtCompany"] <= 2]

early_left = (
    early_employees["Attrition"] == "Yes"
).sum()

early_rate = (
    early_left / len(early_employees) * 100
)

print("\n2. EARLY-TENURE ATTRITION")
print("Employees with 0-2 years tenure:", len(early_employees))
print("Employees who left:", early_left)
print("Early-tenure attrition rate:", round(early_rate, 2), "%")


# 3. Overtime Analysis
overtime_analysis = calculate_attrition(
    df, "OverTime"
)

print("\n3. OVERTIME-WISE ATTRITION")
print(overtime_analysis.to_string(index=False))

overtime_analysis.to_csv(
    "data/processed/overtime_attrition.csv",
    index=False
)

fig2 = px.bar(
    overtime_analysis,
    x="OverTime",
    y="Attrition_Rate",
    text="Attrition_Rate",
    title="Attrition Rate by Overtime"
)

fig2.update_traces(texttemplate="%{text:.2f}%")

fig2.write_html("overtime_attrition.html")


# 4. Work-Life Balance Analysis
worklife_analysis = calculate_attrition(
    df, "WorkLifeBalance"
)

print("\n4. WORK-LIFE BALANCE ANALYSIS")
print(worklife_analysis.to_string(index=False))

worklife_analysis.to_csv(
    "data/processed/worklife_attrition.csv",
    index=False
)

fig3 = px.bar(
    worklife_analysis,
    x="WorkLifeBalance",
    y="Attrition_Rate",
    text="Attrition_Rate",
    title="Attrition Rate by Work-Life Balance"
)

fig3.write_html("worklife_attrition.html")


# 5. Job Satisfaction Analysis
satisfaction_analysis = calculate_attrition(
    df, "JobSatisfaction"
)

print("\n5. JOB SATISFACTION ANALYSIS")
print(satisfaction_analysis.to_string(index=False))

satisfaction_analysis.to_csv(
    "data/processed/job_satisfaction_attrition.csv",
    index=False
)

fig4 = px.bar(
    satisfaction_analysis,
    x="JobSatisfaction",
    y="Attrition_Rate",
    text="Attrition_Rate",
    title="Attrition Rate by Job Satisfaction"
)

fig4.write_html("job_satisfaction_attrition.html")


print("\n========== ANALYSIS COMPLETED ==========")
print("Tenure and workload charts saved successfully!")
