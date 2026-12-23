
import pandas as pd
import plotly.express as px
import os

# Load cleaned dataset
df = pd.read_csv(
    "data/processed/employee_attrition_cleaned.csv"
)

os.makedirs("data/processed", exist_ok=True)

print("========== EMPLOYEE ATTRITION ANALYSIS ==========")

# 1. Overall Attrition Analysis
total_employees = len(df)

employees_left = (df["Attrition"] == "Yes").sum()

employees_stayed = (df["Attrition"] == "No").sum()

attrition_rate = (employees_left / total_employees) * 100

print("\n1. OVERALL ATTRITION")
print("Total Employees:", total_employees)
print("Employees Left:", employees_left)
print("Employees Stayed:", employees_stayed)
print("Attrition Rate:", round(attrition_rate, 2), "%")

# 2. Department-wise Attrition
department = df.groupby("Department").agg(
    Total_Employees=("Attrition", "count"),
    Employees_Left=("Attrition", lambda x: (x == "Yes").sum())
).reset_index()

department["Attrition_Rate"] = (
    department["Employees_Left"] /
    department["Total_Employees"] * 100
)

print("\n2. DEPARTMENT-WISE ATTRITION")
print(department.to_string(index=False))

department.to_csv(
    "data/processed/department_attrition.csv",
    index=False
)

fig1 = px.bar(
    department,
    x="Department",
    y="Attrition_Rate",
    title="Department-wise Attrition Rate (%)",
    text_auto=".2f"
)

fig1.write_html("department_attrition.html")

# 3. Job Role-wise Attrition
job_role = df.groupby("JobRole").agg(
    Total_Employees=("Attrition", "count"),
    Employees_Left=("Attrition", lambda x: (x == "Yes").sum())
).reset_index()

job_role["Attrition_Rate"] = (
    job_role["Employees_Left"] /
    job_role["Total_Employees"] * 100
)

job_role = job_role.sort_values(
    "Attrition_Rate", ascending=False
)

print("\n3. JOB ROLE-WISE ATTRITION")
print(job_role.to_string(index=False))

job_role.to_csv(
    "data/processed/job_role_attrition.csv",
    index=False
)

fig2 = px.bar(
    job_role,
    x="JobRole",
    y="Attrition_Rate",
    title="Job Role-wise Attrition Rate (%)",
    text_auto=".2f"
)

fig2.update_layout(xaxis_tickangle=-45)

fig2.write_html("job_role_attrition.html")

# 4. Age-wise Attrition
df["Age_Group"] = pd.cut(
    df["Age"],
    bins=[17, 25, 35, 45, 55, 100],
    labels=["18-25", "26-35", "36-45", "46-55", "56+"]
)

age_analysis = df.groupby(
    "Age_Group", observed=False
).agg(
    Total_Employees=("Attrition", "count"),
    Employees_Left=("Attrition", lambda x: (x == "Yes").sum())
).reset_index()

age_analysis["Attrition_Rate"] = (
    age_analysis["Employees_Left"] /
    age_analysis["Total_Employees"].replace(0, pd.NA) * 100
).fillna(0)

print("\n4. AGE-WISE ATTRITION")
print(age_analysis.to_string(index=False))

age_analysis.to_csv(
    "data/processed/age_attrition.csv",
    index=False
)

fig3 = px.bar(
    age_analysis,
    x="Age_Group",
    y="Attrition_Rate",
    title="Age Group-wise Attrition Rate (%)",
    text_auto=".2f"
)

fig3.write_html("age_attrition.html")

# 5. Salary-wise Attrition
df["Salary_Band"] = pd.cut(
    df["MonthlyIncome"],
    bins=[0, 3000, 6000, 10000, 15000, float("inf")],
    labels=["Below 3000", "3000-6000", "6001-10000",
            "10001-15000", "Above 15000"]
)

salary_analysis = df.groupby(
    "Salary_Band", observed=False
).agg(
    Total_Employees=("Attrition", "count"),
    Employees_Left=("Attrition", lambda x: (x == "Yes").sum())
).reset_index()

salary_analysis["Attrition_Rate"] = (
    salary_analysis["Employees_Left"] /
    salary_analysis["Total_Employees"].replace(0, pd.NA) * 100
).fillna(0)

print("\n5. SALARY-WISE ATTRITION")
print(salary_analysis.to_string(index=False))

salary_analysis.to_csv(
    "data/processed/salary_attrition.csv",
    index=False
)

fig4 = px.bar(
    salary_analysis,
    x="Salary_Band",
    y="Attrition_Rate",
    title="Salary Band-wise Attrition Rate (%)",
    text_auto=".2f"
)

fig4.write_html("salary_attrition.html")

print("\n========== ANALYSIS COMPLETED ==========")
print("All analysis files and charts saved successfully!")
