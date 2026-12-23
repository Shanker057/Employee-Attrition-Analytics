
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

# Load cleaned dataset
df = pd.read_csv(
    "data/processed/employee_attrition_cleaned.csv"
)

print("========== STATISTICAL ANALYSIS ==========")

# Convert attrition into binary format
df["Attrition_Binary"] = (
    df["Attrition"].map({"Yes": 1, "No": 0})
)

# ---------------------------------
# 1. CHI-SQUARE TEST
# ---------------------------------

print("\n1. CHI-SQUARE TEST RESULTS")

categorical_columns = [
    "Department",
    "JobRole",
    "OverTime",
    "WorkLifeBalance",
    "JobSatisfaction",
    "BusinessTravel"
]

chi_results = []

for column in categorical_columns:

    table = pd.crosstab(
        df[column],
        df["Attrition"]
    )

    chi2, p_value, dof, expected = chi2_contingency(table)

    result = "Significant" if p_value < 0.05 else "Not Significant"

    chi_results.append({
        "Variable": column,
        "Chi_Square": chi2,
        "P_Value": p_value,
        "Result": result
    })

    print("\nVariable:", column)
    print("Chi-Square:", round(chi2, 4))
    print("P-Value:", round(p_value, 6))
    print("Result:", result)


# ---------------------------------
# 2. MANN-WHITNEY U TEST
# ---------------------------------

print("\n2. MANN-WHITNEY U TEST RESULTS")

numerical_columns = [
    "Age",
    "MonthlyIncome",
    "YearsAtCompany",
    "TotalWorkingYears",
    "DistanceFromHome"
]

mann_results = []

left = df[df["Attrition"] == "Yes"]
stayed = df[df["Attrition"] == "No"]

for column in numerical_columns:

    statistic, p_value = mannwhitneyu(
        left[column],
        stayed[column],
        alternative="two-sided"
    )

    result = "Significant" if p_value < 0.05 else "Not Significant"

    mann_results.append({
        "Variable": column,
        "U_Statistic": statistic,
        "P_Value": p_value,
        "Result": result
    })

    print("\nVariable:", column)
    print("U Statistic:", round(statistic, 2))
    print("P-Value:", round(p_value, 6))
    print("Result:", result)


# ---------------------------------
# 3. SAVE RESULTS
# ---------------------------------

chi_df = pd.DataFrame(chi_results)
mann_df = pd.DataFrame(mann_results)

chi_df.to_csv(
    "data/processed/chi_square_results.csv",
    index=False
)

mann_df.to_csv(
    "data/processed/mann_whitney_results.csv",
    index=False
)

print("\n========== STATISTICAL ANALYSIS COMPLETED ==========")

print("\nChi-Square Summary:")
print(chi_df.to_string(index=False))

print("\nMann-Whitney Summary:")
print(mann_df.to_string(index=False))
