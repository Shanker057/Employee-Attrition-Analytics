
import pandas as pd
import os

# Load original dataset
df = pd.read_csv(
    "data/raw/HR-Employee-Attrition-All.csv"
)

print("========== DATA CLEANING ==========")

# 1. Remove duplicate records
before = len(df)

df = df.drop_duplicates()

after = len(df)

print("\nDuplicate records removed:", before - after)

# 2. Remove unnecessary constant columns
unnecessary_columns = [
    "EmployeeCount",
    "Over18",
    "StandardHours"
]

df = df.drop(
    columns=unnecessary_columns,
    errors="ignore"
)

# 3. Remove employee identification number
df = df.drop(
    columns=["EmployeeNumber"],
    errors="ignore"
)

# 4. Remove extra spaces from text columns
text_columns = df.select_dtypes(
    include=["object", "str"]
).columns

for column in text_columns:
    df[column] = df[column].str.strip()

# 5. Check missing values
print("\nMissing values:")
print(df.isnull().sum().sum())

# 6. Check attrition values
print("\nAttrition categories:")
print(df["Attrition"].value_counts())

# 7. Check department values
print("\nDepartments:")
print(df["Department"].unique())

# 8. Check job roles
print("\nJob Roles:")
print(df["JobRole"].unique())

# 9. Save cleaned dataset
os.makedirs("data/processed", exist_ok=True)

df.to_csv(
    "data/processed/employee_attrition_cleaned.csv",
    index=False
)

print("\n========== CLEANING COMPLETED ==========")

print("Original records:", before)
print("Cleaned records:", len(df))
print("Remaining columns:", len(df.columns))

print("\nCleaned dataset saved successfully!")
