
import pandas as pd

# Load employee dataset
file_path = "data/raw/HR-Employee-Attrition-All.csv"

df = pd.read_csv(file_path)

# Display dataset information
print("\n========== EMPLOYEE ATTRITION DATASET ==========")

print("\n1. First 5 Employee Records:")
print(df.head())

print("\n2. Dataset Shape:")
print(df.shape)

print("\n3. Column Names:")
print(df.columns.tolist())

print("\n4. Dataset Information:")
print(df.info())

print("\n5. Missing Values:")
print(df.isnull().sum())

print("\n6. Duplicate Records:")
print(df.duplicated().sum())

print("\n7. Attrition Distribution:")
print(df["Attrition"].value_counts())

print("\n8. Dataset Loaded Successfully!")
