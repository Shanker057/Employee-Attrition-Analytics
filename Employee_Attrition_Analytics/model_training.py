
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# 1. Load cleaned dataset
df = pd.read_csv(
    "data/processed/employee_attrition_cleaned.csv"
)

print("========== EMPLOYEE ATTRITION MODEL ==========")

# 2. Separate input and output
X = df.drop("Attrition", axis=1)
y = df["Attrition"].map({"No": 0, "Yes": 1})

# 3. Identify numerical and categorical columns
numerical_columns = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

print("\nNumerical Columns:", len(numerical_columns))
print("Categorical Columns:", len(categorical_columns))

# 4. Prepare preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_columns)
    ]
)

# 5. Create Logistic Regression model
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]
)

# 6. Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# 7. Train model
model.fit(X_train, y_train)

print("\nModel Training Completed!")

# 8. Make predictions
y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

# 9. Evaluate model
accuracy = accuracy_score(y_test, y_pred)
matrix = confusion_matrix(y_test, y_pred)
report = classification_report(
    y_test,
    y_pred,
    target_names=["Stayed", "Left"],
    zero_division=0
)
roc_score = roc_auc_score(y_test, y_probability)

print("\n========== MODEL EVALUATION ==========")

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix:")
print(matrix)

print("\nClassification Report:")
print(report)

print("\nROC-AUC Score:", round(roc_score, 4))

# 10. Save trained model
joblib.dump(
    model,
    "data/processed/employee_attrition_model.pkl"
)

print("\nModel saved successfully!")

# 11. Save test predictions
results = X_test.copy()
results["Actual_Attrition"] = y_test.map(
    {0: "No", 1: "Yes"}
)
results["Predicted_Attrition"] = [
    "Yes" if value == 1 else "No"
    for value in y_pred
]
results["Attrition_Probability"] = y_probability

results.to_csv(
    "data/processed/model_predictions.csv",
    index=False
)

print("\nPredictions saved successfully!")
print("\n========== MODEL TRAINING COMPLETED ==========")
