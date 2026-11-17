
import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FEATURE_DIR = os.path.join(BASE_DIR, "dataset", "features")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

# Load training and testing data
X_train = pd.read_csv(os.path.join(FEATURE_DIR, "X_train.csv"))
X_test = pd.read_csv(os.path.join(FEATURE_DIR, "X_test.csv"))

y_train = pd.read_csv(os.path.join(FEATURE_DIR, "y_train.csv")).iloc[:, 0]
y_test = pd.read_csv(os.path.join(FEATURE_DIR, "y_test.csv")).iloc[:, 0]

# Check data
if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing feature columns do not match.")

if X_train.isna().any().any() or X_test.isna().any().any():
    raise ValueError("Missing values found in feature datasets.")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Total features:", X_train.shape[1])

# Define models
models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ),

    "SVM": SVC(
        kernel="rbf",
        C=1.0,
        class_weight="balanced"
    )
}

# Train and evaluate models
results = []

for name, model in models.items():

    print(f"\n========== {name} ==========")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, average="weighted", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, average="weighted", zero_division=0
    )

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Save trained model
    filename = name.lower().replace(" ", "_") + ".pkl"
    joblib.dump(model, os.path.join(MODEL_DIR, filename))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1
    })

# Save comparison results
results_df = pd.DataFrame(results)
results_df.to_csv(
    os.path.join(FEATURE_DIR, "model_comparison.csv"),
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nModels saved successfully!")
print("Model folder:", MODEL_DIR)
