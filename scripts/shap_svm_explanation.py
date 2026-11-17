
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "svm.pkl"
FEATURE_DIR = BASE_DIR / "dataset" / "features"

OUTPUT_DIR = BASE_DIR / "xai_results" / "svm"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load model and datasets
print("Loading SVM model...")

model = joblib.load(MODEL_PATH)

X_train = pd.read_csv(FEATURE_DIR / "X_train.csv")
X_test = pd.read_csv(FEATURE_DIR / "X_test.csv")

# Validate feature columns
if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing columns do not match!")

if hasattr(model, "feature_names_in_"):
    if list(model.feature_names_in_) != list(X_test.columns):
        raise ValueError("Model feature columns do not match!")

if X_test.empty or X_train.empty:
    raise ValueError("Dataset is empty!")

print("SVM loaded successfully!")
print("Total features:", X_test.shape[1])

# Select a small background dataset
background = X_train.sample(
    n=min(30, len(X_train)),
    random_state=42
)

# Explain a small number of test samples
X_explain = X_test.iloc[:min(20, len(X_test))].copy()

# Determine which decision score to explain
classes = model.classes_

if len(classes) == 2:
    target_index = 0

    def prediction_score(data):
        return model.decision_function(data)

    score_name = f"Decision margin: {classes[1]} vs {classes[0]}"

else:
    first_prediction = model.predict(X_explain.iloc[:1])[0]
    target_index = list(classes).index(first_prediction)

    def prediction_score(data):
        scores = model.decision_function(data)
        return scores[:, target_index]

    score_name = f"OVR decision score for {classes[target_index]}"

print("\nExplanation:", score_name)

# Create Kernel SHAP explainer
print("\nCreating Kernel SHAP explainer...")

explainer = shap.KernelExplainer(
    prediction_score,
    background
)

# Calculate SHAP values
print("Calculating SHAP values. Please wait...")

shap_values = explainer.shap_values(
    X_explain,
    nsamples=100
)

values = np.asarray(shap_values)

# Handle different SHAP output formats
if values.ndim == 3:
    if values.shape[0] == len(X_explain):
        values = values[:, :, 0]
    else:
        values = values[:, :, 0]

if values.ndim != 2:
    raise ValueError(
        f"Unexpected SHAP output shape: {values.shape}"
    )

if values.shape[1] != X_explain.shape[1]:
    raise ValueError("SHAP feature dimensions do not match!")

# Global feature importance
importance = np.mean(np.abs(values), axis=0)

importance_df = pd.DataFrame({
    "Feature": X_explain.columns,
    "SHAP_Importance": importance
})

importance_df = importance_df.sort_values(
    "SHAP_Importance",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "svm_shap_importance.csv",
    index=False
)

# Plot global feature importance
top_features = importance_df.head(20).sort_values(
    "SHAP_Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["SHAP_Importance"]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Features")
plt.title("SVM SHAP Feature Importance")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "svm_shap_importance.png",
    dpi=300
)

plt.close()

# Explain first test sample
sample = X_explain.iloc[0]

prediction = model.predict(sample.to_frame().T)[0]

base_value = np.asarray(
    explainer.expected_value
).reshape(-1)[0]

explanation = shap.Explanation(
    values=values[0],
    base_values=base_value,
    data=sample.values,
    feature_names=list(X_explain.columns)
)

# Individual waterfall plot
shap.plots.waterfall(
    explanation,
    max_display=15,
    show=False
)

plt.title("SVM Individual Prediction Explanation")

plt.savefig(
    OUTPUT_DIR / "svm_shap_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# Save individual explanation data
individual_df = pd.DataFrame({
    "Feature": X_explain.columns,
    "Feature_Value": sample.values,
    "SHAP_Value": values[0]
})

individual_df.to_csv(
    OUTPUT_DIR / "svm_individual_explanation.csv",
    index=False
)

print("\n========== SVM SHAP RESULTS ==========")

print("Predicted class:", prediction)
print("Explained score:", score_name)

print("\nTop 10 important features:")
print(importance_df.head(10).to_string(index=False))

print("\nGenerated files:")
print("1. svm_shap_importance.png")
print("2. svm_shap_waterfall.png")
print("3. svm_shap_importance.csv")
print("4. svm_individual_explanation.csv")

print("\nSVM SHAP completed successfully!")
print("Output folder:", OUTPUT_DIR)
