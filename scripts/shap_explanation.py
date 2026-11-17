
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# Get project directory
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "random_forest.pkl"
FEATURE_DIR = BASE_DIR / "dataset" / "features"

X_TRAIN_PATH = FEATURE_DIR / "X_train.csv"
X_TEST_PATH = FEATURE_DIR / "X_test.csv"

OUTPUT_DIR = BASE_DIR / "xai_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load trained Random Forest model
print("Loading Random Forest model...")

model = joblib.load(MODEL_PATH)

# 2. Load training and testing features
X_train = pd.read_csv(X_TRAIN_PATH)
X_test = pd.read_csv(X_TEST_PATH)

# 3. Validate feature columns
if list(X_train.columns) != list(X_test.columns):
    raise ValueError("Training and testing columns do not match!")

if hasattr(model, "feature_names_in_"):
    if list(model.feature_names_in_) != list(X_test.columns):
        raise ValueError("Model feature columns do not match!")

if X_train.empty or X_test.empty:
    raise ValueError("Training or testing dataset is empty!")

print("Model loaded successfully!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Total features:", X_test.shape[1])

# 4. Select samples for explanation
X_explain = X_test.iloc[:min(100, len(X_test))].copy()

# 5. Create SHAP explainer
print("\nGenerating SHAP values...")

explainer = shap.TreeExplainer(model)

shap_values = explainer(X_explain)

values = np.asarray(shap_values.values)

# 6. Calculate global feature importance
if values.ndim == 3:
    importance = np.mean(np.abs(values), axis=(0, 2))
else:
    importance = np.mean(np.abs(values), axis=0)

importance_df = pd.DataFrame({
    "Feature": X_explain.columns,
    "SHAP_Importance": importance
})

importance_df = importance_df.sort_values(
    by="SHAP_Importance",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "shap_feature_importance.csv",
    index=False
)

# 7. Generate feature importance graph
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
plt.title("SHAP Feature Importance - Random Forest")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shap_feature_importance.png",
    dpi=300
)

plt.close()

# 8. Explain one individual prediction
sample = X_explain.iloc[0:1]

prediction = model.predict(sample)[0]

print("\nPredicted class:", prediction)

# Select the predicted class explanation
if values.ndim == 3:

    class_index = list(model.classes_).index(prediction)

    sample_values = values[0, :, class_index]

    base_values = np.asarray(shap_values.base_values)
    base_value = base_values[0, class_index]

else:

    sample_values = values[0]

    base_values = np.asarray(shap_values.base_values)
    base_value = base_values.reshape(-1)[0]

# 9. Create SHAP waterfall explanation
explanation = shap.Explanation(
    values=sample_values,
    base_values=base_value,
    data=sample.iloc[0].values,
    feature_names=list(sample.columns)
)

shap.plots.waterfall(
    explanation,
    max_display=15,
    show=False
)

plt.savefig(
    OUTPUT_DIR / "shap_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 10. Save individual explanation values
sample_df = pd.DataFrame({
    "Feature": sample.columns,
    "Feature_Value": sample.iloc[0].values,
    "SHAP_Value": sample_values
})

sample_df.to_csv(
    OUTPUT_DIR / "individual_shap_explanation.csv",
    index=False
)

# 11. Display results
print("\n========== SHAP RESULTS ==========")

print("Predicted class:", prediction)

print("\nTop 10 important features:")

print(
    importance_df.head(10).to_string(index=False)
)

print("\nGenerated files:")

print("1. shap_feature_importance.png")
print("2. shap_waterfall.png")
print("3. shap_feature_importance.csv")
print("4. individual_shap_explanation.csv")

print("\nSHAP implementation completed successfully!")

print("Output folder:", OUTPUT_DIR)
