
import pandas as pd
import os
import joblib

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load converted clinical dataset
input_path = os.path.join(
    BASE_DIR,
    "dataset",
    "clinical",
    "converted_clinical_data.csv"
)

df = pd.read_csv(input_path)

print("Clinical dataset loaded:", df.shape)

# Preserve updated patient IDs and disease labels
patient_ids = df["patient_id"].astype(str)
labels = df["disease_name"].astype(str)

# Remove identification and target columns
X = df.drop(
    columns=[
        "patient_id",
        "image_file",
        "disease_name",
        "source_file"
    ],
    errors="ignore"
)

# Identify numerical and categorical columns
numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()

# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

# Extract clinical features
clinical_features = preprocessor.fit_transform(X)
# Save the fitted clinical preprocessing pipeline
model_dir = os.path.join(BASE_DIR, "models")
os.makedirs(model_dir, exist_ok=True)

preprocessor_path = os.path.join(
    model_dir, "clinical_preprocessor.pkl"
)

joblib.dump(preprocessor, preprocessor_path)

print("Clinical preprocessing pipeline saved:", preprocessor_path)

# Get feature names
feature_names = preprocessor.get_feature_names_out()

# Create feature dataframe
features_df = pd.DataFrame(
    clinical_features,
    columns=feature_names
)

# Add updated patient IDs and disease labels
features_df.insert(0, "patient_id", patient_ids.values)
features_df["disease_name"] = labels.values

# Save extracted features
output_folder = os.path.join(
    BASE_DIR, "dataset", "features"
)

os.makedirs(output_folder, exist_ok=True)

output_path = os.path.join(
    output_folder, "clinical_extracted_features.csv"
)

features_df.to_csv(output_path, index=False)

print("\nClinical feature extraction completed!")
print("Extracted feature shape:", features_df.shape)
print("Unique patients:", features_df["patient_id"].nunique())
print("Saved successfully:", output_path)
