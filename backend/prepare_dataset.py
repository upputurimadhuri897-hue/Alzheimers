
import os
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

input_path = os.path.join(
    BASE_DIR, "dataset", "features", "fused_dataset.csv"
)

output_dir = os.path.join(BASE_DIR, "dataset", "features")
os.makedirs(output_dir, exist_ok=True)

# Load fused dataset
df = pd.read_csv(input_path)

print("Dataset shape:", df.shape)

# Target column
target = "label"

if target not in df.columns:
    raise ValueError("Target column 'label' not found.")

# Remove identifiers and non-feature columns
exclude = [
    "label",
    "disease_name",
    "patient_id",
    "patient_id_mri",
    "patient_id_clinical",
    "filename",
    "image_file",
    "image_path",
    "source_file"
]

# Keep only numeric feature columns
X = df.drop(
    columns=[c for c in exclude if c in df.columns],
    errors="ignore"
).select_dtypes(include=["number"])

y = df[target].astype(str)

if X.empty:
    raise ValueError("No numeric feature columns found.")

if X.isna().any().any():
    raise ValueError("Missing values found. Preprocess them before splitting.")

# Split dataset: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Save datasets
X_train.to_csv(os.path.join(output_dir, "X_train.csv"), index=False)
X_test.to_csv(os.path.join(output_dir, "X_test.csv"), index=False)
y_train.to_csv(os.path.join(output_dir, "y_train.csv"), index=False)
y_test.to_csv(os.path.join(output_dir, "y_test.csv"), index=False)

print("\n========== DATA SPLITTING RESULTS ==========")
print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Number of features:", X.shape[1])

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

print("\nDataset splitting completed!")
