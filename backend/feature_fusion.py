
import os
import pandas as pd

# Project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset paths
mri_path = os.path.join(
    BASE_DIR, "dataset", "features", "mri_extracted_features.csv"
)

clinical_path = os.path.join(
    BASE_DIR, "dataset", "features", "clinical_extracted_features.csv"
)

mapping_path = os.path.join(
    BASE_DIR, "dataset", "clinical", "converted_clinical_data.csv"
)

output_path = os.path.join(
    BASE_DIR, "dataset", "features", "fused_dataset.csv"
)

print("Loading datasets...")

mri = pd.read_csv(mri_path)
clinical = pd.read_csv(clinical_path)
mapping = pd.read_csv(mapping_path)

# Check required columns
required_mri = ["patient_id", "label", "image_path"]
required_clinical = ["patient_id", "disease_name"]
required_mapping = ["patient_id", "image_file"]

for col in required_mri:
    if col not in mri.columns:
        raise ValueError(f"MRI column missing: {col}")

for col in required_clinical:
    if col not in clinical.columns:
        raise ValueError(f"Clinical column missing: {col}")

for col in required_mapping:
    if col not in mapping.columns:
        raise ValueError(f"Mapping column missing: {col}")

# Normalize filenames for matching
mri["filename"] = mri["image_path"].astype(str).apply(
    lambda x: os.path.basename(x.replace("\\", "/"))
)

mapping["filename"] = mapping["image_file"].astype(str).apply(
    lambda x: os.path.basename(x.replace("\\", "/"))
)

# Ensure records are unique
if mri["filename"].duplicated().any():
    raise ValueError("Duplicate MRI filenames found.")

if mapping["filename"].duplicated().any():
    raise ValueError("Duplicate clinical image filenames found.")

if clinical["patient_id"].duplicated().any():
    raise ValueError("Duplicate clinical patient IDs found.")

# Attach original image mapping to clinical features
clinical_with_mapping = clinical.merge(
    mapping[["patient_id", "filename"]],
    on="patient_id",
    how="inner",
    validate="one_to_one"
)

# Join MRI and clinical features using verified image filenames
fused = mri.merge(
    clinical_with_mapping,
    on="filename",
    how="inner",
    suffixes=("_mri", "_clinical"),
    validate="one_to_one"
)

# Verify labels
if not (fused["label"].astype(str) ==
        fused["disease_name"].astype(str)).all():
    raise ValueError(
        "Disease labels do not match between MRI and clinical records."
    )

# Save the fused dataset
fused.to_csv(output_path, index=False)

print("\n========== FEATURE FUSION COMPLETED ==========")
print("MRI records:", len(mri))
print("Clinical records:", len(clinical))
print("Fused records:", len(fused))
print("MRI features:", sum(c.startswith("feature_") for c in mri.columns))
print("Output file:", output_path)

print("\nSample fused records:")
print(fused[["patient_id_mri", "filename", "label"]].head())

print("\nFeature fusion completed successfully!")
