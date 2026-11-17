
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load both feature datasets
mri_path = os.path.join(
    BASE_DIR, "dataset", "features", "mri_extracted_features.csv"
)

clinical_path = os.path.join(
    BASE_DIR, "dataset", "features", "clinical_extracted_features.csv"
)

mri = pd.read_csv(mri_path)
clinical = pd.read_csv(clinical_path)

# Check required columns
for column in ["patient_id", "label"]:
    if column not in mri.columns:
        raise ValueError(f"MRI dataset is missing: {column}")

for column in ["patient_id", "disease_name"]:
    if column not in clinical.columns:
        raise ValueError(f"Clinical dataset is missing: {column}")

# Normalize IDs for comparison
mri["patient_id"] = mri["patient_id"].astype(str).str.strip()
clinical["patient_id"] = clinical["patient_id"].astype(str).str.strip()

# Compare unique patient IDs
mri_ids = set(mri["patient_id"].unique())
clinical_ids = set(clinical["patient_id"].unique())

common_ids = mri_ids.intersection(clinical_ids)

print("\n========== DATASET SUMMARY ==========")
print("MRI records:", len(mri))
print("Clinical records:", len(clinical))

print("\nMRI unique IDs:", len(mri_ids))
print("Clinical unique IDs:", len(clinical_ids))
print("Common patient IDs:", len(common_ids))

print("\nMRI records per patient:")
print(mri["patient_id"].value_counts().value_counts().head())

print("\nClinical records per patient:")
print(clinical["patient_id"].value_counts().value_counts().head())

# Check disease label consistency
mri_labels = mri.groupby("patient_id")["label"].nunique()
clinical_labels = clinical.groupby("patient_id")["disease_name"].nunique()

print("\nMRI patients with conflicting labels:",
      (mri_labels > 1).sum())

print("Clinical patients with conflicting labels:",
      (clinical_labels > 1).sum())

# Check category agreement for common IDs
mri_label_map = mri.groupby("patient_id")["label"].first()
clinical_label_map = clinical.groupby("patient_id")["disease_name"].first()

mismatches = [
    patient_id for patient_id in common_ids
    if str(mri_label_map[patient_id]).strip()
    != str(clinical_label_map[patient_id]).strip()
]

print("Common IDs with different disease labels:", len(mismatches))

print("\nSample common IDs:")
print(sorted(common_ids)[:10])

print("\nSample IDs missing from MRI:",
      list(clinical_ids - mri_ids)[:10])

print("\nSample IDs missing from clinical:",
      list(mri_ids - clinical_ids)[:10])

print("\n========== VERIFICATION FINISHED ==========")
