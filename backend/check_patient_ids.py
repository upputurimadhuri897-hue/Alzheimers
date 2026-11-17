import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

mri_path = os.path.join(
    BASE_DIR, "dataset", "features", "mri_extracted_features.csv"
)

clinical_path = os.path.join(
    BASE_DIR, "dataset", "features", "clinical_extracted_features.csv"
)

mri = pd.read_csv(mri_path)
clinical = pd.read_csv(clinical_path)

print("\n===== MRI DATASET =====")
print("Shape:", mri.shape)
print("Patient ID available:", "patient_id" in mri.columns)

print("\n===== CLINICAL DATASET =====")
print("Shape:", clinical.shape)
print("Patient ID available:", "patient_id" in clinical.columns)

if "patient_id" in mri.columns and "patient_id" in clinical.columns:

    print("\nMRI unique patients:", mri["patient_id"].nunique())
    print("Clinical unique patients:", clinical["patient_id"].nunique())

    common = set(mri["patient_id"].astype(str)) & set(
        clinical["patient_id"].astype(str)
    )

    print("Matching patients:", len(common))

else:
    print("\nPatient ID is missing from one or both datasets.")