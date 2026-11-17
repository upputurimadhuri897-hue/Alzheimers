
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

clinical_path = os.path.join(
    BASE_DIR, "dataset", "clinical", "converted_clinical_data.csv"
)

mri_folder = os.path.join(BASE_DIR, "dataset", "processed")

clinical = pd.read_csv(clinical_path)

# Collect MRI filenames
mri_files = []

for root, dirs, files in os.walk(mri_folder):
    for filename in files:
        if filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            mri_files.append(filename)

# Remove folder paths from clinical filenames
clinical_files = (
    clinical["image_file"]
    .dropna()
    .astype(str)
    .apply(lambda x: os.path.basename(x.replace("\\", "/")))
)

mri_file_set = set(mri_files)

matched = clinical_files[clinical_files.isin(mri_file_set)]
unmatched = clinical_files[~clinical_files.isin(mri_file_set)]

print("\n========== UPDATED IMAGE MAPPING RESULTS ==========")
print("Clinical filenames:", len(clinical_files))
print("MRI filenames:", len(mri_files))
print("Matched filenames:", len(matched))
print("Unmatched filenames:", len(unmatched))

print("\nSample matched filenames:")
print(matched.head(10).tolist())

print("\nSample unmatched filenames:")
print(unmatched.head(10).tolist())
