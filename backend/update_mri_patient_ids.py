
import pandas as pd
import os
import re

# Main project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# MRI extracted features file
mri_path = os.path.join(
    BASE_DIR,
    "dataset",
    "features",
    "mri_extracted_features.csv"
)

# Load MRI features
df = pd.read_csv(mri_path)

# Find image filename column
filename_column = "image_path"

if filename_column not in df.columns:
    raise ValueError(
        f"Column '{filename_column}' not found. "
        f"Available columns: {df.columns.tolist()}"
    )

def extract_patient_id(image_path):

    # Get filename without extension
    filename = os.path.splitext(os.path.basename(str(image_path)))[0]

    # Extract category and number
    match = re.match(
        r"^(Alzheimers|Mild_Demented|Moderate_Demented|Non_Demented)_(\d+)$",
        filename,
        re.IGNORECASE
    )

    if not match:
        return None

    category = match.group(1)
    number = int(match.group(2))

    # Check number range
    if number < 1 or number > 2000:
        return None

    # Standardize patient ID
    return f"{category}_{number:05d}"

# Add patient ID column
df["patient_id"] = df[filename_column].apply(extract_patient_id)

# Check invalid filenames
invalid = df[df["patient_id"].isna()]

if not invalid.empty:
    print("Some image filenames could not be matched:")
    print(invalid[filename_column].head(20).to_string(index=False))
    raise ValueError("Please check the image filenames before saving.")

# Check duplicate patient IDs
print("\nMRI feature extraction summary:")
print("Total MRI images:", len(df))
print("Unique patient IDs:", df["patient_id"].nunique())

print("\nCategory-wise image counts:")
print(df["patient_id"].str.rsplit("_", n=1).str[0].value_counts())

# Save updated features
df.to_csv(mri_path, index=False)

print("\nMRI patient IDs added successfully!")
print("Updated file:", mri_path)

print("\nSample patient IDs:")
print(df[["patient_id", filename_column]].head(10))
