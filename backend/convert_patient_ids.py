import pandas as pd
import os

# Main project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Input and output files
input_path = os.path.join(
    BASE_DIR, "dataset", "clinical", "cleaned_clinical_data.csv"
)

output_path = os.path.join(
    BASE_DIR, "dataset", "clinical", "converted_clinical_data.csv"
)

# Read clinical dataset
df = pd.read_csv(input_path)

# Disease name to MRI filename prefix
prefix_map = {
    "Alzheimers": "Alzheimers",
    "Mild_Demented": "Mild_Demented",
    "Moderate_Demented": "Moderate_Demented",
    "Non_Demented": "Non_Demented"
}

# Extract numeric part from existing patient ID
numbers = df["patient_id"].astype(str).str.extract(r"(\d+)$")[0]

if numbers.isna().any():
    raise ValueError("Some patient IDs do not contain a numeric suffix.")

# Convert number into five-digit format
numbers = numbers.astype(int).map(lambda x: f"{x:05d}")

# Generate new patient IDs based on disease name
df["patient_id"] = (
    df["disease_name"].map(prefix_map) + "_" + numbers
)

# Stop if any disease name was not recognized
if df["patient_id"].isna().any():
    raise ValueError("Unknown disease names found. Check disease_name values.")

# Save converted dataset separately
df.to_csv(output_path, index=False)

print("\nPatient ID conversion completed!")
print("\nDisease-wise record counts:")
print(df["disease_name"].value_counts())

print("\nSample converted IDs:")
print(df[["patient_id", "disease_name"]].head(10))

print("\nSaved file:", output_path)