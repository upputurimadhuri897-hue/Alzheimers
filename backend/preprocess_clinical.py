import pandas as pd
import os

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Clinical dataset folder
clinical_folder = os.path.join(
    BASE_DIR, "dataset", "clinical"
)

# Input and output paths
input_path = os.path.join(
    clinical_folder, "clinical_data_all.csv"
)

output_path = os.path.join(
    clinical_folder, "cleaned_clinical_data.csv"
)

# Load dataset
df = pd.read_csv(input_path)

print("Original Dataset Shape:", df.shape)

# 1. Remove completely empty rows and columns
df.dropna(how="all", inplace=True)
df.dropna(axis=1, how="all", inplace=True)

# 2. Remove duplicate records
df.drop_duplicates(inplace=True)

# 3. Handle missing values
for column in df.columns:

    if df[column].isnull().sum() > 0:

        if pd.api.types.is_numeric_dtype(df[column]):

            median_value = df[column].median()

            if pd.notna(median_value):
                df[column] = df[column].fillna(median_value)

        else:
            mode_values = df[column].mode()

            if not mode_values.empty:
                df[column] = df[column].fillna(mode_values[0])

# 4. Save cleaned dataset
df.to_csv(output_path, index=False)

# 5. Display preprocessing results
print("\nClinical Data Preprocessing Completed!")
print("Final Dataset Shape:", df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

print("\nCleaned Dataset Saved At:")
print(output_path)

print("\nFirst Five Records:")
print(df.head())