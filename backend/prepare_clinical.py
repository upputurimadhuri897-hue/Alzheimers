import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

clinical_folder = os.path.join(
    BASE_DIR, "dataset", "clinical"
)

input_path = os.path.join(
    clinical_folder, "cleaned_clinical_data.csv"
)

df = pd.read_csv(input_path)

print("\n========== CLINICAL DATA ANALYSIS ==========")

# Dataset information
print("\nDataset Shape:")
print(df.shape)

# Column information
print("\nAvailable Columns:")
print(df.columns.tolist())

# Data types
print("\nColumn Data Types:")
print(df.dtypes)

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Unique values in each column
print("\nUnique Values:")
for column in df.columns:
    print(column, ":", df[column].nunique())

# Check possible diagnosis columns
for column in df.columns:
    if any(word in column.lower()
           for word in ["diagnosis", "class", "label", "group", "status"]):
        print("\nPossible Target Column:", column)
        print(df[column].value_counts(dropna=False))

print("\n========== ANALYSIS COMPLETED ==========")