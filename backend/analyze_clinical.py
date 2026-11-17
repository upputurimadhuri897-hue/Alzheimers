import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

clinical_folder = os.path.join(
    BASE_DIR, "dataset", "clinical"
)

file_name = "clinical_data_all.csv"

file_path = os.path.join(clinical_folder, file_name)

print("\n" + "=" * 50)
print("DATASET:", file_name)

df = pd.read_csv(file_path)

print("\nDataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())