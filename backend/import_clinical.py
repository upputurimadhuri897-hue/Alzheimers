import pandas as pd
import zipfile
import os

# Enter your ZIP file path
zip_path = r"C:\Users\upput\Downloads\Alzheimers_Clinical_Data_CSV_Package.zip"

# Project directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Create output folder
clinical_folder = os.path.join(BASE_DIR, "dataset", "clinical")
os.makedirs(clinical_folder, exist_ok=True)

# Read all four CSV datasets
with zipfile.ZipFile(zip_path, "r") as zip_ref:

    data_files = [
        name for name in zip_ref.namelist()
        if name.lower().endswith(".csv")
        and not os.path.basename(name).startswith("~$")
    ]

    all_data = []

    for file_name in data_files:
        with zip_ref.open(file_name) as file:
            df = pd.read_csv(file)

            # Keep the original dataset name
            df["source_file"] = os.path.basename(file_name)

            all_data.append(df)

            print("\nImported:", file_name)
            print("Rows and columns:", df.shape)
            print("Columns:", df.columns.tolist())

    # Combine all four datasets
    combined_df = pd.concat(all_data, ignore_index=True)

    # Save combined dataset
    output_path = os.path.join(
        clinical_folder, "clinical_data_all.csv"
    )

    combined_df.to_csv(output_path, index=False)

print("\nAll clinical datasets imported successfully!")
print("Total dataset shape:", combined_df.shape)
print("Saved location:", output_path)