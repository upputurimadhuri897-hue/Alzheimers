
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMAGE_DIR = os.path.join(BASE_DIR, "dataset", "processed")

OUTPUT_DIR = os.path.join(BASE_DIR, "dataset", "features")

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR, "mri_extracted_features.csv"
)

# =====================================
# 2. CATEGORY FOLDER MAPPING
# =====================================

categories = {
    "Alzheimers": "Alzheimers",
    "Mild_Demented": "Mild_Demented",
    "Moderate_Demented": "Moderate_Demented",
    "Non_Demented": "Non_Demented"
}

# =====================================
# 3. LOAD MOBILENETV2 CNN
# =====================================

print("Loading MobileNetV2 CNN model...")

model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(224, 224, 3)
)

print("MobileNetV2 model loaded successfully!")

# =====================================
# 4. EXTRACT FEATURES
# =====================================

all_features = []

for category, folder_name in categories.items():

    category_path = os.path.join(IMAGE_DIR, folder_name)

    if not os.path.isdir(category_path):
        raise FileNotFoundError(
            f"Category folder not found: {category_path}"
        )

    image_files = sorted([
        f for f in os.listdir(category_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    if len(image_files) != 2000:
        raise ValueError(
            f"{category}: Expected 2000 images, "
            f"but found {len(image_files)}"
        )

    print(f"\nProcessing category: {category}")
    print("Number of images:", len(image_files))

    for index, image_file in enumerate(image_files, start=1):

        image_path = os.path.join(category_path, image_file)

        # Generate patient ID
        patient_id = f"{category}_{index:05d}"

        try:
            # Load and resize MRI image
            image = load_img(
                image_path,
                target_size=(224, 224),
                color_mode="rgb"
            )

            image_array = img_to_array(image)

            # MobileNetV2 preprocessing
            image_array = preprocess_input(image_array)

            image_array = np.expand_dims(image_array, axis=0)

            # Extract CNN features
            features = model.predict(
                image_array,
                verbose=0
            )

            features = features.flatten()

            # Store patient ID, label, image path and features
            record = {
                "patient_id": patient_id,
                "label": category,
                "image_path": image_path
            }

            for feature_index, value in enumerate(features):
                record[f"feature_{feature_index + 1}"] = value

            all_features.append(record)

            if index % 100 == 0:
                print(f"Processed {index}/2000 images")

        except Exception as error:
            raise RuntimeError(
                f"Error processing {image_path}: {error}"
            )

# =====================================
# 5. SAVE EXTRACTED FEATURES
# =====================================

features_df = pd.DataFrame(all_features)

features_df.to_csv(OUTPUT_FILE, index=False)

print("\n================================")
print("MRI FEATURE EXTRACTION COMPLETED")
print("================================")

print("Total MRI images:", len(features_df))
print("Unique patient IDs:", features_df["patient_id"].nunique())

print("\nCategory-wise counts:")
print(features_df["label"].value_counts())

print("\nSample patient IDs:")
print(features_df[["patient_id", "label", "image_path"]].head())

print("\nSaved successfully at:")
print(OUTPUT_FILE)
