
import os
import argparse
import zipfile
import tempfile
from pathlib import Path
from collections import defaultdict
from PIL import Image

# Alzheimer MRI dataset class names
CLASS_NAMES = {
    "nondemented": "Non_Demented",
    "non_demented": "Non_Demented",
    "verymilddemented": "Alzheimers",
    "very_mild_demented": "Alzheimers",
    "milddemented": "Mild_Demented",
    "mild_demented": "Mild_Demented",
    "moderatedemented": "Moderate_Demented",
    "moderate_demented": "Moderate_Demented"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def normalize_name(name):
    return "".join(c.lower() for c in name if c.isalnum() or c == "_")


def prepare_dataset(source, output, per_class):

    source = Path(source)
    output = Path(output)

    if not source.exists():
        print("ERROR: Dataset source does not exist!")
        return

    # Extract ZIP dataset if required
    temp_dir = None

    if source.is_file() and source.suffix.lower() == ".zip":
        temp_dir = tempfile.TemporaryDirectory()
        print("Extracting ZIP dataset...")

        with zipfile.ZipFile(source, "r") as zip_file:
            zip_file.extractall(temp_dir.name)

        dataset_folder = Path(temp_dir.name)

    elif source.is_dir():
        dataset_folder = source

    else:
        print("ERROR: Please provide a dataset folder or ZIP file.")
        return

    output.mkdir(parents=True, exist_ok=True)

    counts = defaultdict(int)
    skipped = 0
    processed = 0

    print("\nStarting Alzheimer MRI preprocessing...\n")

    for root, dirs, files in os.walk(dataset_folder):

        folder = Path(root)

        # Find the matching class folder
        class_name = None

        for parent in reversed(folder.parts):
            normalized = normalize_name(parent)

            if normalized in CLASS_NAMES:
                class_name = CLASS_NAMES[normalized]
                break

        if class_name is None:
            continue

        for filename in files:

            image_path = folder / filename

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            if counts[class_name] >= per_class:
                continue

            try:
                # Open MRI image
                with Image.open(image_path) as img:

                    # Convert image into RGB
                    img = img.convert("RGB")

                    # Resize image for CNN training
                    img = img.resize((224, 224))

                    # Create class output folder
                    class_folder = output / class_name
                    class_folder.mkdir(parents=True, exist_ok=True)

                    # Save processed image
                    new_name = f"{class_name}_{counts[class_name] + 1:05d}.jpg"

                    img.save(class_folder / new_name, quality=95)

                    counts[class_name] += 1
                    processed += 1

            except Exception as error:
                skipped += 1
                print(f"Skipped: {image_path.name} ({error})")

    print("\n========== DATASET SUMMARY ==========")

    for class_name in CLASS_NAMES.values():
        if class_name not in counts:
            continue

        print(f"{class_name}: {counts[class_name]} images")

    print("-------------------------------------")
    print(f"Total processed images: {processed}")
    print(f"Skipped images: {skipped}")
    print(f"Output folder: {output.resolve()}")

    if processed == 0:
        print("\nWARNING: No matching images found.")
        print("Please check your dataset folder structure.")

    else:
        print("\nDataset preprocessing completed successfully!")

    if temp_dir:
        temp_dir.cleanup()


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Prepare Alzheimer MRI image dataset"
    )

    parser.add_argument("--source", required=True)
    parser.add_argument("--output", default="dataset/processed")
    parser.add_argument("--per-class", type=int, default=2000)

    args = parser.parse_args()

    prepare_dataset(
        args.source,
        args.output,
        args.per_class
    )
