
# ============================================================
# NEUROVISTA
# BRAIN MRI IMAGE PREPROCESSING
# ============================================================

import tensorflow as tf
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import train_test_split


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

IMAGE_DIR = DATA_DIR / "Brain Tumor" / "Brain Tumor"

CSV_PATH = DATA_DIR / "Brain Tumor.csv"

IMAGE_SIZE = 128
BATCH_SIZE = 32

print("\nNEUROVISTA PREPROCESSING STARTED")
print("=" * 50)


# ============================================================
# 2. LOAD CSV AND MATCH MRI IMAGES
# ============================================================

def load_image_metadata():

    print("\nReading CSV dataset...")

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"CSV file not found: {CSV_PATH}\n"
            "Place Brain Tumor.csv inside the data folder."
        )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"MRI image folder not found: {IMAGE_DIR}"
        )

    df = pd.read_csv(CSV_PATH)

    required_columns = ["Image", "Class"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required CSV column: {column}"
            )

    print("CSV loaded successfully.")
    print("Total CSV records:", len(df))

    # Build image lookup using filename without extension
    image_lookup = {}

    for image_path in IMAGE_DIR.iterdir():

        if image_path.is_file():

            image_lookup[image_path.stem.lower()] = image_path

    image_paths = []
    labels = []

    missing_images = 0

    for _, row in df.iterrows():

        image_name = str(row["Image"]).strip()

        image_key = Path(image_name).stem.lower()

        image_path = image_lookup.get(image_key)

        if image_path is None:
            missing_images += 1
            continue

        try:
            label = int(row["Class"])
        except (ValueError, TypeError):
            raise ValueError(
                f"Invalid class label for image: {image_name}"
            )

        if label not in [0, 1]:
            raise ValueError(
                f"Unexpected class label {label} for {image_name}"
            )

        image_paths.append(str(image_path))
        labels.append(label)

    if not image_paths:
        raise ValueError(
            "No matching MRI images found. "
            "Check CSV image names and image folder."
        )

    X = np.array(image_paths)
    y = np.array(labels, dtype=np.int32)

    print("\nIMAGE MATCHING COMPLETED")
    print("-" * 40)
    print("Matched images:", len(X))
    print("Missing images:", missing_images)
    print("Class 0:", int(np.sum(y == 0)))
    print("Class 1:", int(np.sum(y == 1)))

    return X, y


# ============================================================
# 3. IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image_path, label):

    image = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        [IMAGE_SIZE, IMAGE_SIZE]
    )

    image = tf.cast(image, tf.float32) / 255.0

    return image, label


# ============================================================
# 4. CREATE TF.DATA DATASETS
# ============================================================

def create_datasets():

    print("\nPreparing MRI image datasets...")

    image_paths, labels = load_image_metadata()

    X_train, X_val, y_train, y_val = train_test_split(
        image_paths,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels
    )

    train_data = tf.data.Dataset.from_tensor_slices(
        (X_train, y_train)
    )

    validation_data = tf.data.Dataset.from_tensor_slices(
        (X_val, y_val)
    )

    train_data = train_data.shuffle(
        buffer_size=len(X_train),
        seed=42
    )

    train_data = train_data.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    validation_data = validation_data.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    train_data = train_data.batch(BATCH_SIZE)

    validation_data = validation_data.batch(BATCH_SIZE)

    train_data = train_data.prefetch(tf.data.AUTOTUNE)

    validation_data = validation_data.prefetch(tf.data.AUTOTUNE)

    print("\nDATASET PREPARATION COMPLETED")
    print("-" * 40)
    print("Training images:", len(X_train))
    print("Validation images:", len(X_val))
    print("Image dimensions:", IMAGE_SIZE, "x", IMAGE_SIZE)

    return train_data, validation_data


# ============================================================
# 5. PREPROCESSING TEST
# ============================================================

if __name__ == "__main__":

    train_data, validation_data = create_datasets()

    for images, labels in train_data.take(1):

        print("\nBATCH INFORMATION")
        print("Image batch shape:", images.shape)
        print("Label batch shape:", labels.shape)

    print("\nPREPROCESSING SUCCESSFUL!")
