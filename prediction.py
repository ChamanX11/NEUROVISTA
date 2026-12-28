
# ============================================================
# NEUROVISTA
# MRI IMAGE PREDICTION ENGINE
# ============================================================

import tensorflow as tf
import numpy as np

from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "brain_tumor_cnn.keras"

IMAGE_SIZE = 128

CLASS_NAMES = [
    "Class 0",
    "Class 1"
]

print("\nNEUROVISTA PREDICTION ENGINE")
print("=" * 50)


# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

def load_trained_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}\n"
            "Please train the CNN model first."
        )

    print("\nLoading trained CNN model...")

    model = tf.keras.models.load_model(MODEL_PATH)

    print("CNN model loaded successfully.")

    return model


# ============================================================
# 3. PREPROCESS INPUT MRI IMAGE
# ============================================================

def preprocess_input_image(image_path):

    print("\nPreprocessing MRI image...")

    image_path = str(image_path)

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

    image = tf.expand_dims(image, axis=0)

    print("MRI image preprocessing completed.")

    print("Input shape:", image.shape)

    return image


# ============================================================
# 4. PREDICT MRI IMAGE
# ============================================================

def predict_mri(image_path):

    model = load_trained_model()

    image = preprocess_input_image(image_path)

    print("\nGenerating prediction...")

    predictions = model.predict(
        image,
        verbose=0
    )

    predicted_index = int(np.argmax(predictions[0]))

    confidence = float(predictions[0][predicted_index])

    result = {

        "predicted_class": int(predicted_index),
        "predicted_label": CLASS_NAMES[predicted_index],

        "confidence": round(confidence * 100, 2),

        "class_0_probability": round(
            float(predictions[0][0]) * 100, 2
        ),

        "class_1_probability": round(
            float(predictions[0][1]) * 100, 2
        )

    }

    print("\nPREDICTION RESULTS")
    print("-" * 40)

    print("Predicted class:", result["predicted_class"])

    print("Confidence:", result["confidence"], "%")

    print(
        "Class 0 probability:",
        result["class_0_probability"], "%"
    )

    print(
        "Class 1 probability:",
        result["class_1_probability"], "%"
    )

    return result


# ============================================================
# 5. EXECUTION
# ============================================================

if __name__ == "__main__":

    print("\nPrediction module is ready.")

    print("Model location:", MODEL_PATH)

    print("\nNEUROVISTA PREDICTION ENGINE READY!")
