
# ============================================================
# NEUROVISTA
# GRAD-CAM EXPLAINABILITY
# ============================================================

import tensorflow as tf
import numpy as np
import cv2

from pathlib import Path


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "brain_tumor_cnn.keras"

IMAGE_SIZE = 128

LAST_CONV_LAYER = "conv2d_2"

print("\nNEUROVISTA GRAD-CAM EXPLAINABILITY")
print("=" * 50)


# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    print("\nLoading trained CNN...")

    model = tf.keras.models.load_model(MODEL_PATH)

    print("Model loaded successfully.")

    return model


# ============================================================
# 3. PREPROCESS MRI IMAGE
# ============================================================

def preprocess_image(image_path):

    print("\nPreprocessing MRI image...")

    image = tf.io.read_file(str(image_path))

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

    return tf.expand_dims(image, axis=0)


# ============================================================
# 4. GENERATE GRAD-CAM HEATMAP
# ============================================================

def generate_gradcam(model, image, class_index=None):

    print("\nGenerating Grad-CAM heatmap...")

    # Find the final convolution layer
    last_conv_layer = model.get_layer(LAST_CONV_LAYER)

    # Create a model that returns:
    # 1. Feature maps
    # 2. Final predictions

    grad_model = tf.keras.models.Model(

        inputs=model.inputs,

        outputs=[
            last_conv_layer.output,
            model.output
        ]

    )

    # Calculate gradients
    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            image,
            training=False
        )

        if class_index is None:

            class_index = tf.argmax(
                predictions[0]
            )

        class_score = predictions[:, class_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    # Average gradients across spatial dimensions
    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    # Weight feature maps
    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_gradients[..., tf.newaxis]

    heatmap = tf.squeeze(heatmap)

    # ReLU and normalization
    heatmap = tf.maximum(
        heatmap,
        0
    )

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
    )

    heatmap = heatmap.numpy()

    print("Grad-CAM heatmap generated.")

    return heatmap, int(class_index)


# ============================================================
# 5. CREATE HEATMAP OVERLAY
# ============================================================

def create_heatmap_overlay(image_path, heatmap):

    print("\nCreating heatmap overlay...")

    # Read original image
    original = cv2.imread(str(image_path))

    if original is None:
        raise ValueError("Unable to read MRI image.")

    original = cv2.resize(
        original,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    # Resize heatmap
    heatmap = cv2.resize(
        heatmap,
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    # Convert to color heatmap
    heatmap = np.uint8(
        255 * heatmap
    )

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    # Combine original image and heatmap
    overlay = cv2.addWeighted(
        original,
        0.6,
        heatmap,
        0.4,
        0
    )

    # Convert BGR to RGB
    original = cv2.cvtColor(
        original,
        cv2.COLOR_BGR2RGB
    )

    overlay = cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB
    )

    print("Heatmap overlay created.")

    return original, overlay


# ============================================================
# 6. COMPLETE EXPLAINABILITY PIPELINE
# ============================================================

def explain_prediction(image_path):

    model = load_model()

    image = preprocess_image(image_path)

    heatmap, class_index = generate_gradcam(
        model,
        image
    )

    original, overlay = create_heatmap_overlay(
        image_path,
        heatmap
    )

    result = {

        "predicted_class": class_index,

        "heatmap": heatmap,

        "original_image": original,

        "overlay": overlay

    }

    print("\nEXPLAINABILITY COMPLETED!")

    return result


# ============================================================
# 7. EXECUTION
# ============================================================

if __name__ == "__main__":

    print("\nGrad-CAM module initialized.")

    print("Target convolution layer:", LAST_CONV_LAYER)

    print("\nNEUROVISTA EXPLAINABILITY READY!")
