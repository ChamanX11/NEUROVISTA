
# ============================================================
# NEUROVISTA
# CUSTOM CNN MODEL ARCHITECTURE
# ============================================================

import tensorflow as tf


# ============================================================
# 1. MODEL CONFIGURATION
# ============================================================

IMAGE_SIZE = 128
CHANNELS = 3
NUM_CLASSES = 2

print("\nNEUROVISTA CNN ARCHITECTURE")
print("=" * 50)


# ============================================================
# 2. BUILD CNN MODEL
# ============================================================

def build_cnn_model():

    print("\nBuilding custom CNN model...")

    model = tf.keras.Sequential([

        tf.keras.layers.Input(
            shape=(IMAGE_SIZE, IMAGE_SIZE, CHANNELS)
        ),

        # CONVOLUTION BLOCK 1
        tf.keras.layers.Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.BatchNormalization(),

        tf.keras.layers.MaxPooling2D((2, 2)),

        # CONVOLUTION BLOCK 2
        tf.keras.layers.Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.BatchNormalization(),

        tf.keras.layers.MaxPooling2D((2, 2)),

        # CONVOLUTION BLOCK 3
        tf.keras.layers.Conv2D(
            128,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.BatchNormalization(),

        tf.keras.layers.MaxPooling2D((2, 2)),

        # FEATURE EXTRACTION
        tf.keras.layers.GlobalAveragePooling2D(),

        # CLASSIFICATION
        tf.keras.layers.Dense(
            128,
            activation="relu"
        ),

        tf.keras.layers.Dropout(0.4),

        # BINARY CLASSIFICATION
        tf.keras.layers.Dense(
            NUM_CLASSES,
            activation="softmax"
        )

    ])

    print("\nCNN model created successfully!")

    return model


# ============================================================
# 3. MODEL TEST
# ============================================================

if __name__ == "__main__":

    model = build_cnn_model()

    model.summary()

    print("\nMODEL INFORMATION")
    print("-" * 40)

    print("Input shape:", model.input_shape)
    print("Output shape:", model.output_shape)
    print("Total parameters:", model.count_params())

    print("\nCNN ARCHITECTURE READY!")
