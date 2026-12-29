
# ============================================================
# NEUROVISTA
# CNN MODEL TRAINING
# ============================================================

import tensorflow as tf

from pathlib import Path

from preprocessing import create_datasets
from model_architecture import build_cnn_model


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "brain_tumor_cnn.keras"

EPOCHS = 25

print("\nNEUROVISTA MODEL TRAINING")
print("=" * 50)


# ============================================================
# 2. TRAIN MODEL
# ============================================================

def train_model():

    # Load datasets
    train_data, validation_data = create_datasets()

    # Build CNN
    print("\nBuilding CNN model...")

    model = build_cnn_model()

    # Compile model
    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="sparse_categorical_crossentropy",

        metrics=["accuracy"]

    )

    print("\nModel compilation completed.")

    # Early stopping
    early_stopping = tf.keras.callbacks.EarlyStopping(

        monitor="val_loss",

        patience=5,

        restore_best_weights=True

    )

    # Save best model
    model_checkpoint = tf.keras.callbacks.ModelCheckpoint(

        filepath=str(MODEL_PATH),

        monitor="val_loss",

        save_best_only=True,

        verbose=1

    )

    # Train
    print("\nStarting CNN training...")
    print("=" * 50)

    history = model.fit(

        train_data,

        validation_data=validation_data,

        epochs=EPOCHS,

        callbacks=[
            early_stopping,
            model_checkpoint
        ]

    )

    print("\nTRAINING COMPLETED!")

    print("Model saved at:", MODEL_PATH)

    return model, history


# ============================================================
# 3. EXECUTION
# ============================================================

if __name__ == "__main__":

    trained_model, training_history = train_model()

    print("\nFINAL TRAINING RESULTS")
    print("-" * 40)

    print(
        "Training accuracy:",
        round(
            training_history.history["accuracy"][-1],
            4
        )
    )

    print(
        "Validation accuracy:",
        round(
            training_history.history["val_accuracy"][-1],
            4
        )
    )

    print("\nNEUROVISTA TRAINING COMPLETED!")
