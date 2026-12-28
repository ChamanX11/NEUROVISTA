# ============================================================
# NEUROVISTA
# CNN MODEL EVALUATION
# ============================================================

import tensorflow as tf
import numpy as np

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score 
)

from preprocessing import create_datasets


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "brain_tumor_cnn.keras"

CLASS_NAMES = [
    "Class 0",
    "Class 1"
]

print("\nNEUROVISTA MODEL EVALUATION")
print("=" * 50)


# ============================================================
# 2. LOAD TRAINED MODEL
# ============================================================

def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    print("\nLoading trained CNN model...")

    model = tf.keras.models.load_model(MODEL_PATH)

    print("Model loaded successfully.")

    return model


# ============================================================
# 3. EVALUATE MODEL
# ============================================================

def evaluate_model():

    # Load validation data
    _, validation_data = create_datasets()

    # Load model
    model = load_model()

    print("\nGenerating predictions...")

    y_true = []
    y_prob = []

    # Collect actual labels and probabilities
    for images, labels in validation_data:

        predictions = model.predict(
            images,
            verbose=0
        )

        y_true.extend(labels.numpy())

        y_prob.extend(predictions)

    y_true = np.array(y_true)

    y_prob = np.array(y_prob)

    y_pred = np.argmax(y_prob, axis=1)

    # Calculate performance metrics
    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        average="binary",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="binary",
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="binary",
        zero_division=0
    )

    auc = roc_auc_score(
        y_true,
        y_prob[:, 1]
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0
    )

    # Display results
    print("\nMODEL PERFORMANCE")
    print("-" * 50)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC-AUC   : {auc:.4f}")

    print("\nCONFUSION MATRIX")
    print(matrix)

    print("\nCLASSIFICATION REPORT")
    print(report)

    # Return results for dashboard
    results = {

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1_score": f1,

        "roc_auc": auc,

        "confusion_matrix": matrix,

        "classification_report": report

    }

    return results


# ============================================================
# 4. EXECUTION
# ============================================================

if __name__ == "__main__":

    results = evaluate_model()

    print("\nEVALUATION COMPLETED!")

