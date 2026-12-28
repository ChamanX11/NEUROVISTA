
import sys
from pathlib import Path

# Get project directories
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

# Add project and src folders to Python import path
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(SRC_DIR))


def main():

    print("\n" + "=" * 55)
    print("          NEUROVISTA - MODEL TRAINING")
    print("=" * 55)

    try:
        print("\nLoading training module...")

        from src.training import train_model

        print("Training module loaded successfully.")
        print("\nStarting CNN training...\n")

        model, history = train_model()

        print("\n" + "=" * 55)
        print("       TRAINING COMPLETED SUCCESSFULLY")
        print("=" * 55)

        final_accuracy = history.history["accuracy"][-1]
        final_val_accuracy = history.history["val_accuracy"][-1]

        print(f"\nTraining Accuracy: {final_accuracy * 100:.2f}%")
        print(f"Validation Accuracy: {final_val_accuracy * 100:.2f}%")

        print("\nModel location:")
        print(BASE_DIR / "models" / "brain_tumor_cnn.keras")

    except Exception as error:

        print("\n" + "=" * 55)
        print("             TRAINING ERROR")
        print("=" * 55)

        print(f"\nError: {error}")

        raise


if __name__ == "__main__":
    main()
