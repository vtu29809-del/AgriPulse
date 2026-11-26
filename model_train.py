"""Training script for the AgriPulse crop recommendation model."""

import pickle
from collections import Counter
from pathlib import Path

from services import load_training_arrays
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent


def train_and_save_model(
    dataset_path: Path | None = None,
    output_path: Path | None = None,
) -> tuple[RandomForestClassifier, float | None]:
    """Load crops.csv, train RandomForestClassifier, and save crop_model.pkl."""
    csv_path = dataset_path or (BASE_DIR / "crops.csv")
    model_path = output_path or (BASE_DIR / "crop_model.pkl")

    X, y, _ = load_training_arrays(csv_path)

    eval_accuracy: float | None = None
    class_counts = Counter(y.tolist())
    if len(y) >= 20 and all(count >= 2 for count in class_counts.values()):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        eval_model = RandomForestClassifier(n_estimators=100, random_state=42)
        eval_model.fit(X_train, y_train)
        eval_accuracy = float(accuracy_score(y_test, eval_model.predict(X_test)))

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    with open(model_path, "wb") as model_file:
        pickle.dump(model, model_file)

    return model, eval_accuracy


if __name__ == "__main__":
    trained_model, test_acc = train_and_save_model()
    print(f"Saved crop_model.pkl with {len(trained_model.classes_)} classes.")
    if test_acc is not None:
        print(f"Validation accuracy: {test_acc:.2%}")
