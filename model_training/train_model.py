import json
from collections import Counter
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "resumes.json"
MODEL_PATH = Path(__file__).resolve().parent / "resume_classifier.pkl"


def load_dataset(path: Path) -> tuple[list[str], list[str]]:
    """Load resume texts and category labels from a JSON file."""
    with path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    texts = [record["resume_text"] for record in records]
    labels = [record["category"] for record in records]
    return texts, labels


def print_confusion_matrix(
    y_true: list[str], y_pred: list[str], labels: list[str]
) -> None:
    """Print a labeled confusion matrix to stdout."""
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    short_names = [label[:14] for label in labels]
    header = "Actual \\ Pred   | " + " | ".join(f"{name:<14}" for name in short_names)
    print(header)
    print("-" * len(header))
    for label, row in zip(labels, matrix):
        row_cells = " | ".join(f"{count:<14}" for count in row)
        print(f"{label:<15} | {row_cells}")


def main() -> None:
    texts, labels = load_dataset(DATASET_PATH)
    counts = Counter(labels)
    print(f"Loaded {len(texts)} resumes: {dict(counts)}")

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    pipeline = Pipeline(
        [
            ("vectorizer", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    print(f"\nTest Accuracy: {accuracy:.2%} ({int(accuracy * len(y_test))}/{len(y_test)})")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, digits=4))

    class_labels = sorted(counts.keys())
    print("Confusion Matrix:")
    print_confusion_matrix(y_test, predictions, class_labels)

    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
