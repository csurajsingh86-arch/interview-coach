import csv
import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline


DATASET_PATH = Path(__file__).with_name("UpdatedResumeDataSet.csv")
MODEL_PATH = Path(__file__).with_name("role_model.joblib")


def clean(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " ", text)
    text = re.sub(
        r"(?:https?://|www\.)\S+|\b(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/\S*)?",
        " ",
        text,
    )
    text = re.sub(r"[^a-z+#. ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    if not DATASET_PATH.is_file():
        raise SystemExit(f"Dataset not found: {DATASET_PATH}")

    with DATASET_PATH.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"Category", "Resume"}.issubset(reader.fieldnames or []):
            raise SystemExit("CSV must contain Category and Resume columns.")
        rows = list(reader)

    print(f"Rows before duplicate removal: {len(rows)}")

    unique_resumes = {}
    for row in rows:
        category = (row["Category"] or "").strip()
        resume = clean(row["Resume"])
        if not category or not resume:
            raise SystemExit("CSV contains an empty Category or Resume value.")
        unique_resumes.setdefault(resume, category)

    texts = list(unique_resumes)
    labels = list(unique_resumes.values())
    print(f"Rows after duplicate removal: {len(texts)}")

    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(stop_words="english", ngram_range=(1, 2)),
            ),
            (
                "classifier",
                LogisticRegression(class_weight="balanced", max_iter=1000),
            ),
        ]
    )

    predictions = cross_val_predict(pipeline, texts, labels, cv=folds)
    print("\nClassification report (3-fold cross-validation):")
    print(classification_report(labels, predictions, zero_division=0))

    pipeline.fit(texts, labels)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH.name}")


if __name__ == "__main__":
    main()
