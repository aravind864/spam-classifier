"""
Spam Email/SMS Classifier
--------------------------
Trains and compares Naive Bayes and SVM classifiers to detect spam
messages based on text content, using TF-IDF features.

Dataset: SMS Spam Collection (5,572 labeled messages: ham/spam)

Usage:
    python spam_classifier.py
"""

import os
import re
import string
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, f1_score
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "sms_spam.tsv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def clean_text(text):
    """Lowercase, strip punctuation/digits, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "text"])
    print(f"Dataset shape: {df.shape}")
    print(df["label"].value_counts())

    df["clean_text"] = df["text"].apply(clean_text)
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})

    # Class balance chart
    plt.figure(figsize=(5, 4))
    df["label"].value_counts().plot(kind="bar", color=["#4C72B0", "#C44E52"])
    plt.title("Class Distribution")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "class_distribution.png"), dpi=150)
    plt.close()

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label_num"],
        test_size=0.2, random_state=42, stratify=df["label_num"]
    )

    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    models = {
        "Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(),
    }

    results = {}
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train_vec, y_train)
        y_pred = model.predict(X_test_vec)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=["ham", "spam"], digits=4)

        print(f"{name} -> Accuracy: {acc:.4f} | F1 (spam): {f1:.4f}")
        print(report)

        results[name] = {
            "model": model, "accuracy": acc, "f1": f1,
            "y_pred": y_pred, "report": report
        }

        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["ham", "spam"])
        fig, ax = plt.subplots(figsize=(5, 5))
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        plt.title(f"Confusion Matrix - {name}")
        plt.tight_layout()
        fname = name.lower().replace(" ", "_")
        plt.savefig(os.path.join(OUT_DIR, f"confusion_matrix_{fname}.png"), dpi=150)
        plt.close()

    # Comparison bar chart
    names = list(results.keys())
    accs = [results[n]["accuracy"] for n in names]
    f1s = [results[n]["f1"] for n in names]

    x = np.arange(len(names))
    width = 0.35
    plt.figure(figsize=(6, 4))
    plt.bar(x - width / 2, accs, width, label="Accuracy")
    plt.bar(x + width / 2, f1s, width, label="F1 (spam)")
    plt.xticks(x, names)
    plt.ylim(0.8, 1.0)
    plt.title("Model Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "model_comparison.png"), dpi=150)
    plt.close()

    # Save combined report
    with open(os.path.join(OUT_DIR, "classification_reports.txt"), "w") as f:
        for name in names:
            f.write(f"=== {name} ===\n")
            f.write(f"Accuracy: {results[name]['accuracy']:.4f}\n")
            f.write(f"F1 (spam): {results[name]['f1']:.4f}\n\n")
            f.write(results[name]["report"])
            f.write("\n\n")

    # Pick best model by F1 and save it + vectorizer
    best_name = max(names, key=lambda n: results[n]["f1"])
    print(f"\nBest model: {best_name}")
    joblib.dump(results[best_name]["model"], os.path.join(OUT_DIR, "best_spam_model.joblib"))
    joblib.dump(vectorizer, os.path.join(OUT_DIR, "tfidf_vectorizer.joblib"))

    # Quick demo predictions
    demo_messages = [
        "Congratulations! You've won a $1000 Walmart gift card. Click here to claim now!",
        "Hey, are we still meeting for lunch tomorrow?",
        "URGENT: Your account has been suspended. Verify your details immediately.",
        "Can you send me the report before end of day?",
    ]
    demo_clean = [clean_text(m) for m in demo_messages]
    demo_vec = vectorizer.transform(demo_clean)
    demo_preds = results[best_name]["model"].predict(demo_vec)

    print("\nDemo predictions:")
    with open(os.path.join(OUT_DIR, "demo_predictions.txt"), "w") as f:
        for msg, pred in zip(demo_messages, demo_preds):
            label = "SPAM" if pred == 1 else "HAM"
            line = f"[{label}] {msg}"
            print(line)
            f.write(line + "\n")

    print(f"\nAll outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
