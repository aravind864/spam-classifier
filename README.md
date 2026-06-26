# Spam Email/SMS Classifier

A text classification project that detects spam vs. legitimate ("ham") messages using **TF-IDF** features and compares **Naive Bayes** and **Linear SVM** classifiers.

## 🎯 Results

| Model | Accuracy | F1-score (spam) |
|---|---|---|
| Naive Bayes | 96.77% | 0.8626 |
| **Linear SVM (best)** | **98.12%** | **0.9273** |

The Linear SVM model was selected as the final model and saved for reuse.

## 📂 Project Structure

```
spam-classifier/
├── spam_classifier.py             # main script: trains, evaluates, compares models
├── data/
│   └── sms_spam.tsv               # SMS Spam Collection dataset (5,572 messages)
├── outputs/
│   ├── best_spam_model.joblib         # saved best model (Linear SVM)
│   ├── tfidf_vectorizer.joblib        # saved TF-IDF vectorizer
│   ├── classification_reports.txt     # full metrics for both models
│   ├── confusion_matrix_naive_bayes.png
│   ├── confusion_matrix_linear_svm.png
│   ├── model_comparison.png           # accuracy/F1 bar chart
│   ├── class_distribution.png         # ham vs spam balance
│   └── demo_predictions.txt           # sample predictions on new messages
└── README.md
```

## 🧠 Approach

1. **Text cleaning** – lowercase, remove URLs, punctuation, and digits.
2. **Feature extraction** – TF-IDF vectorization (English stop words removed, top 5,000 features).
3. **Modeling** – train and compare:
   - **Multinomial Naive Bayes** (classic baseline for text classification)
   - **Linear SVM** (often stronger on sparse, high-dimensional text data)
4. **Evaluation** – accuracy, precision/recall/F1, and confusion matrices on a held-out 20% test set (stratified split).
5. **Demo** – run the trained model on a few new, unseen messages.

## 📊 Sample Demo Predictions

```
[SPAM] Congratulations! You've won a $1000 Walmart gift card. Click here to claim now!
[HAM]  Hey, are we still meeting for lunch tomorrow?
[SPAM] URGENT: Your account has been suspended. Verify your details immediately.
[HAM]  Can you send me the report before end of day?
```

## ▶️ How to Run

```bash
pip install scikit-learn pandas matplotlib joblib
python spam_classifier.py
```

The script will load the dataset, train both models, print/save evaluation metrics, generate visualizations, and save the best model + vectorizer to `outputs/`.

## 📦 Dataset

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) — 5,572 real SMS messages labeled as `ham` (legitimate) or `spam`, commonly used as a benchmark for spam-detection tasks (the techniques generalize directly to email spam filtering).

## 🛠️ Tech Stack

- Python 3
- scikit-learn (TF-IDF, Naive Bayes, SVM, metrics)
- pandas
- Matplotlib
- joblib (model persistence)

## 💡 Possible Improvements

- Try additional models (Logistic Regression, Random Forest, or a small neural net)
- Hyperparameter tuning via GridSearchCV
- N-gram features (bigrams/trigrams) for better context capture
- Deploy as a simple web app / API where users paste a message and get a live spam/ham prediction
