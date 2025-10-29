#!/usr/bin/env python3
"""
Simple Narrow AI: SMS spam classifier
- Downloads SMS Spam Collection dataset from UCI
- Trains a TF-IDF + MultinomialNB classifier
- Evaluates and saves the model and vectorizer
- Shows example of loading and predicting
"""

import os
import zipfile
import io
import requests
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
DATA_DIR = "data"
ZIP_NAME = "smsspamcollection.zip"
RAW_FILE = os.path.join(DATA_DIR, "SMSSpamCollection")
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "spam_clf.joblib")
VECT_PATH = os.path.join(MODEL_DIR, "tfidf_vect.joblib")

def download_and_extract():
    os.makedirs(DATA_DIR, exist_ok=True)
    print("Downloading dataset...")
    r = requests.get(DATA_URL)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    z.extractall(DATA_DIR)
    if not os.path.exists(RAW_FILE):
        raise FileNotFoundError("Expected file not found after extraction.")
    print("Dataset downloaded and extracted to", RAW_FILE)

def load_data():
    # The file is tab-separated: label<TAB>message
    df = pd.read_csv(RAW_FILE, sep="\t", header=None, names=["label", "message"])
    # Convert labels to binary: ham=0, spam=1
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
    return df

def train_and_evaluate(df):
    X = df['message'].values
    y = df['label_num'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Pipeline: TF-IDF vectorizer -> Multinomial Naive Bayes
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1,2),
            max_df=0.95,
            min_df=2
        )),
        ('clf', MultinomialNB())
    ])

    print("Training model...")
    pipeline.fit(X_train, y_train)

    print("Evaluating on test set...")
    preds = pipeline.predict(X_test)

    acc = accuracy_score(y_test, preds)
    print(f"\nAccuracy: {acc:.4f}\n")
    print("Classification report:")
    print(classification_report(y_test, preds, target_names=['ham', 'spam']))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))

    # Save model and vectorizer (pipeline can be saved directly)
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved trained pipeline to {MODEL_PATH}")

    return pipeline

def predict_example(pipeline):
    examples = [
        "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 12345 to enter",
        "Hey, let's meet at the library at 3pm tomorrow.",
        "Congratulations! You've won a $1000 Walmart gift card. Click here to claim."
    ]
    preds = pipeline.predict(examples)
    for msg, p in zip(examples, preds):
        label = 'spam' if p == 1 else 'ham'
        print(f"\nMessage: {msg}\nPredicted: {label}")

def load_and_use_saved_model():
    if not os.path.exists(MODEL_PATH):
        print("No saved model found.")
        return
    pipeline = joblib.load(MODEL_PATH)
    print("Loaded model from", MODEL_PATH)
    sample = "URGENT! Call 09061701461 to claim your reward"
    print("Sample:", sample)
    print("Predicted:", "spam" if pipeline.predict([sample])[0] == 1 else "ham")

if __name__ == "__main__":
    # 1) Download dataset (if not already downloaded)
    if not os.path.exists(RAW_FILE):
        download_and_extract()
    # 2) Load and prepare data
    df = load_data()
    print(f"Loaded {len(df)} messages. Spam ratio: {df['label_num'].mean():.3f}")
    # 3) Train and evaluate
    pipeline = train_and_evaluate(df)
    # 4) Try some example predictions
    predict_example(pipeline)
    # 5) Demonstrate loading saved pipeline
    load_and_use_saved_model()
