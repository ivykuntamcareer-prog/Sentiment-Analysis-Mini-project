"""
01_data_loading_and_baseline.py
---------------------------------
STEP 1 of the project.

What this file does:
  1. Looks for the real Kaggle "Amazon Reviews for Sentiment Analysis" files
     (https://www.kaggle.com/datasets/bittlingmayer/amazonreviews) inside a
     local `data/` folder:
         data/train.ft.txt.bz2
         data/test.ft.txt.bz2
     If they are NOT found, it automatically generates a small synthetic
     sample dataset instead, so you can test the whole project immediately
     without downloading the (huge, 3.6M-row) Kaggle dataset first.
  2. Cleans the review text.
  3. Splits into train/test CSVs (data/train_processed.csv, data/test_processed.csv)
     -> these are what 02_distilbert_training.py reads.
  4. Trains a quick TF-IDF + Logistic Regression BASELINE model, so we have
     a number to compare DistilBERT's accuracy against later.

Run:
    python 01_data_loading_and_baseline.py

To use the REAL Kaggle dataset instead of the sample:
    1. Download from https://www.kaggle.com/datasets/bittlingmayer/amazonreviews
    2. Unzip it
    3. Put train.ft.txt.bz2 and test.ft.txt.bz2 inside a `data/` folder
       next to this script
    4. Re-run this script
"""

import os
import re
import bz2
import random
import csv
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

RAW_TRAIN_FILE = os.path.join(DATA_DIR, "train.ft.txt.bz2")
RAW_TEST_FILE = os.path.join(DATA_DIR, "test.ft.txt.bz2")

PROCESSED_TRAIN_CSV = os.path.join(DATA_DIR, "train_processed.csv")
PROCESSED_TEST_CSV = os.path.join(DATA_DIR, "test_processed.csv")

MAX_TRAIN_SAMPLES = 20000   # cap so the demo stays fast; set None to use everything
MAX_TEST_SAMPLES = 4000
RANDOM_SEED = 42

random.seed(RANDOM_SEED)


# ----------------------------------------------------------------------
# 1a. SYNTHETIC SAMPLE DATA (used only if the real Kaggle files aren't present)
# ----------------------------------------------------------------------
CATEGORIES = ["Electronics", "Home & Kitchen", "Books", "Clothing", "Toys", "Sports"]

POSITIVE_TEMPLATES = [
    "Absolutely love this {product}! Works perfectly and arrived early.",
    "Great quality {product}, exceeded my expectations. Highly recommend.",
    "This {product} is amazing, best purchase I made this year.",
    "Excellent {product}, fast shipping and great customer service.",
    "Very happy with this {product}. Durable and exactly as described.",
    "The {product} works flawlessly, five stars from me.",
    "Impressed with the build quality of this {product}.",
    "Perfect {product} for the price, will buy again.",
]

NEGATIVE_TEMPLATES = [
    "Terrible {product}, broke after two days of use.",
    "Very disappointed with this {product}, not as described at all.",
    "The {product} stopped working within a week. Waste of money.",
    "Poor quality {product}, packaging was also damaged.",
    "This {product} is a scam, doesn't match the pictures.",
    "Awful experience, the {product} arrived defective.",
    "Would not recommend this {product}, customer support was unhelpful.",
    "The {product} is cheaply made and overpriced.",
]

PRODUCTS = {
    "Electronics": ["headphones", "bluetooth speaker", "phone charger", "smartwatch", "webcam"],
    "Home & Kitchen": ["blender", "coffee maker", "air fryer", "vacuum cleaner", "cookware set"],
    "Books": ["novel", "cookbook", "biography", "textbook", "self-help book"],
    "Clothing": ["jacket", "pair of shoes", "t-shirt", "backpack", "winter coat"],
    "Toys": ["board game", "action figure", "puzzle", "remote control car", "building blocks set"],
    "Sports": ["yoga mat", "dumbbell set", "running shoes", "tennis racket", "water bottle"],
}


def generate_synthetic_dataset(n=2000):
    rows = []
    for i in range(n):
        category = random.choice(CATEGORIES)
        product = random.choice(PRODUCTS[category])
        is_positive = random.random() > 0.42
        template = random.choice(POSITIVE_TEMPLATES if is_positive else NEGATIVE_TEMPLATES)
        text = template.format(product=product)
        rows.append({
            "review_text": text,
            "category": category,
            "label": 1 if is_positive else 0,  # 1 = positive, 0 = negative
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 1b. REAL KAGGLE DATA LOADER (FastText format: __label__1 = neg, __label__2 = pos)
# ----------------------------------------------------------------------
def _parse_fasttext_line(line: str):
    line = line.strip()
    if not line.startswith("__label__"):
        return None
    label_str, _, text = line.partition(" ")
    label = 1 if label_str == "__label__2" else 0
    return label, text


def load_kaggle_bz2(path: str, max_rows=None) -> pd.DataFrame:
    rows = []
    with bz2.open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if max_rows and i >= max_rows:
                break
            parsed = _parse_fasttext_line(line)
            if parsed:
                label, text = parsed
                rows.append({"review_text": text, "label": label, "category": "Unknown"})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 2. TEXT CLEANING
# ----------------------------------------------------------------------
def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s.,!?']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ----------------------------------------------------------------------
# 3. BUILD THE PROCESSED DATASET
# ----------------------------------------------------------------------
def build_dataset():
    if os.path.exists(RAW_TRAIN_FILE) and os.path.exists(RAW_TEST_FILE):
        print("Kaggle raw files found -> loading the REAL amazonreviews dataset ...")
        train_df = load_kaggle_bz2(RAW_TRAIN_FILE, max_rows=MAX_TRAIN_SAMPLES)
        test_df = load_kaggle_bz2(RAW_TEST_FILE, max_rows=MAX_TEST_SAMPLES)
    else:
        print("Kaggle raw files not found in data/ folder.")
        print(f"  Expected: {RAW_TRAIN_FILE}")
        print(f"  Expected: {RAW_TEST_FILE}")
        print("Generating a synthetic sample dataset instead so you can test the full project now.\n"
              "(To use the real dataset: download it from "
              "https://www.kaggle.com/datasets/bittlingmayer/amazonreviews , unzip, and place "
              "train.ft.txt.bz2 / test.ft.txt.bz2 in the data/ folder, then re-run this script.)\n")
        full_df = generate_synthetic_dataset(2000)
        train_df, test_df = train_test_split(
            full_df, test_size=0.2, random_state=RANDOM_SEED, stratify=full_df["label"]
        )

    train_df["review_text"] = train_df["review_text"].apply(clean_text)
    test_df["review_text"] = test_df["review_text"].apply(clean_text)

    for df in (train_df, test_df):
        df.dropna(subset=["review_text"], inplace=True)
        df.drop_duplicates(subset=["review_text"], inplace=True)
        df.query("review_text.str.len() > 3", engine="python", inplace=True)

    train_df.to_csv(PROCESSED_TRAIN_CSV, index=False)
    test_df.to_csv(PROCESSED_TEST_CSV, index=False)

    print(f"Saved: {PROCESSED_TRAIN_CSV}  ({len(train_df)} rows)")
    print(f"Saved: {PROCESSED_TEST_CSV}  ({len(test_df)} rows)")
    print("\nLabel balance (train):")
    print(train_df["label"].value_counts(normalize=True).rename({0: "negative", 1: "positive"}))

    return train_df, test_df


# ----------------------------------------------------------------------
# 4. BASELINE MODEL (TF-IDF + Logistic Regression)
#    Gives us a quick accuracy number to compare DistilBERT against later.
# ----------------------------------------------------------------------
def train_baseline(train_df, test_df):
    print("\nTraining baseline model: TF-IDF + Logistic Regression ...")
    vectorizer = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_df["review_text"])
    X_test = vectorizer.transform(test_df["review_text"])

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, train_df["label"])

    preds = clf.predict(X_test)
    acc = accuracy_score(test_df["label"], preds)

    print(f"\nBaseline (TF-IDF + LogisticRegression) accuracy: {acc:.4f}")
    print(classification_report(test_df["label"], preds, target_names=["negative", "positive"]))
    print("This is the number DistilBERT (step 2) should beat.")
    return acc


if __name__ == "__main__":
    train_df, test_df = build_dataset()
    train_baseline(train_df, test_df)