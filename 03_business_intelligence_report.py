"""
03_business_intelligence_report.py
-------------------------------------
STEP 3 of the project.

What this file does:
  1. Loads the fine-tuned DistilBERT model from ./model/distilbert-sentiment
     (created by 02_distilbert_training.py -- run that file first!)
     If it's not found yet, falls back to the base distilbert-base-uncased
     model so you can still test this script.
  2. Runs sentiment prediction on every review in data/test_processed.csv.
  3. Builds a Business Intelligence report:
       - overall positive vs negative ratio
       - sentiment breakdown by product category
       - top keywords driving negative reviews (what customers complain about)
       - top keywords driving positive reviews (what customers praise)
       - automatic alerts when negative ratio crosses a threshold
       - plain-English recommended actions
  4. Saves:
       reports/bi_report.json              <- full structured report
       reports/scored_reviews.csv          <- every review + predicted sentiment
       reports/sentiment_chart.png         <- visual summary chart

Run:
    python 03_business_intelligence_report.py
"""

import os
import re
import json
from collections import Counter

import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "model")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

PROCESSED_TEST_CSV = os.path.join(DATA_DIR, "test_processed.csv")
FINE_TUNED_MODEL_PATH = os.path.join(MODEL_DIR, "distilbert-sentiment")
BASE_MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 128
NUM_LABELS = 2
TOP_N_KEYWORDS = 20
NEGATIVE_ALERT_THRESHOLD = 0.35   # raise an alert if negative ratio >= this

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

STOPWORDS = set("""
a an the this that these those is are was were be been being have has had do does did
will would shall should may might must can could i you he she it we they my your his her
its our their of to in on at for with without and or but if not no so very just really
product item order arrived received bought purchase purchased
""".split())


# ----------------------------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------------------------
def load_model():
    if os.path.exists(FINE_TUNED_MODEL_PATH):
        model_path = FINE_TUNED_MODEL_PATH
        print(f"Loading fine-tuned model from {model_path}")
    else:
        model_path = BASE_MODEL_NAME
        print(f"No fine-tuned model found at {FINE_TUNED_MODEL_PATH}.")
        print(f"Falling back to base '{BASE_MODEL_NAME}' "
              f"(run 02_distilbert_training.py first for real accuracy).")

    tokenizer = DistilBertTokenizerFast.from_pretrained(model_path)
    model = DistilBertForSequenceClassification.from_pretrained(model_path, num_labels=NUM_LABELS)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


def predict_sentiment(text, tokenizer, model):
    inputs = tokenizer(
        str(text), truncation=True, padding=True, max_length=MAX_LENGTH, return_tensors="pt"
    ).to(DEVICE)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
    pred_idx = int(probs.argmax())
    label = "positive" if pred_idx == 1 else "negative"
    return label, float(probs[pred_idx])


# ----------------------------------------------------------------------
# KEYWORD EXTRACTION
# ----------------------------------------------------------------------
def extract_keywords(texts, top_n=20):
    words = []
    for t in texts:
        tokens = re.findall(r"[a-zA-Z']+", str(t).lower())
        words.extend([w for w in tokens if w not in STOPWORDS and len(w) > 2])
    return Counter(words).most_common(top_n)


# ----------------------------------------------------------------------
# BUSINESS RECOMMENDATIONS (plain-English, generated from the report)
# ----------------------------------------------------------------------
def generate_recommendations(report):
    recs = []
    neg_ratio = report["overall_sentiment"]["negative_ratio"]

    if neg_ratio >= NEGATIVE_ALERT_THRESHOLD:
        recs.append(f"Overall negative sentiment is high ({neg_ratio:.1%}) - "
                     f"prioritize a root-cause review of recent products/listings.")
    else:
        recs.append(f"Overall sentiment is healthy ({1 - neg_ratio:.1%} positive).")

    worst_cat, worst_val = None, -1
    for cat, dist in report["sentiment_by_category"].items():
        val = dist.get("negative", 0)
        if val > worst_val:
            worst_cat, worst_val = cat, val
    if worst_cat and worst_val > 0:
        recs.append(f"'{worst_cat}' has the highest negative rate ({worst_val:.1%}) - "
                     f"consider a quality audit for this category.")

    top_neg_kw = [w for w, _ in report["top_negative_keywords"][:5]]
    if top_neg_kw:
        recs.append("Most frequent complaint keywords: " + ", ".join(top_neg_kw) +
                     ". Strong candidates for QA / support-team focus.")

    top_pos_kw = [w for w, _ in report["top_positive_keywords"][:5]]
    if top_pos_kw:
        recs.append("Customers most often praise: " + ", ".join(top_pos_kw) +
                     ". Consider highlighting these in marketing copy.")

    return recs


# ----------------------------------------------------------------------
# CHART
# ----------------------------------------------------------------------
def plot_report(report):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sizes = [report["overall_sentiment"]["positive"], report["overall_sentiment"]["negative"]]
    axes[0].pie(sizes, labels=["Positive", "Negative"], autopct="%1.1f%%",
                colors=["#4CAF50", "#E53935"])
    axes[0].set_title("Overall Sentiment")

    cats = list(report["sentiment_by_category"].keys())
    neg_vals = [report["sentiment_by_category"][c].get("negative", 0) for c in cats]
    axes[1].barh(cats, neg_vals, color="#E53935")
    axes[1].set_xlabel("Negative Review Ratio")
    axes[1].set_title("Negative Sentiment by Category")

    plt.tight_layout()
    out_path = os.path.join(REPORTS_DIR, "sentiment_chart.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Chart saved: {out_path}")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    if not os.path.exists(PROCESSED_TEST_CSV):
        raise FileNotFoundError(
            "Processed test CSV not found. Run 01_data_loading_and_baseline.py first."
        )

    df = pd.read_csv(PROCESSED_TEST_CSV)
    if "category" not in df.columns:
        df["category"] = "Unknown"

    tokenizer, model = load_model()

    print(f"Running sentiment inference on {len(df)} reviews ...")
    labels, confidences = [], []
    for text in df["review_text"]:
        label, conf = predict_sentiment(text, tokenizer, model)
        labels.append(label)
        confidences.append(conf)
    df["predicted_label"] = labels
    df["confidence"] = confidences

    total = len(df)
    pos = int((df["predicted_label"] == "positive").sum())
    neg = int((df["predicted_label"] == "negative").sum())
    neg_ratio = neg / total if total else 0.0

    by_category = (
        df.groupby("category")["predicted_label"]
        .value_counts(normalize=True)
        .unstack(fill_value=0)
        .round(3)
        .to_dict(orient="index")
    )

    negative_texts = df.loc[df["predicted_label"] == "negative", "review_text"]
    positive_texts = df.loc[df["predicted_label"] == "positive", "review_text"]
    top_negative_keywords = extract_keywords(negative_texts, TOP_N_KEYWORDS)
    top_positive_keywords = extract_keywords(positive_texts, TOP_N_KEYWORDS)

    alerts = []
    if neg_ratio >= NEGATIVE_ALERT_THRESHOLD:
        alerts.append(f"ALERT: Negative review ratio ({neg_ratio:.1%}) exceeds threshold "
                       f"({NEGATIVE_ALERT_THRESHOLD:.0%}).")
    for cat, dist in by_category.items():
        cat_neg = dist.get("negative", 0)
        if cat_neg >= NEGATIVE_ALERT_THRESHOLD:
            alerts.append(f"ALERT: Category '{cat}' has {cat_neg:.1%} negative reviews.")

    report = {
        "total_reviews": total,
        "overall_sentiment": {
            "positive": pos,
            "negative": neg,
            "positive_ratio": round(pos / total, 3) if total else 0,
            "negative_ratio": round(neg_ratio, 3),
        },
        "sentiment_by_category": by_category,
        "top_negative_keywords": top_negative_keywords,
        "top_positive_keywords": top_positive_keywords,
        "alerts": alerts,
    }
    report["recommendations"] = generate_recommendations(report)

    json_path = os.path.join(REPORTS_DIR, "bi_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    csv_path = os.path.join(REPORTS_DIR, "scored_reviews.csv")
    df.to_csv(csv_path, index=False)

    plot_report(report)

    print(f"\nBI report saved: {json_path}")
    print(f"Scored reviews saved: {csv_path}")

    print("\n=== SUMMARY ===")
    print(f"Total reviews: {total} | Positive: {pos} ({pos/total:.1%}) | Negative: {neg} ({neg_ratio:.1%})")
    if alerts:
        print("\n".join(alerts))
    print("\nRecommendations:")
    for r in report["recommendations"]:
        print(" -", r)


if __name__ == "__main__":
    main()