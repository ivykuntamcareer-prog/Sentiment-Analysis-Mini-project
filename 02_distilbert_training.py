"""
02_distilbert_training.py
----------------------------
STEP 2 of the project.

What this file does:
  1. Loads data/train_processed.csv and data/test_processed.csv
     (created by 01_data_loading_and_baseline.py -- run that file first!)
  2. Tokenizes the reviews with the DistilBERT tokenizer.
  3. Fine-tunes `distilbert-base-uncased` for binary sentiment classification
     (0 = negative, 1 = positive).
  4. Evaluates on the test set (accuracy, precision, recall, F1) and prints
     them next to the baseline number from step 1 for comparison.
  5. Saves the fine-tuned model to ./model/distilbert-sentiment

Run:
    python 02_distilbert_training.py

Note: the first run downloads the ~260MB distilbert-base-uncased weights
from HuggingFace, so you need an internet connection the first time.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

PROCESSED_TRAIN_CSV = os.path.join(DATA_DIR, "train_processed.csv")
PROCESSED_TEST_CSV = os.path.join(DATA_DIR, "test_processed.csv")
FINE_TUNED_MODEL_PATH = os.path.join(MODEL_DIR, "distilbert-sentiment")

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
NUM_LABELS = 2

BATCH_SIZE = 16
EVAL_BATCH_SIZE = 32
LEARNING_RATE = 2e-5
NUM_EPOCHS = 2
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 100
RANDOM_SEED = 42


# ----------------------------------------------------------------------
# PYTORCH DATASET (tokenizes text on the fly)
# ----------------------------------------------------------------------
class ReviewDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: val.squeeze(0) for key, val in encoding.items()}
        item["labels"] = torch.tensor(label, dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
def main():
    torch.manual_seed(RANDOM_SEED)

    if not (os.path.exists(PROCESSED_TRAIN_CSV) and os.path.exists(PROCESSED_TEST_CSV)):
        raise FileNotFoundError(
            "Processed CSVs not found. Run `python 01_data_loading_and_baseline.py` first."
        )

    train_df = pd.read_csv(PROCESSED_TRAIN_CSV)
    test_df = pd.read_csv(PROCESSED_TEST_CSV)
    print(f"Train rows: {len(train_df)} | Test rows: {len(test_df)}")

    print(f"Loading tokenizer & base model: {MODEL_NAME}")
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)

    train_dataset = ReviewDataset(train_df["review_text"], train_df["label"], tokenizer, MAX_LENGTH)
    eval_dataset = ReviewDataset(test_df["review_text"], test_df["label"], tokenizer, MAX_LENGTH)

    training_args = TrainingArguments(
        output_dir=os.path.join(MODEL_DIR, "checkpoints"),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP_STEPS,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_dir=os.path.join(MODEL_DIR, "logs"),
        logging_steps=50,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )

    print("\nStarting DistilBERT fine-tuning ...")
    trainer.train()

    print("\nEvaluating on test set ...")
    metrics = trainer.evaluate()
    print(metrics)

    print(f"\nSaving fine-tuned model to {FINE_TUNED_MODEL_PATH}")
    trainer.save_model(FINE_TUNED_MODEL_PATH)
    tokenizer.save_pretrained(FINE_TUNED_MODEL_PATH)

    with open(os.path.join(MODEL_DIR, "metrics.txt"), "w") as f:
        f.write(str(metrics))

    print("\nDone. Compare this accuracy/F1 to the baseline printed in step 1.")


if __name__ == "__main__":
    main()