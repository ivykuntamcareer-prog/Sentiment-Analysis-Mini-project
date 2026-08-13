# 💬 Sentiment Analysis using DistilBERT

A Deep Learning based Natural Language Processing (NLP) project that analyzes customer reviews and classifies them into Positive and Negative sentiments using DistilBERT.

## 📌 Project Overview

Sentiment Analysis is an NLP technique used to identify the emotional tone of textual data.

In this project, customer reviews are processed using Natural Language Processing techniques and classified into positive or negative sentiment.

The main Deep Learning model used in this project is **DistilBERT**, a lightweight and efficient Transformer-based model.

The project also includes a traditional **TF-IDF + Logistic Regression** baseline for comparison.

## 🎯 Objectives

- Analyze customer reviews automatically.
- Classify reviews into Positive and Negative sentiments.
- Use DistilBERT for Deep Learning based sentiment classification.
- Compare DistilBERT with a traditional ML baseline.
- Calculate model performance metrics.
- Analyze sentiment across product categories.
- Identify positive and negative keywords.
- Generate business insights and recommendations.

## 🧠 Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- DistilBERT
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## 🤖 Models Used

### 1. TF-IDF + Logistic Regression

TF-IDF converts textual reviews into numerical feature vectors.

Logistic Regression is then used as a baseline classifier.

### 2. DistilBERT

The main Deep Learning model is:

`distilbert-base-uncased`

DistilBERT is a smaller and faster version of BERT while maintaining strong contextual language understanding.

It is fine-tuned for binary sentiment classification.

## 📊 Sentiment Classes

The project performs binary sentiment classification:

| Label | Sentiment |
|------|-----------|
| 0 | Negative |
| 1 | Positive |

## 📂 Dataset

The project uses the Amazon Reviews dataset.

Dataset:

https://www.kaggle.com/datasets/bittlingmayer/amazonreviews

The dataset contains customer reviews that can be used for sentiment classification.

## 🔄 Project Workflow

```text
Customer Reviews
       ↓
Data Loading
       ↓
Text Preprocessing
       ↓
Train/Test Split
       ↓
TF-IDF + Logistic Regression
       ↓
DistilBERT Tokenization
       ↓
DistilBERT Fine-Tuning
       ↓
Sentiment Prediction
       ↓
Performance Evaluation
       ↓
Business Intelligence Analysis
