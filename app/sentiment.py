"""Sentiment classifier on real SmSA data (side quest S4).

Labels (3): positif, negatif, netral. Model: TF-IDF +
LogisticRegression, same pattern as the intent classifier in
app/classifier.py. Trained at startup on the SmSA train file
(data/smsa/train_preprocess.tsv, 11,000 human-labelled Indonesian
reviews/comments from IndoNLU; see data/smsa/README.md for source,
licence, and counts). It only labels a review text; it never
processes an order, a payment, a shipment, or customer data.

Class balance (checked 3 Dec 2026): the SmSA train set is NOT
balanced (positif 6,416 / negatif 3,436 / netral 1,148, so netral
is only about 10%). That is why this model keeps
class_weight="balanced" even though the dummy intent set did not
need it. See README for the numbers.
"""
import csv
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .preprocessing import preprocess

_DATA = os.path.join(
    os.path.dirname(__file__), "..", "data", "smsa", "train_preprocess.tsv"
)
_LABELS = {"positive": "positif", "negative": "negatif", "neutral": "netral"}


def load_review_data(path: str = _DATA):
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) != 2:
                continue
            texts.append(preprocess(row[0]))
            labels.append(_LABELS[row[1]])
    return texts, labels


def build_sentiment_model() -> Pipeline:
    texts, labels = load_review_data()
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000, class_weight="balanced", C=1.0
                ),
            ),
        ]
    )
    model.fit(texts, labels)
    return model


def predict_sentiment(model: Pipeline, text: str):
    """Return (sentiment, confidence). Confidence is the max class proba."""
    cleaned = preprocess(text)
    proba = model.predict_proba([cleaned])[0]
    idx = int(proba.argmax())
    return str(model.classes_[idx]), float(proba[idx])
