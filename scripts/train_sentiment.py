"""Train + evaluate the sentiment classifier on real SmSA data (S4).

Split: the OFFICIAL IndoNLU split. Train on
data/smsa/train_preprocess.tsv (11,000 rows), evaluate on
data/smsa/valid_preprocess.tsv (1,260 rows). No re-splitting, so
there is no leakage from the evaluation set into training.
Metrics: accuracy, macro F1, and per-class F1 on the valid set.
C is compared on the valid set (0.1 / 1.0 / 10.0) and the serving
model in app/sentiment.py uses the best C; all three scores are
reported in outputs/sentiment_model.json so the choice is visible.
Output: outputs/sentiment_model.json (metrics, split, and example
predictions). Run from the repo root:
  .venv/bin/python scripts/train_sentiment.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from app.sentiment import build_sentiment_model, load_review_data, predict_sentiment

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VALID = os.path.join(BASE, "data", "smsa", "valid_preprocess.tsv")
OUT = os.path.join(BASE, "outputs", "sentiment_model.json")

EXAMPLES = [
    "Sepatunya nyaman banget dan bahannya bagus",
    "Sepatu rusak setelah seminggu, sangat kecewa",
    "Ringan dan adem, cocok buat olahraga",
    "Sol keras dan licin, kaki jadi pegal",
    "Harga sepatu ini tiga juta rupiah",
]


def _train(texts, labels, c_value):
    model = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000, class_weight="balanced", C=c_value
                ),
            ),
        ]
    )
    model.fit(texts, labels)
    return model


def main():
    texts, labels = load_review_data()
    val_texts, val_labels = load_review_data(VALID)
    comparison = {}
    for c_value in [0.1, 1.0, 10.0]:
        model = _train(texts, labels, c_value)
        y_pred = model.predict(val_texts)
        comparison[str(c_value)] = {
            "accuracy": round(float(accuracy_score(val_labels, y_pred)), 4),
            "macro_f1": round(
                float(f1_score(val_labels, y_pred, average="macro")), 4
            ),
        }
    best_c = max(comparison, key=lambda k: comparison[k]["macro_f1"])
    best = _train(texts, labels, float(best_c))
    y_pred = best.predict(val_texts)
    per_class = f1_score(val_labels, y_pred, average=None, labels=["positif", "negatif", "netral"])
    serving = build_sentiment_model()
    result = {
        "data_label": "real (SmSA, IndoNLU)",
        "source": "SmSA, IndoNLU benchmark (Wilie et al., 2020); data collected by Prosa.ai (Purwarianti & Crisdayanti, 2019); Apache License 2.0; see data/smsa/README.md",
        "task": "sentiment classification of Indonesian reviews (positif/negatif/netral)",
        "dataset": "train 11,000 rows (positif 6,416 / negatif 3,436 / netral 1,148); valid 1,260 rows (positif 735 / negatif 394 / netral 131)",
        "split": "official IndoNLU split: train on train_preprocess.tsv, evaluate on valid_preprocess.tsv (test file not used)",
        "class_balance": "NOT balanced: netral is only about 10% of train; handled with class_weight=balanced",
        "model": "TF-IDF + LogisticRegression (class_weight=balanced)",
        "c_comparison_on_valid": comparison,
        "best_c": float(best_c),
        "accuracy": comparison[best_c]["accuracy"],
        "macro_f1": comparison[best_c]["macro_f1"],
        "per_class_f1": {
            "positif": round(float(per_class[0]), 4),
            "negatif": round(float(per_class[1]), 4),
            "netral": round(float(per_class[2]), 4),
        },
        "examples": [
            {
                "text": ex,
                "sentiment": predict_sentiment(serving, ex)[0],
                "confidence": round(predict_sentiment(serving, ex)[1], 4),
            }
            for ex in EXAMPLES
        ],
        "limitation": (
            "Real human-labelled data, but general-domain reviews and "
            "comments (restaurants, places, services, other topics), NOT "
            "shoe reviews. The model learns general Indonesian sentiment, "
            "not shop-specific language. Retrain on owner-decided real "
            "shoe reviews before treating it as a shop model."
        ),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
