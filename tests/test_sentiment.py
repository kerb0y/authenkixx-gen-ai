"""Sentiment endpoint tests (side quest S4).

Trained on real SmSA data (11,000 Indonesian reviews/comments,
positif/negatif/netral). See data/smsa/README.md for the source.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient

from app.main import app


def test_sentiment_positive():
    client = TestClient(app)
    r = client.post(
        "/sentiment",
        json={"text": "Sepatunya nyaman banget dan bahannya bagus"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["sentiment"] == "positif"
    assert 0.0 <= body["confidence"] <= 1.0


def test_sentiment_negative():
    client = TestClient(app)
    r = client.post(
        "/sentiment",
        json={"text": "Sepatu rusak setelah seminggu, sangat kecewa"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["sentiment"] == "negatif"
    assert 0.0 <= body["confidence"] <= 1.0


def test_sentiment_neutral():
    client = TestClient(app)
    r = client.post(
        "/sentiment",
        json={"text": "Harga sepatu ini tiga juta rupiah"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["sentiment"] == "netral"
    assert 0.0 <= body["confidence"] <= 1.0


def test_sentiment_empty_input_is_422():
    client = TestClient(app)
    r = client.post("/sentiment", json={"text": "   "})
    assert r.status_code == 422
