"""Regression tests for category retrieval in the RAG chat.

The catalogue CSV originally had no category column, so product
documents contained neither "sepatu" nor "lari" and a question such
as "Sepatu lari apa saja yang tersedia dan berapa harganya?"
retrieved an FAQ about shoe care instead of running-shoe products.
Product documents now carry the Data Science dummy category plus an
Indonesian category phrase, and tanya_produk retrieves five
documents so list questions get several real products as context.
All catalogue data is dummy and labelled contoh.
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from fastapi.testclient import TestClient

from app import main
from app.main import app
from app.rag import PrototypeRetriever

client = TestClient(app)
CATALOGUE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "dummy_products.csv",
)
RUNNING_QUESTION = "Sepatu lari apa saja yang tersedia dan berapa harganya?"


def _catalogue_rows():
    with open(CATALOGUE_PATH, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _names_in_categories(categories):
    return {
        row["product_name_dummy"]
        for row in _catalogue_rows()
        if row["category_dummy"] in categories
    }


def test_running_shoe_question_retrieves_running_products():
    retriever = PrototypeRetriever()
    results = retriever.retrieve(RUNNING_QUESTION, top_k=5)
    running_names = _names_in_categories({"Running", "Trail Running"})

    assert len(results) == 5
    for doc, score in results:
        assert score >= 0.05
        # Product documents only, never an FAQ document.
        assert "DOKUMEN CONTOH (DUMMY)" not in doc
        assert "kategori contoh sepatu lari" in doc
        assert any(name in doc for name in running_names)
        assert "harga contoh" in doc


@pytest.mark.parametrize(
    "question,categories,phrase",
    [
        (
            "Sepatu basket apa saja yang tersedia?",
            {"Basketball"},
            "kategori contoh sepatu basket",
        ),
        (
            "Sandal apa saja yang tersedia dan berapa harganya?",
            {"Sandal dan Clogs"},
            "kategori contoh sandal dan clogs",
        ),
    ],
)
def test_other_category_questions_retrieve_matching_products(
    question, categories, phrase
):
    retriever = PrototypeRetriever()
    results = retriever.retrieve(question, top_k=5)
    expected_names = _names_in_categories(categories)

    assert results
    for doc, _score in results:
        assert "DOKUMEN CONTOH (DUMMY)" not in doc
        assert phrase in doc
        assert any(name in doc for name in expected_names)


def test_running_shoe_chat_context_names_only_catalogue_products(monkeypatch):
    captured = {}

    def fake_generative(prompt):
        captured["prompt"] = prompt
        return "Data contoh sepatu lari tersedia di katalog contoh."

    monkeypatch.setattr(main, "call_generative", fake_generative)
    r = client.post("/chat", json={"message": RUNNING_QUESTION})
    assert r.status_code == 200
    body = r.json()
    running_names = _names_in_categories({"Running", "Trail Running"})

    assert body["intent"] == "tanya_produk"
    assert body["route"] == "rag"
    assert body["generative_ai"] == "used"
    assert len(body["retrieved_docs"]) == 5
    for doc in body["retrieved_docs"]:
        assert "DOKUMEN CONTOH (DUMMY)" not in doc
        assert any(name in doc for name in running_names)
        # The grounded prompt context carries the same real products.
        assert doc in captured["prompt"]
    assert "RunPro X-White" not in body["answer"]


def test_running_shoe_chat_without_key_answers_real_product(monkeypatch):
    monkeypatch.delenv("GENAI_API_KEY", raising=False)
    r = client.post("/chat", json={"message": RUNNING_QUESTION})
    assert r.status_code == 200
    body = r.json()
    running_names = _names_in_categories({"Running", "Trail Running"})

    assert body["route"] == "rag"
    assert any(name in body["answer"] for name in running_names)
    assert "harga contoh" in body["answer"]
    assert "tidak ditemukan" not in body["answer"]
    assert "RunPro X-White" not in body["answer"]
