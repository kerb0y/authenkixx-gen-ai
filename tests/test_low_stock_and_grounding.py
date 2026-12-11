"""Regression tests for low-stock routing and prompt grounding.

The low-stock list is answered deterministically from the structured
dummy catalogue. The running-shoe question is used to prove that the
generative prompt forbids invented product names and requires a
no-match reply when the retrieved context has no matching product.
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
from app.prompts import NO_MATCHING_CONTEXT_REPLY, build_prompt

client = TestClient(app)
CATALOGUE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "dummy_products.csv",
)


def _catalogue_rows():
    with open(CATALOGUE_PATH, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_low_stock_question_lists_all_19_catalogue_products():
    r = client.post(
        "/chat", json={"message": "Produk apa saja yang stoknya menipis?"}
    )
    assert r.status_code == 200
    body = r.json()
    low_rows = [
        row for row in _catalogue_rows() if int(row["stock_dummy"]) <= 5
    ]

    assert len(low_rows) == 19
    assert body["intent"] == "cek_stok_harga"
    assert body["route"] == "rag"
    assert body["generative_ai"] == "not_used_rag_answer"
    assert body["refusal_layer"] is None
    assert "Data contoh: ada 19 produk" in body["answer"]
    assert body["answer"].count("\n- ") == 19
    assert len(body["retrieved_docs"]) == 19
    for row in low_rows:
        assert row["product_name_dummy"] in body["answer"]
        assert row["product_code"] in body["answer"]
        assert f"stok contoh {row['stock_dummy']}" in body["answer"]


@pytest.mark.parametrize(
    "message",
    [
        "Sepatu apa saja yang stoknya hampir habis?",
        "Produk mana saja yang stoknya rendah?",
        "Daftar produk dengan stok menipis apa saja?",
    ],
)
def test_low_stock_phrasing_variants_are_answered(message):
    r = client.post("/chat", json={"message": message})
    assert r.status_code == 200
    body = r.json()
    assert body["route"] == "rag"
    assert "ada 19 produk" in body["answer"]
    assert len(body["retrieved_docs"]) == 19


@pytest.mark.parametrize(
    "message",
    [
        "Berapa harga tiket pesawat ke Singapura?",
        "Siapa presiden Indonesia saat ini?",
        "Stok beras di rumah menipis, bagaimana cara mengatasinya?",
    ],
)
def test_out_of_context_questions_are_still_refused(message):
    r = client.post("/chat", json={"message": message})
    assert r.status_code == 200
    body = r.json()
    assert body["route"] == "refused_out_of_context"
    assert body["generative_ai"] == "not_used_refused"
    assert "ada 19 produk" not in body["answer"]


def test_existing_stock_price_question_still_answered(monkeypatch):
    monkeypatch.delenv("GENAI_API_KEY", raising=False)
    r = client.post("/chat", json={"message": "Berapa stok Nike Air Force 1?"})
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "cek_stok_harga"
    assert body["route"] == "rag"
    assert "Nike Air Force 1 '07 (Contoh)" in body["answer"]
    assert "stok contoh" in body["answer"]


def test_prompt_requires_exact_catalogue_names_and_no_match_reply():
    prompt = build_prompt(
        "Sepatu lari apa saja yang tersedia dan berapa harganya?",
        [
            "Bagaimana cara merawat sepatu? DOKUMEN CONTOH (DUMMY). "
            "Simpan di tempat kering."
        ],
    )
    assert "every product name you mention must appear verbatim" in prompt
    assert "never invent, rename, combine, or infer a product name" in prompt
    assert "hanya sebut nama produk yang tertulis persis sama" in prompt
    assert "Jangan mengarang nama produk" in prompt
    assert NO_MATCHING_CONTEXT_REPLY in prompt
    assert "jangan menyebut nama produk apa pun sebagai alternatif" in prompt


def test_running_shoe_question_uses_grounded_prompt(monkeypatch):
    captured = {}

    def fake_generative(prompt):
        captured["prompt"] = prompt
        return NO_MATCHING_CONTEXT_REPLY

    monkeypatch.setattr(main, "call_generative", fake_generative)
    r = client.post(
        "/chat",
        json={
            "message": "Sepatu lari apa saja yang tersedia dan berapa harganya?"
        },
    )
    assert r.status_code == 200
    body = r.json()
    catalogue_names = {
        row["product_name_dummy"] for row in _catalogue_rows()
    }
    mentioned_catalogue_names = {
        name for name in catalogue_names if name in body["answer"]
    }

    assert body["route"] == "rag"
    assert body["generative_ai"] == "used"
    assert "RunPro X-White" not in body["answer"]
    assert mentioned_catalogue_names <= catalogue_names
    assert "every product name you mention must appear verbatim" in captured["prompt"]
    assert NO_MATCHING_CONTEXT_REPLY in captured["prompt"]


def test_running_shoe_question_without_key_invents_no_product(monkeypatch):
    monkeypatch.delenv("GENAI_API_KEY", raising=False)
    r = client.post(
        "/chat",
        json={
            "message": "Sepatu lari apa saja yang tersedia dan berapa harganya?"
        },
    )
    assert r.status_code == 200
    body = r.json()
    catalogue_names = {
        row["product_name_dummy"] for row in _catalogue_rows()
    }
    mentioned_catalogue_names = {
        name for name in catalogue_names if name in body["answer"]
    }

    assert "RunPro X-White" not in body["answer"]
    assert mentioned_catalogue_names <= catalogue_names
