"""FastAPI serving for the prototype Gen AI service.

Run: uvicorn app.main:app --reload --port 8000
Docs: http://127.0.0.1:8000/docs (Swagger / OpenAPI, auto-generated)
All data is dummy. No real UMKM data, no customer data, no passwords.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.classifier import build_classifier, classify
from app.generative import (
    GenerativeServiceError,
    NotConfiguredError,
    call_generative,
    generative_configured,
)
from app.prompts import (
    INTENT_ROUTES,
    MANUAL_ORDER_REPLY,
    OUT_OF_CONTEXT_REPLY,
    OWNER_ROUTE_REPLY,
    build_prompt,
)
from app.rag import PrototypeRetriever
from app.preprocessing import preprocess
from app.refusal import RefusalChecker
from app.sentiment import build_sentiment_model, predict_sentiment

# Out-of-context rule (tuned on dummy data, documented in README):
# 1) Explicit out-of-scope topic guardrail (prototype keyword list, not
#    a production out-of-distribution detector).
# 2) Fallback: refuse when the question barely matches any dummy
#    document AND the classifier is not confident. Thresholds are
#    prototype values, not production guarantees.
OUT_OF_SCOPE_KEYWORDS = {
    "presiden", "politik", "cuaca", "sepak", "bola", "rendang", "masak",
    "resep", "dongeng", "cpns", "skripsi", "tesis", "relativitas",
    "einstein", "saham", "crypto", "blockchain", "investasi", "film",
    "musik", "lagu", "game", "anime", "selebriti", "gosip",
}
RAG_SIMILARITY_THRESHOLD = 0.10
CLASSIFIER_CONFIDENCE_THRESHOLD = 0.35

# Deterministic catalogue route for low-stock list questions. The
# classifier already labels the guide question cek_stok_harga, but the
# product-reference refusal layer rejects it because a generic word
# such as "produk" is not a product-name anchor. A narrow phrase route
# fixes that without weakening refusal for unrelated topics: the
# question must ask for a list, use a low-stock phrase, and name the
# shop catalogue subject (produk, sepatu, katalog, or stoknya).
_LOW_STOCK_PHRASE = re.compile(
    r"\b(?:menipis|stok(?:nya)? rendah|hampir habis|tinggal sedikit|"
    r"sisa sedikit|perlu restock|restock)\b"
)
_LOW_STOCK_SUBJECT = re.compile(
    r"\b(?:produk|sepatu|katalog|stoknya)\b|\bstok apa saja\b"
)
_LIST_MARKER = re.compile(
    r"\b(?:apa saja|mana saja|daftar|list|semua|yang)\b"
)


def is_low_stock_list_question(message: str) -> bool:
    # Match on the raw wording, not preprocessed text: preprocessing
    # removes list markers such as "apa" and "saja" as stopwords.
    normalized = re.sub(r"[^a-z0-9\s]", " ", message.lower())
    normalized = " ".join(normalized.split())
    return bool(
        _LOW_STOCK_PHRASE.search(normalized)
        and _LOW_STOCK_SUBJECT.search(normalized)
        and _LIST_MARKER.search(normalized)
    )

app = FastAPI(
    title="Authenkixx Prototype Gen AI Service",
    description=(
        "Prototype only. Intent classification + prototype TF-IDF retrieval "
        "over dummy FAQ/product documents. No real UMKM data, no automatic "
        "platform sync, no orders/payments/shipping/customer data."
    ),
    version="0.1.0-prototype",
)

_MODEL = build_classifier()
_RETRIEVER = PrototypeRetriever()
_REFUSAL = RefusalChecker(_MODEL, _RETRIEVER)
_SENTIMENT = build_sentiment_model()


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=500)


class ChatResponse(BaseModel):
    intent: str | None
    intent_confidence: float | None
    route: str
    answer: str
    retrieved_docs: list[str]
    rag_best_score: float
    generative_ai: str
    # Phase 1 transparency: which refusal layer fired, if any.
    # None for answered questions; "keyword", "product_reference",
    # "domain_coverage", or "low_evidence_fallback" for refusals.
    refusal_layer: str | None = None


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "gen-ai-prototype",
        "generative_ai_configured": generative_configured(),
        "note": "Prototype only, dummy data only.",
    }


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)


class SentimentResponse(BaseModel):
    sentiment: str
    confidence: float
    note: str = "Trained on SmSA (11,000 real reviews, positif/negatif/netral)."


@app.post("/sentiment", response_model=SentimentResponse)
def sentiment(payload: SentimentRequest):
    """Side quest S4: label one dummy review as positif/negatif."""
    try:
        label, confidence = predict_sentiment(_SENTIMENT, payload.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return SentimentResponse(
        sentiment=label, confidence=round(confidence, 4)
    )


@app.post("/classify", response_model=ChatResponse)
def classify_only(payload: ChatRequest):
    return _answer(payload.message, generative=False)


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    return _answer(payload.message, generative=True)


def _answer(message: str, generative: bool) -> ChatResponse:
    try:
        cleaned = preprocess(message)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Layer 1: explicit out-of-scope topic guardrail, checked first.
    if set(cleaned.split()) & OUT_OF_SCOPE_KEYWORDS:
        return ChatResponse(
            intent=None,
            intent_confidence=None,
            route="refused_out_of_context",
            answer=OUT_OF_CONTEXT_REPLY,
            retrieved_docs=[],
            rag_best_score=0.0,
            generative_ai="not_used_refused",
            refusal_layer="keyword",
        )

    intent, confidence = classify(_MODEL, message)
    # Category/list questions ("sepatu lari apa saja") need several
    # product documents as context, not just the single best match,
    # so tanya_produk retrieves a wider set. Product documents carry
    # Indonesian category phrases (see app/rag.py), which rank them
    # above FAQ documents for these queries.
    top_k = 5 if intent == "tanya_produk" else 2
    retrieved = _RETRIEVER.retrieve(message, top_k=top_k)
    best_score = retrieved[0][1] if retrieved else 0.0
    docs = [doc for doc, _ in retrieved if _ >= 0.05]

    # Low-stock list questions are answered deterministically from the
    # structured catalogue. This runs after the explicit out-of-scope
    # keyword guardrail and before the product-reference refusal layer,
    # which would otherwise reject a generic catalogue question for
    # naming no individual product. The generative model is bypassed so
    # the count, names, stock, and prices stay exact.
    if is_low_stock_list_question(message):
        answer, low_stock_docs = _RETRIEVER.low_stock_answer()
        return ChatResponse(
            intent=intent,
            intent_confidence=round(confidence, 4),
            route="rag",
            answer=answer,
            retrieved_docs=low_stock_docs,
            rag_best_score=round(best_score, 4),
            generative_ai="not_used_rag_answer",
        )

    # Phase 1 data-driven layers (see app/refusal.py): product
    # reference, domain coverage, and the v1 low-evidence fallback.
    # The v1 thresholds below are kept as the fallback constants;
    # the data-driven layers use their own thresholds in refusal.py.
    layer, _metrics = _REFUSAL.check(message, intent, confidence, best_score)
    if layer is not None:
        return ChatResponse(
            intent=None,
            intent_confidence=round(confidence, 4),
            route="refused_out_of_context",
            answer=OUT_OF_CONTEXT_REPLY,
            retrieved_docs=[],
            rag_best_score=round(best_score, 4),
            generative_ai="not_used_refused",
            refusal_layer=layer,
        )

    # Legacy v1 fallback, retained for completeness (the checker
    # above already covers it, but this keeps the original guard
    # visible if the checker is ever bypassed).
    if best_score < RAG_SIMILARITY_THRESHOLD and confidence < CLASSIFIER_CONFIDENCE_THRESHOLD:
        return ChatResponse(
            intent=None,
            intent_confidence=round(confidence, 4),
            route="refused_out_of_context",
            answer=OUT_OF_CONTEXT_REPLY,
            retrieved_docs=[],
            rag_best_score=round(best_score, 4),
            generative_ai="not_used_refused",
            refusal_layer="low_evidence_fallback",
        )

    route = INTENT_ROUTES.get(intent, "rag")
    if route == "owner":
        answer, gen_status = OWNER_ROUTE_REPLY, "not_used_routed_to_owner"
    elif route == "manual_order":
        answer, gen_status = MANUAL_ORDER_REPLY, "not_used_manual_order"
    else:
        answer = (
            docs[0]
            if docs
            else "Data contoh yang relevan tidak ditemukan. "
            "Silakan tanyakan soal produk contoh, stok contoh, atau harga contoh."
        )
        gen_status = "not_used_rag_answer"
        if generative:
            try:
                gen_answer = call_generative(build_prompt(message, docs))
                answer, gen_status = gen_answer, "used"
            except NotConfiguredError:
                gen_status = "disabled_no_api_key"
            except GenerativeServiceError:
                gen_status = "failed_fell_back_to_rag"

    return ChatResponse(
        intent=intent,
        intent_confidence=round(confidence, 4),
        route=route,
        answer=answer,
        retrieved_docs=docs,
        rag_best_score=round(best_score, 4),
        generative_ai=gen_status,
    )
