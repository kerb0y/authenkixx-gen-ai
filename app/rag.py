"""Prototype RAG-style retrieval over dummy FAQ/product documents.

This is TF-IDF cosine retrieval over the labelled dummy CSV files in
data/. It is NOT a ChromaDB / FAISS / Pinecone / Weaviate vector
database and NOT a real proprietary integration. A production RAG with
an embedding model and a vector store is listed as tomorrow's work.
"""
import csv
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocessing import preprocess

_BASE = os.path.join(os.path.dirname(__file__), "..", "data")


def load_products():
    """Load the labelled dummy catalogue as structured rows."""
    with open(os.path.join(_BASE, "dummy_products.csv"), encoding="utf-8") as f:
        return list(csv.DictReader(f))


# Indonesian category phrases indexed with each product document. The
# category itself comes from the Data Science dummy catalogue
# (category_dummy column, joined by product_code); these phrases only
# translate it into the words a shopper would type. Without them a
# question such as "sepatu lari apa saja" matched no product document
# at all, because product names like Pegasus contain neither "sepatu"
# nor "lari", and an FAQ about shoe care outranked every product.
CATEGORY_PHRASES = {
    "Running": "sepatu lari Running",
    "Trail Running": "sepatu lari trail Trail Running",
    "Sneakers": "sepatu sneakers kasual",
    "Basketball": "sepatu basket Basketball",
    "Training": "sepatu training latihan gym",
    "Sandal dan Clogs": "sandal dan clogs slide",
}


def product_document(row):
    category = row.get("category_dummy", "")
    phrase = CATEGORY_PHRASES.get(category, category)
    return (
        f"{row['product_name_dummy']} kategori contoh {phrase} "
        f"harga contoh {row['price_dummy_idr']} "
        f"stok contoh {row['stock_dummy']} "
        f"ketersediaan {row['availability_dummy']} kanal "
        f"{row['channels_dummy']}"
    )


def load_documents(products=None):
    docs = []
    with open(os.path.join(_BASE, "dummy_faq.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            docs.append(f"{row['question']} {row['answer']}")
    for row in load_products() if products is None else products:
        docs.append(product_document(row))
    return docs


def _format_idr(value):
    return f"Rp{int(value):,}".replace(",", ".")


class PrototypeRetriever:
    def __init__(self):
        self.products = load_products()
        self.docs = load_documents(self.products)
        cleaned = [preprocess(d) for d in self.docs]
        self.vectorizer = TfidfVectorizer()
        self.matrix = self.vectorizer.fit_transform(cleaned)

    def low_stock_products(self, max_stock=5):
        """Return catalogue rows at or below the low-stock threshold."""
        rows = [
            row for row in self.products if int(row["stock_dummy"]) <= max_stock
        ]
        return sorted(
            rows,
            key=lambda row: (
                int(row["stock_dummy"]),
                row["product_name_dummy"],
                row["product_code"],
            ),
        )

    def low_stock_answer(self, max_stock=5):
        """Build an exact low-stock list directly from catalogue data.

        This deliberately bypasses the generative model: a count and a
        19-item list must not be shortened, reordered into invented
        products, or given prices that differ from the catalogue.
        """
        rows = self.low_stock_products(max_stock=max_stock)
        lines = [
            "Data contoh: ada "
            f"{len(rows)} produk dengan stok contoh {max_stock} atau kurang "
            "(termasuk yang stoknya habis):"
        ]
        for row in rows:
            lines.append(
                f"- {row['product_name_dummy']} ({row['product_code']}): "
                f"stok contoh {row['stock_dummy']}, "
                f"harga contoh {_format_idr(row['price_dummy_idr'])}"
            )
        return "\n".join(lines), [product_document(row) for row in rows]

    def retrieve(self, query: str, top_k: int = 2):
        """Return [(doc, score)] sorted by cosine similarity."""
        cleaned = preprocess(query)
        vec = self.vectorizer.transform([cleaned])
        scores = cosine_similarity(vec, self.matrix)[0]
        order = scores.argsort()[::-1][:top_k]
        return [(self.docs[int(i)], float(scores[int(i)])) for i in order]

    def best_score(self, query: str) -> float:
        results = self.retrieve(query, top_k=1)
        return results[0][1] if results else 0.0
