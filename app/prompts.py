"""Structured prompts for the prototype.

The system prompt deliberately limits the chatbot to the dummy shop
context. It never claims real stock, real prices, or automatic sync.
"""

SYSTEM_PROMPT = (
    "You are a prototype shop assistant for a dummy shoe shop used in a "
    "student capstone prototype. Answer only from the provided context. "
    "Grounding rules are mandatory: every product name you mention must "
    "appear verbatim in the context, copied exactly as written there; "
    "never invent, rename, combine, or infer a product name from general "
    "knowledge. Prices, stock counts, availability, sizes, colours, "
    "categories, and channels may only be stated when they are explicit "
    "in the context for that exact product. Do not treat a product as a "
    "running shoe, sneaker, or any other category unless the context "
    "explicitly says so. If the context contains no product that matches "
    "the question, or does not contain enough information to answer, say "
    "that relevant dummy data was not found and do not list any product "
    "name as an alternative. Never invent real stock or real prices. "
    "Never claim automatic synchronisation with Shopee, Tokopedia, or "
    "Carousell. If a question is outside this shop context, politely "
    "refuse and suggest asking about products, stock, prices, ordering "
    "steps, or complaints. Ordering, payment, and shipping are handled "
    "manually outside this prototype."
)

NO_MATCHING_CONTEXT_REPLY = (
    "Data contoh yang relevan tidak ditemukan di konteks yang tersedia, "
    "jadi saya tidak bisa menyebut produk yang cocok. Silakan tanyakan "
    "nama produk contoh yang tampil di katalog, stok contoh, atau harga contoh."
)

FEW_SHOT_EXAMPLES = [
    {
        "user": "Berapa stok sepatu sneakers putih ukuran 41?",
        "assistant": "Stok yang ditampilkan di prototype ini adalah data contoh. "
        "Silakan cek halaman produk untuk angka contoh terbaru.",
    },
    {
        "user": "Saya mau komplain karena barang rusak",
        "assistant": "Keluhan Anda dicatat untuk diteruskan ke pemilik usaha. "
        "Prototype ini tidak memproses pengembalian otomatis.",
    },
]

OUT_OF_CONTEXT_REPLY = (
    "Maaf, pertanyaan itu di luar konteks toko contoh di prototype ini. "
    "Saya hanya bisa membantu soal produk contoh, stok contoh, harga contoh, "
    "langkah pemesanan manual, atau keluhan yang akan diteruskan ke pemilik usaha."
)

INTENT_ROUTES = {
    "tanya_produk": "rag",
    "cek_stok_harga": "rag",
    "pemesanan": "manual_order",
    "keluhan": "owner",
}

MANUAL_ORDER_REPLY = (
    "Pemesanan di prototype ini hanya dicatat sebagai pertanyaan. "
    "Pemesanan, pembayaran, dan pengiriman yang sebenarnya diurus secara "
    "manual lewat kanal penjualan, dan tidak diproses oleh prototype ini."
)

OWNER_ROUTE_REPLY = (
    "Keluhan Anda dicatat untuk diteruskan ke pemilik usaha. "
    "Prototype ini tidak memproses pengembalian, penukaran, atau "
    "pengiriman otomatis."
)


def build_prompt(user_message: str, context_docs: list[str]) -> str:
    """Build a structured prompt: system + few-shot + context + user."""
    context = "\n".join(f"- {doc}" for doc in context_docs) if context_docs else "(no context retrieved)"
    few_shot = "\n".join(
        f"User: {ex['user']}\nAssistant: {ex['assistant']}" for ex in FEW_SHOT_EXAMPLES
    )
    return (
        f"{SYSTEM_PROMPT}\n\nContoh:\n{few_shot}\n\n"
        f"Konteks dokumen contoh:\n{context}\n\n"
        "Aturan grounding wajib: hanya sebut nama produk yang tertulis "
        "persis sama di konteks di atas. Jangan mengarang nama produk, "
        "harga, stok, kategori, ukuran, warna, atau kanal. Jika tidak ada "
        "produk di konteks yang cocok dengan pertanyaan, jawab persis: "
        f"\"{NO_MATCHING_CONTEXT_REPLY}\" dan jangan menyebut nama produk "
        "apa pun sebagai alternatif.\n\n"
        f"Pertanyaan pengguna: {user_message}\nJawaban:"
    )
