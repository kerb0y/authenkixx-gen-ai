# Prototype Gen AI (Capstone Authenkixx)

Dibuat oleh kerb0y. Semua datanya dummy, tidak ada data asli UMKM,
tidak ada data customer, tidak ada password, dan tidak ada
sinkronisasi otomatis ke platform lain.

Live: https://authenkixx-gen-ai-bfde1.containers.snapdeploy.app
(dokumentasi API interaktif di `/docs`, health di `/health`).
Backend Full-Stack yang menjadi perantara ke service ini; frontend
tidak pernah memanggil service ini langsung.

## Masalah yang diselesaikan

Pemilik toko sering ditanya hal yang itu-itu saja soal produk, stok,
harga, cara pesan, dan komplain, dari berbagai kanal. Service ini
mengklasifikasikan pertanyaan ke satu intent, mengambil dokumen FAQ
atau produk dummy yang relevan, lalu mengarahkan pertanyaan:
produk dan stok/harga ke retrieval prototype, pesanan ke catatan
pesanan manual, komplain ke pemilik. Service ini tidak membuat
pesanan, pembayaran, pengiriman, atau retur.

## Cara menjalankan

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload --port 8000
```

## Data (dummy, kecuali sentimen)

- `data/dummy_intents.csv`: 48 contoh berlabel, 12 per intent
  (tanya_produk, cek_stok_harga, pemesanan, keluhan).
- `data/dummy_faq.csv`: 6 dokumen FAQ dummy.
- `data/dummy_products.csv`: 120 produk Nike dummy (NK-DUMMY-001
  sampai NK-DUMMY-120, katalog yang sama dengan inventory
  Full-Stack), dengan kategori, harga, stok, ketersediaan, dan kanal
  contoh (Shopee, Tokopedia, Carousell). Kategorinya (Sneakers,
  Running, Trail Running, Basketball, Training, Sandal dan Clogs)
  diambil dari katalog dummy tim Data Science berdasarkan kode
  produk yang sama.
- Sentimen memakai data ASLI SmSA dari benchmark IndoNLU
  (lihat bagian sentimen di bawah), bukan dummy.

## Klasifikasi intent

`app/classifier.py`: TF-IDF + LogisticRegression. Preprocessing di
`app/preprocessing.py`: huruf kecil, hapus tanda baca, rapikan
spasi, buang stopword Bahasa Indonesia. Input kosong dibalas
HTTP 422.

Perbandingan model (split stratified yang sama, train 36, test 12;
`python scripts/train_compare.py`, hasil di
`outputs/model_comparison.json`):

| Model / konfigurasi | Accuracy (test) | Macro F1 (test) |
|---|---|---|
| TF-IDF + LogisticRegression (C=1.0) | 0.6667 | 0.5750 |
| TF-IDF + MultinomialNB | 0.6667 | 0.5685 |
| TF-IDF + LogisticRegression, tuned (C=10.0) | 0.7500 | 0.6518 |

Dipilih yang tuned (C=10.0, GridSearchCV atas C di [0.1, 1.0, 10.0])
karena accuracy dan macro F1 test-nya paling tinggi. Batasan yang
jujur: test set-nya cuma 12 contoh dummy, jadi angka ini demo
pipeline, bukan bukti performa untuk pertanyaan asli. Dataset dummy
ini seimbang (12/12/12/12), jadi tidak perlu resampling; model
tetap memakai `class_weight="balanced"` untuk jaga-jaga.

## RAG (retrieval prototype, bukan vector database)

`app/rag.py` adalah retrieval TF-IDF cosine atas dokumen FAQ dummy
dan dokumen produk dummy. Ini BUKAN ChromaDB, FAISS, Pinecone,
atau Weaviate, dan tidak memakai embedding model. Itu keputusan
yang disengaja (side quest S5 di-skip, di luar ruang lingkup yang
disetujui); RAG produksi dengan embedding dan vector store adalah
kerjaan lanjutan. Dokumen yang diambil selalu dilabeli dummy di
tiap jawaban. Dokumen produk juga memuat frasa kategori Bahasa
Indonesia, misalnya produk Running diindeks sebagai "sepatu lari",
supaya pertanyaan kategori seperti "Sepatu lari apa saja yang
tersedia dan berapa harganya?" mengambil produk lari asli dari
katalog, bukan dokumen FAQ. Intent tanya_produk mengambil lima
dokumen teratas sebagai konteks, intent lain dua dokumen.

Pertanyaan daftar stok menipis, misalnya "Produk apa saja yang
stoknya menipis?", dijawab deterministik dari katalog terstruktur
`data/dummy_products.csv`, bukan oleh model generatif. Jawabannya
menyebut jumlah produk dengan stok contoh 5 atau kurang (19 produk
pada katalog saat ini), lalu nama, kode, stok contoh, dan harga
contoh tiap produk. Jalur frasa ini sempit: pertanyaan harus meminta
daftar, memakai frasa stok menipis atau sejenisnya, dan menyebut
produk, sepatu, katalog, atau stoknya, sehingga topik lain yang
kebetulan memakai kata menipis tetap ditolak.

## Fitur AI generatif (terverifikasi live)

Atur `GENAI_API_KEY` di environment (jangan pernah ditulis di kode,
lihat `.env.example`) untuk mengaktifkan panggilan ke model
proprietary. Tanpa key, `/chat` membalas jawaban RAG/template
dengan status `generative_ai: "disabled_no_api_key"`. Kalau
service gagal atau timeout, jawaban fallback ke RAG/template
dengan status `generative_ai: "failed_fell_back_to_rag"`, bukan
crash. Prompt terstruktur ada di `app/prompts.py` (system prompt,
contoh few-shot, rute intent). Aturan grounding-nya ketat: model
hanya boleh menyebut nama produk yang tertulis persis sama di
konteks dokumen contoh, dan harga, stok, kategori, ukuran, warna,
serta kanal hanya boleh dinyatakan jika eksplisit untuk produk itu
di konteks. Jika konteks tidak memuat produk yang cocok, model
diinstruksikan menjawab bahwa data contoh yang relevan tidak
ditemukan dan tidak menyebut nama produk alternatif. Panggilan
generatif memakai temperature 0 agar jawaban faktual katalog tidak
kreatif mengarang nama.

Sudah diverifikasi live ke Groq gratis pada 3 Desember 2026:
`/chat` in-scope membalas `generative_ai: "used"` dengan angka
contoh dari dokumen RAG, dan end-to-end lewat backend Full-Stack
juga `"used"`. Model yang dipakai `openai/gpt-oss-120b`; model
Llama lama sudah tidak tersedia di Groq. Satu perbaikan kode yang
dibutuhkan Groq: `User-Agent` kustom di `app/generative.py`,
karena Cloudflare Groq memblokir User-Agent default
`Python-urllib` (error 1010). Key diisi pemilik sendiri di
dashboard deploy, tidak pernah ditulis di repo.

## Klasifikasi sentimen ulasan (side quest S4, data asli SmSA)

Model tambahan: sentimen ulasan pelanggan, 3 kelas
(positif/negatif/netral). Datanya BUKAN dummy: SmSA dari benchmark
IndoNLU, dikumpulkan Prosa.ai, dilabeli manual oleh manusia,
lisensi repo IndoNLU Apache 2.0. File di `data/smsa/` (lihat
`data/smsa/README.md`): train 11.000 baris (positif 6.416, negatif
3.436, netral 1.148), valid 1.260 baris (positif 735, negatif 394,
netral 131). File test sengaja tidak dipakai.

Model: TF-IDF + LogisticRegression, C=1.0 (dibandingkan 0.1/1.0/10.0
di valid). Hasil di valid: accuracy 0.8667, macro F1 0.83
(positif 0.9077, negatif 0.8417, netral 0.7407). Semua angka di
`outputs/sentiment_model.json`. Endpoint: `POST /sentiment` dengan
`{"text": "..."}` (membalas `sentiment` dan `confidence`; input
kosong dibalas 422).

Dua batasan yang jujur: kelas netral cuma sekitar 10 persen, jadi
model memakai `class_weight="balanced"` (ini side quest S1).
Teks SmSA adalah ulasan umum (restoran, tempat, layanan), BUKAN
ulasan sepatu, jadi model belajar sentimen Bahasa Indonesia secara
umum. Kalimat netral yang samar seperti "Biasa saja, tidak ada
yang istimewa" masih salah dijawab negatif. Versi final wajib
latih ulang di ulasan sepatu asli yang diputuskan pemiliknya.

## Penolakan pertanyaan di luar konteks

Chatbot menolak pertanyaan di luar konteks toko dummy dengan pesan
yang sopan, memakai empat lapis berurutan di `app/refusal.py`:
guardrail kata kunci, cek referensi produk, domain-coverage gate
berbasis data, dan fallback bukti rendah. Pertanyaan daftar stok
menipis yang sempit jalurnya dijawab dari katalog sebelum cek
referensi produk, karena pertanyaan katalog generik memang tidak
menyebut satu nama produk. Hasil test: 24/24
pertanyaan di luar konteks ditolak, 13/13 pertanyaan dalam konteks
tidak ditolak (daftar lengkap di `tests/test_out_of_context.py`
dan `tests/test_in_scope.py`). Threshold-nya nilai prototype yang
di-tuning dari data dummy, bukan detektor out-of-distribution
produksi. Pertanyaan yang menyebut produk toko tapi sebenarnya soal
hal lain masih bisa salah rute, karena service ini stateless dan
tidak punya riwayat percakapan.

## Kalau input tidak valid dan service gagal

- Pesan kosong: HTTP 422 dengan pesan yang jelas.
- JSON tidak valid atau tipe data salah: error validasi
  FastAPI/Pydantic.
- Service generatif down atau lambat: jawaban fallback, status yang
  jelas di field `generative_ai`, tanpa crash.
- Proxy backend down: backend Full-Stack membalas HTTP 502 dengan
  pesan yang jelas.

## Test

```bash
.venv/bin/python -m pytest tests/ -v   # 34 test, semua lolos
```

- `tests/test_api.py`: 4 smoke test (`/health`, `/chat` in-scope,
  input kosong -> 422, generatif mati tanpa key).
- `tests/test_generative_mock.py`: 8 test jalur generatif melawan
  server fake OpenAI-compatible lokal (tanpa key asli).
- `tests/test_sentiment.py`: 4 test endpoint sentimen (positif,
  negatif, netral, input kosong -> 422).
- `tests/test_in_scope.py`: 13/13 pertanyaan dalam konteks tidak
  ditolak.
- `tests/test_out_of_context.py`: 24/24 pertanyaan di luar konteks
  ditolak.
- `tests/test_low_stock_and_grounding.py`: 11 test regresi untuk
  daftar 19 produk stok menipis, variasi frasa, penolakan di luar
  konteks, pertanyaan stok/harga lama, dan grounding prompt agar
  nama produk tidak dikarang.
- `tests/test_category_retrieval.py`: 5 test regresi retrieval
  kategori, memastikan pertanyaan sepatu lari, basket, dan sandal
  mengambil dokumen produk asli dari katalog, bukan FAQ.

Lihat `CHECKLIST_STATUS.md` untuk status tiap item checklist tech
stack dan `API_CONTRACT.md` untuk kontrak API yang disepakati
ketiga repo.
