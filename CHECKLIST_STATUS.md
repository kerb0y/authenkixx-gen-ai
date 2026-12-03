# Disclaimer and Checklist Status - Phase 1 (not final)

By kerb0y. Team A26-CS200, Asah 2026 capstone, UMKM Authenkixx.

## Final target

The final version of this project is intended to match the team's
Authenkixx use-case document and to fulfil all Main Quest checklist
items for every learning path: Full-Stack (Front End and Back End),
Gen AI, and Data Science.

Use-case core that must stay true in the final version:
- Centralized inventory for multichannel sales, one master record
  (product name, price, stock quantity, availability).
- Main user is the shop owner only.
- Instagram, Facebook, Carousell, and Shopee appear only as manual
  channel labels. There is no automatic two-way sync to those platforms.
- No orders, payments, shipping, promotions, or customer data.

## Current status: Phase 1, not final

This commit is Phase 1. It does NOT yet claim full checklist
compliance. Do not quote Phase 1 numbers or features as the final
result.

### Fulfilled in Phase 1

- Full-Stack: decoupled Express backend and Vite frontend, routes
  under /api/v1/, Joi validation, Axios networking, clear
  success/failure/loading states, Gen AI accessed only via the
  backend, Gen AI history stored, API contract agreed across repos,
  GitHub history for all three repos.
- Full-Stack + Data Science integration: GET /api/v1/insights now
  serves Data Science business summary and baseline model metrics,
  with a graceful fallback when those files are missing.
- Gen AI: problem explained in README, preprocessing before the
  model, 4-intent classifier, comparison of 3 models/configurations
  with the same metrics and a selection reason in README, structured
  prompts, out-of-context refusal tested (24/24 refused, 13/13
  in-scope not refused in Phase 1), invalid-input and service-failure
  handling, Swagger/OpenAPI docs.
- Generative call demonstrated end-to-end against a local fake
  OpenAI-compatible server (tests/test_generative_mock.py, 8 tests,
  verified 2026-12-02): Bearer header sent, model+messages payload
  correct, fake answer used with generative_ai "used", HTTP 500 and
  connection refused fall back to RAG with
  "failed_fell_back_to_rag", no key raises NotConfiguredError and
  answers honestly from RAG. No real API key was used and
  api.openai.com was never called, so a generative call to a real
  provider has NOT been demonstrated yet (see Partial below).
- Data Science: data wrangling, business questions, findings and
  recommendations, data dictionary, labelled dummy dataset,
  train/test split with no leakage for the baseline model, interactive
  Streamlit dashboard with filters and file upload, outputs provided
  in a form other teams can consume.

### Partial in Phase 1

- Tailwind CSS is loaded via CDN in the prototype; a proper install
  is still needed for production.
- Prototype persistence is a JSON file, not a production database.
- Gen AI history is stored in a JSON file, not a database.
- Data Science outputs are served as JSON through /api/v1/insights,
  but the Streamlit dashboard itself is not yet embedded in the
  Full-Stack web app.
- The Gen AI intent model is trained on dummy intent examples, not
  yet on data supplied by the Data Science team in the checklist sense.
- Data Science has one baseline classification model only; a
  regression/forecasting model and a multi-model comparison for Data
  Science are not yet built.
- The generative AI code path is proven only against a local mock
  server. No proprietary generative call to a real provider has
  been demonstrated yet, because no API key is available. Without
  a key the service runs honestly in RAG-only mode
  (generative_ai "disabled_no_api_key").

### Not yet built

- Public deployment to a free tier (frontend, backend, production
  database). Phase 1 runs locally only. Prepared 2026-12-02 for
  this repo only (Dockerfile, railway.json, DEPLOY.md with exact
  manual steps), but NOT deployed to Railway yet.
- Real embedding model plus vector database RAG (ChromaDB, FAISS,
  Pinecone, or Weaviate). Phase 1 uses TF-IDF retrieval only.
- Login or multi-user authentication. Phase 1 is owner-only and
  single-user by design.
- Optional side quests, if the team chooses them: sentiment
  classification model, and Telegram/WhatsApp integration.
- Replacement of dummy data with owner-decided data, and retraining
  plus re-comparison of models on that larger data.

## Side Quest (dinilai 3 Des 2026 dari Checklist Tech Stack yang dikirim Ade)

- S1 keseimbangan kelas: terpenuhi. Dataset dummy 48 contoh, 12/12/12/12, seimbang, tidak perlu resampling; `class_weight="balanced"` tetap dipakai; dijelaskan di README.
- S2 tuning hyperparameter: terpenuhi. GridSearchCV C [0.1, 1.0, 10.0], C=10 terbaik, accuracy 0.6667 ke 0.7500, macro F1 0.5750 ke 0.6518; di README.
- S3 uji data tersisih: terpenuhi. Stratified split 25 persen (train 36, test 12), metrik di README.
- S4 model sentimen: terpenuhi 3 Des 2026 dengan DATA ASLI (dibangun Musa, karena Ade memutuskan paket tugas tim tidak dipakai dan semua dikerjakan Musa). Dataset SmSA dari IndoNLU (11.000 ulasan/komentar Bahasa Indonesia, dilabeli manual; Apache 2.0; lihat `data/smsa/README.md`); TF-IDF + LogisticRegression C=1.0 (terbaik dari perbandingan C 0.1/1.0/10.0 di valid); split resmi IndoNLU (latih di train, uji di valid 1.260 baris); accuracy 0.8667, macro F1 0.83 (per kelas: positif 0.9077, negatif 0.8417, netral 0.7407); endpoint `POST /sentiment`; 4 test baru lolos (total 18 test). Dataset dummy 60 ulasan yang dibuat sebelumnya sudah dihapus dan diganti SmSA. Batasan jujur: SmSA adalah ulasan umum, bukan ulasan sepatu; lihat README bagian sentimen.
- S1 keseimbangan kelas: sekarang terpenuhi dengan data asli, bukan dummy. SmSA train TIDAK seimbang (netral hanya sekitar 10 persen) dan ditangani dengan `class_weight="balanced"`; dijelaskan di README bagian sentimen.
- S5 RAG vector DB (ChromaDB/FAISS/dll): SKIP, keputusan 3 Des. Butuh embedding model + vector DB; berat dan berisiko merusak RAG TF-IDF yang sudah terverifikasi; Main Quest tidak mewajibkannya.
- S6 intent classifier 4 intent: terpenuhi (tanya_produk, cek_stok_harga, pemesanan, keluhan; routing terverifikasi live).
- S7 prompt terstruktur: terpenuhi (`app/prompts.py`: system + few-shot).
- S8 tolak out-of-context, min 10 pertanyaan: terpenuhi (24/24 ditolak, 13/13 in-scope tidak ditolak; di README).
- S9 kontrak API: terpenuhi (`API_CONTRACT.md` di ketiga repo). Kekurangan yang ditemukan saat audit 3 Des 2026: ketiga salinan sudah beda isinya (Gen AI masih Phase 1 tanpa forecast dan tanpa `/sentiment`; DS masih menulis forecast "belum di-wire"). Disatukan 3 Des 2026 ke satu versi yang sama persis di ketiga repo (tambah endpoint `POST /sentiment` + bentuk SentimentResponse, urutan fallback DS outputs, dan status forecast yang sudah ter-wire).
- S10 input tidak valid + gagal layanan AI: terpenuhi (HTTP 422, fallback `failed_fell_back_to_rag`, status `generative_ai` tampil di frontend).
- S11 Telegram/WhatsApp: SKIP, keputusan 3 Des. Butuh WhatsApp Cloud API + webhook; berat dan di luar ruang lingkup yang disetujui (kanal hanya label manual, tanpa sinkronisasi otomatis).
- S12 Swagger/OpenAPI: terpenuhi (FastAPI `/docs` otomatis).
- Tambahan 3 Des: panggilan generatif live terverifikasi ke Groq gratis (`openai/gpt-oss-120b`, `generative_ai: "used"`); perbaikan User-Agent di `app/generative.py` (Cloudflare Groq memblokir User-Agent default Python-urllib, error 1010).

## Data warning

All figures are dummy, labelled dummy. Since the Nike dummy
update, inventory and Data Science use the SAME product set:
120 Nike dummy products (NK-DUMMY-001 to NK-DUMMY-120) and
86,400 dummy sales rows (2026-01-01 to 2026-06-29). The old
Phase 1 mismatch (6-product inventory vs 600-row September 2026
summary) no longer applies to the current outputs; do not mix
old and new figures in one summary.
