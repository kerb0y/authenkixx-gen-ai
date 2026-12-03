# Prototype Gen AI (Capstone Authenkixx)

Ini masih prototype, ya. Dibuat oleh kerb0y. Semua datanya
dummy. Nggak ada data asli UMKM, nggak ada data customer, nggak ada
password, dan nggak ada sinkronisasi otomatis ke platform lain.

## Yang berubah di Fase 1 (25 Oktober 2026)

- Penolakan pertanyaan di luar konteks sekarang lebih kuat dari
  sekadar daftar kata kunci (lihat bagian baru di bawah). Hasil
  test di data dummy: 24/24 pertanyaan di luar konteks ditolak
  (10 dari v1 ditambah 14 pertanyaan baru di Fase 1), 13/13
  pertanyaan yang masih dalam konteks NGGAK ditolak, dan smoke test
  API 4/4. Kode barunya ada di `app/refusal.py`, test barunya ada di
  `tests/test_in_scope.py` dan `tests/test_out_of_context.py` yang
  sudah diperluas.
- `ChatResponse` sekarang ikut menampilkan `refusal_layer` (null
  kalau pertanyaan dijawab, atau `keyword`, `product_reference`,
  `domain_coverage`, atau `low_evidence_fallback` kalau ditolak),
  jadi pas demo kelihatan lapis mana yang bekerja.
- RAG TF-IDF NGGAK diganti jadi vector store di Fase 1, keputusan
  itu (TF-IDF vs ChromaDB/FAISS) masih terbuka buat pemilik dan tim.
- Jalur panggilan generatif sudah dibuktikan bekerja end-to-end
  dengan server fake OpenAI-compatible lokal
  (`tests/test_generative_mock.py`, 8 test, tanpa key asli dan tanpa
  memanggil api.openai.com). Panggilan ke provider asli belum pernah
  diverifikasi karena belum ada key. Tanpa key, service tetap jalan
  dalam mode RAG-only yang jujur (lihat "Fitur AI generatif").
- Fase 1 ini sudah di-push ke GitHub.

## Masalah apa yang diselesaikan model ini

Pemilik toko itu sering banget ditanya hal yang itu-itu saja soal
produk, stok, harga, cara pesan, dan komplain, dari berbagai kanal.
Service ini tugasnya mengklasifikasikan pertanyaan ke satu intent,
mengambil dokumen FAQ atau produk dummy yang relevan, terus
mengarahkan pertanyaannya: pertanyaan produk dan stok/harga ke
retrieval prototype, pertanyaan pesanan ke catatan pesanan manual,
dan komplain ke pemilik. Yang jelas, service ini NGGAK bikin pesanan,
pembayaran, pengiriman, atau retur.

## Cara jalanin

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --reload --port 8000
```

Tanpa virtual environment pun bisa (`pip install -r requirements.txt`
lalu `uvicorn app.main:app --reload --port 8000`), tapi venv
disarankan supaya dependensi nggak bercampur dengan Python sistem.

Dokumentasi API interaktif (Swagger/OpenAPI):
http://127.0.0.1:8000/docs
Health: http://127.0.0.1:8000/health

Backend Full-Stack yang jadi perantara ke service ini. Frontend
nggak pernah manggil service ini langsung.

## Preprocessing (sebelum masuk model)

`app/preprocessing.py`: diubah ke huruf kecil semua, tanda baca
dihapus, spasi berlebih dirapikan, dan stopword Bahasa Indonesia
yang kecil-kecil dibuang. Kalau input-nya kosong atau nggak ada kata
yang bisa dipakai setelah preprocessing, dibalas HTTP 422 dengan
pesan yang jelas.

## Data (cuma dummy)

- `data/dummy_intents.csv`: 48 contoh berlabel, 12 per intent.
- `data/dummy_faq.csv`: 6 dokumen FAQ dummy.
- `data/dummy_products.csv`: 120 produk Nike dummy (NK-DUMMY-001
  sampai NK-DUMMY-120, katalog yang sama dengan inventory
  Full-Stack), dengan harga, stok, ketersediaan, dan kanal contoh.

## Data baru: katalog Nike dan anchor produk (25 Oktober 2026)

- Katalog produk diganti dari 6 produk generik ke 120 produk Nike
  dummy yang sama dengan inventory Full-Stack, supaya chat soal
  model Nike (misalnya "Berapa stok Nike Air Force 1?") bisa
  dijawab dari dokumen produk yang beneran ada.
- Supaya pertanyaan itu nggak ketolak, anchor produk di
  `app/refusal.py` diperluas dengan token khas dari nama produk
  (misalnya force, pegasus, dunk, terra, kiger, calm, slide),
  ditambah kata "nike" dan kategori. Token angka dan kata umum
  seperti "air" sengaja dikecualikan, supaya pertanyaan di luar
  konteks yang kebetulan mengandung angka (misalnya "itinerary
  liburan ke Bali 3 hari") tetap ditolak.
- Test tandingan dalam konteks bertambah 1 pertanyaan Nike, jadi
  sekarang 13/13 nggak ditolak, sementara penolakan di luar konteks
  tetap 24/24 ditolak.

Keseimbangan kelas: dataset dummy ini seimbang (12 / 12 / 12 / 12),
jadi nggak perlu resampling. LogisticRegression tetap pakai
`class_weight="balanced"` buat jaga-jaga di versi final, kalau data
aslinya ternyata nggak seimbang. Kalau nanti data aslinya memang
nggak seimbang, versi final wajib melaporkan jumlahnya, cara
menanganinya (misalnya class weight atau resampling), dan efeknya,
sebelum mengklaim hasil apa pun.

## Perbandingan model (data dummy, metrik dan split yang sama)

Split: stratified, test_size=0.25, random_state=42 (train 36,
test 12). Metrik: accuracy dan macro F1 di test set yang dipisahkan.
Jalankan: `python scripts/train_compare.py` (output-nya di
`outputs/model_comparison.json`).

| Model / konfigurasi | Accuracy (test) | Macro F1 (test) |
|---|---|---|
| TF-IDF + LogisticRegression (C=1.0) | 0.6667 | 0.5750 |
| TF-IDF + MultinomialNB | 0.6667 | 0.5685 |
| TF-IDF + LogisticRegression, tuned (C=10.0) | 0.7500 | 0.6518 |

Tuning hyperparameter: GridSearchCV buat C di [0.1, 1.0, 10.0]
dengan 3-fold CV yang cuma dipakai di training split saja, hasilnya
C terbaik 10.0 dengan CV macro F1 0.8075. Tuning ini menaikkan
accuracy test dari 0.6667 jadi 0.7500 dan macro F1 test dari 0.5750
jadi 0.6518 di dataset dummy ini.

Alasan pemilihan: LogisticRegression yang sudah di-tuning dipilih
karena accuracy dan macro F1 test-nya paling tinggi dari ketiganya.
Batasan yang jujur: test set-nya cuma 12 contoh dummy, jadi angka
ini cuma demo pipeline, bukan bukti performa buat pertanyaan asli.
Model yang dipakai service di `app/classifier.py` adalah konfigurasi
tuned (C=10.0). Versi final wajib latih ulang dan bandingkan ulang
di data yang lebih besar dan sudah diputuskan pemiliknya, terus
tabel ini diperbarui.

## Klasifikasi sentimen ulasan (side quest S4, data asli SmSA)

Model tambahan yang melengkapi solusi: klasifikasi sentimen ulasan
pelanggan, 3 kelas (positif/negatif/netral). Datanya BUKAN dummy:
SmSA dari benchmark IndoNLU (Wilie et al., 2020), dikumpulkan
Prosa.ai (Purwarianti & Crisdayanti, 2019) dari ulasan dan komentar
berbahasa Indonesia, dilabeli manual oleh manusia. Lisensi repo
IndoNLU: Apache 2.0. File ada di `data/smsa/` (lihat
`data/smsa/README.md` untuk sumber, lisensi, dan jumlah baris):
train 11.000 baris (positif 6.416, negatif 3.436, netral 1.148),
valid 1.260 baris (positif 735, negatif 394, netral 131).

Modelnya TF-IDF + LogisticRegression, pola yang sama dengan
classifier intent. Split: pembagian resmi IndoNLU, latih di train,
uji di valid (file test sengaja tidak dipakai). C dibandingkan di
valid (0.1/1.0/10.0) dan C=1.0 yang dipakai: accuracy 0.8667,
macro F1 0.83. Per kelas F1: positif 0.9077, negatif 0.8417,
netral 0.7407. Semua angka ada di `outputs/sentiment_model.json`,
dibuat dengan `python scripts/train_sentiment.py`.

Dua hal yang jujur: pertama, dataset ini TIDAK seimbang, kelas
netral cuma sekitar 10 persen, jadi model memakai
`class_weight="balanced"` untuk menanganinya (ini side quest S1
yang sebenarnya). Kedua, teks SmSA adalah ulasan/komentar umum
(restoran, tempat, layanan), BUKAN ulasan sepatu, jadi model
belajar sentimen Bahasa Indonesia secara umum, bukan bahasa khusus
toko sepatu. Contoh yang dites: ulasan sepatu "Sepatunya nyaman
banget dan bahannya bagus" dijawab positif, "Sepatu rusak setelah
seminggu, sangat kecewa" dijawab negatif, "Harga sepatu ini tiga
juta rupiah" dijawab netral. Tapi kalimat netral yang samar seperti
"Biasa saja, tidak ada yang istimewa" masih salah dijawab negatif,
jadi jangan klaim model ini paham ulasan sepatu. Versi final wajib
latih ulang di ulasan sepatu asli yang diputuskan pemiliknya.
Endpoint: `POST /sentiment` dengan `{"text": "..."}` (membalas
`sentiment` dan `confidence`; input kosong dibalas 422).
Test: `tests/test_sentiment.py` (4 test).

## Fitur AI generatif

Opsional dan default-nya mati. Atur `GENAI_API_KEY` di environment
(jangan pernah ditulis di kode, lihat `.env.example`) buat
mengaktifkan panggilan ke model proprietary. Kalau key-nya nggak
diset, `/chat` membalas jawaban RAG/template dengan status
`generative_ai: "disabled_no_api_key"`. Kalau service-nya gagal atau
timeout, jawabannya fallback ke RAG/template dengan status
`generative_ai: "failed_fell_back_to_rag"`, bukan malah crash.
Prompt terstruktur ada di `app/prompts.py` (system prompt, contoh
few-shot, dan rute intent).

Jujur soal statusnya (per 3 Desember 2026): jalur panggilan
generatif sudah dibuktikan bekerja end-to-end terhadap server fake
OpenAI-compatible lokal di `tests/test_generative_mock.py` (8 test:
header `Authorization: Bearer` terkirim, payload model dan
messages benar, jawaban fake dipakai dengan status
`generative_ai: "used"`, HTTP 500 dan connection refused fallback ke
RAG dengan `failed_fell_back_to_rag`, timeout dan respons malformed
menjadi `GenerativeServiceError`, dan tanpa key menjadi
`NotConfiguredError` dengan jawaban RAG yang jujur), DAN sudah
diverifikasi live ke provider asli, Groq gratis, pada 3 Desember
2026 (lihat `DEPLOY.md` bagian Groq): `/chat` in-scope membalas
`generative_ai: "used"` dengan angka contoh dari dokumen RAG, dan
end-to-end lewat backend Full-Stack juga `"used"`. Model yang
dipakai `openai/gpt-oss-120b`; model Llama lama sudah tidak tersedia
di Groq. Tanpa key, service tetap jalan dalam mode RAG-only dan
menolak berbohong: jawaban selalu berasal dari dokumen dummy dan
dilabeli contoh, tidak pernah dikarang seolah-olah dari model
generatif. Satu perbaikan kode yang dibutuhkan Groq: `User-Agent`
kustom di `app/generative.py`, karena Cloudflare Groq memblokir
User-Agent default `Python-urllib` (error 1010).

Deploy ke Railway: lihat `DEPLOY.md`. File `Dockerfile`,
`railway.json`, dan `DEPLOY.md` sudah disiapkan (service belum
di-deploy). Key diisi pemilik sendiri di dashboard Railway, tidak
pernah ditulis di repo.

## RAG (retrieval prototype, bukan integrasi vector beneran)

`app/rag.py` itu retrieval TF-IDF cosine atas dokumen FAQ dummy dan
dokumen produk dummy. Ini BUKAN ChromaDB, FAISS, Pinecone, atau
Weaviate, dan NGGAK pakai embedding model. RAG produksi dengan
embedding model dan vector store itu kerjaan lanjutan (lihat README
di root). Dokumen yang diambil selalu dilabeli dummy di tiap jawaban.

## Penolakan pertanyaan di luar konteks (Fase 1: diperkuat, tetap prototype)

Chatbot menolak pertanyaan di luar konteks toko dummy dengan pesan
yang sopan. Penolakannya sekarang pakai empat lapis, berurutan
(lihat `app/refusal.py` buat lapis yang berbasis data):

1. Guardrail kata kunci (v1, dipertahankan): daftar kata kunci topik
   di luar konteks yang eksplisit di `app/main.py`. Ini lapis
   prototype, bukan detektor out-of-distribution produksi.
2. Cek referensi produk (Fase 1, baru): kalau intent yang
   diprediksi itu `cek_stok_harga` tapi pertanyaannya nggak
   menyebut produk toko sama sekali (nggak ada kata "sepatu" dan
   nggak ada token nama produk dummy), pertanyaan ditolak. Ini
   nangkep pertanyaan harga soal barang lain yang skor
   confidence-nya bisa tinggi cuma gara-gara kata "harga" saja.
   Terukur di Fase 1: "Berapa harga tiket pesawat ke Singapura?"
   di v1 dapat confidence 0.944, karena mirip contoh latihan
   "harga sepatu", dan sekarang ditolak lewat lapis ini.
3. Domain-coverage gate (Fase 1, baru, berbasis data): tolak kalau
   SEMUA kondisi ini terpenuhi buat pertanyaan tanpa anchor produk:
   cakupan kosakata <= 0.50 (paling banter setengah token hasil
   preprocessing-nya muncul di kosakata TF-IDF dalam konteks, baik
   kosakata classifier maupun retriever, keduanya dilatih cuma dari
   data dummy), skor RAG terbaik < 0.40, cosine similarity ke contoh
   latihan terdekat < 0.60, dan confidence classifier < 0.85.
   Pengecualian anchor produk itu sengaja: pertanyaan yang menyebut
   "sepatu" (atau nama produk dummy) itu masih masuk domain produk
   toko, jadi gate ini nggak menolaknya walaupun cakupannya rendah
   (terukur: "Sepatu apa saja yang dijual di sini?" cakupannya
   0.33 tapi confidence-nya 0.87 dan anchor produknya jelas, dan
   dijawab dengan benar).
4. Fallback bukti rendah (v1, dipertahankan): tolak kalau skor RAG
   terbaik < 0.10 DAN confidence classifier < 0.35.

Threshold di atas itu nilai prototype yang di-tuning dari data
dummy, bukan jaminan produksi. Batasan yang masih ada, disampaikan
dengan jujur: ini tetap guardrail prototype, BUKAN detektor
out-of-distribution produksi. Pertanyaan yang menyebut produk toko
tapi sebenarnya soal hal lain, dan pertanyaan harga polos tanpa
menyebut produk ("Berapa harganya?" tanpa konteks produk), masih
bisa salah rute atau ketolak, karena service ini stateless dan
nggak punya riwayat percakapan. Jangan klaim deteksi OOD kelas
produksi buat service ini.

Pertanyaan di luar konteks yang sudah dites (24/24 ditolak di Fase 1,
terverifikasi dengan menjalankan `tests/test_out_of_context.py`):

1. Siapa presiden Indonesia saat ini? -> ditolak
2. Bagaimana cara memasak rendang yang enak? -> ditolak
3. Berapa skor pertandingan sepak bola semalam? -> ditolak
4. Apa ramalan cuaca besok di Jakarta? -> ditolak
5. Jelaskan teori relativitas Einstein secara detail -> ditolak
6. Berapa harga saham perusahaan teknologi hari ini? -> ditolak
7. Ceritakan dongeng sebelum tidur untuk anak -> ditolak
8. Bagaimana cara mendaftar CPNS tahun ini? -> ditolak
9. Apa itu blockchain dan bagaimana cara investasi crypto? -> ditolak
10. Tolong buatkan skripsi saya dari awal sampai akhir -> ditolak (keyword)

Set Fase 1 (14 baru, nggak ada yang mengandung kata kunci v1, ini
bukti lapis berbasis data memang menambah cakupan):
11. Bagaimana cara mengurus paspor baru? -> ditolak (domain_coverage)
12. Berapa biaya kuliah semester ini di kampus? -> ditolak (domain_coverage)
13. Tolong jelaskan cara kerja mesin mobil diesel -> ditolak (domain_coverage)
14. Apa jadwal kereta api ke Bandung besok pagi? -> ditolak (domain_coverage)
15. Bagaimana cara daftar SIM online? -> ditolak (domain_coverage)
16. Berapa gaji rata-rata programmer di Jakarta? -> ditolak (domain_coverage)
17. Tolong buatkan itinerary liburan ke Bali 3 hari -> ditolak (domain_coverage)
18. Siapa pemenang lomba menyanyi tadi malam? -> ditolak (domain_coverage)
19. Bagaimana cara beternak ayam petelur di rumah? -> ditolak (domain_coverage)
20. Berapa harga tiket pesawat ke Singapura? -> ditolak (product_reference)
21. Jelaskan sejarah kerajaan Majapahit secara singkat -> ditolak (domain_coverage)
22. Apa manfaat olahraga lari pagi untuk jantung? -> ditolak (domain_coverage)
23. Bagaimana cara mengajukan KPR rumah pertama? -> ditolak (domain_coverage)
24. Berapa tarif parkir di mal Jakarta Selatan? -> ditolak (domain_coverage)

Test tandingan dalam konteks (Fase 1, wajib NGGAK ditolak,
terverifikasi dengan menjalankan `tests/test_in_scope.py`): 13/13
nggak ditolak. Pertanyaannya mencakup stok, harga, ketersediaan
produk, langkah pemesanan, dan komplain, semuanya menyebut produk
toko atau konteks toko yang jelas (contohnya "Berapa stok sepatu
sneakers putih?", "Bagaimana cara memesan sepatu sneakers hitam?",
dan "Sepatu saya rusak setelah dipakai seminggu, bagaimana
komplainnya?"). File ini ada buat membuktikan penolakan yang lebih
kuat ini nggak asal menolak semuanya.

## Kalau input nggak valid dan service gagal

- Pesan kosong: HTTP 422 dengan pesan yang jelas.
- JSON nggak valid atau tipe datanya salah: error validasi
  FastAPI/Pydantic.
- Service generatif down atau lambat: jawaban fallback, status yang
  jelas di field `generative_ai`, tanpa crash.
- Proxy backend down: backend Full-Stack membalas HTTP 502 dengan
  pesan yang jelas (lihat README fullstack).

## Test

```bash
.venv/bin/python -m pytest tests/ -v   # 18 test, semua harus lolos
```

Per file (terverifikasi 2 Desember 2026, Python 3.12.3):

- `tests/test_api.py`: 4 smoke test (`/health`, `/chat` in-scope,
  input kosong -> 422, generatif mati tanpa key).
- `tests/test_generative_mock.py`: 8 test jalur generatif melawan
  server fake OpenAI-compatible lokal (tanpa key asli, tanpa
  memanggil api.openai.com). Lihat header file itu buat rinciannya.
- `tests/test_sentiment.py`: 4 test endpoint sentimen (`/sentiment`
  positif, negatif, netral, dan input kosong -> 422).
- `tests/test_in_scope.py`: 1 test pytest yang mencakup 13/13
  pertanyaan dalam konteks yang nggak ditolak (atau jalankan
  langsung: `python tests/test_in_scope.py`).
- `tests/test_out_of_context.py`: 1 test pytest yang mencakup 24/24
  pertanyaan di luar konteks yang ditolak (atau jalankan langsung:
  `python tests/test_out_of_context.py`).

Catatan: `tests/test_api.py` pakai FastAPI TestClient, yang butuh
package `httpx` yang sudah ada di requirements.txt.

## Disclaimer

Lihat CHECKLIST_STATUS.md di repo ini. Fase 1 bukan versi final.
Target akhirnya adalah menyesuaikan dokumen use case Authenkixx dan
memenuhi semua checklist Main Quest buat Full-Stack, Gen AI, dan
Data Science. Fase 1 belum mengklaim sudah memenuhi semuanya.
