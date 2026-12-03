# Deploy ke Railway (manual, belum di-deploy)

Service ini disiapkan untuk Railway, tapi **belum di-deploy**. Langkah
di bawah dilakukan manual oleh pemilik dari dashboard Railway, setelah
repo ini di-push ke GitHub. Jangan pernah menulis API key di repo,
di Dockerfile, atau di file `.env` yang di-commit.

## Yang perlu disiapkan dulu

- Repo ini sudah di-push ke GitHub (branch yang mau di-deploy).
- Akun Railway (paket gratis/trial). Railway memberi `$PORT` otomatis
  ke container; Dockerfile sudah memakainya
  (`uvicorn app.main:app --host 0.0.0.0 --port $PORT`).
- Keputusan soal API key: tanpa key pun service tetap bisa di-deploy
  dan jalan dalam mode RAG-only (lihat bagian "Tanpa API key" di
  bawah). Key hanya diisi kalau pemilik sudah memutuskan memakai
  model generatif proprietary.

## Langkah deploy

1. Buka https://railway.app, login, klik **New Project**.
2. Pilih **Deploy from GitHub repo**, pilih repo Gen AI ini.
3. Railway mendeteksi `Dockerfile` dan `railway.json` di root repo,
   lalu build image Python 3.12 dan install `requirements.txt`.
   Tunggu sampai status deploy **Active** dan healthcheck `/health`
   lolos.
4. Di service yang baru dibuat, buka tab **Variables**, lalu isi
   (opsional, hanya kalau pemilik memutuskan memakai generative AI):
   - `GENAI_API_KEY` — tempel key dari provider di sini. Key ini
     hanya hidup di dashboard Railway, tidak pernah ditulis di repo.
   - `GENAI_MODEL` — contoh: `gpt-4o-mini` (default kalau tidak diisi).
   - `GENAI_BASE_URL` — contoh:
     `https://api.openai.com/v1/chat/completions` (default kalau
     tidak diisi). Isi URL lain hanya kalau memakai endpoint yang
     OpenAI-compatible.
   Klik **Deploy** ulang (Redeploy) setelah mengubah variable.
5. Di tab **Settings > Networking**, klik **Generate Domain** untuk
   mendapat URL publik service, contoh
   `https://authenkixx-gen-ai.up.railway.app` (domain persisnya
   ditentukan Railway saat dibuat).
6. Verifikasi dari terminal lokal (ganti URL dengan domain Railway):
   ```bash
   curl https://<domain-railway>/health
   curl -X POST https://<domain-railway>/chat \
     -H 'Content-Type: application/json' \
     -d '{"message":"Berapa stok Nike Air Force 1?"}'
   ```

## Opsi gratis: Groq (terverifikasi live 2026-12-03)

Pemilik memakai key gratis dari https://console.groq.com/keys.
Groq OpenAI-compatible, jadi tidak perlu ubah kode selain
`User-Agent` di `app/generative.py` (Cloudflare Groq memblokir
User-Agent default `Python-urllib` dengan error 1010; sudah
diperbaiki 2026-12-03). Isi di Railway **Variables**:

- `GENAI_API_KEY` — key Groq (diawali `gsk_`, dari console Groq).
- `GENAI_MODEL` — `openai/gpt-oss-120b` (dipakai saat verifikasi
  live; jawaban paling detail, menyebut angka contoh dari dokumen
  RAG). Alternatif terverifikasi: `openai/gpt-oss-20b` (lebih
  ringan, jawaban juga detail) dan `qwen/qwen3.8-27b` (jalan, tapi
  jawabannya generik, cenderung menyalin contoh few-shot).
- `GENAI_BASE_URL` —
  `https://api.groq.com/openai/v1/chat/completions`

Jangan pakai `llama-3.3-70b-versatile` atau
`llama-3.1-8b-instant`: per 2026-12-03 keduanya sudah tidak ada
di `GET /openai/v1/models` Groq (hanya 11 model, dan pemakaian
keduanya dibalas `model_not_found`). Selalu cek daftar model
live sebelum ganti model.

Verifikasi live 2026-12-03 (lokal, key hanya di environment,
tidak pernah ditulis di repo): `/health` membalas
`generative_ai_configured: true`; `/chat` "Berapa stok Nike Air
Force 1?" membalas `generative_ai: "used"` dengan stok contoh 8
dan 25; `/chat` "Berapa harga Nike Dunk Low?" membalas `"used"`
dengan harga contoh Rp3.030.000 dan Rp1.539.000; dan end-to-end
lewat backend Full-Stack (`POST /api/v1/ai/chat`) juga `"used"`.
Semua 14 test pytest tetap lolos.

## Verifikasi yang diharapkan

- `/health` membalas `{"status": "ok", "service": "gen-ai-prototype",
  "generative_ai_configured": false, ...}` kalau key belum diisi,
  atau `true` kalau key sudah diisi di dashboard.
- `/chat` in-scope membalas route `rag` dengan jawaban dokumen dummy
  (dilabeli contoh) dan `generative_ai` sesuai keadaan key.
- `/chat` out-of-context (contoh: "Siapa presiden Indonesia saat
  ini?") membalas route `refused_out_of_context`.

## Tanpa API key (mode RAG-only, perilaku jujur)

- Service tetap jalan normal. `/chat` menjawab dari retrieval
  TF-IDF atas dokumen dummy, dengan status
  `generative_ai: "disabled_no_api_key"`.
- Tidak ada jawaban yang dikarang seolah-olah dari model generatif.
  Jalur generatif hanya aktif kalau `GENAI_API_KEY` diisi di
  dashboard Railway; jalur itu sudah dibuktikan bekerja end-to-end
  lewat test mock lokal (`tests/test_generative_mock.py`, server
  fake OpenAI-compatible di 127.0.0.1, tanpa key asli dan tanpa
  memanggil api.openai.com). Panggilan generatif ke provider asli
  sudah diverifikasi live 2026-12-03 dengan key Groq gratis
  (lihat bagian "Opsi gratis: Groq" di atas).
- Kalau key sudah diisi tapi service generatif gagal/timeout,
  `/chat` fallback ke jawaban RAG dengan status
  `generative_ai: "failed_fell_back_to_rag"`, bukan crash.

## Catatan

- Jangan commit file `.env` (sudah ditutup `.gitignore`).
  `.env.example` di repo hanya berisi placeholder kosong.
- Service ini tidak menyimpan data dan tidak memakai database;
  semua data adalah dummy Nike (120 produk) dan FAQ dummy.
- Tidak ada sinkronisasi otomatis ke Instagram, Facebook,
  Carousell, atau Shopee; kanal hanya label manual.
