# Data sentimen SmSA (bukan dummy)

Sumber: SmSA (Sentiment Analysis on Indonesian reviews), salah satu
tugas di benchmark IndoNLU (Wilie et al., 2020). Data aslinya
dikumpulkan Prosa.ai (Purwarianti & Crisdayanti, 2019) dari ulasan
dan komentar berbahasa Indonesia di berbagai platform online, lalu
dilabeli manual oleh manusia.

Diunduh 3 Desember 2026 dari repo IndoNLU (bukan hasil karangan):
- https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/smsa_doc-sentiment-prosa/train_preprocess.tsv
- https://raw.githubusercontent.com/IndoNLP/indonlu/master/dataset/smsa_doc-sentiment-prosa/valid_preprocess.tsv

Lisensi repo IndoNLU: Apache License 2.0 (file LICENSE di repo
IndoNLU). Sitasi: Wilie et al., 2020, "IndoNLU: Benchmark and
Resources for Evaluating Indonesian Natural Language Understanding",
AACL-IJCNLP 2020.

## Isi file (dicek langsung 3 Des 2026)

Format: TSV tanpa header, 2 kolom (teks, label). Label asli
`positive` / `negative` / `neutral`, dipetakan ke
`positif` / `negatif` / `netral` di kode (`app/sentiment.py`).

| File | Baris | positif | negatif | netral |
|---|---|---|---|---|
| `train_preprocess.tsv` | 11.000 | 6.416 | 3.436 | 1.148 |
| `valid_preprocess.tsv` | 1.260 | 735 | 394 | 131 |

File `test_preprocess.tsv` sengaja TIDAK dipakai: IndoNLU
menyediakan pembagian train/valid/test, dan model ini dilatih di
train lalu diuji di valid (pembagian resmi).

## Yang perlu dicatat dengan jujur

- Dataset TIDAK seimbang: kelas netral hanya sekitar 10 persen.
  Model memakai `class_weight="balanced"` untuk menanganinya
  (lihat README utama bagian sentimen).
- Teksnya ulasan/komentar umum (restoran, tempat, layanan, dan
  topik lain), BUKAN ulasan sepatu. Model belajar sentimen Bahasa
  Indonesia secara umum, bukan bahasa khusus toko sepatu. Ulasan
  sepatu asli dari Authenkixx tetap belum ada; kalau pemilik
  memutuskan memakai data ulasan asli nanti, model wajib dilatih
  ulang di data itu.
- File `data/dummy_reviews.csv` (60 ulasan dummy buatan 3 Des 2026)
  sudah dihapus dan diganti dataset ini.
