# Proyek Analisis Sentimen — Review Aplikasi Gojek

Analisis sentimen 3 kelas (**negatif / netral / positif**) pada review aplikasi
Gojek dari Google PlayStore. Data hasil scraping mandiri, model dilatih dengan 3
skema berbeda. Submission kelas *Belajar Pengembangan Machine Learning* (Dicoding).

## Struktur

| File | Keterangan |
|------|------------|
| `scraping.py` | Scraping review Gojek (`com.gojek.app`) via `google-play-scraper`. |
| `dataset_gojek.csv` | Hasil scraping (>10.000 review). |
| `notebook_sentimen.ipynb` | Notebook pelatihan (sudah dijalankan, output ter-embed) + inference. |
| `build_notebook.py` | Generator notebook (sumber sel notebook, opsional). |
| `requirements.txt` | Dependensi Python. |
| `Dockerfile`, `docker-compose.yml` | Lingkungan reproducible. |

## Skema pelatihan

| Skema | Algoritma | Ekstraksi Fitur | Split | Test Acc |
|-------|-----------|-----------------|-------|----------|
| 1 | **Feature-Rich** Logistic Regression | TF-IDF (word+char) + fitur negasi/punktuasi/panjang | 80/20 | ~85.5% |
| 2 | **Deep Learning** BiLSTM | Word Embedding | 80/20 | ~85.3% |
| 3 | SVM (LinearSVC) | TF-IDF (word+char) | 70/30 | ~85.1% |

Pelabelan berbasis rating: score 1–2 → negatif, 3 → netral, 4–5 → positif.
**Seluruh data dipakai** (tanpa undersampling, agar tidak membuang ribuan ulasan) dengan
split *stratified*. Konsekuensinya recall kelas minoritas `netral` rendah — terlihat pada
confusion matrix; pengembangan lanjut: *text augmentation* atau *Focal Loss*.

Preprocessing: cleaning + **normalisasi slang/alay** + stopword removal. Skema 3
divalidasi dengan **K-Fold (K=5)** untuk memastikan kestabilan.

## Menjalankan dengan Docker

```bash
# 1. Scraping (hasilkan dataset_gojek.csv)
docker compose run --rm sentimen python scraping.py

# 2. Eksekusi notebook end-to-end (embed output)
docker compose run --rm sentimen \
  jupyter nbconvert --to notebook --execute --inplace notebook_sentimen.ipynb

# 3. Atau buka Jupyter Lab interaktif di http://localhost:8888
docker compose up
```

## Menjalankan tanpa Docker

```bash
pip install -r requirements.txt
python scraping.py
jupyter lab notebook_sentimen.ipynb
```
