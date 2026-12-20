# Klasifikasi Sentimen Ulasan Produk Tokopedia (PRDECT-ID)

Final project mata kuliah Text Mining, Kelompok 6. Proyek ini menerapkan *text categorization*
untuk mengklasifikasikan ulasan produk Tokopedia berbahasa Indonesia ke dalam sentimen biner
(**Positive** dan **Negative**) dengan pipeline TF-IDF + algoritma klasifikasi supervised, lalu
menyajikan model terbaik dalam prototipe Streamlit.

Dosen pengampu: Dini Adni Navastra dan Nurul Fajrin Ariyani.

## Anggota
| Nama | NRP | Peran | Skenario |
|---|---|---|---|
| Shafira Fajriyatul Hasanah | 5052241011 | Eksplorasi data, prototipe Streamlit | S1 |
| Alycia Zada | 5052241034 | Ekstraksi fitur, evaluasi dan analisis hasil | S2 |
| Annisa Maulida Zahro | 5052241038 | Pengumpulan data, preprocessing, pemodelan | S3 |

## Dataset
- Nama: PRDECT-ID (Product Reviews Dataset for Emotions Classification Tasks, Indonesian)
- Isi: 5.400 ulasan Tokopedia, 29 kategori produk, 11 kolom. Kolom yang dipakai: `Customer Review` (input) dan `Sentiment` (target).
- Label: `Sentiment` diturunkan dari `Emotion` (Love dan Happy → Positive; Anger, Fear, dan Sadness → Negative). Tidak ada label Neutral.
- Sumber: Mendeley Data, https://doi.org/10.17632/574v66hf2v.1 (Sutoyo dkk., 2022b)
- Rujukan paper: Sutoyo dkk. (2022a), *Data in Brief*, 44, 108554, https://doi.org/10.1016/j.dib.2022.108554
- Data dikumpulkan dengan mengunduh dataset, bukan scraping mandiri.

Jumlah data per tahap pembersihan:

| Tahap | Dibuang | Sisa |
|---|---|---|
| Data mentah | – | 5.400 |
| Hapus teks/label kosong dan label tidak valid | 0 | 5.400 |
| Hapus duplikat teks ulasan | 95 | 5.305 |
| Hapus teks kosong setelah preprocessing | 0 | 5.305 |
| Hapus duplikat teks hasil preprocessing | 68 | **5.237** |

Data akhir: 2.728 Negative (52,1%) dan 2.509 Positive (47,9%). Pembagian stratified, seed 42:
latih 3.665, validasi 786, uji 786.

Unduh `PRDECT-ID Dataset.csv` dan simpan di `data/raw/` (tidak di-commit).

## Struktur
```
config.py                  konstanta bersama (kolom, seed, split, target, path artefak)
preprocessing.py           clean_text: case folding, cleaning, slang, stopword (negasi dipertahankan)
train.py                   tuning 4 algoritma, pilih model terbaik, simpan artefak
app.py, ui.py              dashboard Streamlit (halaman) dan tema/komponen
models/                    sentiment_artifacts.joblib (pipeline terbaik + semua hasil evaluasi)
data/raw/                  dataset mentah (tidak di-commit)
data/processed/            sentiment_classified.csv (data bersih + split + prediksi)
results.csv                rekap hasil skenario S1, S2, S3
screenshots/               tangkapan layar prototipe (Lampiran B laporan)
docs/                      jobdesc dan alur kerja tim
experiments/, notebooks/   disiapkan untuk skrip/notebook eksperimen (belum berisi file)
.streamlit/config.toml     tema dashboard
```

## Cara menjalankan
```
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt

# melatih ulang (opsional, artefak sudah tersedia di models/ dan data/processed/)
python train.py --csv "data/raw/PRDECT-ID Dataset.csv"
python train.py --csv "data/raw/PRDECT-ID Dataset.csv" --quick     # grid kecil untuk uji cepat
python train.py --csv "data/raw/PRDECT-ID Dataset.csv" --target emotion   # klasifikasi Emotion (terpisah, opsional)

streamlit run app.py
```
`train.py` menghasilkan `models/<target>_artifacts.joblib` dan `data/processed/<target>_classified.csv`.
Model dilatih dengan Python 3.13 dan scikit-learn 1.9.1; gunakan versi scikit-learn yang sama saat
memuat `.joblib`.

## Metodologi
1. **Preprocessing** (`clean_text`, dipasang sebagai `preprocessor` TF-IDF): lowercase, hapus URL dan karakter non-huruf, rapikan huruf berulang, normalisasi slang (31 entri), buang stopword (35 kata) dan token satu huruf. Kata negasi (`tidak`, `bukan`, `belum`, `kurang`, `jangan`) dipertahankan.
2. **Representasi**: TF-IDF (sublinear TF, L2, `max_df` 0,9). `ngram_range` (1,1) atau (1,2) dan `min_df` 2 atau 3 ikut di-tuning.
3. **Algoritma**: Logistic Regression, SVM linear (LinearSVC + CalibratedClassifierCV), Multinomial Naive Bayes, Random Forest. Total 108 konfigurasi.
4. **Seleksi model**: GridSearchCV dengan PredefinedSplit, skor Macro F1 pada data validasi, `refit=False`. Data uji hanya untuk pelaporan akhir.

## Hasil utama
Model terbaik: **Logistic Regression** (C=10, class_weight=None, min_df=3, n-gram 1–2, 3.908 fitur).

| Algoritma | Macro F1 validasi | Akurasi uji | Macro F1 uji |
|---|---|---|---|
| Logistic Regression | 0,9579 | 0,9631 | 0,9630 |
| SVM (Linear) | 0,9554 | 0,9644 | 0,9643 |
| Multinomial Naive Bayes | 0,9489 | 0,9542 | 0,9540 |
| Random Forest | 0,9426 | 0,9275 | 0,9275 |

Majority-class baseline pada data uji: akurasi 0,5204. Pada data uji model salah pada 29 dari 786 ulasan
(15 positif → negatif, 14 negatif → positif).

## Skenario pengujian
| Kode | Skenario | Yang diubah | Tetap | Penanggung jawab |
|---|---|---|---|---|
| S1 | Variasi prapemrosesan | 6 varian (P1–P6) | TF-IDF 1–2 gram, Logistic Regression C=10 | Shafira |
| S2 | Metode ekstraksi fitur | 5 varian BoW/TF-IDF (F1–F5) | Prapemrosesan P4, Logistic Regression C=10 | Alycia |
| S3 | Algoritma dan tuning | 4 algoritma, 108 konfigurasi | Prapemrosesan P4, TF-IDF | Annisa |

Temuan: mempertahankan kata negasi berpengaruh paling jelas (P6 turun ke Macro F1 uji 0,9311);
stemming tidak menambah performa; TF-IDF unigram+bigram terbaik, sedangkan bigram saja turun jauh
(Macro F1 validasi 0,8821). Rekap angka lengkap ada di `results.csv`. Varian P5 (stemming) memakai
pustaka Sastrawi, yang tidak dibutuhkan oleh pipeline utama.

## Dashboard
`app.py` (halaman) dan `ui.py` (tema, CSS, komponen) membentuk dashboard lima halaman:
Overview, Classification Exploration, Review Analyzer (satu ulasan dan unggah CSV), Model Evaluation,
dan Data Explorer. Dashboard hanya membaca `models/<target>_artifacts.joblib` dan
`data/processed/<target>_classified.csv`; tidak ada training ulang. Tema ada di `.streamlit/config.toml`.
Tangkapan layar ada di `screenshots/`.

## Atribusi
- Dataset: Sutoyo dkk. (2022a, 2022b), PRDECT-ID.
- Pustaka: scikit-learn (Pedregosa dkk., 2011), pandas, Streamlit, Plotly, WordCloud.
- Kamus slang dan daftar stopword pada `preprocessing.py` disusun tim; lengkapi di sini bila ada bagian yang diadaptasi dari sumber lain.
- Laporan lengkap: Group6_Laporan_Tokopedia (Kelompok 6, Text Mining).
