# Text Clustering Ulasan Produk Tokopedia (PRDECT-ID)

Final project Text Mining. Mengelompokkan ulasan produk berbahasa Indonesia dengan
pipeline TF-IDF → LSA → K-Means, dievaluasi dengan metrik internal dan eksternal
(ground truth: Emotion, Sentiment, Category), serta prototipe Streamlit.

## Anggota
| Shafira Fajriyatul Hasanah|5052241011|
| Alycia Zada | 5052241034 |
| Annisa Maulida | 5052241038 |

## Dataset
- Nama: PRDECT-ID Dataset (5.400 ulasan, 29 kategori, Tokopedia)
- Sumber: Mendeley Data, https://data.mendeley.com/datasets/574v66hf2v/1
- Lisensi / sitasi: lengkapi dari halaman dataset (DOI dan paper rujukan)
- Periode pengumpulan: merujuk ke paper asli dataset (lengkapi)
- Jumlah data per tahap: mentah 5.400 → drop NaN 5.396 → drop duplikat ... → final ...

Unduh `PRDECT-ID Dataset.csv` dan simpan di `data/raw/`.

## Struktur
```
data/raw, data/processed   dataset mentah (tidak di-commit) dan hasil olahan
notebooks/                 EDA dan eksperimen
experiments/               skrip eksperimen skenario
models/                    pipeline tersimpan (joblib)
preprocessing.py           fungsi preprocessing (dipakai train dan app)
train.py                   melatih pipeline dan menyimpan artefak
app.py                     prototipe Streamlit
results.csv                rekap semua skenario pengujian
docs/                      jobdesc dan alur kerja tim
screenshots/               tangkapan layar prototipe untuk laporan
```

## Cara menjalankan
```
python -m venv venv && source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
python train.py --csv "data/raw/PRDECT-ID Dataset.csv" --k 5
streamlit run app.py
```

## Dashboard
`app.py` (halaman) dan `ui.py` (tema, CSS, komponen) membentuk dashboard lima halaman:
Overview, Cluster Exploration, Review Analyzer (satu ulasan dan unggah CSV), Model Evaluation, dan Data Explorer.
Dashboard hanya membaca `models/artifacts.joblib`, `data/processed/clustered.csv`, dan `results.csv`; tidak ada training ulang.
Tema ada di `.streamlit/config.toml`. Fitur yang dihitung sekali disimpan di `data/processed/features.npz` (tidak di-commit).

## Skenario pengujian
| Kode | Skenario | Penanggung jawab |
|---|---|---|
| S1 | Variasi preprocessing | ... |
| S2 | Perbandingan metode ekstraksi fitur | ... |
| S3 | Perbandingan algoritma dan variasi k | ... |

## Atribusi
Daftar kode, notebook, atau kamus (misalnya kamus slang) yang diadaptasi dari sumber lain:
- (isi di sini)
