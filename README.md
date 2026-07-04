# Eksperimen_SML_Andri-Darnius

Kriteria 1 Proyek Akhir **Membangun Sistem Machine Learning (MSML)** — eksperimen
dataset + otomatisasi preprocessing.

## Dataset

**Statlog (German Credit Data)** — UCI ML Repository
(https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data).
Klasifikasi biner *credit scoring*: 1000 nasabah, 20 fitur (kategorikal + numerik),
target `good`(1)/`bad`(0). Distribusi ~70% good / 30% bad.

## Struktur

```
Eksperimen_SML_Andri-Darnius/
├── .github/workflows/preprocessing.yml     # Actions: re-run preprocessing tiap push (Advance)
├── german_credit_raw/
│   └── german_credit_raw.csv               # data mentah
└── preprocessing/
    ├── Eksperimen_Andri-Darnius.ipynb      # eksperimen manual: load, EDA, preprocessing
    ├── automate_Andri-Darnius.py           # fungsi preprocess_data() -> data siap latih
    └── german_credit_preprocessing/        # output: train.csv & test.csv
```

## Preprocessing

`automate_Andri-Darnius.py` mengonversi langkah notebook menjadi satu fungsi:
hapus duplikat → petakan target ke 1/0 → one-hot encoding fitur kategorikal →
standarisasi fitur numerik (fit di train saja, hindari *data leakage*) →
split train/test 80:20 stratified.

## Menjalankan

```bash
pip install pandas scikit-learn
python preprocessing/automate_Andri-Darnius.py \
  --input german_credit_raw/german_credit_raw.csv \
  --out preprocessing/german_credit_preprocessing
```

Hasil: `train.csv` (800×49) & `test.csv` (200×49). GitHub Actions menjalankan
langkah yang sama otomatis tiap push dan mengunggah dataset hasil sebagai artifact.
