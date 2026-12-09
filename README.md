# UMKM Insight & Forecasting

Proyek analisis dan peramalan penjualan UMKM berbasis dataset Store Sales Time Series Forecasting (Kaggle), disusun dengan struktur standar agar kolaborasi tim berjalan tanpa konflik.

## 1. Struktur Folder

```text
umkm-insight-forecasting/
├── data/
│   ├── raw/            # Data mentah dari Kaggle (JANGAN di-push ke GitHub)
│   └── processed/      # Hasil cleaning (.parquet & sample_store1_streamlit.csv)
├── notebooks/
│   ├── 01_data_cleaning_merging.ipynb  # Role 1: Data Cleaning, Domain & Merging
│   ├── 02_eda_feature_eng.ipynb        # Role 2: EDA & Feature Engineering
│   └── 03_modeling.ipynb               # Tim Modeling: Training & Evaluasi
├── app/
│   └── app.py          # Aplikasi dashboard Streamlit
├── .gitignore
├── requirements.txt
└── README.md
```

## 2. Setup Lingkungan & GitHub

1. Buat dan aktifkan virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Ekstrak `store-sales-time-series-forecasting.zip` ke `data/raw/`.
4. Jalankan notebook `notebooks/01_data_cleaning_merging.ipynb` untuk menghasilkan 3 file di `data/processed/`:
   - `train_clean.parquet`
   - `test_clean.parquet`
   - `sample_store1_streamlit.csv` (~5.000 baris terakhir toko 1 untuk pengembangan UI Streamlit Cloud)
5. Jalankan Streamlit:
   ```bash
   streamlit run app/app.py
   ```

## 3. Aturan Git Tim

- `.gitignore` memblokir `data/raw/`, `*.zip`, `train.csv`, `test.csv`, dan `transactions.csv` agar tidak terkena batas keras 100 MB per file di GitHub (`train.csv` berukuran ~121,8 MB).
- `transactions.csv` hanya digunakan untuk EDA dan tidak digabung ke fitur utama modeling karena tidak tersedia di `test.csv`.
- Setiap role bekerja di notebook/file masing-masing untuk menghindari merge conflict.
