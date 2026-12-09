# UMKM Insight & Forecasting

Proyek analisis dan peramalan penjualan UMKM berbasis dataset Store Sales Time Series Forecasting (Kaggle), disusun dengan struktur standar agar kolaborasi tim berjalan tanpa konflik.

## 1. Struktur Folder

```text
umkm-insight-forecasting/
├── data/
│   ├── raw/            # Data mentah dari Kaggle (tidak di-push ke GitHub)
│   └── processed/      # Dataset bersih siap pakai (hasil Role 1)
├── notebooks/
│   ├── 01_data_cleaning_merging.ipynb  # Role 1: Selesai (Data Cleaning, Domain & Merging)
│   ├── 02_eda_feature_eng.ipynb        # Role 2: EDA & Feature Engineering
│   └── 03_modeling.ipynb               # Tim Modeling: Training & Evaluasi
├── app/
│   └── app.py          # Aplikasi dashboard Streamlit
├── .gitignore
├── requirements.txt
└── README.md
```

## 2. Dataset Siap Pakai (`data/processed/`)

Proses cleaning, penggabungan tabel (merging), penambahan fitur domain, dan optimasi memori **sudah selesai dijalankan**  melalui `notebooks/01_data_cleaning_merging.ipynb`.

Output yang tersedia di `data/processed/`:
- **`train_clean.parquet`** (`3.000.888` baris × `15` kolom, ~22,2 MB) — data latih bersih dan ter-merge untuk Role 2 dan tim modeling.
- **`test_clean.parquet`** (`28.512` baris × `14` kolom, ~0,2 MB) — data uji bersih dan ter-merge untuk inferensi modeling.
- **`sample_store1_streamlit.csv`** (`5.000` baris terakhir toko 1) — sampel ringan untuk Role 3–6 mengembangkan UI Streamlit Cloud.

### Ringkasan Hasil Cleaning & Merging (Role 1)
- **Skema kolom:** `id`, `date`, `store_nbr`, `family`, `sales` *(khusus train)*, `onpromotion`, `city`, `state`, `type`, `cluster`, `dcoilwtico`, `is_holiday`, `is_workday`, `is_payday`, `is_earthquake_period`.
- **Aturan cleaning:** `date` bertipe `datetime64`, `sales` bertipe `float32` dengan `clip(lower=0)`, `onpromotion` dipertahankan sebagai jumlah (`count`).
- **Data pendukung:** `oil.csv` di-reindex ke seluruh rentang tanggal `train`–`test` (1.704 hari) dan diisi interpolasi linear + `bfill()`/`ffill()`. Data `holidays_events.csv` membuang `transferred == True`, memisahkan `Work Day` (`is_workday`), dan mengambil libur `National` unik per tanggal (`is_holiday`).
- **Fitur domain:** `is_payday` (tanggal 15 dan akhir bulan) serta `is_earthquake_period` (`2016-04-16` s.d. `2016-05-15`).
- **Validasi & memori:** `len(train_clean) == len(train)`, `len(test_clean) == len(test)`, total missing value `0`, numerik di-downcast (`int8`/`int16`/`int32`, `float32`), dan kolom teks berulang (`family`, `city`, `state`, `type`) bertipe `category`.
- **Catatan `transactions.csv`:** Sengaja tidak digabung ke dataset utama karena tidak tersedia di `test.csv` (jika diperlukan untuk EDA tambahan, gunakan file terpisah dari Kaggle di `data/raw/`).

## 3. Setup Lingkungan Kerja

1. Clone repository dan masuk ke folder proyek:
   ```bash
   git clone https://github.com/Dzaina13/umkm-insight-forecasting.git
   cd umkm-insight-forecasting
   ```
2. Buat dan aktifkan virtual environment, lalu install dependensi:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Mulai bekerja langsung dari `data/processed/` sesuai role masing-masing:
   ```python
   import pandas as pd

   train_clean = pd.read_parquet("data/processed/train_clean.parquet")
   test_clean = pd.read_parquet("data/processed/test_clean.parquet")
   ```
4. Untuk menjalankan kerangka dashboard Streamlit:
   ```bash
   streamlit run app/app.py
   ```

## 4. Aturan Git & Akses Data Mentah

- `.gitignore` memblokir `data/raw/`, `*.zip`, `train.csv`, `test.csv`, dan `transactions.csv` agar tidak terkena batas keras 100 MB per file di GitHub.
- Setiap role bekerja di notebook/file masing-masing untuk menghindari merge conflict.
- Jika memerlukan data mentah asli (`train.csv`, `test.csv`, `transactions.csv`, dll.), silakan cek dan unduh melalui folder Google Drive tim: [Dataset Google Drive](https://drive.google.com/drive/folders/1Xj7vP4sMOqEVLjPamKmYUC0o6Gkb8NKg).
