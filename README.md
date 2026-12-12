# UMKM Insight & Forecasting

Proyek analisis dan peramalan penjualan UMKM berbasis dataset Store Sales Time Series Forecasting (Kaggle), disusun dengan struktur standar agar kolaborasi tim berjalan tanpa konflik.

## 1. Struktur Folder

```text
umkm-insight-forecasting/
├── data/
│   ├── raw/            # Data mentah dari Kaggle (tidak di-push ke GitHub)
│   └── processed/      # Dataset bersih siap pakai (hasil Role 1)
├── src/
│   ├── features.py     # Shared feature engineering bebas data leakage (46 fitur, horizon 16 hari)
│   ├── baselines.py    # Baseline estimator kompatibel scikit-learn
│   ├── portable_xgb.py # Wrapper XGBoost lintas-OS berbasis UBJSON
│   └── train_models.py # Pipeline training & hyperparameter tuning (ML Engineer 1)
├── models/
│   ├── candidate_xgb_tuned.joblib      # Model terbaik sementara (22,27 MB, CPU-safe & lintas-OS)
│   ├── candidate_rf_tuned.joblib       # Kandidat Random Forest tuned (46,65 MB)
│   ├── candidate_ridge_tuned.joblib    # Kandidat Ridge Regression log-log tuned (0,005 MB)
│   ├── baseline_moving_avg_dow.joblib  # Baseline 4-Week Same-Weekday MA
│   ├── baseline_seasonal_naive.joblib  # Baseline Seasonal Naive (Lag-21)
│   ├── model_metrics.csv               # Tabel ringkasan metrik kandidat model
│   └── model_configs.json              # Konfigurasi fitur, split & hyperparameter lengkap
├── notebooks/
│   ├── 01_data_cleaning_merging.ipynb  # Role 1: Selesai (Data Cleaning, Domain & Merging)
│   ├── 02_eda_feature_eng.ipynb        # Role 2: EDA & Feature Engineering
│   ├── 03a_model_development.ipynb     # ML Engineer 1: Selesai (Model Development & Tuning)
│   └── 03_modeling.ipynb               # ML Engineer 2: Evaluasi, Backtesting & Finalisasi
├── reports/
│   ├── experiment_summary.md           # Laporan lengkap 19 eksperimen & panduan handoff
│   ├── experiment_logs.csv             # Log detail 19 eksperimen
│   ├── data_eda_summary.json           # Ringkasan statistik dataset bersih
│   └── fig_*.png                       # Grafik perbandingan model & feature importance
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

## 3. Hasil Model Development & Tuning (ML Engineer 1 — Dinda Zahra)

Pengembangan baseline, eksperimen 19 konfigurasi, dan *hyperparameter tuning* telah selesai dijalankan pada **Google Colab GPU Tesla T4** menggunakan `data/processed/train_clean.parquet` melalui `src/train_models.py` dan didokumentasikan di `notebooks/03a_model_development.ipynb` serta `reports/experiment_summary.md`.

- **Feature engineering bebas *data leakage* (`src/features.py`):** 46 fitur (kalender, siklikal, promosi, harga minyak, fitur domain Role 1, serta lag/rolling penjualan dengan `shift >= 16` hari sesuai horizon `test_clean.parquet`).
- **Kontrak split kronologis:**
  - *Train:* `2015-01-01` s.d. `2017-07-15` *(dan ablasi full `2013-01-01` s.d. `2017-07-15`)*
  - *Dev-Validation (tuning ML Eng 1):* `2017-07-16` s.d. `2017-07-31` (16 hari)
  - *Holdout (untouched, khusus evaluasi independen & backtesting ML Eng 2):* `2017-08-01` s.d. `2017-08-15` (15 hari)

### Ringkasan Performa Kandidat Model (Chronological Dev-Validation)

| Kandidat Model | Eksperimen | Dev MAE | Dev RMSE | Dev WAPE | Dev RMSLE | Ukuran File | Artefak (`models/`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **XGBoost Regressor (Tuned)** *(Terbaik Sementara)* | `EXP16_xgb_best_full_2013_2017` | **57,74** | **208,32** | **12,06%** | **0,3941** | 22,27 MB | `candidate_xgb_tuned.joblib` |
| **Random Forest Regressor (Tuned)** | `EXP09_rf_tune_d18_leaf15` | 62,58 | 219,20 | 13,07% | 0,4105 | 46,65 MB | `candidate_rf_tuned.joblib` |
| **Ridge Regression (Log-Log Tuned)** | `EXP06d_ridge_loglog_a100` | 86,08 | 365,40 | 17,98% | 0,4407 | 0,005 MB | `candidate_ridge_tuned.joblib` |
| **Baseline — 4W Same-Weekday MA** | `EXP02_baseline_dow_ma4w` | 67,54 | 234,85 | 14,10% | 0,4539 | 0,001 MB | `baseline_moving_avg_dow.joblib` |
| **Baseline — Seasonal Naive (Lag-21)** | `EXP01_baseline_seasonal_naive` | 88,95 | 327,51 | 18,58% | 0,5385 | 0,001 MB | `baseline_seasonal_naive.joblib` |

> **Catatan kolaborasi & kompatibilitas:**
> - Seluruh file model berukuran `< 50 MB` (aman di bawah batas 100 MB GitHub), diekspor pada `scikit-learn 1.10.0` + `xgboost 3.4.1`, dan `candidate_xgb_tuned.joblib` memakai serialisasi UBJSON lintas-OS (`src/portable_xgb.py`) sehingga aman di-load di Windows, macOS, Linux, maupun Streamlit Cloud tanpa GPU.
> - Tabel metrik lengkap tersedia di `models/model_metrics.csv` dan `reports/experiment_logs.csv`; contoh kode evaluasi Holdout untuk ML Engineer 2 tersedia di `reports/experiment_summary.md`.

## 4. Setup Lingkungan Kerja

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

## 5. Aturan Git & Akses Data Mentah

- `.gitignore` memblokir `data/raw/`, `*.zip`, `train.csv`, `test.csv`, dan `transactions.csv` agar tidak terkena batas keras 100 MB per file di GitHub.
- Setiap role bekerja di notebook/file masing-masing untuk menghindari merge conflict.
- Jika memerlukan data mentah asli (`train.csv`, `test.csv`, `transactions.csv`, dll.), silakan cek dan unduh melalui folder Google Drive tim: [Dataset Google Drive](https://drive.google.com/drive/folders/1Xj7vP4sMOqEVLjPamKmYUC0o6Gkb8NKg).
