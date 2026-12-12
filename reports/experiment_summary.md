# Laporan Eksperimen & Dokumentasi Model Development (ML Engineer 1)

- **PIC:** Dinda Zahra (ML Engineer 1 — Model Development)
- **Handoff ke:** Grace Tampubolon (ML Engineer 2 — Model Evaluation) & Role 6 (Integrasi Streamlit)
- **Lingkungan Training & Export:** Google Colab GPU Tesla T4 (15 GB VRAM, 12,7 GB RAM, `scikit-learn 1.10.0`, `xgboost 3.4.1`, `joblib 1.6.0`)
- **Dataset Sumber:** `data/processed/train_clean.parquet` (3.000.888 baris × 15 kolom) & `data/processed/test_clean.parquet` (28.512 baris × 14 kolom)

---

## 1. Pemahaman Dataset & Implikasi ke Modeling

Ringkasan dari [`reports/data_eda_summary.json`](data_eda_summary.json):
- **Skala seri waktu:** 54 toko × 33 kategori produk (`family`) = **1.782 deret waktu paralel**.
- **Rentang tanggal:** Train `2013-01-01` s.d. `2017-08-15`; Test `2017-08-16` s.d. `2017-08-31` (**horizon prediksi = 16 hari**).
- **Distribusi target `sales`:** Sangat miring ke kanan (*right-skewed*) — median `11,0`, rata-rata `357,78`, persentil ke-95 `1.965,0`, maksimum `124.717,0`, dengan rasio penjualan nol sebesar **31,30%** (menurun dari 50,45% di 2013 menjadi 15,09% di 2017 seiring pembukaan toko baru).
- **Implikasi modeling:**
  1. Target `sales` ditransformasikan dengan **`log1p(sales)`** dan dibalikkan dengan **`clip(expm1(y_hat), 0, None)`** (`src.features.clip_expm1`) agar model tidak bias terhadap *outlier* dan tidak pernah menghasilkan prediksi negatif.
  2. Dilakukan eksperimen pembanding rentang historis **2015–2017 (recent)** vs **2013–2017 (full)** untuk mengukur dampak pergeseran rasio nol pada tahun-tahun awal.

---

## 2. Desain Feature Engineering Bebas Data Leakage (`src/features.py`)

Total **46 fitur** (6 kategorikal + 40 numerik) dibangun di fungsi bersama `src.features.build_features(df, horizon=16)`:
- **Aturan anti-leakage ketat:** Karena horizon prediksi `test_clean.parquet` adalah **16 hari**, seluruh fitur berbasis target `sales` (*lag* dan *rolling statistics*) digeser **minimal 16 hari ke belakang** per pasangan `(store_nbr, family)`:
  - *Lag harian/mingguan:* `sales_lag_16`, `sales_lag_21`, `sales_lag_28`, `sales_lag_35`, `sales_lag_42`, `sales_lag_56`.
  - *Same-weekday seasonal average:* `sales_same_dow_mean_4w` = rata-rata `lag_21, 28, 35, 42` (seluruhnya jatuh di hari-dalam-minggu yang sama dan aman untuk horizon 16 hari).
  - *Rolling statistics (di atas `sales.shift(16)`):* `sales_roll_mean_7/14/28`, `sales_roll_std_14/28`, `sales_roll_max_14`, dan `sales_zero_ratio_28`.
- **Fitur eksogen & kalender (diketahui ke depan pada `test_clean.parquet`):** `year`, `month`, `day`, `dayofweek`, `dayofyear`, `weekofyear`, `is_weekend`, `is_month_start`, `is_month_end`, encoding siklikal (`dow_sin/cos`, `month_sin/cos`), `time_idx`, `log_onpromotion`, `has_promotion`, `promo_roll_mean_7`, `promo_lag_7`, `oil_roll_mean_7`, `oil_diff_7`, serta fitur domain Role 1 (`is_holiday`, `is_workday`, `is_payday`, `is_earthquake_period`).

---

## 3. Kontrak Split Kronologis (Pembagian ML Eng 1 vs ML Eng 2)

| Partisi | Rentang Tanggal | Jumlah Baris | Kegunaan |
| :--- | :--- | ---: | :--- |
| **Train (Recent)** | `2015-01-01` s.d. `2017-07-15` | 1.648.350 | Training utama eksperimen & tuning (ML Eng 1) |
| **Train (Full)** | `2013-01-01` s.d. `2017-07-15` | 2.945.646 | Eksperimen ablasi rentang historis (ML Eng 1) |
| **Dev-Validation** | `2017-07-16` s.d. `2017-07-31` (16 hari) | 28.512 | Pemilihan hyperparameter & *early stopping* (ML Eng 1) |
| **Holdout (Untouched)** | `2017-08-01` s.d. `2017-08-15` (15 hari) | 26.730 | **TIDAK DISENTUH saat tuning** — khusus evaluasi independen & *error analysis* oleh **Grace (ML Eng 2)** |
| **Test (Inference)** | `2017-08-16` s.d. `2017-08-31` (16 hari) | 28.512 | Prediksi akhir / deployment |

---

## 4. Ringkasan 19 Eksperimen (Pada Chronological Dev-Validation)

Log lengkap tersedia di [`reports/experiment_logs.csv`](experiment_logs.csv).

| Experiment ID | Model Family | Stage | Window | Target Transform | Dev MAE | Dev RMSE | Dev WAPE (%) | Dev RMSLE | Durasi (s) | Disimpan? |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `EXP01_baseline_seasonal_naive` | Baseline | baseline | 2015–2017 | none | 88,95 | 327,51 | 18,58% | 0,5385 | 0,02 | `baseline_seasonal_naive.joblib` |
| `EXP02_baseline_dow_ma4w` | Baseline | baseline | 2015–2017 | none | 67,54 | 234,85 | 14,10% | 0,4539 | 0,02 | `baseline_moving_avg_dow.joblib` |
| `EXP03_ridge_raw_a1` | Linear/Ridge | baseline | 2015–2017 | none | 89,05 | 242,35 | 18,60% | 1,7217 | 39,97 | — |
| `EXP04_ridge_log1p_a1` | Linear/Ridge | tuning | 2015–2017 | log1p (raw lags) | 466,95 | 4.723,30 | 97,52% | 0,6475 | 29,13 | — |
| `EXP05_ridge_log1p_a10` | Linear/Ridge | tuning | 2015–2017 | log1p (raw lags) | 467,58 | 4.731,61 | 97,65% | 0,6476 | 29,54 | — |
| `EXP06_ridge_log1p_a100` | Linear/Ridge | tuning | 2015–2017 | log1p (raw lags) | 473,26 | 4.805,79 | 98,83% | 0,6479 | 29,92 | — |
| `EXP06b_ridge_loglog_a1` | Linear/Ridge | tuning | 2015–2017 | log-log | 86,20 | 366,56 | 18,00% | 0,4410 | 28,42 | — |
| `EXP06c_ridge_loglog_a10` | Linear/Ridge | tuning | 2015–2017 | log-log | 86,19 | 366,46 | 18,00% | 0,4410 | 28,19 | — |
| `EXP06d_ridge_loglog_a100` | Linear/Ridge | tuning | 2015–2017 | log-log | 86,09 | 365,44 | 17,98% | 0,4407 | 29,41 | `candidate_ridge_tuned.joblib` |
| `EXP07_rf_default` | RandomForest | default | 2015–2017 | log1p | 64,65 | 223,45 | 13,50% | 0,4167 | 398,65 | — |
| `EXP08_rf_tune_d16_leaf5` | RandomForest | tuning | 2015–2017 | log1p | 63,54 | 220,84 | 13,27% | 0,4154 | 582,16 | — |
| `EXP09_rf_tune_d18_leaf15` | RandomForest | tuning | 2015–2017 | log1p | 62,44 | 218,91 | 13,04% | 0,4107 | 698,49 | `candidate_rf_tuned.joblib` |
| `EXP10_rf_tune_d14_leaf20` | RandomForest | tuning | 2015–2017 | log1p | 63,71 | 221,93 | 13,31% | 0,4126 | 871,48 | — |
| `EXP11_xgb_default` | XGBoost | default | 2015–2017 | log1p | 63,84 | 226,31 | 13,33% | 0,4050 | 10,89 | — |
| `EXP12_xgb_tune_d8_lr005` | XGBoost | tuning | 2015–2017 | log1p | 58,40 | 211,75 | 12,20% | 0,3984 | 36,11 | — |
| `EXP13_xgb_tune_d10_lr004` | XGBoost | tuning | 2015–2017 | log1p | **57,56** | 210,94 | **12,02%** | 0,3956 | 49,90 | — |
| `EXP14_xgb_tune_d7_lr003_reg` | XGBoost | tuning | 2015–2017 | log1p | 59,37 | 213,65 | 12,40% | 0,3973 | 40,37 | — |
| `EXP15_xgb_tune_d9_lr005_mcw5` | XGBoost | tuning | 2015–2017 | log1p | 58,71 | 213,61 | 12,26% | 0,3968 | 29,15 | — |
| **`EXP16_xgb_best_full_2013_2017`** | **XGBoost** | **ablation** | **2013–2017** | **log1p** | **57,74** | **208,32** | **12,06%** | **0,3941** | **87,00** | **`candidate_xgb_tuned.joblib`** |

### Temuan Kunci dari Eksperimen
1. **Perbaikan kritis pada Ridge Regression (EXP04–06 → EXP06b–06d):** Melatih model linear dengan target `log1p(sales)` menggunakan fitur lag skala mentah menyebabkan ekstrapolasi berlebih saat `expm1()` (`WAPE 97,5%`, `RMSE 4.723`). Menerapkan transformasi `log1p` pada fitur lag/rolling penjualan (pendekatan *log-log* di dalam pipeline Ridge) langsung memperbaiki error secara drastis menjadi **`WAPE 17,98%` dan `RMSLE 0,4407`** (mengungguli kedua baseline secara RMSLE).
2. **Hyperparameter tuning Random Forest:** Kedalaman lebih tinggi (`max_depth=18`) dengan regularisasi daun (`min_samples_leaf=15`) dan `max_features=0.5` (`EXP09`) menekan RMSLE dari `0,4167` → `0,4107` dan WAPE dari `13,50%` → `13,04%`, dengan ukuran model tetap terkontrol (`44,07 MB`, di bawah batas 100 MB GitHub).
3. **Hyperparameter tuning & ablasi historis XGBoost:** Tuning `max_depth=10`, `learning_rate=0.04`, `min_child_weight=20`, `reg_alpha=1.0`, `reg_lambda=5.0`, `subsample=0.8`, `colsample_bytree=0.75` menurunkan dev-val MAE dari `63,84` → `57,56` dan RMSLE dari `0,4050` → `0,3956`. Melatih konfigurasi terbaik pada rentang penuh **2013–2017 (`EXP16`, 1.209 pohon)** semakin memperbaiki RMSE (`208,32`) dan RMSLE (**`0,3941`**), sekaligus tetap ringkas (**`22,27 MB`**) dan cepat dilatih di GPU T4 (87 detik).
4. **Top 5 Fitur Paling Berpengaruh (XGBoost Tuned):** `sales_roll_mean_7` (50,5%), `sales_same_dow_mean_4w` (16,4%), `sales_lag_21` (15,5%), `sales_roll_mean_14` (3,3%), `sales_lag_56` (2,0%), diikuti `promo_roll_mean_7` (1,2%) dan `sales_zero_ratio_28` (1,0%).

![Perbandingan Kandidat Model](fig_candidate_comparison.png)
![Top 15 Feature Importance XGBoost](fig_xgb_feature_importance.png)

---

## 5. Daftar Artefak & Panduan Handoff untuk ML Engineer 2 (Grace)

Seluruh kandidat model tersimpan di folder `models/` dengan konfigurasi lengkap di [`models/model_configs.json`](../models/model_configs.json):
- `models/baseline_seasonal_naive.joblib` (0,001 MB)
- `models/baseline_moving_avg_dow.joblib` (0,001 MB)
- `models/candidate_ridge_tuned.joblib` (0,005 MB)
- `models/candidate_rf_tuned.joblib` (46,654 MB)
- `models/candidate_xgb_tuned.joblib` (22,266 MB — menggunakan serialisasi UBJSON lintas-OS `src.portable_xgb.PortableXGBRegressor` dengan `device="cpu"` sehingga aman di-load di Windows, macOS, Linux, maupun Streamlit Cloud tanpa GPU)
- `models/model_metrics.csv` (tabel ringkasan metrik seluruh kandidat model)

### Contoh Kode Evaluasi Independen di `03b_model_evaluation.ipynb` (untuk Grace)

```python
import json
from pathlib import Path
import joblib
import pandas as pd
from src.features import ALL_FEATURES, SPLIT_CONFIG, build_features, compute_forecast_metrics

# 1. Load data bersih & bangun fitur bersama (bebas data leakage)
train_clean = pd.read_parquet("data/processed/train_clean.parquet")
df_feat = build_features(train_clean, horizon=16)

# 2. Ambil periode HOLDOUT (2017-08-01 s.d. 2017-08-15) yang belum pernah disentuh saat tuning
holdout = df_feat[
    (df_feat["date"] >= SPLIT_CONFIG["holdout_start"])
    & (df_feat["date"] <= SPLIT_CONFIG["holdout_end"])
].copy()

X_holdout = holdout[ALL_FEATURES]
y_holdout = holdout["sales"].to_numpy()

# 3. Evaluasi seluruh kandidat model secara seragam
with open("models/model_configs.json") as f:
    cfg = json.load(f)

results = []
for name, meta in cfg["candidate_models"].items():
    model = joblib.load(meta["file"])
    preds = model.predict(X_holdout)
    metrics = compute_forecast_metrics(y_holdout, preds)
    results.append({"model": name, "family": meta["model_family"], **metrics, "size_mb": meta["size_mb"]})

eval_df = pd.DataFrame(results).sort_values("rmsle")
display(eval_df)
```
