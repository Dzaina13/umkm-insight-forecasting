"""Leakage-free shared feature engineering & chronological split utilities.

Digunakan bersama oleh:
- ML Engineer 1 (Dinda Zahra): Model Development & Hyperparameter Tuning
- ML Engineer 2 (Grace Tampubolon): Chronological Validation, Backtesting & Evaluation
- Role 6 (Streamlit Integration): Live Inference pada dashboard
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

# Horizon prediksi sesuai test_clean.parquet (2017-08-16 s.d. 2017-08-31 = 16 hari)
FORECAST_HORIZON_DAYS: int = 16

# Kontrak split kronologis standar (disepakati agar tidak terjadi data leakage)
SPLIT_CONFIG = {
    "train_full_start": "2013-01-01",
    "train_recent_start": "2015-01-01",
    "train_end": "2017-07-15",
    "dev_val_start": "2017-07-16",
    "dev_val_end": "2017-07-31",  # 16 hari (untuk tuning & early stopping ML Eng 1)
    "holdout_start": "2017-08-01",
    "holdout_end": "2017-08-15",  # 15 hari (reserved untuk evaluasi independen ML Eng 2)
    "test_start": "2017-08-16",
    "test_end": "2017-08-31",     # 16 hari (inferensi akhir / kompetisi)
}

CATEGORICAL_FEATURES: List[str] = [
    "store_nbr",
    "family",
    "city",
    "state",
    "type",
    "cluster",
]

NUMERIC_FEATURES: List[str] = [
    # Fitur asal (Role 1)
    "onpromotion",
    "dcoilwtico",
    "is_holiday",
    "is_workday",
    "is_payday",
    "is_earthquake_period",
    # Kalender & siklikal
    "year",
    "month",
    "day",
    "dayofweek",
    "dayofyear",
    "weekofyear",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "time_idx",
    # Fitur promosi & makro (aman karena tersedia di test_clean)
    "log_onpromotion",
    "has_promotion",
    "promo_roll_mean_7",
    "promo_lag_7",
    "oil_roll_mean_7",
    "oil_diff_7",
    # Target lag & rolling (semua shift >= 16 hari -> bebas data leakage!)
    "sales_lag_16",
    "sales_lag_21",
    "sales_lag_28",
    "sales_lag_35",
    "sales_lag_42",
    "sales_lag_56",
    "sales_same_dow_mean_4w",
    "sales_roll_mean_7",
    "sales_roll_mean_14",
    "sales_roll_mean_28",
    "sales_roll_std_14",
    "sales_roll_std_28",
    "sales_roll_max_14",
    "sales_zero_ratio_28",
]

ALL_FEATURES: List[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES


DEFAULT_ORIGIN_DATE: str = "2013-01-01"


def build_features(
    df: pd.DataFrame,
    horizon: int = FORECAST_HORIZON_DAYS,
    origin_date: Optional[str] = DEFAULT_ORIGIN_DATE,
) -> pd.DataFrame:
    """Bangun fitur time-series bebas data leakage untuk data penjualan toko.

    Aturan anti-leakage:
    - Semua fitur lag dan rolling berbasis `sales` di-shift minimal `horizon` hari
      (default 16 hari) per pasangan `(store_nbr, family)`.
    - Fitur `sales_same_dow_mean_4w` merata-ratakan lag 21, 28, 35, 42 hari
      (semuanya >= 16 hari ke belakang dan jatuh pada hari-dalam-minggu yang sama).
    - Jika `df` adalah gabungan `[train_clean, test_clean]` (dengan `sales=NaN` di test),
      semua fitur lag/rolling pada periode test otomatis terisi dari riwayat train!

    Parameters
    ----------
    df : pd.DataFrame
        Dataset hasil cleaning Role 1 (train saja atau concat train + test).
    horizon : int, default=16
        Minimum shift untuk fitur berbasis target `sales`.
    origin_date : str, optional
        Tanggal awal referensi untuk `time_idx` (default: tanggal minimum dataset).

    Returns
    -------
    pd.DataFrame
        Salinan dataframe dengan kolom fitur baru yang sudah di-downcast (hemat RAM).
    """
    if horizon < 1:
        raise ValueError("horizon harus >= 1")

    data = df.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    # 1. Fitur kalender & siklikal
    dt = data["date"].dt
    data["year"] = dt.year.astype("int16")
    data["month"] = dt.month.astype("int8")
    data["day"] = dt.day.astype("int8")
    data["dayofweek"] = dt.dayofweek.astype("int8")
    data["dayofyear"] = dt.dayofyear.astype("int16")
    data["weekofyear"] = dt.isocalendar().week.astype("int8")
    data["is_weekend"] = (data["dayofweek"] >= 5).astype("int8")
    data["is_month_start"] = dt.is_month_start.astype("int8")
    data["is_month_end"] = dt.is_month_end.astype("int8")

    data["dow_sin"] = np.sin(2.0 * np.pi * data["dayofweek"] / 7.0).astype("float32")
    data["dow_cos"] = np.cos(2.0 * np.pi * data["dayofweek"] / 7.0).astype("float32")
    data["month_sin"] = np.sin(2.0 * np.pi * data["month"] / 12.0).astype("float32")
    data["month_cos"] = np.cos(2.0 * np.pi * data["month"] / 12.0).astype("float32")

    ref_date = pd.Timestamp(origin_date) if origin_date else data["date"].min()
    data["time_idx"] = (data["date"] - ref_date).dt.days.astype("int16")

    # 2. Fitur makro minyak (per tanggal unik agar sangat cepat & hemat memori)
    oil_daily = (
        data[["date", "dcoilwtico"]]
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    oil_daily["oil_roll_mean_7"] = (
        oil_daily["dcoilwtico"].rolling(7, min_periods=1).mean().astype("float32")
    )
    oil_daily["oil_diff_7"] = (
        oil_daily["dcoilwtico"].diff(7).fillna(0.0).astype("float32")
    )
    data = data.merge(
        oil_daily[["date", "oil_roll_mean_7", "oil_diff_7"]],
        on="date",
        how="left",
    )

    # 3. Fitur promosi (diketahui ke depan pada test_clean)
    data["log_onpromotion"] = np.log1p(data["onpromotion"].clip(lower=0)).astype("float32")
    data["has_promotion"] = (data["onpromotion"] > 0).astype("int8")

    grp = data.groupby(["store_nbr", "family"], observed=True, sort=False)

    data["promo_lag_7"] = grp["onpromotion"].shift(7).fillna(0).astype("float32")
    data["promo_roll_mean_7"] = (
        grp["onpromotion"]
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
        .astype("float32")
    )

    # 4. Fitur target lag & rolling (semua >= horizon hari -> bebas leakage)
    if "sales" in data.columns:
        lag_days = sorted({horizon, 21, 28, 35, 42, 56})
        for lag in lag_days:
            col_name = f"sales_lag_{lag}"
            data[col_name] = grp["sales"].shift(lag).astype("float32")

        # Rata-rata 4 minggu terakhir di hari-dalam-minggu yang sama (lag 21, 28, 35, 42)
        same_dow_cols = ["sales_lag_21", "sales_lag_28", "sales_lag_35", "sales_lag_42"]
        data["sales_same_dow_mean_4w"] = (
            data[same_dow_cols].mean(axis=1).astype("float32")
        )

        # Rolling stats dari sales yang sudah di-shift `horizon` hari
        shifted_sales = grp["sales"].shift(horizon)
        shifted_grp = shifted_sales.groupby(
            [data["store_nbr"], data["family"]], observed=True, sort=False
        )

        data["sales_roll_mean_7"] = shifted_grp.transform(
            lambda s: s.rolling(7, min_periods=1).mean()
        ).astype("float32")
        data["sales_roll_mean_14"] = shifted_grp.transform(
            lambda s: s.rolling(14, min_periods=1).mean()
        ).astype("float32")
        data["sales_roll_mean_28"] = shifted_grp.transform(
            lambda s: s.rolling(28, min_periods=1).mean()
        ).astype("float32")
        data["sales_roll_std_14"] = shifted_grp.transform(
            lambda s: s.rolling(14, min_periods=2).std()
        ).fillna(0.0).astype("float32")
        data["sales_roll_std_28"] = shifted_grp.transform(
            lambda s: s.rolling(28, min_periods=2).std()
        ).fillna(0.0).astype("float32")
        data["sales_roll_max_14"] = shifted_grp.transform(
            lambda s: s.rolling(14, min_periods=1).max()
        ).astype("float32")

        is_zero_shifted = (shifted_sales == 0).astype("float32")
        is_zero_shifted = is_zero_shifted.where(shifted_sales.notna(), np.nan)
        zero_grp = is_zero_shifted.groupby(
            [data["store_nbr"], data["family"]], observed=True, sort=False
        )
        data["sales_zero_ratio_28"] = zero_grp.transform(
            lambda s: s.rolling(28, min_periods=1).mean()
        ).fillna(0.0).astype("float32")

        # Pastikan lag_16 selalu ada walau horizon != 16
        if "sales_lag_16" not in data.columns:
            data["sales_lag_16"] = grp["sales"].shift(16).astype("float32")

        # Isi NaN pada awal seri (56 hari pertama) dengan 0.0 untuk kompatibilitas semua model
        lag_fill_cols = [
            "sales_lag_16",
            "sales_lag_21",
            "sales_lag_28",
            "sales_lag_35",
            "sales_lag_42",
            "sales_lag_56",
            "sales_same_dow_mean_4w",
            "sales_roll_mean_7",
            "sales_roll_mean_14",
            "sales_roll_mean_28",
            "sales_roll_max_14",
        ]
        for col in lag_fill_cols:
            data[col] = data[col].fillna(0.0).astype("float32")

    # Pastikan tipe kategorikal seragam (string/category) untuk encoder sklearn & XGBoost
    for col in CATEGORICAL_FEATURES:
        data[col] = data[col].astype(str)

    return data


def split_chronological(
    df_feat: pd.DataFrame,
    train_start: str = SPLIT_CONFIG["train_recent_start"],
    train_end: str = SPLIT_CONFIG["train_end"],
    dev_val_start: str = SPLIT_CONFIG["dev_val_start"],
    dev_val_end: str = SPLIT_CONFIG["dev_val_end"],
    holdout_start: str = SPLIT_CONFIG["holdout_start"],
    holdout_end: str = SPLIT_CONFIG["holdout_end"],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Bagi dataset secara kronologis ketat: Train, Dev-Val (tuning), Holdout (ML Eng 2)."""
    dates = pd.to_datetime(df_feat["date"])
    train_mask = (dates >= train_start) & (dates <= train_end)
    dev_mask = (dates >= dev_val_start) & (dates <= dev_val_end)
    holdout_mask = (dates >= holdout_start) & (dates <= holdout_end)
    return (
        df_feat.loc[train_mask].reset_index(drop=True),
        df_feat.loc[dev_mask].reset_index(drop=True),
        df_feat.loc[holdout_mask].reset_index(drop=True),
    )


def clip_expm1(y: np.ndarray) -> np.ndarray:
    """Inverse transform aman dari log1p dengan clipping non-negatif (>= 0)."""
    return np.clip(np.expm1(np.clip(y, -20.0, 20.0)), 0.0, None)


def compute_forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Hitung metrik standar forecasting (MAE, RMSE, WAPE, RMSLE)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)

    abs_err = np.abs(y_true - y_pred)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(abs_err) / denom) if denom > 0 else float("nan")
    rmsle = float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(np.clip(y_true, 0.0, None))) ** 2)))

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "wape": round(wape, 6),
        "wape_pct": round(wape * 100.0, 4),
        "rmsle": round(rmsle, 5),
    }
