"""Model Development, Training & Hyperparameter Tuning Pipeline (ML Engineer 1 - Dinda Zahra).

Menjalankan seluruh tugas ML Engineer 1:
1. Memahami output EDA & membuat ringkasan statistik dataset bersih (`reports/data_eda_summary.json`).
2. Menentukan baseline models (Seasonal Naive, 4-Week Same-Weekday Moving Average, Linear/Ridge).
3. Mengembangkan kandidat model forecasting (Random Forest & XGBoost).
4. Melakukan eksperimen (perbandingan rentang historis, transformasi target log1p, default vs tuned).
5. Melakukan hyperparameter tuning menggunakan strict chronological Dev-Validation split
   (2017-07-16 s.d. 2017-07-31) tanpa menyentuh Holdout set (2017-08-01 s.d. 2017-08-15)
   yang disiapkan untuk evaluasi independen oleh ML Engineer 2 (Grace).
6. Menyimpan kandidat model (`.joblib`, terkompresi agar < 100 MB untuk GitHub & Streamlit)
   beserta konfigurasi lengkap (`models/model_configs.json`).
7. Mendokumentasikan seluruh hasil eksperimen (`reports/experiment_logs.csv` & `.json`).
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

# Pastikan modul `src` bisa diimpor baik dijalankan dari root repo maupun dari Colab `/content`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.baselines import ColumnLookupBaseline
from src.portable_xgb import PortableXGBRegressor
from src.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    FORECAST_HORIZON_DAYS,
    NUMERIC_FEATURES,
    SPLIT_CONFIG,
    build_features,
    clip_expm1,
    compute_forecast_metrics,
    split_chronological,
)


def detect_xgb_device() -> str:
    """Deteksi apakah GPU CUDA tersedia untuk mempercepat training XGBoost."""
    try:
        X_tmp = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        y_tmp = np.array([1.0, 2.0], dtype=np.float32)
        m = xgb.XGBRegressor(n_estimators=2, tree_method="hist", device="cuda")
        m.fit(X_tmp, y_tmp)
        return "cuda"
    except Exception:
        return "cpu"


SKEWED_SALES_FEATURES = [
    c for c in NUMERIC_FEATURES
    if c.startswith("sales_") and c != "sales_zero_ratio_28"
]
OTHER_NUMERIC_FEATURES = [c for c in NUMERIC_FEATURES if c not in SKEWED_SALES_FEATURES]


def build_linear_preprocessor(log_sales_lags: bool = False) -> ColumnTransformer:
    if not log_sales_lags:
        return ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32),
                    CATEGORICAL_FEATURES,
                ),
                (
                    "num",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    NUMERIC_FEATURES,
                ),
            ],
            remainder="drop",
        )

    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32),
                CATEGORICAL_FEATURES,
            ),
            (
                "skewed_sales",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("log1p", FunctionTransformer(np.log1p, validate=False)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                SKEWED_SALES_FEATURES,
            ),
            (
                "other_num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                OTHER_NUMERIC_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_tree_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    dtype=np.float32,
                ),
                CATEGORICAL_FEATURES,
            ),
            (
                "num",
                SimpleImputer(strategy="median"),
                NUMERIC_FEATURES,
            ),
        ],
        remainder="drop",
    )


def summarize_dataset(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, Any]:
    """Hasilkan ringkasan statistik dataset (memenuhi pemahaman EDA sebelum modeling)."""
    yearly = (
        train_df.assign(year=train_df["date"].dt.year)
        .groupby("year")["sales"]
        .agg(["count", "mean", "sum", lambda s: float((s == 0).mean())])
        .rename(columns={"<lambda_0>": "zero_ratio"})
    )
    top_families = (
        train_df.groupby("family", observed=True)["sales"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
    )
    summary = {
        "train_shape": list(train_df.shape),
        "test_shape": list(test_df.shape),
        "train_date_min": str(train_df["date"].min().date()),
        "train_date_max": str(train_df["date"].max().date()),
        "test_date_min": str(test_df["date"].min().date()),
        "test_date_max": str(test_df["date"].max().date()),
        "n_stores": int(train_df["store_nbr"].nunique()),
        "n_families": int(train_df["family"].nunique()),
        "n_series": int(train_df["store_nbr"].nunique() * train_df["family"].nunique()),
        "forecast_horizon_days": FORECAST_HORIZON_DAYS,
        "sales_mean": round(float(train_df["sales"].mean()), 4),
        "sales_median": round(float(train_df["sales"].median()), 4),
        "sales_p95": round(float(train_df["sales"].quantile(0.95)), 4),
        "sales_max": round(float(train_df["sales"].max()), 4),
        "sales_zero_ratio": round(float((train_df["sales"] == 0).mean()), 4),
        "missing_train": int(train_df.isna().sum().sum()),
        "missing_test": int(test_df.isna().sum().sum()),
        "yearly_stats": {
            str(idx): {
                "rows": int(row["count"]),
                "mean_sales": round(float(row["mean"]), 3),
                "total_sales": round(float(row["sum"]), 2),
                "zero_ratio": round(float(row["zero_ratio"]), 4),
            }
            for idx, row in yearly.iterrows()
        },
        "top_10_families_total_sales": {
            str(k): round(float(v), 2) for k, v in top_families.items()
        },
    }
    return summary


def save_model_artifact(model: Any, path: Path, compress: int = 3) -> float:
    """Simpan model ke .joblib terkompresi dan kembalikan ukuran dalam MB."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=compress)
    size_mb = path.stat().st_size / (1024 * 1024)
    return round(size_mb, 3)


def run_pipeline(
    project_root: Path,
    random_state: int = 42,
) -> None:
    data_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    reports_dir = project_root / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    xgb_device = detect_xgb_device()
    print(f"[INFO] Starting ML Engineer 1 pipeline | XGBoost device: {xgb_device}")

    # 1. Load cleaned data
    t0 = time.perf_counter()
    train_clean = pd.read_parquet(data_dir / "train_clean.parquet")
    test_clean = pd.read_parquet(data_dir / "test_clean.parquet")
    print(
        f"[INFO] Loaded train_clean {train_clean.shape} & test_clean {test_clean.shape} "
        f"in {time.perf_counter() - t0:.2f}s"
    )

    eda_summary = summarize_dataset(train_clean, test_clean)
    with open(reports_dir / "data_eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)
    print(
        f"[EDA] Series: {eda_summary['n_series']} | Sales mean={eda_summary['sales_mean']}, "
        f"zero_ratio={eda_summary['sales_zero_ratio']:.2%}"
    )

    # 2. Build shared leakage-free features on train_clean
    t_fe = time.perf_counter()
    df_feat = build_features(train_clean, horizon=FORECAST_HORIZON_DAYS)
    print(
        f"[INFO] Built {len(ALL_FEATURES)} features on {len(df_feat):,} rows "
        f"in {time.perf_counter() - t_fe:.2f}s"
    )
    del train_clean
    gc.collect()

    # Chronological splits:
    # - Recent train (2015-01-01 .. 2017-07-15): stabil, relevan dgn struktur toko terbaru
    # - Full train   (2013-01-01 .. 2017-07-15): untuk eksperimen pembanding rentang data
    # - Dev-Val      (2017-07-16 .. 2017-07-31): 16 hari untuk tuning ML Eng 1
    # - Holdout      (2017-08-01 .. 2017-08-15): 15 hari TIDAK DISENTUH (untuk ML Eng 2 Grace)
    train_recent, dev_val, holdout = split_chronological(
        df_feat, train_start=SPLIT_CONFIG["train_recent_start"]
    )
    train_full, _, _ = split_chronological(
        df_feat, train_start=SPLIT_CONFIG["train_full_start"]
    )
    print(
        f"[SPLIT] train_recent={len(train_recent):,} | train_full={len(train_full):,} | "
        f"dev_val={len(dev_val):,} (16d) | holdout={len(holdout):,} (15d reserved for ML Eng 2)"
    )

    X_train_recent = train_recent[ALL_FEATURES]
    y_train_recent = train_recent["sales"].to_numpy(dtype=np.float32)

    X_train_full = train_full[ALL_FEATURES]
    y_train_full = train_full["sales"].to_numpy(dtype=np.float32)

    X_dev = dev_val[ALL_FEATURES]
    y_dev = dev_val["sales"].to_numpy(dtype=np.float32)

    # Free holdout dataframe immediately to guarantee zero leakage & save RAM
    del holdout, df_feat
    gc.collect()

    experiment_logs: List[Dict[str, Any]] = []
    saved_models_config: Dict[str, Any] = {}

    def log_exp(
        exp_id: str,
        model_family: str,
        stage: str,
        train_window: str,
        target_transform: str,
        params: Dict[str, Any],
        metrics: Dict[str, Any],
        train_sec: float,
        artifact_path: Optional[str] = None,
        artifact_size_mb: Optional[float] = None,
        notes: str = "",
    ) -> None:
        row = {
            "experiment_id": exp_id,
            "model_family": model_family,
            "stage": stage,
            "train_window": train_window,
            "target_transform": target_transform,
            "params_json": json.dumps(params, sort_keys=True),
            "dev_mae": metrics["mae"],
            "dev_rmse": metrics["rmse"],
            "dev_wape": metrics["wape"],
            "dev_wape_pct": metrics["wape_pct"],
            "dev_rmsle": metrics["rmsle"],
            "train_time_sec": round(train_sec, 2),
            "artifact_path": artifact_path or "",
            "artifact_size_mb": artifact_size_mb if artifact_size_mb is not None else "",
            "notes": notes,
        }
        experiment_logs.append(row)
        print(
            f"[EXP] {exp_id:28s} | MAE={metrics['mae']:7.2f} | RMSE={metrics['rmse']:8.2f} | "
            f"WAPE={metrics['wape_pct']:6.2f}% | RMSLE={metrics['rmsle']:.4f} | {train_sec:.1f}s"
        )

    # =========================================================================
    # A. BASELINE MODELS
    # =========================================================================
    # A1. Seasonal Naive (lag 21 = hari yang sama 3 minggu lalu)
    t1 = time.perf_counter()
    m_naive = ColumnLookupBaseline(feature_col="sales_lag_21")
    m_naive.fit(X_train_recent, y_train_recent)
    t_dur = time.perf_counter() - t1
    pred_naive = m_naive.predict(X_dev)
    met_naive = compute_forecast_metrics(y_dev, pred_naive)
    p_naive = models_dir / "baseline_seasonal_naive.joblib"
    sz_naive = save_model_artifact(m_naive, p_naive)
    log_exp(
        "EXP01_baseline_seasonal_naive",
        "Baseline",
        "baseline",
        "2015-2017",
        "none",
        {"feature_col": "sales_lag_21"},
        met_naive,
        t_dur,
        str(p_naive.relative_to(project_root)).replace("\\", "/"),
        sz_naive,
        "Seasonal naive (same weekday, 3 weeks prior, horizon-safe)",
    )
    saved_models_config["baseline_seasonal_naive"] = {
        "file": str(p_naive.relative_to(project_root)).replace("\\", "/"),
        "model_family": "Baseline (Seasonal Naive)",
        "train_window": "2015-01-01 to 2017-07-15",
        "target_transform": "none",
        "params": {"feature_col": "sales_lag_21"},
        "dev_metrics": met_naive,
        "size_mb": sz_naive,
    }

    # A2. 4-Week Same-Weekday Moving Average Baseline
    t1 = time.perf_counter()
    m_ma = ColumnLookupBaseline(feature_col="sales_same_dow_mean_4w")
    m_ma.fit(X_train_recent, y_train_recent)
    t_dur = time.perf_counter() - t1
    pred_ma = m_ma.predict(X_dev)
    met_ma = compute_forecast_metrics(y_dev, pred_ma)
    p_ma = models_dir / "baseline_moving_avg_dow.joblib"
    sz_ma = save_model_artifact(m_ma, p_ma)
    log_exp(
        "EXP02_baseline_dow_ma4w",
        "Baseline",
        "baseline",
        "2015-2017",
        "none",
        {"feature_col": "sales_same_dow_mean_4w"},
        met_ma,
        t_dur,
        str(p_ma.relative_to(project_root)).replace("\\", "/"),
        sz_ma,
        "4-week same-weekday moving average (lag 21/28/35/42)",
    )
    saved_models_config["baseline_moving_avg_dow"] = {
        "file": str(p_ma.relative_to(project_root)).replace("\\", "/"),
        "model_family": "Baseline (4-Week Same-Weekday MA)",
        "train_window": "2015-01-01 to 2017-07-15",
        "target_transform": "none",
        "params": {"feature_col": "sales_same_dow_mean_4w"},
        "dev_metrics": met_ma,
        "size_mb": sz_ma,
    }

    # A3. Linear / Ridge Regression (baseline + alpha tuning, compare raw vs log1p)
    best_ridge_model = None
    best_ridge_rmsle = float("inf")
    best_ridge_meta: Dict[str, Any] = {}

    ridge_grid = [
        ("EXP03_ridge_raw_a1", 1.0, False, False, "2015-2017"),
        ("EXP04_ridge_log1p_a1", 1.0, True, False, "2015-2017"),
        ("EXP05_ridge_log1p_a10", 10.0, True, False, "2015-2017"),
        ("EXP06_ridge_log1p_a100", 100.0, True, False, "2015-2017"),
        ("EXP06b_ridge_loglog_a1", 1.0, True, True, "2015-2017"),
        ("EXP06c_ridge_loglog_a10", 10.0, True, True, "2015-2017"),
        ("EXP06d_ridge_loglog_a100", 100.0, True, True, "2015-2017"),
    ]
    for exp_id, alpha, use_log, log_lags, win_label in ridge_grid:
        t1 = time.perf_counter()
        base_pipe = Pipeline(
            steps=[
                ("preprocess", build_linear_preprocessor(log_sales_lags=log_lags)),
                ("reg", Ridge(alpha=alpha, solver="lsqr", max_iter=300)),
            ]
        )
        if use_log:
            model = TransformedTargetRegressor(
                regressor=base_pipe, func=np.log1p, inverse_func=clip_expm1, check_inverse=False
            )
        else:
            model = base_pipe

        model.fit(X_train_recent, y_train_recent)
        t_dur = time.perf_counter() - t1
        preds = np.clip(model.predict(X_dev), 0.0, None)
        met = compute_forecast_metrics(y_dev, preds)
        log_exp(
            exp_id,
            "Linear/Ridge",
            "baseline" if exp_id == "EXP03_ridge_raw_a1" else "tuning",
            win_label,
            "log1p (log-log sales lags)" if log_lags else ("log1p" if use_log else "none"),
            {"alpha": alpha, "solver": "lsqr", "log_sales_lags": log_lags},
            met,
            t_dur,
            notes="Log-log linear model (prevents expm1 explosion)" if log_lags else "Linear model with OneHot + StandardScaler",
        )
        # Pilih Ridge terbaik berdasarkan RMSLE
        if met["rmsle"] < best_ridge_rmsle:
            best_ridge_rmsle = met["rmsle"]
            best_ridge_model = model
            best_ridge_meta = {
                "exp_id": exp_id,
                "params": {"alpha": alpha, "solver": "lsqr", "log_sales_lags": log_lags},
                "target_transform": "log1p (log-log sales lags)" if log_lags else ("log1p" if use_log else "none"),
                "dev_metrics": met,
            }

    p_ridge = models_dir / "candidate_ridge_tuned.joblib"
    sz_ridge = save_model_artifact(best_ridge_model, p_ridge)
    saved_models_config["candidate_ridge_tuned"] = {
        "file": str(p_ridge.relative_to(project_root)).replace("\\", "/"),
        "model_family": "Ridge Regression (Linear)",
        "selected_from_experiment": best_ridge_meta["exp_id"],
        "train_window": "2015-01-01 to 2017-07-15",
        "target_transform": best_ridge_meta["target_transform"],
        "params": best_ridge_meta["params"],
        "dev_metrics": best_ridge_meta["dev_metrics"],
        "size_mb": sz_ridge,
    }
    del best_ridge_model
    gc.collect()

    # =========================================================================
    # B. RANDOM FOREST REGRESSOR (Default + Hyperparameter Tuning)
    # =========================================================================
    # Catatan: Untuk menjaga ukuran file .joblib <= 50 MB (batas GitHub 100 MB & Streamlit Cloud)
    # dan mencegah OOM pada jutaan baris, kita gunakan max_samples + max_depth & min_samples_leaf terkontrol.
    rf_configs = [
        (
            "EXP07_rf_default",
            "default",
            {
                "n_estimators": 80,
                "max_depth": 14,
                "min_samples_leaf": 10,
                "max_features": 0.7,
                "max_samples": 350_000,
                "n_jobs": -1,
                "random_state": random_state,
            },
        ),
        (
            "EXP08_rf_tune_d16_leaf5",
            "tuning",
            {
                "n_estimators": 100,
                "max_depth": 16,
                "min_samples_leaf": 5,
                "max_features": 0.6,
                "max_samples": 450_000,
                "n_jobs": -1,
                "random_state": random_state,
            },
        ),
        (
            "EXP09_rf_tune_d18_leaf15",
            "tuning",
            {
                "n_estimators": 120,
                "max_depth": 18,
                "min_samples_leaf": 15,
                "max_features": 0.5,
                "max_samples": 500_000,
                "n_jobs": -1,
                "random_state": random_state,
            },
        ),
        (
            "EXP10_rf_tune_d14_leaf20",
            "tuning",
            {
                "n_estimators": 120,
                "max_depth": 14,
                "min_samples_leaf": 20,
                "max_features": 0.8,
                "max_samples": 500_000,
                "n_jobs": -1,
                "random_state": random_state,
            },
        ),
    ]

    best_rf_model = None
    best_rf_rmsle = float("inf")
    best_rf_meta: Dict[str, Any] = {}

    for exp_id, stage, rf_params in rf_configs:
        t1 = time.perf_counter()
        rf_pipe = Pipeline(
            steps=[
                ("preprocess", build_tree_preprocessor()),
                ("reg", RandomForestRegressor(**rf_params)),
            ]
        )
        rf_model = TransformedTargetRegressor(
            regressor=rf_pipe, func=np.log1p, inverse_func=clip_expm1
        )
        rf_model.fit(X_train_recent, y_train_recent)
        t_dur = time.perf_counter() - t1
        preds = np.clip(rf_model.predict(X_dev), 0.0, None)
        met = compute_forecast_metrics(y_dev, preds)
        log_exp(
            exp_id,
            "RandomForest",
            stage,
            "2015-2017",
            "log1p",
            rf_params,
            met,
            t_dur,
            notes="RandomForest with OrdinalEncoder + log1p target (subsampled bootstrap)",
        )
        if met["rmsle"] < best_rf_rmsle:
            best_rf_rmsle = met["rmsle"]
            best_rf_model = rf_model
            best_rf_meta = {
                "exp_id": exp_id,
                "params": rf_params,
                "dev_metrics": met,
            }
        else:
            del rf_model
            gc.collect()

    p_rf = models_dir / "candidate_rf_tuned.joblib"
    sz_rf = save_model_artifact(best_rf_model, p_rf, compress=3)
    saved_models_config["candidate_rf_tuned"] = {
        "file": str(p_rf.relative_to(project_root)).replace("\\", "/"),
        "model_family": "Random Forest Regressor",
        "selected_from_experiment": best_rf_meta["exp_id"],
        "train_window": "2015-01-01 to 2017-07-15",
        "target_transform": "log1p",
        "params": best_rf_meta["params"],
        "dev_metrics": best_rf_meta["dev_metrics"],
        "size_mb": sz_rf,
    }
    del best_rf_model
    gc.collect()

    # =========================================================================
    # C. XGBOOST REGRESSOR (Default + Hyperparameter Tuning + Data Window Exp)
    # =========================================================================
    # Fit shared tree preprocessor sekali untuk evaluasi early stopping cepat saat tuning,
    # lalu bungkus kandidat terbaik dalam full sklearn Pipeline agar 100% plug-and-play!
    tree_prep_recent = build_tree_preprocessor()
    X_tr_enc = tree_prep_recent.fit_transform(X_train_recent).astype(np.float32)
    X_dv_enc = tree_prep_recent.transform(X_dev).astype(np.float32)
    y_tr_log = np.log1p(y_train_recent)
    y_dv_log = np.log1p(y_dev)

    xgb_configs = [
        (
            "EXP11_xgb_default",
            "default",
            "2015-2017",
            {
                "n_estimators": 400,
                "max_depth": 6,
                "learning_rate": 0.1,
                "subsample": 1.0,
                "colsample_bytree": 1.0,
                "min_child_weight": 1,
                "reg_alpha": 0.0,
                "reg_lambda": 1.0,
            },
        ),
        (
            "EXP12_xgb_tune_d8_lr005",
            "tuning",
            "2015-2017",
            {
                "n_estimators": 1500,
                "max_depth": 8,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 10,
                "reg_alpha": 0.5,
                "reg_lambda": 2.0,
            },
        ),
        (
            "EXP13_xgb_tune_d10_lr004",
            "tuning",
            "2015-2017",
            {
                "n_estimators": 1500,
                "max_depth": 10,
                "learning_rate": 0.04,
                "subsample": 0.8,
                "colsample_bytree": 0.75,
                "min_child_weight": 20,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
            },
        ),
        (
            "EXP14_xgb_tune_d7_lr003_reg",
            "tuning",
            "2015-2017",
            {
                "n_estimators": 2000,
                "max_depth": 7,
                "learning_rate": 0.03,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "min_child_weight": 15,
                "reg_alpha": 0.2,
                "reg_lambda": 3.0,
            },
        ),
        (
            "EXP15_xgb_tune_d9_lr005_mcw5",
            "tuning",
            "2015-2017",
            {
                "n_estimators": 1500,
                "max_depth": 9,
                "learning_rate": 0.05,
                "subsample": 0.85,
                "colsample_bytree": 0.8,
                "min_child_weight": 5,
                "reg_alpha": 0.1,
                "reg_lambda": 1.5,
            },
        ),
    ]

    best_xgb_rmsle = float("inf")
    best_xgb_meta: Dict[str, Any] = {}

    for exp_id, stage, win_label, xparams in xgb_configs:
        t1 = time.perf_counter()
        reg = xgb.XGBRegressor(
            **xparams,
            objective="reg:squarederror",
            tree_method="hist",
            device=xgb_device,
            eval_metric="rmse",
            early_stopping_rounds=50,
            n_jobs=-1,
            random_state=random_state,
        )
        reg.fit(
            X_tr_enc,
            y_tr_log,
            eval_set=[(X_dv_enc, y_dv_log)],
            verbose=False,
        )
        t_dur = time.perf_counter() - t1
        best_iter = int(getattr(reg, "best_iteration", xparams["n_estimators"] - 1)) + 1
        preds = clip_expm1(reg.predict(X_dv_enc))
        met = compute_forecast_metrics(y_dev, preds)
        logged_params = dict(xparams)
        logged_params["best_n_estimators"] = best_iter
        logged_params["device"] = xgb_device
        log_exp(
            exp_id,
            "XGBoost",
            stage,
            win_label,
            "log1p",
            logged_params,
            met,
            t_dur,
            notes=f"Early stopped at {best_iter} trees on dev-val",
        )
        if met["rmsle"] < best_xgb_rmsle:
            best_xgb_rmsle = met["rmsle"]
            best_xgb_meta = {
                "exp_id": exp_id,
                "train_window": win_label,
                "params": logged_params,
                "raw_params": dict(xparams),
                "best_n_estimators": best_iter,
                "dev_metrics": met,
            }
        del reg
        gc.collect()

    # EXP16: Bandingkan performa terbaik XGBoost jika dilatih pada FULL history (2013-2017)
    t1 = time.perf_counter()
    tree_prep_full = build_tree_preprocessor()
    X_tr_full_enc = tree_prep_full.fit_transform(X_train_full).astype(np.float32)
    X_dv_full_enc = tree_prep_full.transform(X_dev).astype(np.float32)
    y_tr_full_log = np.log1p(y_train_full)

    full_xparams = dict(best_xgb_meta["raw_params"])
    reg_full = xgb.XGBRegressor(
        **full_xparams,
        objective="reg:squarederror",
        tree_method="hist",
        device=xgb_device,
        eval_metric="rmse",
        early_stopping_rounds=50,
        n_jobs=-1,
        random_state=random_state,
    )
    reg_full.fit(
        X_tr_full_enc,
        y_tr_full_log,
        eval_set=[(X_dv_full_enc, y_dv_log)],
        verbose=False,
    )
    t_dur = time.perf_counter() - t1
    best_iter_full = int(getattr(reg_full, "best_iteration", full_xparams["n_estimators"] - 1)) + 1
    preds_full = clip_expm1(reg_full.predict(X_dv_full_enc))
    met_full = compute_forecast_metrics(y_dev, preds_full)
    logged_full_params = dict(full_xparams)
    logged_full_params["best_n_estimators"] = best_iter_full
    logged_full_params["device"] = xgb_device
    log_exp(
        "EXP16_xgb_best_full_2013_2017",
        "XGBoost",
        "window_ablation",
        "2013-2017",
        "log1p",
        logged_full_params,
        met_full,
        t_dur,
        notes=f"Ablation: full 2013-2017 history vs recent 2015-2017 (trees={best_iter_full})",
    )
    if met_full["rmsle"] < best_xgb_rmsle:
        best_xgb_rmsle = met_full["rmsle"]
        best_xgb_meta = {
            "exp_id": "EXP16_xgb_best_full_2013_2017",
            "train_window": "2013-2017",
            "params": logged_full_params,
            "raw_params": full_xparams,
            "best_n_estimators": best_iter_full,
            "dev_metrics": met_full,
        }

    del X_tr_enc, X_dv_enc, X_tr_full_enc, X_dv_full_enc, reg_full
    gc.collect()

    # Refit final XGBoost candidate dalam full sklearn Pipeline (CPU-safe untuk inferensi di Streamlit!)
    final_xgb_params = dict(best_xgb_meta["raw_params"])
    final_xgb_params["n_estimators"] = best_xgb_meta["best_n_estimators"]
    final_xgb_pipe = Pipeline(
        steps=[
            ("preprocess", build_tree_preprocessor()),
            (
                "reg",
                PortableXGBRegressor(
                    **final_xgb_params,
                    objective="reg:squarederror",
                    tree_method="hist",
                    device=xgb_device,
                    n_jobs=-1,
                    random_state=random_state,
                ),
            ),
        ]
    )
    final_xgb_model = TransformedTargetRegressor(
        regressor=final_xgb_pipe, func=np.log1p, inverse_func=clip_expm1, check_inverse=False
    )
    if best_xgb_meta["train_window"] == "2013-2017":
        final_xgb_model.fit(X_train_full, y_train_full)
        chosen_window_str = "2013-01-01 to 2017-07-15"
    else:
        final_xgb_model.fit(X_train_recent, y_train_recent)
        chosen_window_str = "2015-01-01 to 2017-07-15"

    # Ambil feature importance top 20 untuk dokumentasi
    importances = final_xgb_model.regressor_.named_steps["reg"].feature_importances_
    fi_pairs = sorted(
        zip(ALL_FEATURES, [round(float(x), 6) for x in importances]),
        key=lambda x: x[1],
        reverse=True,
    )

    p_xgb = models_dir / "candidate_xgb_tuned.joblib"
    sz_xgb = save_model_artifact(final_xgb_model, p_xgb, compress=3)
    saved_models_config["candidate_xgb_tuned"] = {
        "file": str(p_xgb.relative_to(project_root)).replace("\\", "/"),
        "model_family": "XGBoost Regressor",
        "selected_from_experiment": best_xgb_meta["exp_id"],
        "train_window": chosen_window_str,
        "target_transform": "log1p",
        "params": final_xgb_params,
        "dev_metrics": best_xgb_meta["dev_metrics"],
        "size_mb": sz_xgb,
        "top_15_features": fi_pairs[:15],
    }

    # Sanity check: reload seluruh .joblib & uji predict pada 100 baris pertama X_dev
    print("\n[CHECK] Verifying saved .joblib artifacts reload & predict cleanly...")
    sample_X = X_dev.head(100)
    for name, cfg in saved_models_config.items():
        loaded = joblib.load(project_root / cfg["file"])
        sample_preds = loaded.predict(sample_X)
        assert len(sample_preds) == 100
        assert np.all(np.isfinite(sample_preds)), f"Non-finite prediction in {name}"
        assert float(np.min(sample_preds)) >= 0.0, f"Negative prediction in {name}"
        print(
            f"  OK {name:26s} | size={cfg['size_mb']:6.3f} MB | "
            f"sample pred mean={float(np.mean(sample_preds)):.2f}"
        )

    # Save experiment logs (CSV + JSON)
    logs_df = pd.DataFrame(experiment_logs)
    logs_df.to_csv(reports_dir / "experiment_logs.csv", index=False)
    with open(reports_dir / "experiment_logs.json", "w", encoding="utf-8") as f:
        json.dump(experiment_logs, f, indent=2)

    # Save master model_configs.json (kontrak handoff ke Grace / ML Engineer 2 & Role 6)
    master_config = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "owner": "Dinda Zahra (ML Engineer 1 - Model Development)",
        "handoff_to": "Grace Tampubolon (ML Engineer 2 - Model Evaluation)",
        "forecast_horizon_days": FORECAST_HORIZON_DAYS,
        "split_config": SPLIT_CONFIG,
        "feature_schema": {
            "categorical_features": CATEGORICAL_FEATURES,
            "numeric_features": NUMERIC_FEATURES,
            "all_features": ALL_FEATURES,
            "feature_builder": "src.features.build_features(df, horizon=16)",
        },
        "candidate_models": saved_models_config,
        "notes_for_ml_engineer_2": [
            "Holdout period (2017-08-01 s.d. 2017-08-15) sengaja TIDAK disentuh selama tuning.",
            "Semua file .joblib dapat langsung di-load dengan joblib.load() dan dipanggil .predict(df_feat[ALL_FEATURES]).",
            "Gunakan src.features.build_features(train_clean, horizon=16) untuk menjamin fitur identik tanpa data leakage.",
            "XGBoost model sudah diset ke device='cpu' sebelum disimpan agar kompatibel dengan laptop & Streamlit Cloud.",
        ],
    }
    with open(models_dir / "model_configs.json", "w", encoding="utf-8") as f:
        json.dump(master_config, f, indent=2)

    print("\n[DONE] All candidate models, configs, and experiment logs saved successfully!")


if __name__ == "__main__":
    base = Path(os.environ.get("PROJECT_ROOT", str(ROOT_DIR)))
    run_pipeline(project_root=base)
