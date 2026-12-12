"""Sklearn-compatible baseline forecasting estimators.

Semua baseline menggunakan antarmuka `.fit(X, y)` / `.predict(X)` yang sama dengan
model scikit-learn dan XGBoost sehingga ML Engineer 2 (Grace) dapat mengevaluasi
seluruh kandidat secara seragam lewat `joblib.load(...)`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class ColumnLookupBaseline(BaseEstimator, RegressorMixin):
    """Baseline forecasting yang memprediksi langsung dari kolom lag/moving-average aman.

    Contoh:
    - Seasonal Naive (hari sama 3 minggu lalu): `feature_col="sales_lag_21"`
    - 4-Week Same-Weekday Moving Average: `feature_col="sales_same_dow_mean_4w"`
    """

    def __init__(self, feature_col: str = "sales_lag_21", fallback_value: float = 0.0):
        self.feature_col = feature_col
        self.fallback_value = fallback_value

    def fit(self, X: pd.DataFrame, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ColumnLookupBaseline membutuhkan input pandas.DataFrame.")
        if self.feature_col not in X.columns:
            raise ValueError(f"Kolom '{self.feature_col}' tidak ditemukan di X.")
        self.fallback_ = float(np.nanmedian(y)) if y is not None else float(self.fallback_value)
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ColumnLookupBaseline membutuhkan input pandas.DataFrame.")
        preds = X[self.feature_col].to_numpy(dtype=np.float64, copy=True)
        preds = np.where(np.isnan(preds), self.fallback_, preds)
        return np.clip(preds, 0.0, None)
