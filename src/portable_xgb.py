"""Cross-platform XGBRegressor wrapper menggunakan format UBJSON resmi XGBoost.

Menghindari `XGBoostError: input stream corrupted` saat artefak `.joblib` yang
dilatih di Google Colab (Linux + GPU CUDA) di-load di Windows / macOS / Streamlit Cloud.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import xgboost as xgb
from sklearn.base import BaseEstimator, RegressorMixin


class PortableXGBRegressor(BaseEstimator, RegressorMixin):
    """Sklearn-compatible XGBRegressor dengan serialisasi UBJSON lintas-OS."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 1.0,
        colsample_bytree: float = 1.0,
        min_child_weight: float = 1.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        objective: str = "reg:squarederror",
        tree_method: str = "hist",
        device: str = "cpu",
        n_jobs: int = -1,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.min_child_weight = min_child_weight
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.objective = objective
        self.tree_method = tree_method
        self.device = device
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        reg = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            objective=self.objective,
            tree_method=self.tree_method,
            device=self.device,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        reg.fit(X, y)
        self.feature_importances_ = np.asarray(reg.feature_importances_, dtype=np.float32)
        self.n_features_in_ = int(X.shape[1])
        # Serialisasi resmi lintas-OS (Universal Binary JSON)
        self.ubj_bytes_: bytes = bytes(reg.get_booster().save_raw("ubj"))
        self._booster_: Optional[xgb.Booster] = None
        return self

    def _get_booster(self) -> xgb.Booster:
        if getattr(self, "_booster_", None) is None:
            booster = xgb.Booster()
            booster.load_model(bytearray(self.ubj_bytes_))
            booster.set_param({"device": "cpu", "nthread": self.n_jobs if self.n_jobs > 0 else 0})
            self._booster_ = booster
        return self._booster_

    def predict(self, X) -> np.ndarray:
        booster = self._get_booster()
        dmat = xgb.DMatrix(np.asarray(X, dtype=np.float32))
        return booster.predict(dmat)

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        # Jangan pernah pickle C++ pointer booster — cukup simpan ubj_bytes_!
        state["_booster_"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._booster_ = None
