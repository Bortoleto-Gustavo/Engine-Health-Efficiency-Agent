"""Etapa 5A / Abordagem B: aprendizado supervisionado.

  * HealthClassifier : classe de saúde 0-3 (normal, anomalia leve, risco, crítica)
  * RiskPredictor    : P(evento crítico em [t, t+5 s])  (target temporal do plano)
Modelos tabulares (HistGradientBoosting) - rápidos, interpretáveis e bons com poucos dados.
Se `xgboost` estiver instalado, pode-se trocar `backend="xgboost"`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src.features.engineering import MODEL_FEATURES
from src.preprocessing.pipeline import FeaturePipeline


def _make(backend: str, multiclass: bool, seed: int):
    if backend == "xgboost":
        from xgboost import XGBClassifier   # opcional
        return XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.08, subsample=0.8,
                             random_state=seed, n_jobs=1)
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=seed)


class _Base:
    target = ""
    multiclass = False

    def __init__(self, backend: str = "sklearn", seed: int = 0):
        self.features = MODEL_FEATURES
        self.pipe = FeaturePipeline(self.features)
        self.model = _make(backend, self.multiclass, seed)

    def fit(self, df: pd.DataFrame, stride: int = 3):
        y = df[self.target].astype(int)
        keep = (df["label_health_class"] > 0) | (df["label_critical_5s"] > 0) | (np.arange(len(df)) % stride == 0)
        d, y = df[keep], y[keep]
        self.pipe.fit(d)
        w = compute_sample_weight("balanced", y)
        w = np.clip(w / w.mean(), 0.05, 25)
        self.model.fit(self.pipe.transform(d), y, sample_weight=w)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.pipe.transform(df))


class HealthClassifier(_Base):
    target, multiclass = "label_health_class", True

    def predict_proba(self, df):
        p = super().predict_proba(df)
        out = np.zeros((len(df), 4))
        for j, c in enumerate(self.model.classes_):
            out[:, int(c)] = p[:, j]
        return out


class RiskPredictor(_Base):
    target = "label_critical_5s"

    def predict_proba(self, df):
        p = super().predict_proba(df)
        j = list(self.model.classes_).index(1) if 1 in self.model.classes_ else None
        return p[:, j] if j is not None else np.zeros(len(df))
