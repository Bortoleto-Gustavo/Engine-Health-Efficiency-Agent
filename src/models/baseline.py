"""Baseline contextual: comportamento ESPERADO de cada sinal dado o contexto de operação
(Etapa 4, 6.3 - "a temperatura está alta considerando RPM, carga, velocidade...")."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.features.engineering import RESID_TARGETS


class ContextBaseline:
    def __init__(self, max_iter: int = 120, seed: int = 0):
        self.models, self.seed, self.max_iter = {}, seed, max_iter

    def fit(self, d: pd.DataFrame, normal_mask: pd.Series, max_rows: int = 150_000):
        dn = d[normal_mask]
        if len(dn) > max_rows:
            dn = dn.iloc[:: int(np.ceil(len(dn) / max_rows))]
        for k, (sig, ctx) in RESID_TARGETS.items():
            tgt = dn["lambda_dev_mean_3s"] if k == "lambda" else dn[sig]
            ok = tgt.notna()
            m = HistGradientBoostingRegressor(max_iter=self.max_iter, max_depth=5, learning_rate=0.1,
                                              random_state=self.seed)
            m.fit(dn.loc[ok, ctx], tgt[ok])
            self.models[k] = m
        return self

    def predict(self, d: pd.DataFrame) -> dict:
        return {k: self.models[k].predict(d[RESID_TARGETS[k][1]]) for k in RESID_TARGETS}
