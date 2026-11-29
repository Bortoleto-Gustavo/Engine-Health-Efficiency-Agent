"""Etapa 5A / Abordagem A: detecção de anomalias não supervisionada (Isolation Forest)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.features.engineering import ANOMALY_FEATURES
from src.preprocessing.pipeline import FeaturePipeline

# descrição legível de cada contribuinte: (texto se negativo, texto se positivo)
EXPLAIN = {
    "coolant_temp_resid_mean_2s": ("Temperatura do motor abaixo do esperado para a carga atual",
                                   "Temperatura do motor acima do esperado para RPM/carga/velocidade atuais"),
    "oil_temp_resid_mean_2s": ("Temperatura do óleo abaixo do esperado", "Temperatura do óleo acima do esperado"),
    "oil_pressure_resid_mean_2s": ("Pressão de óleo abaixo do esperado para o RPM e a temperatura do óleo",
                                   "Pressão de óleo acima do esperado"),
    "fuel_pressure_resid_mean_2s": ("Pressão de combustível abaixo do esperado", "Pressão de combustível acima do esperado"),
    "lambda_resid_mean_2s": ("Mistura mais rica que o alvo da ECU", "Mistura mais pobre que o alvo da ECU"),
    "battery_resid_mean_2s": ("Tensão da bateria abaixo do esperado", "Tensão da bateria acima do esperado"),
    "coolant_temp_rate": ("Temperatura do motor caindo rapidamente", "Temperatura do motor subindo rapidamente"),
    "oil_pressure_rate": ("Pressão de óleo em queda", "Pressão de óleo em alta"),
    "fuel_pressure_variation": ("", "Pressão de combustível instável"),
    "lambda_deviation": ("Lambda abaixo do alvo", "Lambda acima do alvo"),
    "rpm": ("", ""), "tps": ("", ""), "engine_load_estimate": ("", ""), "rpm_variation": ("", ""),
}
CONTRIB_FEATURES = [f for f in ANOMALY_FEATURES if EXPLAIN[f][0] or EXPLAIN[f][1]]


class AnomalyDetector:
    def __init__(self, n_estimators: int = 150, seed: int = 0):
        self.features = ANOMALY_FEATURES
        self.pipe = FeaturePipeline(self.features)
        self.model = IsolationForest(n_estimators=n_estimators, max_samples=2048, contamination="auto",
                                     random_state=seed, n_jobs=1)
        self.lo = self.hi = 0.0
        self.center = self.scale = None

    def fit(self, train_normal: pd.DataFrame, val_normal: pd.DataFrame, max_rows: int = 100_000):
        if len(train_normal) > max_rows:
            train_normal = train_normal.iloc[:: int(np.ceil(len(train_normal) / max_rows))]
        self.pipe.fit(train_normal)
        x = self.pipe.transform(train_normal)
        self.model.fit(x)
        # estatísticas robustas para explicações
        self.center = x.median()
        self.scale = ((x - self.center).abs().median() * 1.4826).replace(0, 1e-6)
        # calibração em validação normal: 0 = típico, 1 = extremo (p99,9 dos normais)
        raw = self._raw(val_normal)
        self.lo, self.hi = float(np.percentile(raw, 50)), float(np.percentile(raw, 99.9))
        return self

    def _raw(self, df: pd.DataFrame) -> np.ndarray:
        return -self.model.score_samples(self.pipe.transform(df))

    def score(self, df: pd.DataFrame) -> np.ndarray:
        raw = self._raw(df)
        return np.clip((raw - self.lo) / max(self.hi - self.lo, 1e-6), 0, 1.5)

    def explain(self, row: pd.DataFrame, top: int = 3) -> list[tuple[str, float, str]]:
        """Variáveis que mais contribuíram: [(feature, z-robusto, texto)]."""
        x = self.pipe.transform(row.iloc[[-1]]).iloc[0]
        z = ((x - self.center) / self.scale)[CONTRIB_FEATURES]
        out = []
        for f in z.abs().sort_values(ascending=False).index[:top]:
            if abs(z[f]) < 3:
                continue
            txt = EXPLAIN[f][1] if z[f] > 0 else EXPLAIN[f][0]
            out.append((f, float(z[f]), txt))
        return out
