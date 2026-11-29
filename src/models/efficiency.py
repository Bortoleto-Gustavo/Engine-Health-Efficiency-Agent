"""Etapa 5B: modelos de eficiência.

  * BTEModel          : eficiência térmica de frenagem estimada (treinada onde há torque, ex.: bancada;
                         aplicada na pista onde não há torque medido)
  * ConsumptionModel  : fluxo de combustível esperado por condição de operação
  * PerformanceModel  : aceleração longitudinal esperada f(RPM, TPS, MAP, marcha, V)
Indicadores: eficiência operacional, consumo por volta/distância, desvio de desempenho.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.preprocessing.pipeline import FeaturePipeline

LHV_J_PER_G = 43.0e3          # J/g
FUEL_DENSITY_G_PER_L = 745.0
BTE_REF = 0.32

BTE_FEATURES = ["rpm", "tps", "map_kpa", "lambda_", "coolant_temp", "intake_air_temp", "engine_load_estimate"]
CONS_FEATURES = ["rpm", "tps", "map_kpa", "lambda_", "intake_air_temp", "coolant_temp"]
PERF_FEATURES = ["rpm", "tps", "map_kpa", "gear", "vehicle_speed", "lat_accel"]


class _Reg:
    features: list[str] = []

    def __init__(self, seed: int = 0):
        self.pipe = FeaturePipeline(self.features)
        self.model = HistGradientBoostingRegressor(max_iter=200, max_depth=6, learning_rate=0.08, random_state=seed)

    def fit(self, df: pd.DataFrame, y: pd.Series, max_rows: int = 150_000):
        if len(df) > max_rows:
            s = int(np.ceil(len(df) / max_rows))
            df, y = df.iloc[::s], y.iloc[::s]
        self.pipe.fit(df)
        self.model.fit(self.pipe.transform(df), y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self.pipe.transform(df))


class BTEModel(_Reg):
    features = BTE_FEATURES

    @staticmethod
    def measured_bte(df: pd.DataFrame) -> pd.Series:
        """η = P_eixo / (ṁ_f · PCI) a partir do torque medido (bancada)."""
        p_w = df["torque_nm"].clip(lower=0) * df["rpm"] * 2 * np.pi / 60.0
        return p_w / (df["fuel_flow_gs"] * LHV_J_PER_G).replace(0, np.nan)


class ConsumptionModel(_Reg):
    features = CONS_FEATURES


class PerformanceModel(_Reg):
    features = PERF_FEATURES


def regression_metrics(y, yh) -> dict:
    y, yh = np.asarray(y, float), np.asarray(yh, float)
    ok = np.isfinite(y) & np.isfinite(yh)
    y, yh = y[ok], yh[ok]
    err = yh - y
    ss = float(((y - y.mean()) ** 2).sum())
    return {"MAE": float(np.abs(err).mean()), "RMSE": float(np.sqrt((err ** 2).mean())),
            "R2": float(1 - (err ** 2).sum() / ss) if ss > 0 else float("nan"), "n": int(ok.sum())}


def lap_summary(dec: pd.DataFrame) -> pd.DataFrame:
    """Consumo e eficiência por volta (a partir das decisões do agente)."""
    d = dec[(dec["lap"] > 0)]
    if d.empty:
        return pd.DataFrame()
    dt = float(np.median(np.diff(d["timestamp"]))) if len(d) > 1 else 0.05
    rows = []
    for lap, g in d.groupby("lap"):
        if len(g) < 0.8 * (g["timestamp"].iloc[-1] - g["timestamp"].iloc[0]) / dt:
            continue
        fuel_g = float((g["fuel_flow_gs"].fillna(0) * dt).sum())
        dist = float(g["distance_m"].iloc[-1] - g["distance_m"].iloc[0])
        low_eff = ((g["engine_load_estimate"] > 0.6) & (g["bte_est"] < 0.22)).mean()
        rows.append(dict(lap=int(lap), lap_time_s=len(g) * dt, fuel_g=fuel_g,
                         fuel_l=fuel_g / FUEL_DENSITY_G_PER_L,
                         l_per_100km=(fuel_g / FUEL_DENSITY_G_PER_L) / max(dist, 1) * 1e5,
                         mean_bte_est=float(g["bte_est"].mean()),
                         mean_perf_deviation_g=float(g["performance_deviation"].mean()),
                         pct_time_low_efficiency_band=float(100 * low_eff)))
    return pd.DataFrame(rows)
