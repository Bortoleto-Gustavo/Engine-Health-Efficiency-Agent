"""Engenharia de características (plano, Etapa 4).

Todas as features são CAUSAIS (janelas só olham o passado), de modo que o cálculo offline
(treino) e o cálculo em fluxo (agente, com buffer de BUFFER_SAMPLES) produzem o mesmo valor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import settings as S

W1, W3, W5, W10 = S.FS, 3 * S.FS, 5 * S.FS, 10 * S.FS
BUFFER_SAMPLES = 260        # > maior janela (10 s) + deslocamentos
MASS = 290.0

RAW_FEATURES = ["rpm", "tps", "map_kpa", "coolant_temp", "oil_temp", "oil_pressure", "fuel_pressure",
                "lambda_", "battery_v", "vehicle_speed", "long_accel", "lat_accel", "ambient_temp"]
BASE_FEATURES = [
    "engine_load_estimate", "power_demand_estimate", "wheel_power_est_kw", "rig_mode",
    "rpm_variation", "rpm_mean_3s", "map_mean_3s",
    "coolant_temp_rate", "temperature_mean_5s", "temperature_std_5s", "oil_temp_rate",
    "oil_pressure_rate", "oil_pressure_min_3s", "oil_pressure_mean_1s",
    "fuel_pressure_variation", "fuel_pressure_mean_1s", "lambda_deviation", "lambda_dev_mean_3s",
    "battery_mean_1s", "rpm_mean_10s", "tps_mean_10s", "map_mean_10s", "speed_mean_10s",
    "load_mean_10s", "long_accel_mean_1s", "lat_accel_abs_mean_1s",
]
RESID_TARGETS = {          # alvo -> (coluna do sinal, features de contexto)
    "coolant_temp": ("coolant_temp_mean_1s", ["rpm_mean_10s", "tps_mean_10s", "map_mean_10s",
                                              "speed_mean_10s", "rig_mode", "ambient_temp", "load_mean_10s"]),
    "oil_temp": ("oil_temp", ["temperature_mean_5s", "load_mean_10s", "ambient_temp", "rpm_mean_10s"]),
    "oil_pressure": ("oil_pressure_mean_1s", ["rpm_mean_3s", "oil_temp", "rpm"]),
    "fuel_pressure": ("fuel_pressure_mean_1s", ["rpm_mean_3s", "load_mean_10s", "map_kpa"]),
    "lambda": ("lambda_dev_mean_3s", ["map_kpa", "rpm_mean_3s", "tps"]),
    "battery": ("battery_mean_1s", ["rpm_mean_3s"]),
}
RESID_FEATURES = [f"{k}_resid" for k in RESID_TARGETS] + [f"{k}_resid_mean_2s" for k in RESID_TARGETS]
MODEL_FEATURES = RAW_FEATURES + BASE_FEATURES + RESID_FEATURES
ANOMALY_FEATURES = [
    "coolant_temp_resid_mean_2s", "oil_temp_resid_mean_2s", "oil_pressure_resid_mean_2s",
    "fuel_pressure_resid_mean_2s", "lambda_resid_mean_2s", "battery_resid_mean_2s",
    "coolant_temp_rate", "oil_pressure_rate", "fuel_pressure_variation", "lambda_deviation",
    "rpm", "tps", "engine_load_estimate", "rpm_variation",
]


def lambda_target(map_kpa):
    """Alvo de lambda da ECU em função da carga (conhecimento de calibração)."""
    return 1.0 - 0.13 * np.clip((map_kpa - 60.0) / 35.0, 0, 1)


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features instantâneas, de janela temporal e de contexto. Retorna novo DataFrame."""
    d = df.copy()
    r = lambda col, w, fn, mp=1: getattr(d[col].rolling(w, min_periods=mp), fn)()  # noqa: E731
    d["rig_mode"] = (d["gear"].fillna(0) == 0).astype(float)
    map_wot = 100.0 - 14.0 * (d["rpm"] / 12000.0) ** 2
    d["engine_load_estimate"] = ((d["map_kpa"] - 22.0) / (map_wot - 22.0)).clip(0, 1)
    d["power_demand_estimate"] = d["pedal_pos"].clip(0, 100) / 100.0 * d["rpm"] / 12000.0
    v = d["vehicle_speed"].fillna(0) / 3.6
    p_w = MASS * d["long_accel"].fillna(0) * 9.81 * v + 0.5 * 1.2 * 1.1 * v ** 3 + 0.016 * MASS * 9.81 * v
    d["wheel_power_est_kw"] = (p_w.clip(lower=0) / 1000.0).where(d["rig_mode"] == 0, 0.0)

    d["rpm_variation"] = r("rpm", W1, "std", 2).fillna(0)
    d["rpm_mean_3s"], d["map_mean_3s"] = r("rpm", W3, "mean"), r("map_kpa", W3, "mean")
    d["coolant_temp_mean_1s"] = r("coolant_temp", W1, "mean")
    cm = d["coolant_temp_mean_1s"]
    d["coolant_temp_rate"] = ((cm - cm.shift(4 * W1)) / 4.0).fillna(0)          # °C/s em 4 s
    d["temperature_mean_5s"] = r("coolant_temp", W5, "mean")
    d["temperature_std_5s"] = r("coolant_temp", W5, "std", 2).fillna(0)
    om = r("oil_temp", W1, "mean")
    d["oil_temp_rate"] = ((om - om.shift(4 * W1)) / 4.0).fillna(0)
    pm = r("oil_pressure", 10, "mean")
    d["oil_pressure_rate"] = ((pm - pm.shift(W3)) / 3.0).fillna(0)              # bar/s em 3 s
    d["oil_pressure_min_3s"] = r("oil_pressure", W3, "min")
    d["oil_pressure_mean_1s"] = r("oil_pressure", W1, "mean")
    d["fuel_pressure_variation"] = r("fuel_pressure", W3, "std", 2).fillna(0)
    d["fuel_pressure_mean_1s"] = r("fuel_pressure", W1, "mean")
    d["lambda_deviation"] = d["lambda_"] - lambda_target(d["map_kpa"])
    d["lambda_dev_mean_3s"] = d["lambda_deviation"].rolling(W3, min_periods=1).mean()
    d["battery_mean_1s"] = r("battery_v", W1, "mean")
    d["rpm_mean_10s"], d["tps_mean_10s"] = r("rpm", W10, "mean"), r("tps", W10, "mean")
    d["map_mean_10s"], d["speed_mean_10s"] = r("map_kpa", W10, "mean"), r("vehicle_speed", W10, "mean")
    d["load_mean_10s"] = d["engine_load_estimate"].rolling(W10, min_periods=1).mean()
    d["long_accel_mean_1s"] = r("long_accel", W1, "mean")
    d["lat_accel_abs_mean_1s"] = d["lat_accel"].abs().rolling(W1, min_periods=1).mean()
    return d


def add_residual_features(d: pd.DataFrame, baseline) -> pd.DataFrame:
    """Resíduos = valor observado - valor esperado para o contexto (aprendido em dados normais)."""
    d = d.copy()
    exp = baseline.predict(d)
    for k, (sig, _) in RESID_TARGETS.items():
        if k == "lambda":
            observed = d["lambda_dev_mean_3s"]          # já em desvio em relação ao alvo da ECU
        else:
            observed = d[sig]
        d[f"{k}_resid"] = observed - exp[k]
        d[f"{k}_resid_mean_2s"] = d[f"{k}_resid"].rolling(2 * S.FS, min_periods=1).mean()
    return d


def compute_features(df: pd.DataFrame, baseline=None) -> pd.DataFrame:
    d = add_basic_features(df)
    if baseline is not None:
        d = add_residual_features(d, baseline)
    return d
