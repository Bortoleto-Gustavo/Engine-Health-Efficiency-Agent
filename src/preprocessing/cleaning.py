"""Tratamento e sincronização dos dados (plano, Etapa 3).

Passos (5.1): valores impossíveis, picos de leitura, dados ausentes, timestamps duplicados/
desordenados, sincronização em grade uniforme, detecção de motor desligado, separação de
sessões e registro do que foi corrigido/descartado.

Dois modos:
  * "offline" (treino): interpolação temporal limitada (limit=5 amostras), como no plano.
  * "causal"  (agente): somente informação passada (ffill limitado) -> sem vazamento de futuro.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import settings as S

STEP_COLS = ["gear", "lap", "distance_m", "ambient_temp"]
INTERP_LIMIT = 5   # amostras (0,25 s a 20 Hz): falhas longas NÃO são preenchidas


def _label_cols(df):
    return [c for c in df.columns if c.startswith("label_")]


def resample_uniform(df: pd.DataFrame, fs: int = S.FS) -> pd.DataFrame:
    """Sincroniza linhas na grade uniforme t0 + k/fs (atribuição pela amostra mais próxima)."""
    dt = 1.0 / fs
    t0 = df["timestamp"].iloc[0]
    k = np.rint((df["timestamp"].to_numpy() - t0) / dt).astype(int)
    out = df.copy()
    out["_k"] = k
    out = out.drop_duplicates(subset="_k", keep="first").set_index("_k")
    full = pd.RangeIndex(0, int(out.index.max()) + 1, name="_k")
    out = out.reindex(full)
    out["timestamp"] = t0 + full.to_numpy() * dt
    return out.reset_index(drop=True)


def clean_session(df: pd.DataFrame, mode: str = "offline") -> tuple[pd.DataFrame, dict]:
    """Limpa uma sessão. Retorna (df_limpo, relatório)."""
    rep: dict = {"mode": mode, "n_in": int(len(df))}
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    n0 = len(df)
    df = df.drop_duplicates(subset="timestamp", keep="first").reset_index(drop=True)
    rep["n_duplicates"] = int(n0 - len(df))
    df = resample_uniform(df)
    rep["n_after_sync"] = int(len(df))
    rep["n_grid_gaps"] = int(df["rpm"].isna().sum())

    # valores impossíveis -> NaN
    rep["out_of_range"] = {}
    for c, (lo, hi) in S.PHYS_RANGES.items():
        if c in df.columns:
            bad = (df[c] < lo) | (df[c] > hi)
            if bad.any():
                rep["out_of_range"][c] = int(bad.sum())
                df.loc[bad, c] = np.nan

    # picos de leitura: desvio da mediana móvel CAUSAL de 5 amostras
    rep["spikes"] = {}
    for c, thr in S.SPIKE_THRESH.items():
        med = df[c].rolling(5, min_periods=3).median()
        spk = (df[c] - med).abs() > thr
        if spk.any():
            rep["spikes"][c] = int(spk.sum())
            df.loc[spk, c] = med[spk]

    # preenchimento limitado de ausentes
    lab = _label_cols(df)
    cont = [c for c in S.SENSOR_COLS if c not in STEP_COLS + ["timestamp"]]
    nan_before = int(df[cont].isna().sum().sum())
    if mode == "offline":
        df[cont] = df[cont].interpolate(method="linear", limit=INTERP_LIMIT, limit_area="inside")
    else:
        df[cont] = df[cont].ffill(limit=INTERP_LIMIT)
    df[STEP_COLS] = df[STEP_COLS].ffill(limit=INTERP_LIMIT)
    rep["n_filled"] = nan_before - int(df[cont].isna().sum().sum())
    rep["remaining_nan"] = {c: int(v) for c, v in df[cont].isna().sum().items() if v}
    if lab:
        df[lab] = df[lab].ffill(limit=INTERP_LIMIT)
        for c, d in [("label_health_class", 0), ("label_critical_5s", 0), ("label_sensor_fault", 0),
                     ("label_fault_progress", 0.0)]:
            if c in df:
                df[c] = df[c].fillna(d)
        if "label_fault_type" in df:
            df["label_fault_type"] = df["label_fault_type"].fillna("none")

    # motor desligado e separação de sessões
    df["engine_on"] = (df["rpm"].fillna(1e4) > 300).astype(int)   # NaN = desconhecido (não "desligado")
    rep["n_engine_off"] = int((df["engine_on"] == 0).sum())
    rep["n_out"] = int(len(df))
    return df, rep
