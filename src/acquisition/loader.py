"""Leitura automática de dados: CSV do ECU/telemetria (+ rótulos opcionais), pasta de entrada
monitorada (watch) e reprodução (replay) em fluxo."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd

from config import settings as S


def load_raw_csv(path: Path) -> pd.DataFrame:
    """Lê um CSV bruto. Aceita colunas extras e ausentes (sinais podem ser adicionados depois)."""
    df = pd.read_csv(path)
    if "lambda" in df.columns and "lambda_" not in df.columns:
        df = df.rename(columns={"lambda": "lambda_"})
    if "timestamp" not in df.columns:
        raise ValueError(f"{path.name}: coluna 'timestamp' obrigatória")
    for c in S.SENSOR_COLS:
        if c not in df.columns:
            df[c] = float("nan")
    return df[S.SENSOR_COLS + [c for c in df.columns if c.startswith("label_")]]


def load_labeled(session_id: str, raw_path: Path, with_labels: bool = True) -> pd.DataFrame:
    """Raw + rótulos (data/labeled/<id>_labels.csv) alinhados por posição de linha."""
    df = load_raw_csv(raw_path)
    lp = S.LABELED / f"{session_id}_labels.csv"
    if with_labels and lp.exists():
        lab = pd.read_csv(lp)
        if len(lab) == len(df):
            for c in S.LABEL_COLS:
                df[c] = lab[c].to_numpy()
    return df


def find_sessions() -> pd.DataFrame:
    """Lê o manifesto do dataset gerado."""
    m = S.DATASETS / "manifest.csv"
    if not m.exists():
        raise FileNotFoundError("manifest.csv não encontrado: rode `python main.py generate` primeiro.")
    return pd.read_csv(m)


def watch_folder(folder: Path = S.INCOMING, poll_s: float = 2.0, once: bool = False,
                 stop_after_s: Optional[float] = None) -> Iterator[Path]:
    """Gera caminhos de CSVs novos na pasta (leitura automática). `once`: apenas os existentes."""
    seen: set[Path] = set()
    t0 = time.time()
    while True:
        for p in sorted(folder.glob("*.csv")):
            if p not in seen:
                seen.add(p)
                yield p
        if once or (stop_after_s is not None and time.time() - t0 > stop_after_s):
            return
        time.sleep(poll_s)


def replay_rows(df: pd.DataFrame, realtime: bool = False, speed: float = 1.0) -> Iterator[dict]:
    """Reproduz um DataFrame como fluxo de amostras (dict), opcionalmente em tempo real."""
    cols = [c for c in df.columns if not c.startswith("label_")]
    t_prev = None
    for rec in df[cols].to_dict("records"):
        if realtime and t_prev is not None:
            time.sleep(max(rec["timestamp"] - t_prev, 0) / speed)
        t_prev = rec["timestamp"]
        yield rec
