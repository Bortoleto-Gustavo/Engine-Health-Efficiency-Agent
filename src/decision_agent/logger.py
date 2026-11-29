"""Registro das decisões (plano: SQLite para eventos/sessões/decisões + CSV/JSON para análise)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings as S

DB = S.OUTPUTS / "engine_ai.db"


def _conn():
    S.OUTPUTS.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS sessions(session_id TEXT PRIMARY KEY, n_samples INT, duration_s REAL,
        worst_state TEXT, first_warning_s REAL, first_critical_s REAL, first_emergency_s REAL, processed_at TEXT);
    CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, t REAL,
        state TEXT, recommendation TEXT, risk REAL, anomaly REAL, confidence REAL, reasons TEXT);
    """)
    return con


def state_events(dec: pd.DataFrame) -> pd.DataFrame:
    chg = dec["state"].ne(dec["state"].shift())
    return dec[chg]


def save_session(session_id: str, dec: pd.DataFrame) -> dict:
    """Salva CSV completo, JSON (5 Hz) para o dashboard e eventos no SQLite."""
    (S.OUTPUTS / "decisions").mkdir(parents=True, exist_ok=True)
    (S.OUTPUTS / "dashboard").mkdir(parents=True, exist_ok=True)
    dec.to_csv(S.OUTPUTS / "decisions" / f"{session_id}_decisions.csv", index=False, float_format="%.5g")
    small = dec.iloc[::4].copy()
    small = small.replace([np.inf, -np.inf], np.nan)
    (S.OUTPUTS / "dashboard" / f"{session_id}.json").write_text(
        json.dumps({"session_id": session_id, "records": json.loads(small.to_json(orient="records"))}))
    from src.models.efficiency import lap_summary
    laps = lap_summary(dec)
    (S.OUTPUTS / "dashboard" / f"{session_id}_laps.json").write_text(laps.to_json(orient="records"))
    ev = state_events(dec)
    t0 = dec["timestamp"].iloc[0]
    first = lambda s: (dec.loc[dec["state"] == s, "timestamp"].min() - t0) if (dec["state"] == s).any() else None  # noqa: E731
    worst = max(dec["state"], key=lambda s: ["NORMAL", "WARNING", "CRITICAL", "EMERGENCY"].index(s))
    info = dict(session_id=session_id, n_samples=len(dec), duration_s=float(dec["timestamp"].iloc[-1] - t0),
                worst_state=worst, first_warning_s=first("WARNING"), first_critical_s=first("CRITICAL"),
                first_emergency_s=first("EMERGENCY"))
    con = _conn()
    con.execute("DELETE FROM events WHERE session_id=?", (session_id,))
    con.execute("INSERT OR REPLACE INTO sessions VALUES(?,?,?,?,?,?,?,datetime('now'))",
                (info["session_id"], info["n_samples"], info["duration_s"], info["worst_state"],
                 info["first_warning_s"], info["first_critical_s"], info["first_emergency_s"]))
    con.executemany("INSERT INTO events(session_id,t,state,recommendation,risk,anomaly,confidence,reasons) VALUES(?,?,?,?,?,?,?,?)",
                    [(session_id, float(r.timestamp - t0), r.state, r.recommendation, float(r.risk_smoothed),
                      float(r.anomaly_smoothed), float(r.confidence), r.reasons) for r in ev.itertuples()])
    con.commit()
    con.close()
    return info
