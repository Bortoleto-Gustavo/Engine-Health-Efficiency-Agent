"""Validação do agente completo (Etapa 7): antecedência de detecção, falsos alarmes e estabilidade.

Para cada sessão (test do manifesto + demos em data/incoming) o agente roda em modo causal e
as decisões são comparadas aos rótulos (que o agente nunca vê).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config import settings as S
from src.acquisition.loader import find_sessions, load_raw_csv
from src.decision_agent.agent import EngineAgent
from src.decision_agent.logger import save_session

RANK = {"NORMAL": 0, "WARNING": 1, "CRITICAL": 2, "EMERGENCY": 3}


def _t_crit(sid: str):
    lp = S.LABELED / f"{sid}_labels.csv"
    if not lp.exists():
        return None
    lab = pd.read_csv(lp)
    hit = lab.loc[lab["label_health_class"] == 3, "timestamp"]
    return float(hit.min()) if len(hit) else None


def evaluate_session(agent: EngineAgent, sid: str, raw_path, save: bool = True) -> dict:
    raw = load_raw_csv(raw_path)
    dec = agent.analyze_dataframe(raw)
    t_c = _t_crit(sid)
    t0 = float(dec["timestamp"].iloc[0])
    rk = dec["state"].map(RANK)
    ts = dec["timestamp"]
    entries = lambda lvl: int(((rk >= lvl) & ~(rk.shift(fill_value=0) >= lvl)).sum())  # noqa: E731
    first = lambda lvl: float(ts[rk >= lvl].min()) if (rk >= lvl).any() else None  # noqa: E731
    res = dict(session_id=sid, duration_s=round(float(ts.iloc[-1] - t0), 1), has_critical_event=t_c is not None,
               t_critical=t_c, first_warning=first(1), first_critical=first(2),
               n_warning_entries=entries(1), n_critical_entries=entries(2),
               state_changes_per_min=round(float((dec["state"] != dec["state"].shift()).sum() - 1)
                                           / max((ts.iloc[-1] - t0) / 60, 1e-6), 2),
               pct_time_warning_or_worse=round(float((rk >= 1).mean() * 100), 2))
    if t_c is not None:
        fw, fc = res["first_warning"], res["first_critical"]
        res["lead_warning_s"] = round(t_c - fw, 1) if fw is not None and fw <= t_c else None
        res["lead_critical_s"] = round(t_c - fc, 1) if fc is not None and fc <= t_c else None
    if save:
        save_session(sid, dec)
    return res


def evaluate_agent(include_demos: bool = True) -> pd.DataFrame:
    agent = EngineAgent()
    man = find_sessions()
    rows = [evaluate_session(agent, r.session_id, S.ROOT / r.path)
            for r in man[man.split == "test"].itertuples()]
    if include_demos:
        for p in sorted(S.INCOMING.glob("demo_*.csv")):
            rows.append(evaluate_session(agent, p.stem, p))
    df = pd.DataFrame(rows)
    ev = df[df.has_critical_event]
    nm = df[~df.has_critical_event]
    summary = {
        "n_sessions": int(len(df)), "n_with_critical_event": int(len(ev)),
        "detected_critical_before_event": int(ev["lead_critical_s"].notna().sum()) if len(ev) else 0,
        "detected_warning_before_event": int(ev["lead_warning_s"].notna().sum()) if len(ev) else 0,
        "median_lead_critical_s": float(ev["lead_critical_s"].median()) if len(ev) else None,
        "median_lead_warning_s": float(ev["lead_warning_s"].median()) if len(ev) else None,
        "normal_sessions": int(len(nm)),
        "false_critical_alarms_in_normal_sessions": int(nm["n_critical_entries"].sum()) if len(nm) else 0,
        "false_warning_entries_in_normal_sessions": int(nm["n_warning_entries"].sum()) if len(nm) else 0,
        "mean_state_changes_per_min": float(df["state_changes_per_min"].mean()),
    }
    S.OUTPUTS.mkdir(exist_ok=True)
    df.to_csv(S.OUTPUTS / "agent_eval_sessions.csv", index=False)
    (S.OUTPUTS / "agent_eval.json").write_text(json.dumps(summary, indent=2))
    return df, summary
