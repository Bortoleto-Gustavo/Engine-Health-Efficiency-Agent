"""API FastAPI + dashboard (Etapa 9): Engine Health, Efficiency Analysis, Race Context, AI Decision Log."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402

from config import settings as S  # noqa: E402

app = FastAPI(title="engine_ai - Engine Health & Efficiency Agent")
STATIC = Path(__file__).parent / "static"
DASH = S.OUTPUTS / "dashboard"


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/sessions")
def sessions():
    names = sorted(p.stem for p in DASH.glob("*.json") if not p.stem.endswith("_laps"))
    # demos primeiro
    names.sort(key=lambda n: (not n.startswith("demo_"), n))
    ev = S.OUTPUTS / "agent_eval.json"
    return {"sessions": names, "evaluation": json.loads(ev.read_text()) if ev.exists() else None}


@app.get("/api/session/{sid}")
def session(sid: str):
    p = DASH / f"{sid}.json"
    if not p.exists() or "/" in sid or ".." in sid:
        raise HTTPException(404, "sessão não encontrada")
    data = json.loads(p.read_text())
    lp = DASH / f"{sid}_laps.json"
    data["laps"] = json.loads(lp.read_text()) if lp.exists() else []
    return JSONResponse(data)


@app.post("/api/process/{name}")
def process(name: str):
    """Processa agora um CSV de data/incoming/ (leitura automática sob demanda)."""
    from src.acquisition.loader import load_raw_csv
    from src.decision_agent.agent import EngineAgent
    from src.decision_agent.logger import save_session
    p = S.INCOMING / f"{name}.csv"
    if not p.exists() or "/" in name or ".." in name:
        raise HTTPException(404, "arquivo não encontrado em data/incoming/")
    dec = EngineAgent().analyze_dataframe(load_raw_csv(p))
    return save_session(name, dec)
