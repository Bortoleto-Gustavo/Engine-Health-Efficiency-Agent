"""Ponta a ponta sobre o projeto já gerado/treinado (rode `python main.py all` antes).

Se os modelos ainda não existem, o teste é ignorado (skip)."""
import numpy as np
import pytest

from config import settings as S

pytestmark = pytest.mark.skipif(not (S.MODELS / "risk_predictor.pkl").exists(),
                                reason="rode `python main.py all` para gerar dados e treinar os modelos")


def test_agent_reads_demo_and_flags_fault():
    from src.acquisition.generate_data import generate_demo_sessions
    from src.acquisition.loader import load_raw_csv
    from src.decision_agent.agent import EngineAgent
    paths = {p.stem: p for p in generate_demo_sessions(only=["demo_normal", "demo_oil_leak"])}
    agent = EngineAgent()
    normal = agent.analyze_dataframe(load_raw_csv(paths["demo_normal"]))
    fault = agent.analyze_dataframe(load_raw_csv(paths["demo_oil_leak"]))
    assert {"state", "recommendation", "risk_prob", "bte_est", "performance_deviation"} <= set(fault.columns)
    assert np.isfinite(fault.risk_prob).all()
    assert (normal.state.isin(["CRITICAL", "EMERGENCY"])).sum() == 0     # sem falso alarme crítico
    assert fault.state.isin(["CRITICAL", "EMERGENCY"]).any()              # falha detectada


def test_streaming_matches_batch_state_logic():
    from src.acquisition.loader import load_raw_csv, replay_rows
    from src.decision_agent.agent import EngineAgent
    raw = load_raw_csv(S.INCOMING / "demo_normal.csv").iloc[:600]
    agent = EngineAgent()
    batch = agent.analyze_dataframe(raw)
    agent.reset()
    stream = [agent.process_sample(r) for r in replay_rows(raw)]
    assert len(stream) == len(batch)
    assert stream[-1]["state"] == batch["state"].iloc[-1]
