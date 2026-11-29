from config import settings as S
from src.decision_agent.agent import DecisionEngine

TH = {"risk_warn": 0.15, "risk_crit": 0.5, "anomaly_warn": 0.8}
NO_FLAGS = {k: False for k in S.HARD_LIMITS}


def x(risk=0.0, anom=0.0, p3=0.0, p2=0.0, flags=None, inval=0.0):
    return dict(risk_prob=risk, anomaly_score=anom, p3=p3, p2plus=p2, hard_flags=flags or NO_FLAGS,
                invalid_s=inval, adverse_trend=False, explain=[])


def test_isolated_spike_does_not_change_state():
    e = DecisionEngine(TH)
    for i in range(200):
        d = e.step(x(risk=1.0 if i == 50 else 0.0, anom=1.2 if i == 50 else 0.0))
    assert d["state"] == "NORMAL"


def test_escalation_and_hysteresis():
    e = DecisionEngine(TH)
    states = [e.step(x(risk=0.9, p3=0.9))["state"] for _ in range(30)]
    assert states[-1] == "CRITICAL"
    # risco cai para zona intermediária: permanece em CRITICAL enquanto acima do limiar de saída (0,6 * 0,5)
    for _ in range(100):
        d = e.step(x(risk=0.35))
    assert d["state"] in ("CRITICAL",)
    for _ in range(400):
        d = e.step(x(risk=0.0))
    assert d["state"] == "NORMAL"


def test_hard_limit_emergency_independent_of_ml():
    e = DecisionEngine(TH)
    flags = dict(NO_FLAGS, oil_press_low=True)
    for _ in range(int(S.HARD_LIMITS["oil_press_low"]["persist_s"] * S.FS) + 2):
        d = e.step(x(flags=flags))
    assert d["state"] == "EMERGENCY" and d["recommendation"] == "SHUTDOWN_NOW" and "oil_press_low" in d["hard_limits"]


def test_sensor_invalid_escalation():
    e = DecisionEngine(TH)
    for _ in range(30):
        d = e.step(x(inval=2.0))
    assert d["state"] == "WARNING"
