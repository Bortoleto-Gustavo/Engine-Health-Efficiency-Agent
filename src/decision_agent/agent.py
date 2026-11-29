"""Agente de decisão híbrido (plano, Etapa 6).

Camada 1 - limites duros determinísticos (independem de ML, com persistência temporal)
Camada 2 - avaliação inteligente (anomalia + risco + tendência + contexto + histórico)
Camada 3 - decisão com persistência/histerese para evitar recomendações instáveis

Em um carro real o ML NÃO comanda o desligamento: o agente é sistema de recomendação e
monitoramento; proteções determinísticas/hardware independentes permanecem responsáveis pelas
condições críticas (ver README).
"""
from __future__ import annotations

from collections import deque
from typing import Optional

import joblib
import json
import numpy as np
import pandas as pd

from config import settings as S
from src.features.engineering import BUFFER_SAMPLES, add_basic_features, add_residual_features
from src.models.efficiency import BTE_REF, LHV_J_PER_G
from src.preprocessing.cleaning import clean_session

STATES = ["NORMAL", "WARNING", "CRITICAL", "EMERGENCY"]
STATES_PT = {"NORMAL": "Normal", "WARNING": "Atenção", "CRITICAL": "Crítico", "EMERGENCY": "Emergência"}
RECOMMENDATIONS = {0: "CONTINUE", 1: "MONITOR", 2: "REDUCE_LOAD_AND_STOP", 3: "SHUTDOWN_NOW"}


# ===================================================================== camada 1
def hard_limit_flags(c: pd.DataFrame) -> dict[str, np.ndarray]:
    """Condições instantâneas (antes da persistência). NaN nunca dispara (sensor tratado à parte)."""
    L = S.LIMIT_VALUES
    return {
        "rpm_over": (c["rpm"] > L["rpm_max"]).to_numpy(),
        "coolant_over": (c["coolant_temp"] > L["coolant_max"]).to_numpy(),
        "oil_temp_over": (c["oil_temp"] > L["oil_temp_max"]).to_numpy(),
        "oil_press_low": ((c["rpm"] > 4000) & (c["oil_pressure"] < L["oil_press_min"])).to_numpy(),
        "fuel_press_low": ((c["rpm"] > 3000) & (c["fuel_pressure"] < L["fuel_press_min"])).to_numpy(),
        "lean_high_load": ((c["tps"] > 60) & (c["lambda_"] > L["lambda_lean_max"])).to_numpy(),
        "battery_low": (c["battery_v"] < L["battery_min"]).to_numpy(),
    }


# ===================================================================== camada 3
class DecisionEngine:
    """Máquina de estados com persistência temporal e histerese."""

    def __init__(self, thresholds: dict, params: Optional[dict] = None):
        self.th, self.p = thresholds, params or S.AGENT
        self.state = 0
        self.up = [0, 0, 0, 0]
        self.down = 0
        self.hl_cnt = {k: 0 for k in S.HARD_LIMITS}
        self.risk_s = self.anom_s = self.p3_s = self.p2_s = 0.0
        self.anom_run = 0
        self.last_reasons: list[str] = []

    def step(self, x: dict) -> dict:
        p, th = self.p, self.th
        if x.get("warmup"):      # janelas de features ainda incompletas: ML ignorado (como no treino)
            x = dict(x, risk_prob=0.0, anomaly_score=0.0, p3=0.0, p2plus=0.0, adverse_trend=False, explain=[])
        a = p["risk_ema_alpha"]
        self.risk_s += a * (x["risk_prob"] - self.risk_s)
        self.anom_s += p["anomaly_ema_alpha"] * (x["anomaly_score"] - self.anom_s)
        self.p3_s += p["class_ema_alpha"] * (x["p3"] - self.p3_s)
        self.p2_s += p["class_ema_alpha"] * (x["p2plus"] - self.p2_s)
        # --- limites duros com persistência
        active = []
        for k, cond in x["hard_flags"].items():
            self.hl_cnt[k] = self.hl_cnt[k] + 1 if cond else 0
            if self.hl_cnt[k] >= max(1, int(S.HARD_LIMITS[k]["persist_s"] * S.FS)):
                active.append(k)
        # --- avaliação inteligente
        # histerese: critérios diferentes para entrar e para permanecer em um estado
        k_w = 0.6 if self.state >= 1 else 1.0
        k_c = 0.6 if self.state >= 2 else 1.0
        anom_hi = self.anom_s >= th["anomaly_warn"] * (0.8 if self.state >= 1 else 1.0)
        self.anom_run = self.anom_run + 1 if anom_hi else 0
        inval = x["invalid_s"]
        target = 0
        if active:
            target = 3
        elif self.risk_s >= th["risk_crit"] * k_c or self.p3_s >= 0.5 * k_c or inval >= p["sensor_invalid_crit_s"]:
            target = 2
        elif self.risk_s >= th["risk_warn"] * k_w or anom_hi or self.p2_s >= 0.5 * k_w or inval >= p["sensor_invalid_warn_s"]:
            target = 1
        need = [0, p["warn_enter_samples"], p["crit_enter_samples"], 1]
        for lvl in (1, 2, 3):
            self.up[lvl] = self.up[lvl] + 1 if target >= lvl else 0
        new = self.state
        for lvl in (3, 2, 1):
            if lvl > self.state and self.up[lvl] >= need[lvl]:
                new = lvl
                break
        if new > self.state:
            self.state, self.down = new, 0
        elif target < self.state:
            self.down += 1
            hold = [0, p["exit_hold_warn_samples"], p["exit_hold_crit_samples"], p["exit_hold_emerg_samples"]][self.state]
            if self.down >= hold:
                self.state, self.down = self.state - 1, 0
        else:
            self.down = 0
        # --- recomendação
        rec = RECOMMENDATIONS[self.state]
        if self.state == 1 and (self.anom_run >= p["anomaly_persist_reduce_samples"] or x["adverse_trend"]):
            rec = "REDUCE_LOAD"
        conf = self._confidence(active)
        reasons = [S.HARD_LIMITS[k]["msg"] for k in active]
        if self.state >= 1:
            reasons += x.get("explain", []) or self.last_reasons
            if inval >= p["sensor_invalid_warn_s"]:
                reasons.append(f"Sensor crítico sem leitura há {inval:.1f} s")
            if self.risk_s >= th["risk_warn"]:
                reasons.append(f"Probabilidade de condição crítica em 5 s: {self.risk_s:.0%}")
            if x.get("explain"):
                self.last_reasons = x["explain"]
        else:
            self.last_reasons = []
        return {"state": STATES[self.state], "recommendation": rec, "confidence": conf,
                "risk_smoothed": self.risk_s, "anomaly_smoothed": self.anom_s,
                "hard_limits": ",".join(active), "reasons": " | ".join(dict.fromkeys(reasons))}

    def _confidence(self, active) -> float:
        if active:
            return 1.0
        ev = 0.5 * self.risk_s + 0.3 * min(self.anom_s, 1.0) + 0.2 * self.p2_s
        return float(np.clip(ev if self.state >= 1 else 1.0 - max(self.risk_s, 0.5 * min(self.anom_s, 1.0)), 0, 1))


# ===================================================================== agente
class EngineAgent:
    def __init__(self, models_dir=S.MODELS):
        m = lambda n: joblib.load(models_dir / f"{n}.pkl")  # noqa: E731
        self.base, self.ad = m("context_baseline"), m("anomaly_detector")
        self.hc, self.rp = m("health_classifier"), m("risk_predictor")
        self.bte, self.cons, self.perf = m("efficiency_model"), m("consumption_model"), m("performance_model")
        self.th = json.loads((models_dir / "thresholds.json").read_text())
        self.meta = json.loads((models_dir / "metadata.json").read_text())
        self.reset()

    # ------------------------------------------------------------ inferência ML
    def _infer(self, f: pd.DataFrame) -> pd.DataFrame:
        o = pd.DataFrame(index=f.index)
        o["anomaly_score"] = self.ad.score(f)
        o["risk_prob"] = self.rp.predict_proba(f)
        ph = self.hc.predict_proba(f)
        for j in range(4):
            o[f"p_class{j}"] = ph[:, j]
        o["bte_est"] = self.bte.predict(f)
        o["fuel_flow_est"] = self.cons.predict(f)
        o["accel_est"] = self.perf.predict(f)
        return o

    @staticmethod
    def _efficiency(f: pd.DataFrame, o: pd.DataFrame) -> pd.DataFrame:
        """Indicadores de eficiência a partir das predições (Etapa 5B)."""
        e = pd.DataFrame(index=f.index)
        e["efficiency_score"] = (o["bte_est"] / BTE_REF).clip(0, 1.2)
        fe = o["fuel_flow_est"].clip(lower=0.05)
        e["consumption_dev"] = ((f["fuel_flow_gs"] / fe) - 1).rolling(S.FS, min_periods=1).mean().fillna(0)
        accel = (f["tps"] > 30) & (f["gear"] > 0)
        dev = (f["long_accel"] - o["accel_est"]).where(accel)
        e["performance_deviation"] = dev.rolling(3 * S.FS, min_periods=1).mean().fillna(0)
        ff = f["fuel_flow_gs"].clip(lower=0.05)
        eta_w = f["wheel_power_est_kw"] * 1000.0 / (ff * LHV_J_PER_G)
        e["operational_efficiency"] = eta_w.where(f["wheel_power_est_kw"] > 2).fillna(0)
        return e

    # ------------------------------------------------------------ batch (arquivo)
    def analyze_dataframe(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Processa uma sessão inteira com semântica causal (equivale ao fluxo amostra a amostra)."""
        c, rep = clean_session(raw, mode="causal")
        f = add_residual_features(add_basic_features(c), self.base)
        o = self._infer(f)
        eff = self._efficiency(f, o)
        flags = hard_limit_flags(c)
        inval = self._invalid_seconds(c)
        eng = DecisionEngine(self.th)
        adverse = self._adverse(f)
        out_rows = []
        explain_cache: list[str] = []
        for i in range(len(f)):
            if i >= 100 and i % 10 == 0 and eng.state >= 1:
                explain_cache = [t for _, _, t in self.ad.explain(f.iloc[max(0, i - 0): i + 1])]
            d = eng.step(dict(
                risk_prob=o["risk_prob"].iat[i], anomaly_score=o["anomaly_score"].iat[i],
                p3=o["p_class3"].iat[i], p2plus=o["p_class2"].iat[i] + o["p_class3"].iat[i],
                hard_flags={k: v[i] for k, v in flags.items()}, invalid_s=inval[i],
                adverse_trend=bool(adverse[i]), explain=explain_cache if eng.state >= 1 else [],
                warmup=i < S.AGENT["warmup_samples"]))
            out_rows.append(d)
        dec = pd.DataFrame(out_rows, index=f.index)
        ctx_cols = ["timestamp", "rpm", "tps", "map_kpa", "gear", "vehicle_speed", "long_accel", "lat_accel",
                    "coolant_temp", "oil_temp", "oil_pressure", "fuel_pressure", "lambda_", "battery_v",
                    "ambient_temp", "fuel_flow_gs", "lap", "distance_m", "engine_load_estimate",
                    "wheel_power_est_kw"]
        res = pd.concat([f[ctx_cols], o, eff, dec], axis=1)
        res.attrs["cleaning"] = rep
        return res

    @staticmethod
    def _invalid_seconds(c: pd.DataFrame) -> np.ndarray:
        bad = c[S.CRITICAL_SENSORS].isna().any(axis=1).to_numpy()
        run, out = 0, np.zeros(len(bad))
        for i, b in enumerate(bad):
            run = run + 1 if b else 0
            out[i] = run * S.DT
        return out

    @staticmethod
    def _adverse(f: pd.DataFrame) -> np.ndarray:
        return ((f["coolant_temp_rate"] > 0.4) & (f["coolant_temp_resid_mean_2s"] > 4)
                | (f["oil_pressure_rate"] < -0.2) & (f["oil_pressure_resid_mean_2s"] < -0.4)
                | (f["fuel_pressure_resid_mean_2s"] < -0.3)
                | (f["battery_resid_mean_2s"] < -1.0)).to_numpy()

    # ------------------------------------------------------------ streaming (amostra a amostra)
    def reset(self):
        self._buf: deque = deque(maxlen=BUFFER_SAMPLES)
        self._eng = DecisionEngine(self.th)
        self._n = 0
        self._ml: Optional[dict] = None
        self._invalid_run = 0

    def process_sample(self, row: dict) -> dict:
        """Recebe UMA amostra bruta (dict de sensores) e devolve a decisão + indicadores.

        ML roda a cada AGENT['ml_every'] amostras; limites duros e sensores a cada amostra.
        """
        self._buf.append({k: v for k, v in row.items() if not k.startswith("label_")})
        self._n += 1
        for c in S.SENSOR_COLS:
            self._buf[-1].setdefault(c, float("nan"))
        c, _ = clean_session(pd.DataFrame(self._buf), mode="causal")
        last = c.iloc[[-1]]
        bad = bool(last[S.CRITICAL_SENSORS].isna().any(axis=1).iat[0])
        self._invalid_run = self._invalid_run + 1 if bad else 0
        flags = {k: bool(v[-1]) for k, v in hard_limit_flags(c.tail(1)).items()}
        do_ml = self._ml is None or self._n % S.AGENT["ml_every"] == 0
        if do_ml and len(c) >= 20:
            f = add_basic_features(c)
            f = add_residual_features(f.tail(2 * S.FS + 1), self.base)      # resíduos só na cauda
            o = self._infer(f.tail(1))
            eff = self._efficiency(f.tail(1), o)
            expl = ([t for _, _, t in self.ad.explain(f)] if self._eng.state >= 1 else [])
            self._ml = dict(o=o.iloc[0].to_dict(), eff=eff.iloc[0].to_dict(), expl=expl,
                            adverse=bool(self._adverse(f.tail(1))[0]), f=f.iloc[-1])
        ml = self._ml or dict(o=dict(anomaly_score=0, risk_prob=0, p_class2=0, p_class3=0, p_class0=1, p_class1=0,
                                     bte_est=np.nan, fuel_flow_est=np.nan, accel_est=np.nan),
                              eff={}, expl=[], adverse=False, f=None)
        d = self._eng.step(dict(
            risk_prob=ml["o"]["risk_prob"], anomaly_score=ml["o"]["anomaly_score"], p3=ml["o"]["p_class3"],
            p2plus=ml["o"]["p_class2"] + ml["o"]["p_class3"], hard_flags=flags,
            invalid_s=self._invalid_run * S.DT, adverse_trend=ml["adverse"], explain=ml["expl"],
            warmup=self._n <= S.AGENT["warmup_samples"]))
        d.update({k: float(last[k].iat[0]) for k in ("timestamp", "rpm", "coolant_temp", "oil_pressure", "fuel_pressure",
                                                     "lambda_", "vehicle_speed", "tps")})
        d.update(ml["o"])
        d.update(ml["eff"])
        return d
