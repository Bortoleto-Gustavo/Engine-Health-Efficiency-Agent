"""Simulador de telemetria de um motor FSAE (dados FALSOS, porém fisicamente coerentes).

Gera sessões de três tipos (plano, Etapa 2):
  * dyno  : bancada (rpm imposto pelo dinamômetro, torque medido)
  * track : pista (piloto virtual seguindo perfil de velocidade, com marchas)
  * controlled : testes controlados de condição anormal (falhas com progresso limitado)

O simulador injeta falhas progressivas (vazamento de óleo, superaquecimento, bomba de
combustível fraca, mistura pobre, alternador) e artefatos de aquisição (dropouts, picos,
jitter de timestamp, temperaturas a 10 Hz) e produz rótulos para o aprendizado
supervisionado:
  label_health_class (0-3), label_critical_5s (evento crítico em [t, t+5 s]),
  label_fault_type, label_fault_progress, label_sensor_fault, label_bte_true.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np
import pandas as pd

from config import settings as S

G = 9.81
LHV = 43.0e6            # J/kg (gasolina)
DISP_L = 0.6e-3         # m3
T_WOT_RPM = np.array([1500, 3000, 5000, 7000, 9000, 10500, 12000], float)
T_WOT_NM = np.array([28, 38, 46, 51, 52, 48, 41], float)

# ---------------------------------------------------------------------- falhas


@dataclass
class FaultSpec:
    type: str
    t_start: float
    ramp_s: float
    cap: float = 1.0          # progresso máximo (controlled tests < 0.75 => nunca crítico)

    def progress(self, t: float) -> float:
        x = (t - self.t_start) / self.ramp_s
        return self.cap * min(max(x, 0.0), 1.0)

    @property
    def t_critical(self) -> Optional[float]:
        """Instante em que o progresso atinge a fronteira da classe 3 (None se nunca)."""
        b = S.CLASS_BOUNDS[2]
        if self.cap < b:
            return None
        return self.t_start + self.ramp_s * b / self.cap


def health_class(p: float) -> int:
    b = S.CLASS_BOUNDS
    return 0 if p < b[0] else 1 if p < b[1] else 2 if p < b[2] else 3


# ---------------------------------------------------------------------- pista


class Track:
    """Pista periódica definida por curvatura κ(s) em grade de 1 m."""

    def __init__(self, track_id: int, vtop_ms: float = 30.0):
        rng = np.random.default_rng(1000 + track_id)
        kappa = []
        n_seg = int(rng.integers(14, 22))
        for i in range(n_seg):
            if i % 2 == 0:                       # reta
                length = int(rng.integers(25, 130 if track_id % 2 == 0 else 90))
                kappa += [0.0] * length
            else:                                # curva
                r = float(rng.uniform(8, 36))
                ang = float(rng.uniform(0.7, 3.0))
                sign = 1.0 if rng.random() < 0.5 else -1.0
                kappa += [sign / r] * max(int(r * ang), 6)
        self.kappa = np.array(kappa)
        self.length = len(self.kappa)
        self.vtop = vtop_ms
        self.track_id = track_id

    def speed_profile(self, a_lat: float, a_acc: float, a_brk: float) -> np.ndarray:
        n = self.length
        k = np.abs(self.kappa)
        v = np.where(k > 1e-6, np.sqrt(a_lat * G / np.maximum(k, 1e-6)), self.vtop)
        v = np.minimum(v, self.vtop)
        for _ in range(2):                       # duas voltas para fechar a periodicidade
            for i in range(1, 2 * n):
                j, p = i % n, (i - 1) % n
                v[j] = min(v[j], math.sqrt(v[p] ** 2 + 2 * a_acc))
            for i in range(2 * n - 2, -1, -1):
                j, nx = i % n, (i + 1) % n
                v[j] = min(v[j], math.sqrt(v[nx] ** 2 + 2 * a_brk))
        return v


# ------------------------------------------------------------------- motor


@dataclass
class EngineParams:
    ambient: float = 25.0
    cool_mult: float = 1.0        # variação de unidade para unidade
    oil_mult: float = 1.0
    fuel_p_base: float = 3.0
    bias_temp: float = 0.0
    sensor_noise: float = 1.0


class EngineModel:
    """Modelo de motor 4 cilindros 600 cc com restritor: estado térmico/hidráulico."""

    def __init__(self, p: EngineParams, rng: np.random.Generator, T0: float = 80.0):
        self.p, self.rng = p, rng
        self.coolant = T0
        self.oil_t = T0 + 8
        self.oil_p = 3.0
        self.fuel_p = p.fuel_p_base
        self.lam = 1.0

    @staticmethod
    def torque_wot(rpm):
        return np.interp(rpm, T_WOT_RPM, T_WOT_NM)

    @staticmethod
    def map_wot(rpm):
        return 100.0 - 14.0 * (rpm / 12000.0) ** 2

    def step(self, rpm: float, tps: float, airspeed: float, dt: float, fault_type: Optional[str],
             prog: float) -> dict:
        p, rng = self.p, self.rng
        rpm = max(rpm, 900.0)
        # ---------------------------------------------------- admissão e torque
        mp = 28.0 + 72.0 * (max(tps, 0.0) / 100.0) ** 0.75 - 14.0 * (rpm / 12000.0) ** 2 * tps / 100.0
        mp = float(np.clip(mp, 22.0, 100.0))
        fric = 5.0 + 0.0016 * rpm
        frac = float(np.clip((mp - 22.0) / (self.map_wot(rpm) - 22.0), 0.0, 1.0))
        torque = float((self.torque_wot(rpm) + fric) * frac - fric)
        iat = p.ambient + 6.0 + 0.06 * (self.coolant - p.ambient) - 0.15 * airspeed
        ve = 0.78 + 0.22 * math.exp(-(((rpm - 8000.0) / 3500.0) ** 2))
        rho = 1.184 * 298.15 / (iat + 273.15)
        air = ve * DISP_L * rpm / 120.0 * rho * (mp / 101.3)             # kg/s
        lam_t = 1.0 - 0.13 * float(np.clip((mp - 60.0) / 35.0, 0, 1))
        fuel = air / (14.7 * lam_t)                                       # kg/s
        fuel_gs = fuel * 1000.0
        p_out = max(torque, 0.0) * rpm * 2 * math.pi / 60.0
        bte = p_out / max(fuel * LHV, 1e-9)
        # -------------------------------------------------------- térmica
        cool_f = p.cool_mult * (1 - 0.93 * prog if fault_type == "overheat" else 1.0)
        open_ = float(np.clip((self.coolant - 86.0) / 10.0, 0, 1))
        g = (0.04 + 0.62 * open_ + 0.005 * airspeed) * cool_f             # kW/K
        q = 0.30 * fuel_gs * 43.0 * (1 + 0.8 * prog if fault_type == "overheat" else 1.0)                                          # kW p/ o líquido
        self.coolant += (q - g * (self.coolant - p.ambient)) / 28.0 * dt
        oil_target = self.coolant + 8.0 + 18.0 * frac
        if fault_type == "oil_leak":
            oil_target += 14.0 * prog
        self.oil_t += (oil_target - self.oil_t) / 45.0 * dt
        # -------------------------------------------------------- hidráulica
        visc = float(np.clip(1.25 - 0.006 * (self.oil_t - 80.0), 0.7, 1.3))
        op_t = min(p.oil_mult * (0.9 + 0.00033 * rpm) * visc, 5.5)
        if fault_type == "oil_leak":
            op_t *= 1 - 0.70 * prog
        self.oil_p += (op_t - self.oil_p) / 0.4 * dt
        fp_t = p.fuel_p_base - 0.02 * fuel_gs
        if fault_type == "fuel_pump":
            fp_t *= 1 - 0.55 * prog
        self.fuel_p += (fp_t - self.fuel_p) / 0.3 * dt
        lam_off = 0.0
        if fault_type == "fuel_pump":
            lam_off = 0.14 * prog * float(np.clip((mp - 40.0) / 50.0, 0, 1))
        elif fault_type == "lean_mix":
            lam_off = 0.16 * prog
        self.lam += ((lam_t + lam_off) - self.lam) / 0.15 * dt
        batt = 13.9 + 0.35 * rpm / 12000.0 - (4.0 * prog if fault_type == "alternator" else 0.0)
        ign = 12.0 + 16.0 * rpm / 12000.0 - 10.0 * frac
        # --------------------------------------------------- injeção
        per_event = fuel_gs / (rpm / 120.0 * 4.0)                          # g por injeção
        inj_ms = 0.5 + per_event / 4.0 * 1000.0
        n = p.sensor_noise
        return dict(
            rpm=rpm + rng.normal(0, 8 * n), tps=tps + rng.normal(0, 0.3 * n),
            map_kpa=mp + rng.normal(0, 0.6 * n),
            coolant_temp=self.coolant + p.bias_temp + rng.normal(0, 0.12 * n),
            oil_temp=self.oil_t + p.bias_temp + rng.normal(0, 0.15 * n),
            oil_pressure=self.oil_p + rng.normal(0, 0.04 * n),
            fuel_pressure=self.fuel_p + rng.normal(0, 0.025 * n),
            lambda_=self.lam + rng.normal(0, 0.008 * n),
            battery_v=batt + rng.normal(0, 0.05 * n),
            inj_time_ms=inj_ms * (1 + rng.normal(0, 0.01 * n)),
            ign_advance=ign + rng.normal(0, 0.2 * n),
            fuel_flow_gs=fuel_gs * (1 + rng.normal(0, 0.015 * n)),
            intake_air_temp=iat + rng.normal(0, 0.2 * n), ambient_temp=p.ambient,
            torque=torque, bte_true=bte if p_out > 500 else float("nan"), frac=frac,
        )


# ---------------------------------------------------------------- sessão

GEAR_RATIOS = [2.75, 2.0, 1.667, 1.444, 1.304, 1.208]
PRIMARY, FINAL, R_WHEEL, MASS = 2.111, 3.4, 0.26, 290.0
RPM_IDLE, RPM_LIMIT = 1800.0, 12500.0


def _gear_total(g: int) -> float:
    return PRIMARY * GEAR_RATIOS[g - 1] * FINAL


def random_fault(rng, kind: str, duration: float, controlled: bool = False,
                 ftype: Optional[str] = None) -> FaultSpec:
    ftype = ftype or str(rng.choice(S.FAULT_TYPES))
    ramp = float(rng.uniform(20, 70))
    if controlled:
        cap = float(rng.uniform(0.35, 0.60))          # teste interrompido antes da condição crítica
        t0 = float(rng.uniform(0.15, 0.45) * duration)
    else:
        cap = 1.0
        t0 = float(rng.uniform(0.15, 0.5) * duration)
        ramp = min(ramp, max(duration - t0 - 15, 15))
    return FaultSpec(ftype, t0, ramp, cap)


def simulate_session(kind: str = "track", seed: int = 0, duration_s: float = 300.0,
                     fault: Optional[FaultSpec] = None, track_id: Optional[int] = None,
                     mode: Optional[str] = None, artifacts: bool = True) -> Iterator[dict]:
    """Gera amostras (dict) a 20 Hz, uma a uma (usável em modo "ao vivo").

    kind: 'dyno' | 'track' | 'controlled'. Para 'controlled', `mode` escolhe 'dyno' ou 'track'.
    """
    rng = np.random.default_rng(seed)
    run_mode = mode or ("dyno" if kind == "dyno" else "track")
    params = EngineParams(
        ambient=float(rng.uniform(18, 36) if run_mode == "track" else rng.uniform(20, 28)),
        cool_mult=float(rng.uniform(0.92, 1.08)), oil_mult=float(rng.uniform(0.95, 1.05)),
        fuel_p_base=float(rng.uniform(2.9, 3.1)), bias_temp=float(rng.normal(0, 0.4)),
    )
    eng = EngineModel(params, rng, T0=float(rng.uniform(70, 86)))
    dt = S.DT
    n_max = int(duration_s * S.FS)
    t_crit = fault.t_critical if fault else None
    stop_t = (t_crit + 4.0) if t_crit is not None else None   # parada ~4 s após condição crítica

    # ---- artefatos de aquisição (eventos de falha de sensor)
    events = []
    if artifacts:
        for _ in range(int(rng.integers(2, 7))):
            sensor = str(rng.choice(["coolant_temp", "oil_temp", "oil_pressure", "fuel_pressure",
                                     "lambda_", "battery_v", "map_kpa", "rpm"]))
            typ = "dropout" if (rng.random() < 0.5 or sensor in ("map_kpa", "rpm")) else "spike"
            events.append(dict(t=float(rng.uniform(10, duration_s - 10)), sensor=sensor, typ=typ,
                               dur=float(rng.uniform(0.1, 1.5)) if typ == "dropout" else dt))
    held = {"coolant_temp": None, "oil_temp": None}

    # ---- estado do veículo / dyno
    track = None
    if run_mode == "track":
        track = Track(track_id if track_id is not None else int(rng.integers(0, 3)))
        aggr = float(rng.uniform(0.85, 1.0))
        prof = track.speed_profile(1.25 * aggr, 6.0 * aggr, 10.5 * aggr)
        s, v, gear, shift_t, shift_cd, integ = 0.0, float(rng.uniform(6, 10)), 2, 0.0, 0.0, 0.0
        pedal_noise = 0.0
        lap_len = track.length
    else:
        plan = _dyno_plan(rng, duration_s)
        rpm_f = 3000.0
    tps_act, last_a = 0.0, 0.0
    t = 0.0
    for i in range(n_max):
        t = i * dt
        prog = fault.progress(t) if fault else 0.0
        ftype = fault.type if fault else None
        # ---------------------------------------------------- entradas de condução
        if run_mode == "track":
            idx = int(s) % lap_len
            look = int(s + max(v, 3.0) * 0.5) % lap_len
            v_ref = float(prof[look])
            err = v_ref - v
            pedal_noise += (-pedal_noise / 0.8) * dt + rng.normal(0, 2.0) * math.sqrt(dt)
            if err < -0.5:
                pedal, brake = 0.0, float(np.clip(2.6 * (-err), 0, 10.5 * aggr))
                integ = 0.0
            else:
                integ = float(np.clip(integ + 3.0 * err * dt, -15, 15))
                pedal = float(np.clip(12 + 0.55 * v + 30 * err + integ + pedal_noise, 0, 100))
                brake = 0.0
            ratio = _gear_total(gear)
            rpm_w = v / R_WHEEL * ratio * 60 / (2 * math.pi)
            rpm = max(rpm_w, 3500.0 if v < 4 else RPM_IDLE)
            shift_cd -= dt
            if shift_cd <= 0:
                if rpm > 11000 and gear < 6:
                    gear, shift_t, shift_cd = gear + 1, 0.12, 0.6
                elif rpm < 6200 and gear > 1:
                    gear, shift_t, shift_cd = gear - 1, 0.12, 0.6
                ratio = _gear_total(gear)
                rpm_w = v / R_WHEEL * ratio * 60 / (2 * math.pi)
                rpm = max(rpm_w, 3500.0 if v < 4 else RPM_IDLE)
            tps_act += (pedal - tps_act) / 0.08 * dt
            tps_eff = tps_act * (0.1 if shift_t > 0 else 1.0)
            shift_t = max(shift_t - dt, 0.0)
            if rpm >= RPM_LIMIT:
                tps_eff, rpm = 0.0, RPM_LIMIT
            airspeed = v
        else:
            rpm_t, pedal = plan(t)
            rpm_f += (rpm_t - rpm_f) / 0.35 * dt
            rpm, tps_act = rpm_f, pedal
            tps_eff, airspeed = tps_act, 8.0
        st = eng.step(rpm, tps_eff, airspeed, dt, ftype, prog)
        # ---------------------------------------------------- dinâmica longitudinal
        if run_mode == "track":
            torque = st["torque"]
            f_w = torque * ratio * 0.92 / R_WHEEL
            f_w = min(f_w, 1.4 * G * MASS)
            drag = 0.5 * 1.2 * 1.1 * v * v
            roll = 0.016 * MASS * G
            a = (f_w - drag - roll) / (MASS * 1.08) - brake / 1.0 * (1.0 if brake > 0 else 0.0)
            v = max(v + a * dt, 2.0)
            s += v * dt
            k = track.kappa[int(s) % lap_len]
            lat = v * v * k / G
            long_g = a / G
            speed_kmh = v * 3.6
            wheel_kmh = speed_kmh * (1 + 0.01 + 0.04 * max(long_g, 0)) + rng.normal(0, 0.2)
            lap = int(s // lap_len) + 1
            dist = s
            gear_out = gear
        else:
            lat = long_g = 0.0
            speed_kmh = wheel_kmh = dist = 0.0
            lap, gear_out = 0, 0

        cls = health_class(prog)
        if stop_t is not None and t >= stop_t:
            break
        row = dict(
            timestamp=t + float(rng.normal(0, 0.002)) * (1 if artifacts else 0),
            rpm=st["rpm"], tps=st["tps"], pedal_pos=float(pedal) + rng.normal(0, 0.3),
            map_kpa=st["map_kpa"], coolant_temp=st["coolant_temp"], oil_temp=st["oil_temp"],
            oil_pressure=st["oil_pressure"], fuel_pressure=st["fuel_pressure"],
            lambda_=st["lambda_"], battery_v=st["battery_v"], inj_time_ms=st["inj_time_ms"],
            ign_advance=st["ign_advance"], fuel_flow_gs=st["fuel_flow_gs"],
            intake_air_temp=st["intake_air_temp"], ambient_temp=st["ambient_temp"],
            vehicle_speed=speed_kmh, long_accel=long_g + rng.normal(0, 0.03),
            lat_accel=lat + rng.normal(0, 0.03), gear=gear_out, wheel_speed=wheel_kmh,
            lap=lap, distance_m=dist,
            torque_nm=(st["torque"] + rng.normal(0, 0.6)) if run_mode == "dyno" else float("nan"),
        )
        # temperaturas a 10 Hz (sample-and-hold)
        if artifacts:
            for sname in held:
                if i % 2 == 0 or held[sname] is None:
                    held[sname] = row[sname]
                row[sname] = held[sname]
        # eventos de sensor
        sens_flag = 0
        if artifacts:
            for ev in events:
                if ev["t"] <= t < ev["t"] + ev["dur"] + 1e-9:
                    sens_flag = 1
                    if ev["typ"] == "dropout":
                        row[ev["sensor"]] = float("nan")
                    else:
                        row[ev["sensor"]] = row[ev["sensor"]] * float(rng.choice([0.25, 2.6]))
        row.update(
            label_health_class=cls,
            label_critical_5s=int(t_crit is not None and (t_crit - S.CRITICAL_HORIZON_S) <= t),
            label_fault_type=ftype if prog > 0 else "none",
            label_fault_progress=prog, label_sensor_fault=sens_flag,
            label_bte_true=st["bte_true"],
        )
        yield row


def _dyno_plan(rng, duration_s):
    """Plano de bancada: varreduras WOT, regimes estáveis e transientes (rpm, pedal)."""
    segs, t = [], 0.0
    while t < duration_s + 30:
        kind = rng.choice(["sweep", "steady", "transient"], p=[0.3, 0.4, 0.3])
        if kind == "sweep":
            d = float(rng.uniform(12, 22))
            segs.append(("sweep", t, d, float(rng.uniform(2500, 4000)), float(rng.uniform(10500, 12200))))
        elif kind == "steady":
            d = float(rng.uniform(15, 40))
            segs.append(("steady", t, d, float(rng.uniform(3500, 11000)), float(rng.uniform(15, 95))))
        else:
            d = float(rng.uniform(10, 25))
            segs.append(("transient", t, d, float(rng.uniform(4000, 9000)), float(rng.uniform(5, 15))))
        t += d
    offs = rng.uniform(0, 6.28, size=3)

    def plan(tt):
        for kind, t0, d, a, b in segs:
            if t0 <= tt < t0 + d:
                x = (tt - t0) / d
                if kind == "sweep":
                    return (a + (b - a) * x, 100.0)
                if kind == "steady":
                    return (a, b)
                return (a + 1500 * math.sin(6.28 * x * 2 + offs[0]), 30 + 60 * abs(math.sin(6.28 * x * 3 + offs[1])))
        return (3000.0, 10.0)

    return plan


# ------------------------------------------------------------- utilitários


def session_to_frames(kind: str, seed: int, duration_s: float, fault: Optional[FaultSpec] = None,
                      track_id: Optional[int] = None, mode: Optional[str] = None,
                      artifacts: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simula uma sessão inteira. Retorna (raw_sensores, labels) com o mesmo nº de linhas."""
    rows = list(simulate_session(kind, seed, duration_s, fault, track_id, mode, artifacts))
    df = pd.DataFrame(rows)
    rng = np.random.default_rng(seed + 7)
    if artifacts and len(df) > 100:                        # duplicatas e inversões leves de timestamp
        dup = rng.choice(len(df) - 1, size=max(1, len(df) // 4000), replace=False)
        df = pd.concat([df, df.iloc[dup]]).sort_index(kind="stable").reset_index(drop=True)
    labels = df[["timestamp"] + S.LABEL_COLS].copy()
    raw = df[S.SENSOR_COLS].copy()
    return raw, labels
