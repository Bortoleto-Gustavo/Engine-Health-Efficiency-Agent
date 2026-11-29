"""Configuração central do projeto engine_ai.

ATENÇÃO: todos os limites (HARD_LIMITS) e faixas físicas abaixo são
ILUSTRATIVOS e calibrados para o motor SIMULADO. Para um motor real eles
devem ser definidos pela engenharia (especificação do motor, instrumentação,
regulamento da competição e procedimentos da equipe).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
LABELED = DATA / "labeled"
DATASETS = DATA / "datasets"
INCOMING = DATA / "incoming"
MODELS = ROOT / "models"
OUTPUTS = ROOT / "outputs"

# ----------------------------------------------------------------- amostragem
FS = 20                 # Hz - taxa uniforme do pipeline (após sincronização)
DT = 1.0 / FS

# --------------------------------------------------------------------- colunas
SENSOR_COLS = [
    "timestamp", "rpm", "tps", "pedal_pos", "map_kpa", "coolant_temp", "oil_temp",
    "oil_pressure", "fuel_pressure", "lambda_", "battery_v", "inj_time_ms",
    "ign_advance", "fuel_flow_gs", "intake_air_temp", "ambient_temp",
    "vehicle_speed", "long_accel", "lat_accel", "gear", "wheel_speed",
    "lap", "distance_m", "torque_nm",
]
LABEL_COLS = [
    "label_health_class", "label_critical_5s", "label_fault_type",
    "label_fault_progress", "label_sensor_fault", "label_bte_true",
]
# sensores críticos (validade monitorada pelo agente)
CRITICAL_SENSORS = ["rpm", "coolant_temp", "oil_temp", "oil_pressure", "fuel_pressure", "lambda_"]

# faixas físicas plausíveis -> fora disso o valor é "impossível" (sensor com defeito)
PHYS_RANGES = {
    "rpm": (0, 16000), "tps": (-2, 102), "pedal_pos": (-2, 102), "map_kpa": (5, 260),
    "coolant_temp": (-20, 160), "oil_temp": (-20, 200), "oil_pressure": (-0.2, 12),
    "fuel_pressure": (-0.2, 8), "lambda_": (0.5, 2.0), "battery_v": (4, 18),
    "inj_time_ms": (0, 30), "ign_advance": (-20, 60), "fuel_flow_gs": (0, 15),
    "intake_air_temp": (-20, 120), "ambient_temp": (-20, 60), "vehicle_speed": (0, 200),
    "long_accel": (-4, 4), "lat_accel": (-4, 4), "gear": (0, 7), "wheel_speed": (0, 220),
}
# desvio máximo (abs.) em relação à mediana móvel causal de 5 amostras = "pico"
SPIKE_THRESH = {
    "coolant_temp": 6.0, "oil_temp": 6.0, "oil_pressure": 0.9, "fuel_pressure": 0.7,
    "lambda_": 0.2, "battery_v": 1.2,
}

CLASS_NAMES = {0: "Operação normal", 1: "Anomalia leve", 2: "Condição de risco", 3: "Condição crítica"}
FAULT_TYPES = ["oil_leak", "overheat", "fuel_pump", "lean_mix", "alternator"]

# fronteiras de progresso de falha -> classe de saúde (usadas só pelo simulador/rotulagem)
CLASS_BOUNDS = (0.10, 0.40, 0.75)
CRITICAL_HORIZON_S = 5.0

# ---------------------------------------------------------------- limites duros
# (camada 1 do agente - independentes de ML). Valores para o motor SIMULADO.
HARD_LIMITS = {
    "rpm_over":        {"persist_s": 0.2, "msg": "RPM acima do limite admissível"},
    "coolant_over":    {"persist_s": 1.0, "msg": "Temperatura do motor acima do limite"},
    "oil_temp_over":   {"persist_s": 1.0, "msg": "Temperatura do óleo acima do limite"},
    "oil_press_low":   {"persist_s": 0.5, "msg": "Pressão de óleo incompatível com o regime de rotação"},
    "fuel_press_low":  {"persist_s": 0.5, "msg": "Pressão de combustível insuficiente para a condição exigida"},
    "lean_high_load":  {"persist_s": 0.5, "msg": "Mistura pobre sob alta carga"},
    "battery_low":     {"persist_s": 1.0, "msg": "Tensão de bateria crítica"},
}
LIMIT_VALUES = {
    "rpm_max": 13000.0, "coolant_max": 115.0, "oil_temp_max": 145.0,
    "oil_press_min": 0.9,      # bar (válido para rpm > 4000)
    "fuel_press_min": 1.6,     # bar (válido para rpm > 3000)
    "lambda_lean_max": 1.12,   # com tps > 60 %
    "battery_min": 10.5,
}

# ------------------------------------------------------------ parâmetros do agente
AGENT = {
    "risk_ema_alpha": 0.25,
    "anomaly_ema_alpha": 0.10,
    "class_ema_alpha": 0.20,
    "warn_enter_samples": 10,        # 0,5 s
    "crit_enter_samples": 6,         # 0,3 s
    "exit_hold_crit_samples": 60,    # 3 s para sair de CRITICAL
    "exit_hold_warn_samples": 100,   # 5 s para sair de WARNING
    "exit_hold_emerg_samples": 100,
    "anomaly_persist_reduce_samples": 60,   # anomalia persistente (3 s) => reduzir carga
    "sensor_invalid_warn_s": 1.0,
    "sensor_invalid_crit_s": 5.0,
    "warmup_samples": 100,           # 5 s: janelas de features incompletas (igual ao treino)
    "ml_every": 4,                   # modo streaming: ML a cada N amostras (5 Hz)
}
