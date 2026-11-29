import numpy as np

from config import settings as S
from src.acquisition.simulator import FaultSpec, health_class, session_to_frames


def test_columns_and_rate():
    raw, lab = session_to_frames("track", 1, 60)
    assert list(raw.columns) == S.SENSOR_COLS
    assert list(lab.columns) == ["timestamp"] + S.LABEL_COLS
    assert len(raw) == len(lab) and len(raw) >= 1200


def test_physical_plausibility():
    raw, _ = session_to_frames("track", 2, 120, artifacts=False)
    assert 70 < raw.coolant_temp.mean() < 105
    assert raw.rpm.between(1000, 13000).all()
    assert raw.oil_pressure.between(1.0, 6.0).all()
    assert raw.fuel_pressure.between(2.5, 3.5).all()


def test_fault_labels_consistent():
    f = FaultSpec("oil_leak", t_start=20, ramp_s=40)
    raw, lab = session_to_frames("track", 3, 120, fault=f)
    assert (lab.label_health_class == 3).any()
    assert lab.label_critical_5s.sum() >= 5 * S.FS
    t_crit = f.t_critical
    first_pos = lab.timestamp[lab.label_critical_5s == 1].min()
    assert abs(first_pos - (t_crit - S.CRITICAL_HORIZON_S)) < 0.2
    assert raw.timestamp.max() < t_crit + 4.5          # sessão encerra ~4 s após a condição crítica
    assert health_class(0.0) == 0 and health_class(0.9) == 3


def test_controlled_never_critical():
    f = FaultSpec("overheat", 10, 30, cap=0.55)
    _, lab = session_to_frames("controlled", 4, 80, fault=f, mode="dyno")
    assert lab.label_health_class.max() <= 2 and lab.label_critical_5s.sum() == 0
