import numpy as np

from config import settings as S
from src.acquisition.simulator import session_to_frames
from src.features.engineering import BASE_FEATURES, BUFFER_SAMPLES, add_basic_features
from src.preprocessing.cleaning import clean_session


def _session():
    raw, lab = session_to_frames("track", 11, 90)
    for c in S.LABEL_COLS:
        raw[c] = lab[c].to_numpy()
    return raw


def test_cleaning_uniform_grid_and_report():
    c, rep = clean_session(_session())
    assert np.allclose(np.diff(c.timestamp), S.DT, atol=1e-6)
    assert c.timestamp.is_monotonic_increasing and not c.timestamp.duplicated().any()
    assert "spikes" in rep and "out_of_range" in rep


def test_spike_removed_and_long_gap_not_filled():
    raw = _session()
    raw.loc[400, "oil_pressure"] = 50.0                       # valor impossível
    raw.loc[600, "coolant_temp"] = raw.loc[600, "coolant_temp"] + 40   # pico
    raw.loc[800:900, "lambda_"] = np.nan                       # 5 s sem leitura
    c, _ = clean_session(raw)
    assert c.oil_pressure.max() < 12
    assert c.coolant_temp.max() < 130
    assert c.lambda_.iloc[850:890].isna().all()                # falha prolongada NÃO é preenchida


def test_features_are_causal_and_buffer_consistent():
    c, _ = clean_session(_session())
    full = add_basic_features(c)
    n = 1500
    part = add_basic_features(c.iloc[:n].copy())
    assert np.allclose(full[BASE_FEATURES].iloc[:n].to_numpy(), part[BASE_FEATURES].to_numpy(), equal_nan=True)
    buf = add_basic_features(c.iloc[n - BUFFER_SAMPLES:n].copy())
    assert np.allclose(full[BASE_FEATURES].iloc[n - 1].to_numpy(), buf[BASE_FEATURES].iloc[-1].to_numpy(),
                       atol=1e-6, equal_nan=True)
