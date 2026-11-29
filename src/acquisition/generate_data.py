"""Gera o dataset sintético completo (treino/validação/teste) e as sessões de demonstração.

Saídas:
  data/raw/<dyno|track|controlled_tests>/<id>.csv   -> sensores (o que o ECU/telemetria registra)
  data/labeled/<id>_labels.csv                      -> rótulos (health class, evento crítico em 5 s, ...)
  data/datasets/manifest.csv                        -> lista de sessões, split e tipo de falha
  data/incoming/demo_*.csv                          -> sessões "novas" que o agente lê automaticamente
"""
from __future__ import annotations

import hashlib
import shutil
from typing import Optional

import numpy as np
import pandas as pd

from config import settings as S
from src.acquisition.simulator import FaultSpec, random_fault, session_to_frames

SPLIT_PLAN = {
    # split: (dyno, track_normal, track_fault, controlled)
    "train": (8, 12, 20, 12),
    "val":   (2, 3, 5, 3),
    "test":  (2, 3, 5, 3),
}
KIND_DIR = {"dyno": "dyno", "track": "track", "controlled": "controlled_tests"}


def _write(sid, kind, raw, lab, folder):
    p = folder / f"{sid}.csv"
    raw.to_csv(p, index=False, float_format="%.5g")
    lab.to_csv(S.LABELED / f"{sid}_labels.csv", index=False, float_format="%.5g")
    return p


def generate_dataset(seed: int = 42, scale: float = 1.0, clean_first: bool = True) -> pd.DataFrame:
    """scale<1 reduz o número de sessões (útil para testes rápidos)."""
    if clean_first:
        for d in list(S.RAW.glob("*")) + [S.LABELED, S.DATASETS, S.PROCESSED]:
            if d.is_dir():
                for f in d.glob("*"):
                    if f.is_file() and f.name != ".gitkeep":
                        f.unlink()
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    ftype_cycle = {s: i for i, s in enumerate(S.FAULT_TYPES)}
    fault_counter = 0
    for split, (n_dyno, n_tn, n_tf, n_ctl) in SPLIT_PLAN.items():
        plan = ([("dyno", None)] * max(int(n_dyno * scale), 1) +
                [("track", None)] * max(int(n_tn * scale), 1) +
                [("track", "fault")] * max(int(n_tf * scale), 2) +
                [("controlled", "fault")] * max(int(n_ctl * scale), 2))
        for kind, has_fault in plan:
            k += 1
            sseed = int(rng.integers(1, 10**8))
            dur = float(rng.uniform(150, 330) if kind == "track" else rng.uniform(150, 280))
            fault, mode = None, None
            if has_fault:
                ftype = S.FAULT_TYPES[fault_counter % len(S.FAULT_TYPES)]
                fault_counter += 1
                fault = random_fault(np.random.default_rng(sseed), kind, dur,
                                     controlled=(kind == "controlled"), ftype=ftype)
            if kind == "controlled":
                mode = "dyno" if rng.random() < 0.5 else "track"
            sid = f"{kind[:3]}_{split}_{k:03d}"
            raw, lab = session_to_frames(kind, sseed, dur, fault, mode=mode)
            _write(sid, kind, raw, lab, S.RAW / KIND_DIR[kind])
            rows.append(dict(session_id=sid, kind=kind, split=split, mode=mode or kind,
                             fault_type=fault.type if fault else "none",
                             fault_cap=fault.cap if fault else 0.0,
                             t_fault_start=fault.t_start if fault else np.nan,
                             t_critical=(fault.t_critical if fault and fault.t_critical else np.nan),
                             duration_s=len(raw) / S.FS, n_rows=len(raw), seed=sseed,
                             ambient=float(raw["ambient_temp"].iloc[0]),
                             path=str((S.RAW / KIND_DIR[kind] / f"{sid}.csv").relative_to(S.ROOT))))
    man = pd.DataFrame(rows)
    man.to_csv(S.DATASETS / "manifest.csv", index=False)
    ver = hashlib.md5(man.to_csv(index=False).encode()).hexdigest()[:10]
    (S.DATASETS / "VERSION").write_text(ver)
    return man


DEMO_SESSIONS = [
    ("demo_normal", None, 240),
    ("demo_oil_leak", "oil_leak", 300),
    ("demo_overheat", "overheat", 330),
    ("demo_lean_mix", "lean_mix", 260),
]


def generate_demo_sessions(seed: int = 777, only: Optional[list[str]] = None) -> list:
    """Sessões inéditas (seeds fora do treino) escritas em data/incoming/ para o agente ler."""
    S.INCOMING.mkdir(parents=True, exist_ok=True)
    out = []
    for i, (sid, ftype, dur) in enumerate(DEMO_SESSIONS):
        if only and sid not in only:
            continue
        sseed = seed + 31 * i
        fault = random_fault(np.random.default_rng(sseed), "track", dur, ftype=ftype) if ftype else None
        if fault:
            fault.t_start, fault.ramp_s = 0.35 * dur, 0.30 * dur
        raw, lab = session_to_frames("track", sseed, dur, fault, track_id=(i % 3))
        raw.to_csv(S.INCOMING / f"{sid}.csv", index=False, float_format="%.5g")
        lab.to_csv(S.LABELED / f"{sid}_labels.csv", index=False, float_format="%.5g")
        out.append(S.INCOMING / f"{sid}.csv")
    return out
