"""Treino e avaliação de todos os modelos (Etapas 5A, 5B e 7).

Divisão por SESSÃO (nunca por linhas aleatórias): train / val / test vêm do manifesto.
Saídas em models/: *.pkl, thresholds.json, metadata.json e outputs/metrics.json.
"""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_score,
                             recall_score, roc_auc_score)

from config import settings as S
from src.acquisition.loader import find_sessions, load_labeled
from src.features.engineering import (ANOMALY_FEATURES, MODEL_FEATURES, add_basic_features,
                                      add_residual_features)
from src.models.anomaly import AnomalyDetector
from src.models.baseline import ContextBaseline
from src.models.efficiency import (BTEModel, ConsumptionModel, PerformanceModel, regression_metrics)
from src.models.risk import HealthClassifier, RiskPredictor
from src.preprocessing.cleaning import clean_session
from src.preprocessing.pipeline import FeaturePipeline

WARMUP = 100   # amostras iniciais descartadas (janelas ainda incompletas)


def _log(msg):
    print(f"[train] {msg}", flush=True)


def prepare_processed(man: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Etapas 3-4 (parte 1): limpeza + features básicas; salva em data/processed/."""
    out = {}
    for r in man.itertuples():
        df = load_labeled(r.session_id, S.ROOT / r.path)
        c, rep = clean_session(df, mode="offline")
        f = add_basic_features(c)
        f["session_id"], f["split"], f["kind"], f["mode"] = r.session_id, r.split, r.kind, r.mode
        f = f.iloc[WARMUP:].reset_index(drop=True)
        f.to_pickle(S.PROCESSED / f"{r.session_id}.pkl")
        (S.PROCESSED / f"{r.session_id}_cleaning.json").write_text(json.dumps(rep))
        out[r.session_id] = f
    return out


def _normal_mask(d: pd.DataFrame) -> pd.Series:
    return (d["label_fault_progress"] == 0) & (d["label_sensor_fault"] == 0) & (d["engine_on"] == 1)


def train_all(seed: int = 0, quick: bool = False) -> dict:
    t0 = time.time()
    man = find_sessions()
    _log(f"{len(man)} sessões; limpando e extraindo features...")
    sessions = prepare_processed(man)
    allf = pd.concat(sessions.values(), ignore_index=True)
    tr, va, te = (allf[allf.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    _log(f"linhas: train={len(tr):,} val={len(va):,} test={len(te):,}")

    # --------------------------------------------- baseline contextual + resíduos
    base = ContextBaseline(max_iter=40 if quick else 120, seed=seed).fit(tr, _normal_mask(tr))
    tr, va, te = (add_residual_features(x, base) for x in (tr, va, te))
    pipe = FeaturePipeline(MODEL_FEATURES).fit(tr)
    metrics: dict = {}

    # ------------------------------------------------------- 5A-A anomalias (IF)
    _log("Isolation Forest (comportamento normal)...")
    ad = AnomalyDetector(n_estimators=60 if quick else 150, seed=seed).fit(
        tr[_normal_mask(tr)], va[_normal_mask(va)])
    for name, x in (("val", va), ("test", te)):
        sc = ad.score(x)
        nm = _normal_mask(x).to_numpy()
        faulty = (x["label_health_class"] >= 2).to_numpy()
        metrics[f"anomaly_{name}"] = {
            "score_mean_normal": float(sc[nm].mean()), "score_p99_normal": float(np.percentile(sc[nm], 99)),
            "score_mean_risk_or_critical": float(sc[faulty].mean()) if faulty.any() else None,
            "roc_auc_risk_vs_normal": float(roc_auc_score(np.r_[np.zeros(nm.sum()), np.ones(faulty.sum())],
                                                           np.r_[sc[nm], sc[faulty]])) if faulty.any() else None}

    # --------------------------------------------- 5A-B supervisionado (saúde + risco 5 s)
    _log("Classificador de saúde (0-3) e preditor de risco (5 s)...")
    hc = HealthClassifier(seed=seed).fit(tr)
    rp = RiskPredictor(seed=seed).fit(tr)
    r_val = rp.predict_proba(va)
    neg = ((va["label_critical_5s"] == 0) & (va["label_health_class"] <= 1)).to_numpy()
    thr_warn = float(np.clip(np.percentile(r_val[neg], 99.5), 0.15, 0.5))
    thr_crit = float(np.clip(max(np.percentile(r_val[neg], 99.95), 0.5), 0.5, 0.9))
    a_val = ad.score(va)
    thresholds = {"risk_warn": thr_warn, "risk_crit": thr_crit,
                  "anomaly_warn": float(max(0.7, np.percentile(a_val[_normal_mask(va).to_numpy()], 99.5)))}
    for name, x in (("val", va), ("test", te)):
        r = rp.predict_proba(x)
        y = x["label_critical_5s"].to_numpy()
        pred = r >= thr_crit
        ph = hc.predict_proba(x)
        yc = x["label_health_class"].to_numpy()
        m = {"positive_rate": float(y.mean()),
             "avg_precision": float(average_precision_score(y, r)) if y.any() else None,
             "roc_auc": float(roc_auc_score(y, r)) if 0 < y.sum() < len(y) else None,
             "recall_at_crit": float(recall_score(y, pred, zero_division=0)),
             "precision_at_crit": float(precision_score(y, pred, zero_division=0)),
             "false_positive_rate_at_crit": float(((pred) & (y == 0)).sum() / max((y == 0).sum(), 1)),
             "false_negative_rate_at_crit": float(((~pred) & (y == 1)).sum() / max((y == 1).sum(), 1)),
             "health_accuracy": float((ph.argmax(1) == yc).mean()),
             "health_confusion_matrix": confusion_matrix(yc, ph.argmax(1), labels=[0, 1, 2, 3]).tolist()}
        metrics[f"risk_{name}"] = m

    # --------------------------------------------------- 5B eficiência
    _log("Modelos de eficiência (BTE, consumo, desempenho)...")
    nt, nv, ne = _normal_mask(tr), _normal_mask(va), _normal_mask(te)
    bte = BTEModel(seed)
    meas = BTEModel.measured_bte(tr)
    ok = nt & tr["torque_nm"].notna() & (tr["fuel_flow_gs"] > 0.4) & (tr["torque_nm"] > 2) & meas.between(0.05, 0.45)
    bte.fit(tr[ok], meas[ok])
    cons = ConsumptionModel(seed).fit(tr[nt], tr.loc[nt, "fuel_flow_gs"])
    pm = nt & (tr["gear"] > 0) & (tr["tps"] > 10)
    perf = PerformanceModel(seed).fit(tr[pm], tr.loc[pm, "long_accel"])
    for name, x, nm in (("val", va, nv), ("test", te, ne)):
        e = {}
        mb = BTEModel.measured_bte(x)
        okb = nm & x["torque_nm"].notna() & (x["fuel_flow_gs"] > 0.4) & (x["torque_nm"] > 2) & mb.between(0.05, 0.45)
        if okb.any():
            e["bte_bench_vs_measured"] = regression_metrics(mb[okb], bte.predict(x[okb]))
        okt = nm & x["label_bte_true"].between(0.1, 0.45) & (x["gear"] > 0)
        if okt.any():                    # transferência bancada -> pista (sem torque na pista)
            e["bte_track_vs_truth"] = regression_metrics(x.loc[okt, "label_bte_true"], bte.predict(x[okt]))
        e["fuel_flow"] = regression_metrics(x.loc[nm, "fuel_flow_gs"], cons.predict(x[nm]))
        pmx = nm & (x["gear"] > 0) & (x["tps"] > 10)
        if pmx.any():
            e["longitudinal_accel_g"] = regression_metrics(x.loc[pmx, "long_accel"], perf.predict(x[pmx]))
        metrics[f"efficiency_{name}"] = e

    # ------------------------------------------------------------ salvar
    S.MODELS.mkdir(exist_ok=True)
    for name, obj in [("context_baseline", base), ("preprocessing_pipeline", pipe), ("anomaly_detector", ad),
                      ("health_classifier", hc), ("risk_predictor", rp), ("efficiency_model", bte),
                      ("consumption_model", cons), ("performance_model", perf)]:
        joblib.dump(obj, S.MODELS / f"{name}.pkl")
    (S.MODELS / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    ver = (S.DATASETS / "VERSION").read_text() if (S.DATASETS / "VERSION").exists() else "?"
    meta = {"trained_at": datetime.now().isoformat(timespec="seconds"), "dataset_version": ver,
            "n_sessions": int(len(man)), "features": MODEL_FEATURES, "anomaly_features": ANOMALY_FEATURES,
            "thresholds": thresholds, "sklearn": sklearn.__version__, "python": platform.python_version(),
            "seed": seed, "quick": quick, "train_seconds": round(time.time() - t0, 1),
            "hyperparameters": {"risk": "HistGradientBoosting(200 it, lr .08, 31 leaves)",
                                "anomaly": "IsolationForest(150 trees, max_samples 2048)"}}
    (S.MODELS / "metadata.json").write_text(json.dumps(meta, indent=2))
    S.OUTPUTS.mkdir(exist_ok=True)
    (S.OUTPUTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    _log(f"concluído em {time.time() - t0:.0f}s; thresholds={thresholds}")
    return metrics
