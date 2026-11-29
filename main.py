#!/usr/bin/env python3
"""engine_ai - AI-Powered Engine Health & Efficiency Agent (FSAE)

Uso:
  python main.py all                 # tudo: gera dados -> treina -> agente lê data/incoming -> avalia -> relatórios
  python main.py all --quick         # versão rápida (menos sessões/árvores) para testes
  python main.py generate            # dados falsos realistas (treino/val/teste + sessões de demo)
  python main.py train               # limpeza + features + modelos (anomalia, risco, saúde, eficiência)
  python main.py agent               # o agente lê TODOS os CSV novos de data/incoming/ automaticamente
  python main.py agent --watch       # idem, mas fica monitorando a pasta (novos arquivos são lidos sozinhos)
  python main.py live --fault oil_leak   # simulador AO VIVO alimentando o agente amostra a amostra
  python main.py evaluate            # métricas do agente (antecedência, falsos alarmes, estabilidade)
  python main.py report              # gráficos PNG por sessão em outputs/reports/
  python main.py serve               # dashboard web em http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import settings as S  # noqa: E402


def cmd_generate(a):
    from src.acquisition.generate_data import generate_dataset, generate_demo_sessions
    man = generate_dataset(seed=a.seed, scale=0.4 if a.quick else 1.0)
    demos = generate_demo_sessions()
    print(man.groupby(["split", "kind"]).size().unstack(fill_value=0))
    print(f"{len(man)} sessões, {int(man.n_rows.sum()):,} amostras. Demos em {S.INCOMING}: {[d.name for d in demos]}")


def cmd_train(a):
    from src.models.training import train_all
    m = train_all(seed=a.seed, quick=a.quick)
    print("\n== Métricas (teste) ==")
    r = m["risk_test"]
    print(f"Risco 5 s: AP={r['avg_precision']:.3f} ROC-AUC={r['roc_auc']:.3f} recall={r['recall_at_crit']:.2f} "
          f"precisão={r['precision_at_crit']:.2f} FPR={r['false_positive_rate_at_crit']:.4f}")
    e = m["efficiency_test"]
    for k, v in e.items():
        print(f"{k}: MAE={v['MAE']:.4f} RMSE={v['RMSE']:.4f} R²={v['R2']:.3f}")


def _process(agent, path: Path):
    from src.acquisition.loader import load_raw_csv
    from src.decision_agent.logger import save_session
    dec = agent.analyze_dataframe(load_raw_csv(path))
    info = save_session(path.stem, dec)
    ev = dec[dec["state"].ne(dec["state"].shift())]
    print(f"\n[agente] {path.name}: {info['n_samples']} amostras, pior estado = {info['worst_state']}")
    t0 = dec["timestamp"].iloc[0]
    for r in ev.itertuples():
        print(f"   t={r.timestamp - t0:7.1f}s  {r.state:<9} {r.recommendation:<22} conf={r.confidence:.2f}  {r.reasons[:110]}")


def cmd_agent(a):
    from src.acquisition.loader import watch_folder
    from src.decision_agent.agent import EngineAgent
    agent = EngineAgent()
    S.INCOMING.mkdir(parents=True, exist_ok=True)
    if a.watch:
        print(f"Monitorando {S.INCOMING} (Ctrl+C para sair)...")
    try:
        for p in watch_folder(S.INCOMING, poll_s=2.0, once=not a.watch):
            _process(agent, p)
    except KeyboardInterrupt:
        pass


def cmd_live(a):
    """Simulador ao vivo -> agente em modo streaming (process_sample) + CSV gravado em data/incoming/live_*.csv."""
    import csv
    import numpy as np
    from src.acquisition.simulator import random_fault, simulate_session
    from src.decision_agent.agent import EngineAgent
    agent = EngineAgent()
    dur = a.duration
    fault = None
    if a.fault != "none":
        fault = random_fault(np.random.default_rng(a.seed), "track", dur, ftype=a.fault)
        fault.t_start, fault.ramp_s = 0.35 * dur, 0.30 * dur
    out = S.INCOMING / f"live_{a.fault}_{a.seed}.csv.part"
    last, n = None, 0
    t_wall = time.time()
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=S.SENSOR_COLS, extrasaction="ignore")
        w.writeheader()
        for row in simulate_session("track", a.seed, dur, fault, track_id=a.seed % 3):
            w.writerow({k: row[k] for k in S.SENSOR_COLS})
            d = agent.process_sample(row)
            n += 1
            if d["state"] != last:
                last = d["state"]
                print(f"t={d['timestamp']:6.1f}s  {d['state']:<9} {d['recommendation']:<22} "
                      f"risco={d['risk_smoothed']:.2f}  {d['reasons'][:100]}", flush=True)
            if a.realtime:
                time.sleep(max(0, n / S.FS - (time.time() - t_wall)))
    final = out.with_suffix("")          # remove .part -> o modo watch passa a enxergar o arquivo
    out.rename(final)
    print(f"{n} amostras processadas em {time.time() - t_wall:.1f}s; CSV salvo em {final.name}")


def cmd_evaluate(a):
    from src.decision_agent.evaluate import evaluate_agent
    df, sm = evaluate_agent()
    cols = ["session_id", "has_critical_event", "t_critical", "first_warning", "first_critical",
            "lead_warning_s", "lead_critical_s", "n_warning_entries", "n_critical_entries"]
    print(df[[c for c in cols if c in df.columns]].to_string(index=False))
    print(json.dumps(sm, indent=2))


def cmd_report(a):
    from src.dashboard.report import make_reports
    for p in make_reports():
        print("gerado:", p)


def cmd_serve(a):
    import uvicorn
    uvicorn.run("src.dashboard.api:app", host=a.host, port=a.port, reload=False)


def cmd_all(a):
    cmd_generate(a)
    cmd_train(a)
    cmd_agent(argparse.Namespace(watch=False))
    cmd_evaluate(a)
    cmd_report(a)
    print("\nPronto. Dashboard: python main.py serve  |  Ao vivo: python main.py live --fault oil_leak")


def main():
    ap = argparse.ArgumentParser(description="engine_ai - agente de saúde e eficiência de motor FSAE")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in [("generate", cmd_generate), ("train", cmd_train), ("evaluate", cmd_evaluate),
                     ("report", cmd_report), ("all", cmd_all)]:
        p = sub.add_parser(name)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--quick", action="store_true")
        p.set_defaults(fn=fn)
    p = sub.add_parser("agent"); p.add_argument("--watch", action="store_true"); p.set_defaults(fn=cmd_agent)
    p = sub.add_parser("live")
    p.add_argument("--fault", default="none", choices=["none"] + S.FAULT_TYPES)
    p.add_argument("--duration", type=float, default=200.0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--realtime", action="store_true", help="respeita 20 Hz (padrão: o mais rápido possível)")
    p.set_defaults(fn=cmd_live)
    p = sub.add_parser("serve"); p.add_argument("--host", default="127.0.0.1"); p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_serve)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
