"""Gráficos PNG por sessão (estado, risco, sinais, eficiência)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from config import settings as S  # noqa: E402

COLORS = {"NORMAL": "#2e9e5b", "WARNING": "#e0a800", "CRITICAL": "#e4572e", "EMERGENCY": "#9b1d20"}


def plot_session(csv_path, out_png):
    d = pd.read_csv(csv_path)
    t = d["timestamp"] - d["timestamp"].iloc[0]
    fig, ax = plt.subplots(5, 1, figsize=(12, 11), sharex=True, gridspec_kw={"height_ratios": [1, 1.2, 1.2, 1.2, 1]})
    for st, c in COLORS.items():
        m = d["state"] == st
        ax[0].fill_between(t, 0, 1, where=m, color=c, step="mid", label=st)
    ax[0].set_yticks([]); ax[0].legend(ncol=4, loc="upper left", fontsize=8); ax[0].set_title(csv_path.stem.replace("_decisions", ""))
    ax[1].plot(t, d["risk_prob"], lw=.5, alpha=.4, label="risco (bruto)")
    ax[1].plot(t, d["risk_smoothed"], label="risco (suavizado)")
    ax[1].plot(t, d["anomaly_score"].clip(0, 1.2), lw=.7, label="anomaly score")
    ax[1].axhline(0.5, ls="--", c="gray", lw=.7); ax[1].legend(fontsize=8, ncol=3); ax[1].set_ylabel("risco / anomalia")
    ax[2].plot(t, d["coolant_temp"], label="T motor °C"); ax2 = ax[2].twinx()
    ax2.plot(t, d["oil_pressure"], c="tab:red", lw=.7, label="P óleo bar"); ax[2].set_ylabel("°C"); ax2.set_ylabel("bar")
    ax[2].legend(loc="upper left", fontsize=8); ax2.legend(loc="upper right", fontsize=8)
    ax[3].plot(t, d["fuel_pressure"], label="P comb. bar"); ax3 = ax[3].twinx()
    ax3.plot(t, d["lambda_"], c="tab:green", lw=.7, label="lambda"); ax[3].legend(loc="upper left", fontsize=8); ax3.legend(loc="upper right", fontsize=8)
    ax[4].plot(t, d["bte_est"], lw=.6, label="BTE estimada"); ax[4].plot(t, d["efficiency_score"] * 0.32, lw=.6, alpha=.0)
    ax4 = ax[4].twinx(); ax4.plot(t, d["performance_deviation"], c="tab:purple", lw=.8, label="desvio de desempenho (g)")
    ax[4].legend(loc="upper left", fontsize=8); ax4.legend(loc="upper right", fontsize=8); ax[4].set_xlabel("tempo (s)")
    fig.tight_layout(); fig.savefig(out_png, dpi=90); plt.close(fig)


def make_reports(only=None):
    out = S.OUTPUTS / "reports"
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in sorted((S.OUTPUTS / "decisions").glob("*_decisions.csv")):
        if only and p.stem.replace("_decisions", "") not in only:
            continue
        if p.stem.startswith(("demo_", "tra_test", "con_test")) or only:
            png = out / f"{p.stem.replace('_decisions', '')}.png"
            plot_session(p, png)
            paths.append(png)
    return paths
