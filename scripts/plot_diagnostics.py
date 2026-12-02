"""Diagnostic training curves: actor loss, critic loss, policy/message entropy, and team returns.

Accepts either config prefixes (expanding runs/<prefix>_s*/progress.csv) or run directories:
  uv run python scripts/plot_diagnostics.py v2_long
  uv run python scripts/plot_diagnostics.py mappo_h128 --out presentation/figures/diagnostics.pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from worldcomm.plotting import COLORS, MUTED, style_axes

ROOT = Path(__file__).resolve().parents[1]


def resolve_runs(specs: list[str]) -> list[pd.DataFrame]:
    paths: list[Path] = []
    for s in specs:
        p = Path(s)
        if (p / "progress.csv").exists():
            paths.append(p / "progress.csv")
        elif (ROOT / "runs" / s / "progress.csv").exists():
            paths.append(ROOT / "runs" / s / "progress.csv")
        else:
            paths += sorted(ROOT.glob(f"runs/{s}_s*/progress.csv"))
    return [pd.read_csv(str(f)) for f in paths if f.exists()]


def plot_series(ax, dfs: list[pd.DataFrame], col: str, label: str, color: str, window: int = 25, scale: float = 1.0,
                x_col: str = "env_steps", dropna: bool = False):
    sub = [d[[x_col, col]].dropna() if dropna else d[[x_col, col]] for d in dfs if col in d]
    sub = [d for d in sub if len(d)]
    if not sub:
        return
    n = min(len(d) for d in sub)
    x = sub[0][x_col].values[:n] / 1e6
    ys = []
    for d in sub:
        s = pd.Series(d[col].values[:n] * scale).rolling(window, min_periods=1).mean().values
        ys.append(s)
    y = np.stack(ys)
    mk = "." if len(x) < 5 else None
    ax.plot(x, y.mean(0), color=color, lw=1.7, marker=mk, label=label)
    if len(sub) > 1:
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.16, lw=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", help="config prefix (e.g. mappo_h128, v2_long) or run dir(s)")
    p.add_argument("--window", type=int, default=30, help="rolling window (iterations) for per-update losses")
    p.add_argument("--out", default="presentation/figures/diagnostics.pdf")
    p.add_argument("--png", default="docs/figures/diagnostics.png")
    args = p.parse_args()

    dfs = resolve_runs(args.runs)
    if not dfs:
        raise SystemExit(f"No progress.csv found for {args.runs}")

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 4.5), dpi=160)

    # 1. Actor surrogate loss
    ax = axes[0, 0]
    for (col, lab), c in zip([("pg_leader", "lider"), ("pg_adversary", "drapieżnik"), ("pg_good", "ofiara")], COLORS):
        plot_series(ax, dfs, col, lab, c, window=args.window)
    ax.axhline(0.0, color=MUTED, lw=0.8, ls=":")
    style_axes(ax, "Strata aktora (PPO clipped surrogate)", "loss aktora")
    ax.legend(fontsize=7, frameon=False, loc="best")

    # 2. Critic Huber value loss
    ax = axes[0, 1]
    for (col, lab), c in zip([("vloss_adv", "krytyk drapieżników"), ("vloss_good", "krytyk ofiar")], COLORS):
        plot_series(ax, dfs, col, lab, c, window=args.window)
    style_axes(ax, "Strata krytyka (znormalizowane V, Huber)", "loss krytyka")
    ax.legend(fontsize=7, frameon=False, loc="upper right")

    # 3. Exploration: normalized policy & communication entropy (% of uniform max)
    ax = axes[1, 0]
    ent_specs = [
        ("entropy_leader", "ruch+kom. lidera (20 akcji)", 100.0 / np.log(20), COLORS[0]),
        ("entropy_adversary", "ruch drapieżnika (5 akcji)", 100.0 / np.log(5), COLORS[1]),
        ("entropy_good", "ruch ofiary (5 akcji)", 100.0 / np.log(5), COLORS[2]),
        ("say_entropy", "komunikaty lidera (maks. 2 bity)", 100.0 / 2.0, COLORS[3]),
    ]
    for col, lab, sc, c in ent_specs:
        plot_series(ax, dfs, col, lab, c, window=args.window, scale=sc)
    ax.set_ylim(0, 105)
    style_axes(ax, "Eksploracja: entropia polityk i komunikatów", "% maks. entropii")
    ax.legend(fontsize=6.8, frameon=False, loc="lower left")

    # 4. Evaluation team returns vs heuristic opponents
    ax = axes[1, 1]
    plot_series(ax, dfs, "eval_adv_vs_heuristic_adv_return", "drapieżnicy MAPPO (vs heur.)",
                COLORS[0], window=3, dropna=True)
    plot_series(ax, dfs, "eval_good_vs_heuristic_good_return", "ofiary MAPPO (vs heur.)",
                COLORS[2], window=3, dropna=True)
    base_path = ROOT / "results" / "baselines" / "summary.json"
    if base_path.exists():
        rows = json.loads(base_path.read_text())
        hh = next((r for r in rows if r["adv"] == "heuristic" and r["good"] == "heuristic" and r["num_forests"] == 2),
                  None)
        if hh:
            ax.axhline(hh["adv_return"], color=COLORS[0], lw=1.0, ls="--", alpha=0.7, label="heur. drapieżnicy")
            ax.axhline(hh["good_return"], color=COLORS[2], lw=1.0, ls="--", alpha=0.7, label="heur. ofiary")
    style_axes(ax, "Nagroda drużyny w ewaluacji vs heurystyka", "średnia nagroda")
    ax.legend(fontsize=6.8, frameon=False, loc="best")

    fig.tight_layout()
    for target in [args.out, args.png]:
        if target:
            out = ROOT / target
            out.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out)
            print("saved", out)


if __name__ == "__main__":
    main()
