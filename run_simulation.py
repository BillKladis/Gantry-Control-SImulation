#!/usr/bin/env python3
"""Demonstration: move the trolley 4 m and compare anti-sway strategies.

Run ``python run_simulation.py`` to print a performance table and write
``docs/comparison.png``.
"""
from __future__ import annotations

import os

import numpy as np

from gantry import (
    GantryParams,
    LQRController,
    PIDController,
    SimResult,
    ZVInputShaper,
    simulate,
    trapezoidal_profile,
)
from gantry.plotting import plot_comparison


def main() -> None:
    p = GantryParams()
    dt = 0.005
    t = np.arange(0.0, 14.0, dt)

    # Acceleration-limited move from 0 m to 4 m.
    ref = trapezoidal_profile(0.0, 4.0, v_max=1.0, a_max=0.6, t=t)

    # --- Baseline PID (position only) ---
    pid = PIDController(kp=90.0, ki=35.0, kd=70.0, dt=dt)
    pid_law = lambda s, r, k: pid(s[0], s[1], r)  # noqa: E731

    # --- LQR full-state anti-sway ---
    Q = np.diag([60.0, 1.0, 220.0, 12.0])  # heavy penalty on position & sway
    R = np.array([[0.012]])
    lqr = LQRController(p, Q, R)
    lqr_law = lambda s, r, k: lqr(s, r)  # noqa: E731

    # --- ZV input shaper feeding the same PID ---
    shaper = ZVInputShaper(p.natural_frequency(), p.damping_ratio())
    ref_shaped = shaper.shape(t, ref)
    pid2 = PIDController(kp=90.0, ki=35.0, kd=70.0, dt=dt)
    shaped_law = lambda s, r, k: pid2(s[0], s[1], ref_shaped[k])  # noqa: E731

    runs: dict[str, SimResult] = {
        "PID (no anti-sway)": simulate(p, pid_law, ref, t),
        "LQR full-state": simulate(p, lqr_law, ref, t),
        "ZV shaper + PID": simulate(p, shaped_law, ref, t),
    }

    print(f"\n{'controller':22s}{'settle [s]':>12s}"
          f"{'peak sway [deg]':>18s}{'residual [deg]':>16s}")
    print("-" * 68)
    for name, r in runs.items():
        st, peak, resid = r.settling_summary()
        print(f"{name:22s}{st:12.2f}{peak:18.2f}{resid:16.3f}")

    os.makedirs("docs", exist_ok=True)
    out = os.path.join("docs", "comparison.png")
    plot_comparison(runs, out)
    print(f"\nSaved comparison figure to {out}\n")


if __name__ == "__main__":
    main()
