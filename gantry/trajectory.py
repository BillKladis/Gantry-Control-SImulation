"""Reference trajectory generation.

A trapezoidal velocity profile produces a smooth, acceleration-limited move
between two rest states.  The trolley accelerates at ``a_max`` up to ``v_max``,
cruises, then decelerates symmetrically.  Short moves degrade to a triangular
profile when cruise velocity is never reached.
"""
from __future__ import annotations

import numpy as np


def trapezoidal_profile(
    x0: float, xf: float, v_max: float, a_max: float, t: np.ndarray
) -> np.ndarray:
    """Sample a trapezoidal-velocity position reference on the grid ``t``.

    Parameters
    ----------
    x0, xf : start and end positions [m]
    v_max  : cruise speed limit [m/s]
    a_max  : acceleration limit [m/s^2]
    t      : monotonically increasing time samples [s]
    """
    distance = xf - x0
    direction = np.sign(distance) if distance != 0 else 1.0
    D = abs(distance)

    t_acc = v_max / a_max               # time to reach cruise speed
    d_acc = 0.5 * a_max * t_acc**2      # distance covered while accelerating

    if 2.0 * d_acc >= D:
        # Triangular profile: never reach v_max.
        t_acc = np.sqrt(D / a_max)
        t_cruise = 0.0
        v_peak = a_max * t_acc
    else:
        t_cruise = (D - 2.0 * d_acc) / v_max
        v_peak = v_max

    t_total = 2.0 * t_acc + t_cruise

    pos = np.empty_like(t, dtype=float)
    for i, ti in enumerate(t):
        if ti <= 0.0:
            d = 0.0
        elif ti < t_acc:
            d = 0.5 * a_max * ti**2
        elif ti < t_acc + t_cruise:
            d = 0.5 * a_max * t_acc**2 + v_peak * (ti - t_acc)
        elif ti < t_total:
            td = ti - t_acc - t_cruise
            d = (0.5 * a_max * t_acc**2 + v_peak * t_cruise
                 + v_peak * td - 0.5 * a_max * td**2)
        else:
            d = D
        pos[i] = x0 + direction * d
    return pos
