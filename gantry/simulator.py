"""Fixed-step RK4 simulation engine and result container."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .model import GantryParams, dynamics, payload_position


@dataclass
class SimResult:
    """Time histories produced by a simulation run."""

    t: np.ndarray            # time grid [s]
    states: np.ndarray       # (N, 4) state trajectory
    forces: np.ndarray       # (N,) applied control force [N]
    reference: np.ndarray    # (N,) trolley position reference [m]
    params: GantryParams

    @property
    def x(self) -> np.ndarray:
        return self.states[:, 0]

    @property
    def theta(self) -> np.ndarray:
        return self.states[:, 2]

    def payload_path(self) -> np.ndarray:
        """(N, 2) Cartesian payload positions."""
        return np.array([payload_position(s, self.params) for s in self.states])

    def settling_summary(self, tol_pos: float = 0.02, tol_sway: float = 0.017):
        """Return ``(pos_settle_t, max_sway_deg, residual_sway_deg)``.

        ``pos_settle_t`` is the last time the position error exceeds
        ``tol_pos`` (m); residual sway is the peak |theta| in the final second.
        """
        pos_err = np.abs(self.x - self.reference)
        outside = np.where(pos_err > tol_pos)[0]
        pos_settle_t = self.t[outside[-1]] if outside.size else 0.0
        max_sway = np.max(np.abs(self.theta))
        tail = self.t >= (self.t[-1] - 1.0)
        residual = np.max(np.abs(self.theta[tail]))
        return pos_settle_t, np.degrees(max_sway), np.degrees(residual)


def rk4_step(s: np.ndarray, F: float, p: GantryParams, dt: float) -> np.ndarray:
    """One classical 4th-order Runge-Kutta step with zero-order-hold input."""
    k1 = dynamics(s, F, p)
    k2 = dynamics(s + 0.5 * dt * k1, F, p)
    k3 = dynamics(s + 0.5 * dt * k2, F, p)
    k4 = dynamics(s + dt * k3, F, p)
    return s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate(
    params: GantryParams,
    control_law: Callable[[np.ndarray, float, int], float],
    reference: np.ndarray,
    t: np.ndarray,
    s0: np.ndarray | None = None,
) -> SimResult:
    """Integrate the closed loop.

    ``control_law(state, x_ref, k) -> force`` is evaluated once per step with a
    zero-order hold between steps (emulating a digital controller).
    """
    n = len(t)
    dt = t[1] - t[0]
    states = np.empty((n, 4))
    forces = np.empty(n)
    states[0] = np.zeros(4) if s0 is None else np.asarray(s0, dtype=float)

    for k in range(n - 1):
        F = control_law(states[k], reference[k], k)
        forces[k] = F
        states[k + 1] = rk4_step(states[k], F, params, dt)
    forces[-1] = control_law(states[-1], reference[-1], n - 1)

    return SimResult(t=t, states=states, forces=forces,
                     reference=reference, params=params)
