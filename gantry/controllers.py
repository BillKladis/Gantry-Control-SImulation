"""Controllers for the gantry crane.

Three strategies are provided, in increasing order of swing performance:

* :class:`PIDController` - regulates only trolley position; serves as a
  baseline that exposes the uncontrolled payload sway.
* :class:`LQRController`  - full-state feedback that explicitly penalises the
  swing angle, trading trolley aggressiveness for a damped payload.
* :class:`ZVInputShaper`  - a feed-forward command filter that cancels residual
  vibration at the pendulum natural frequency without any swing feedback.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import solve_continuous_are

from .model import GantryParams, linearize


@dataclass
class PIDController:
    """Discrete PID on trolley position error with output saturation."""

    kp: float
    ki: float
    kd: float
    dt: float
    u_max: float = 80.0
    _integral: float = field(default=0.0, init=False)

    def reset(self) -> None:
        self._integral = 0.0

    def __call__(self, x: float, x_dot: float, x_ref: float) -> float:
        error = x_ref - x
        self._integral += error * self.dt
        # Derivative of error = -x_dot since the reference is piecewise constant.
        u = self.kp * error + self.ki * self._integral - self.kd * x_dot
        u_sat = float(np.clip(u, -self.u_max, self.u_max))
        # Conditional anti-windup: stop integrating when saturated and pushing further.
        if u != u_sat and np.sign(error) == np.sign(u):
            self._integral -= error * self.dt
        return u_sat


@dataclass
class LQRController:
    """Infinite-horizon LQR computed from the linearised model.

    The gain solves ``min int (s^T Q s + u^T R u) dt`` via the continuous
    algebraic Riccati equation ``A^T P + P A - P B R^-1 B^T P + Q = 0`` with
    optimal feedback ``u = -K (s - s_ref)`` and ``K = R^-1 B^T P``.
    """

    params: GantryParams
    Q: np.ndarray
    R: np.ndarray
    u_max: float = 80.0
    K: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        A, B = linearize(self.params)
        P = solve_continuous_are(A, B, self.Q, self.R)
        self.K = np.linalg.solve(self.R, B.T @ P)  # R^-1 B^T P

    def reset(self) -> None:  # stateless; present for a uniform interface
        pass

    def __call__(self, s: np.ndarray, x_ref: float) -> float:
        s_ref = np.array([x_ref, 0.0, 0.0, 0.0])
        u = float(-(self.K @ (s - s_ref)).item())
        return float(np.clip(u, -self.u_max, self.u_max))


@dataclass
class ZVInputShaper:
    """Zero-Vibration (ZV) input shaper for a damped second-order mode.

    Convolving any reference command with two impulses spaced half a damped
    period apart cancels residual oscillation at ``omega_n``.  Impulse gains
    ``A1 = 1/(1+K)``, ``A2 = K/(1+K)`` with ``K = exp(-zeta*pi/sqrt(1-zeta^2))``.
    """

    omega_n: float
    zeta: float = 0.0

    def __post_init__(self) -> None:
        z = self.zeta
        omega_d = self.omega_n * np.sqrt(max(1.0 - z**2, 1e-9))
        K = np.exp(-z * np.pi / np.sqrt(max(1.0 - z**2, 1e-9)))
        self.times = np.array([0.0, np.pi / omega_d])
        self.amps = np.array([1.0 / (1.0 + K), K / (1.0 + K)])

    def shape(self, t: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """Return the shaped reference sampled on the same time grid ``t``."""
        dt = t[1] - t[0]
        shaped = np.zeros_like(ref)
        for amp, delay in zip(self.amps, self.times):
            shift = int(round(delay / dt))
            delayed = np.concatenate([np.full(shift, ref[0]), ref])[: len(ref)]
            shaped += amp * delayed
        return shaped
