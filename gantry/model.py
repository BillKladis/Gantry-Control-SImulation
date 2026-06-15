"""Dynamics of a 2-D overhead gantry crane.

The system is a trolley of mass ``M`` translating horizontally under an
actuating force ``F``.  A payload of mass ``m`` hangs from the trolley on a
rigid, mass-less cable of fixed length ``l`` and swings with angle ``theta``
measured from the downward vertical.  The crane is *underactuated*: a single
input ``F`` must regulate two degrees of freedom ``(x, theta)``.

State vector
------------
``s = [x, x_dot, theta, theta_dot]``

* ``x``         trolley position            [m]
* ``x_dot``     trolley velocity            [m/s]
* ``theta``     cable angle from vertical   [rad]
* ``theta_dot`` cable angular velocity      [rad/s]

The equations of motion are derived with the Euler-Lagrange method; see the
README for the full derivation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GantryParams:
    """Physical parameters of the gantry crane."""

    M: float = 5.0      # trolley mass [kg]
    m: float = 1.0      # payload mass [kg]
    l: float = 2.0      # cable length [m]
    g: float = 9.81     # gravitational acceleration [m/s^2]
    b: float = 12.0     # trolley viscous friction [N.s/m]
    c: float = 0.02     # cable pivot damping [N.m.s/rad]

    def natural_frequency(self) -> float:
        """Clamped-trolley swing frequency ``omega_n = sqrt(g/l)``.

        This is the frequency at which residual sway oscillates once the
        trolley is held at its setpoint, and the one targeted by the input
        shaper.
        """
        return np.sqrt(self.g / self.l)

    def coupled_swing_frequency(self) -> float:
        """Open-loop swing frequency with a free trolley,
        ``sqrt(g (M+m)/(M l))`` -- always higher than ``natural_frequency``."""
        return np.sqrt(self.g * (self.M + self.m) / (self.M * self.l))

    def damping_ratio(self) -> float:
        """Effective payload damping ratio of the linearised swing mode."""
        omega_n = self.natural_frequency()
        return self.c / (2.0 * self.m * self.l**2 * omega_n)


def dynamics(s: np.ndarray, F: float, p: GantryParams) -> np.ndarray:
    """Full nonlinear state derivative ``s_dot = f(s, F)``.

    Solves the coupled rigid-body equations

        (M+m) x_ddot + m l cos(th) th_ddot - m l sin(th) th_dot^2 + b x_dot = F
        m l cos(th) x_ddot + m l^2 th_ddot + m g l sin(th) + c th_dot = 0

    for the accelerations via the 2x2 mass matrix.
    """
    x, x_dot, th, th_dot = s
    M, m, l, g, b, c = p.M, p.m, p.l, p.g, p.b, p.c
    s_th, c_th = np.sin(th), np.cos(th)

    # Mass (inertia) matrix multiplying [x_ddot, theta_ddot]^T.
    A = np.array([[M + m, m * l * c_th],
                  [m * l * c_th, m * l**2]])
    rhs = np.array([F + m * l * s_th * th_dot**2 - b * x_dot,
                    -m * g * l * s_th - c * th_dot])
    x_ddot, th_ddot = np.linalg.solve(A, rhs)
    return np.array([x_dot, x_ddot, th_dot, th_ddot])


def linearize(p: GantryParams) -> tuple[np.ndarray, np.ndarray]:
    """Continuous-time state-space matrices about the equilibrium ``theta = 0``.

    Returns ``(A, B)`` such that ``s_dot = A s + B F`` for small angles, where
    ``sin(th) -> th``, ``cos(th) -> 1`` and ``th_dot^2 -> 0``.
    """
    M, m, l, g, b, c = p.M, p.m, p.l, p.g, p.b, p.c
    A = np.array([
        [0.0, 1.0, 0.0, 0.0],
        [0.0, -b / M, m * g / M, c / (M * l)],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, b / (M * l), -(M + m) * g / (M * l), -(M + m) * c / (M * m * l**2)],
    ])
    B = np.array([[0.0], [1.0 / M], [0.0], [-1.0 / (M * l)]])
    return A, B


def payload_position(s: np.ndarray, p: GantryParams) -> tuple[float, float]:
    """Cartesian position ``(x_p, y_p)`` of the payload in world coordinates."""
    x, _, th, _ = s
    return x + p.l * np.sin(th), -p.l * np.cos(th)


def total_energy(s: np.ndarray, p: GantryParams) -> float:
    """Mechanical energy ``T + V`` (useful for validating the integrator)."""
    x, x_dot, th, th_dot = s
    M, m, l, g = p.M, p.m, p.l, p.g
    xp_dot = x_dot + l * np.cos(th) * th_dot
    yp_dot = l * np.sin(th) * th_dot
    T = 0.5 * M * x_dot**2 + 0.5 * m * (xp_dot**2 + yp_dot**2)
    V = -m * g * l * np.cos(th)
    return T + V
