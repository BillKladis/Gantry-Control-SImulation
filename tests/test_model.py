"""Tests for the crane dynamics and its linearisation."""
import numpy as np

from gantry.model import (
    GantryParams,
    dynamics,
    linearize,
    payload_position,
    total_energy,
)
from gantry.simulator import rk4_step


def test_equilibrium_is_fixed_point():
    p = GantryParams()
    s = np.zeros(4)
    assert np.allclose(dynamics(s, 0.0, p), 0.0)


def test_gravity_restores_swing():
    # A positive angle at rest should produce a negative (restoring) accel.
    p = GantryParams()
    s = np.array([0.0, 0.0, 0.2, 0.0])
    assert dynamics(s, 0.0, p)[3] < 0.0


def test_energy_conserved_without_damping():
    # With no friction the RK4 integrator must conserve energy tightly.
    p = GantryParams(b=0.0, c=0.0)
    s = np.array([0.0, 0.0, 0.3, 0.0])
    e0 = total_energy(s, p)
    dt = 0.001
    for _ in range(5000):
        s = rk4_step(s, 0.0, p, dt)
    assert abs(total_energy(s, p) - e0) / abs(e0) < 1e-4


def test_linearization_matches_nonlinear_for_small_angle():
    p = GantryParams()
    A, B = linearize(p)
    s = np.array([0.3, 0.1, 1e-4, 1e-4])
    F = 2.0
    nonlin = dynamics(s, F, p)
    lin = A @ s + (B * F).ravel()
    assert np.allclose(nonlin, lin, atol=1e-3)


def test_linear_system_has_pendulum_mode():
    # With a free trolley the open-loop swing mode is sqrt(g (M+m)/(M l)),
    # higher than the clamped-trolley frequency sqrt(g/l).
    p = GantryParams(b=0.0, c=0.0)
    A, _ = linearize(p)
    eig = np.linalg.eigvals(A)
    osc = np.max(np.abs(eig.imag))
    omega_free = np.sqrt(p.g * (p.M + p.m) / (p.M * p.l))
    assert abs(osc - omega_free) < 1e-6
    assert omega_free > p.natural_frequency()  # clamped < free


def test_payload_position_hangs_below():
    p = GantryParams()
    xp, yp = payload_position(np.array([1.0, 0.0, 0.0, 0.0]), p)
    assert np.isclose(xp, 1.0) and np.isclose(yp, -p.l)
