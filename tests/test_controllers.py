"""Tests for the control strategies and closed-loop behaviour."""
import numpy as np

from gantry import (
    GantryParams,
    LQRController,
    PIDController,
    ZVInputShaper,
    simulate,
    trapezoidal_profile,
)
from gantry.model import linearize


def test_pid_saturates():
    pid = PIDController(kp=1e6, ki=0.0, kd=0.0, dt=0.01, u_max=50.0)
    assert abs(pid(0.0, 0.0, 10.0)) <= 50.0


def test_lqr_is_stabilising():
    # Closed-loop A - B K must be Hurwitz (all real parts negative).
    p = GantryParams()
    lqr = LQRController(p, np.diag([10.0, 1.0, 50.0, 5.0]), np.array([[0.05]]))
    A, B = linearize(p)
    eig = np.linalg.eigvals(A - B @ lqr.K)
    assert np.all(eig.real < 0.0)


def test_lqr_reaches_setpoint():
    p = GantryParams()
    lqr = LQRController(p, np.diag([60.0, 1.0, 220.0, 12.0]), np.array([[0.012]]))
    t = np.arange(0.0, 12.0, 0.005)
    ref = np.full_like(t, 3.0)
    res = simulate(p, lambda s, r, k: lqr(s, r), ref, t)
    assert abs(res.x[-1] - 3.0) < 0.05
    assert abs(res.theta[-1]) < np.radians(1.0)


def test_input_shaper_reduces_residual_sway():
    # The ZV-shaped reference must leave less residual swing than the raw one.
    p = GantryParams()
    t = np.arange(0.0, 12.0, 0.005)
    ref = trapezoidal_profile(0.0, 4.0, 1.0, 0.6, t)
    shaper = ZVInputShaper(p.natural_frequency(), p.damping_ratio())
    ref_s = shaper.shape(t, ref)

    pid_a = PIDController(60.0, 8.0, 45.0, 0.005)
    pid_b = PIDController(60.0, 8.0, 45.0, 0.005)
    raw = simulate(p, lambda s, r, k: pid_a(s[0], s[1], ref[k]), ref, t)
    shaped = simulate(p, lambda s, r, k: pid_b(s[0], s[1], ref_s[k]), ref, t)

    tail = t >= t[-1] - 1.0
    assert np.max(np.abs(shaped.theta[tail])) < np.max(np.abs(raw.theta[tail]))


def test_shaper_amplitudes_sum_to_one():
    shaper = ZVInputShaper(2.0, 0.05)
    assert np.isclose(shaper.amps.sum(), 1.0)
