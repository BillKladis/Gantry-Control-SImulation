"""Tests for the trapezoidal trajectory generator."""
import numpy as np

from gantry.trajectory import trapezoidal_profile


def test_endpoints():
    t = np.arange(0.0, 15.0, 0.01)
    pos = trapezoidal_profile(0.0, 5.0, 1.0, 0.5, t)
    assert np.isclose(pos[0], 0.0)
    assert np.isclose(pos[-1], 5.0)


def test_monotonic_for_positive_move():
    t = np.arange(0.0, 15.0, 0.01)
    pos = trapezoidal_profile(0.0, 5.0, 1.0, 0.5, t)
    assert np.all(np.diff(pos) >= -1e-9)


def test_velocity_respects_limit():
    t = np.arange(0.0, 15.0, 0.01)
    pos = trapezoidal_profile(0.0, 5.0, 1.0, 0.5, t)
    vel = np.diff(pos) / 0.01
    assert np.max(vel) <= 1.0 + 1e-3


def test_negative_direction():
    t = np.arange(0.0, 15.0, 0.01)
    pos = trapezoidal_profile(2.0, -3.0, 1.0, 0.5, t)
    assert np.isclose(pos[0], 2.0)
    assert np.isclose(pos[-1], -3.0)


def test_triangular_short_move():
    # A short move never reaches v_max but must still land on target.
    t = np.arange(0.0, 10.0, 0.01)
    pos = trapezoidal_profile(0.0, 0.2, 2.0, 0.5, t)
    vel = np.diff(pos) / 0.01
    assert np.max(vel) < 2.0
    assert np.isclose(pos[-1], 0.2)
