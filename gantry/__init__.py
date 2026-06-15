"""Gantry crane anti-sway control simulation package."""
from __future__ import annotations

from .controllers import LQRController, PIDController, ZVInputShaper
from .model import GantryParams, dynamics, linearize, payload_position, total_energy
from .simulator import SimResult, rk4_step, simulate
from .trajectory import trapezoidal_profile

__all__ = [
    "GantryParams",
    "dynamics",
    "linearize",
    "payload_position",
    "total_energy",
    "PIDController",
    "LQRController",
    "ZVInputShaper",
    "trapezoidal_profile",
    "SimResult",
    "rk4_step",
    "simulate",
]

__version__ = "0.1.0"
