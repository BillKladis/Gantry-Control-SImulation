"""Matplotlib visualisation of simulation results.

Uses the non-interactive ``Agg`` backend so figures render headlessly (e.g. in
CI or on a server) and are written straight to disk.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .simulator import SimResult  # noqa: E402


def plot_comparison(results: dict[str, SimResult], path: str) -> None:
    """Overlay trolley position, sway angle and control force for each run."""
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    ref_drawn = False

    for label, r in results.items():
        if not ref_drawn:
            axes[0].plot(r.t, r.reference, "k--", lw=1.2, label="reference")
            ref_drawn = True
        axes[0].plot(r.t, r.x, lw=1.6, label=label)
        axes[1].plot(r.t, r.theta * 180.0 / 3.141592653589793, lw=1.6, label=label)
        axes[2].plot(r.t, r.forces, lw=1.6, label=label)

    axes[0].set_ylabel("trolley x [m]")
    axes[1].set_ylabel("sway angle [deg]")
    axes[2].set_ylabel("force F [N]")
    axes[2].set_xlabel("time [s]")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    axes[0].set_title("Gantry crane: anti-sway controller comparison")

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
