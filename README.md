# Gantry Crane Anti-Sway Control Simulation

A from-scratch simulation of a 2-D overhead **gantry crane** and a comparative
study of three control strategies for moving a suspended payload quickly while
suppressing pendulum sway. The crane is **underactuated** — a single horizontal
force on the trolley must regulate *two* degrees of freedom (trolley position
and cable angle) — which makes it a compact but genuine controls problem.

![Controller comparison](docs/comparison.png)

---

## 1. Problem Statement

A trolley of mass $M$ rides on a horizontal rail under an actuating force $F$.
A payload of mass $m$ hangs from it on a rigid, mass-less cable of fixed length
$l$, swinging at angle $\theta$ from the downward vertical. The goal is a
**rest-to-rest move** of distance $d$ that minimises both the *transient* peak
sway and the *residual* sway that remains after the trolley stops.

Generalised coordinates $q = [\,x,\ \theta\,]^\top$; the single input is $F$.

---

## 2. Equations of Motion

The payload Cartesian position is

$$
x_p = x + l\sin\theta, \qquad y_p = -\,l\cos\theta .
$$

With trolley kinetic energy and payload kinetic/potential energy, the system
Lagrangian $\mathcal{L} = T - V$ is

$$
T = \tfrac12 M\dot x^2 + \tfrac12 m\!\left(\dot x^2 + 2l\cos\theta\,\dot x\dot\theta + l^2\dot\theta^2\right),
\qquad
V = -\,m g l\cos\theta .
$$

Applying the Euler–Lagrange equation
$\frac{d}{dt}\frac{\partial \mathcal{L}}{\partial \dot q_i} - \frac{\partial \mathcal{L}}{\partial q_i} = Q_i$
with viscous trolley friction $b\dot x$ and cable-pivot damping $c\dot\theta$
gives the two coupled equations

$$
(M+m)\,\ddot x + m l\cos\theta\,\ddot\theta - m l\sin\theta\,\dot\theta^2 + b\dot x = F,
$$

$$
m l\cos\theta\,\ddot x + m l^2\,\ddot\theta + m g l\sin\theta + c\dot\theta = 0 .
$$

In matrix form $\mathbf{A}(\theta)\,[\ddot x,\ \ddot\theta]^\top = \mathbf{r}$,

$$
\underbrace{\begin{bmatrix} M+m & ml\cos\theta \\ ml\cos\theta & ml^2 \end{bmatrix}}_{\mathbf{A}(\theta)}
\begin{bmatrix}\ddot x\\ \ddot\theta\end{bmatrix}=
\begin{bmatrix} F + ml\sin\theta\,\dot\theta^2 - b\dot x \\ -m g l\sin\theta - c\dot\theta\end{bmatrix}.
$$

The inertia matrix $\mathbf{A}(\theta)$ is symmetric positive-definite, so the
accelerations are obtained by solving the $2\times2$ system each step
(`gantry/model.py::dynamics`). Energy $T+V$ is conserved to $<10^{-4}$ relative
error by the integrator when $b=c=0$ (verified in the test suite).

---

## 3. Linearisation and State-Space Model

With state $s = [\,x,\ \dot x,\ \theta,\ \dot\theta\,]^\top$ and the
small-angle approximation $\sin\theta\to\theta,\ \cos\theta\to1,\ \dot\theta^2\to0$,
eliminating $\ddot\theta$ from the coupled equations yields the linear model
$\dot s = \mathbf{A}s + \mathbf{B}F$ with

$$
\mathbf{A}=\begin{bmatrix}
0 & 1 & 0 & 0\\
0 & -\dfrac{b}{M} & \dfrac{mg}{M} & \dfrac{c}{Ml}\\
0 & 0 & 0 & 1\\
0 & \dfrac{b}{Ml} & -\dfrac{(M{+}m)g}{Ml} & -\dfrac{(M{+}m)c}{Mml^2}
\end{bmatrix},
\qquad
\mathbf{B}=\begin{bmatrix}0\\[2pt] \dfrac{1}{M}\\[2pt] 0\\[2pt] -\dfrac{1}{Ml}\end{bmatrix}.
$$

**Two distinct swing frequencies.** Clamping the trolley gives the textbook
pendulum frequency $\omega_n=\sqrt{g/l}$ — this is what *residual* sway
oscillates at once the trolley is held at setpoint. The *open-loop* system with
a free trolley swings faster, at

$$
\omega_\text{free}=\sqrt{\frac{g\,(M+m)}{M\,l}} > \omega_n ,
$$

which is exactly the imaginary part of the oscillatory eigenvalues of
$\mathbf{A}$ (asserted in `tests/test_model.py`). The input shaper below targets
$\omega_n$, since it cancels the sway that persists *after* the move completes.

---

## 4. Control Strategies

### 4.1 PID (baseline, position-only)

A discrete PID regulates trolley position error $e = x_\text{ref}-x$ with
derivative-on-measurement and conditional integral anti-windup:

$$
F = K_p\,e + K_i\!\int e\,dt - K_d\,\dot x,
\qquad F \leftarrow \mathrm{sat}(F,\pm F_\text{max}).
$$

It has no knowledge of $\theta$, so it serves as the baseline that *exposes* the
sway problem — large, slowly-decaying residual oscillation.

### 4.2 LQR full-state feedback

Using the linear model, the infinite-horizon LQR minimises

$$
J = \int_0^\infty \big(s^\top \mathbf{Q}\,s + R\,F^2\big)\,dt ,
$$

by solving the continuous algebraic **Riccati** equation for $\mathbf{P}\succ0$,

$$
\mathbf{A}^\top \mathbf{P} + \mathbf{P}\mathbf{A} - \mathbf{P}\mathbf{B}R^{-1}\mathbf{B}^\top\mathbf{P} + \mathbf{Q} = 0,
\qquad
\mathbf{K}=R^{-1}\mathbf{B}^\top\mathbf{P},
$$

with control law $F = -\mathbf{K}\,(s - s_\text{ref})$ (`scipy.linalg.solve_continuous_are`).
Penalising the $\theta$ state in $\mathbf{Q}$ explicitly buys swing damping; the
closed-loop $\mathbf{A}-\mathbf{B}\mathbf{K}$ is verified Hurwitz.

### 4.3 Zero-Vibration (ZV) input shaper

A purely **feed-forward** method: convolve the reference command with two
impulses spaced half a damped period apart so their induced vibrations cancel.
For damping ratio $\zeta$ and $K=\exp\!\big(-\zeta\pi/\sqrt{1-\zeta^2}\big)$,

$$
\begin{array}{c|cc}
 t_i & 0 & \dfrac{\pi}{\omega_n\sqrt{1-\zeta^2}}\\[6pt]\hline
 A_i & \dfrac{1}{1+K} & \dfrac{K}{1+K}
\end{array}
\qquad\sum_i A_i = 1 .
$$

The shaped command leaves almost no residual sway *without* any angle feedback —
its cost is a rise-time delay of one half-period (visible in the figure).

---

## 5. Trajectory Generation

Reference moves use an acceleration-limited **trapezoidal velocity profile**:
accelerate at $a_\text{max}$ to cruise speed $v_\text{max}$, cruise, then
decelerate symmetrically. When the move is too short to reach $v_\text{max}$ the
profile degrades gracefully to a triangular one with peak speed
$v_\text{peak}=\sqrt{a_\text{max}\,d}$ (`gantry/trajectory.py`).

---

## 6. Numerical Integration

The closed loop is integrated with a fixed-step classical **Runge–Kutta 4**
scheme and a zero-order hold on the control input (emulating a digital
controller):

$$
s_{k+1} = s_k + \tfrac{\Delta t}{6}\,(k_1 + 2k_2 + 2k_3 + k_4).
$$

Default step $\Delta t = 5\ \text{ms}$ (200 Hz). RK4 was chosen over Euler for
its stability on the lightly-damped oscillatory swing mode at modest step size.

---

## 7. Software Architecture

```
gantry/
  model.py        GantryParams, nonlinear dynamics, linearisation, energy
  controllers.py  PIDController, LQRController, ZVInputShaper
  trajectory.py   trapezoidal_profile()
  simulator.py    rk4_step(), simulate(), SimResult (+ metrics)
  plotting.py     headless Agg comparison plots
run_simulation.py demo: 4 m move, all three controllers, metrics + figure
tests/            16 pytest cases (dynamics, control, trajectory)
```

Design notes:

- **Plant / controller separation.** `simulate()` takes any
  `control_law(state, x_ref, k) -> force` callable, so controllers are swapped
  without touching the integrator.
- **Dataclass parameters.** `GantryParams` centralises physics and exposes
  derived quantities ($\omega_n$, $\zeta$) consumed by the shaper.
- **Headless plotting.** The `Agg` backend renders figures in CI/servers with
  no display.

---

## 8. Results

Rest-to-rest move of **4 m** ($v_\text{max}=1$ m/s, $a_\text{max}=0.6$ m/s²),
default plant ($M=5,\ m=1,\ l=2,\ b=12,\ c=0.02$):

| Controller          | Settle [s] | Peak sway [°] | Residual sway [°] |
|---------------------|:----------:|:-------------:|:-----------------:|
| PID (no anti-sway)  | 12.67      | 8.25          | 4.957             |
| LQR full-state      | **7.87**   | 4.25          | 0.021             |
| ZV shaper + PID     | 13.34      | **3.42**      | 0.056             |

**Takeaways.** Baseline PID leaves ~5° of persistent sway. LQR settles fastest
and damps sway to near-zero by sensing the angle. The ZV shaper achieves the
lowest *peak* sway with no angle feedback at all, trading a small rise-time
delay — the classic feedback-vs-feedforward engineering trade-off.

---

## 9. Usage

```bash
pip install -r requirements.txt   # numpy, scipy, matplotlib, pytest

python run_simulation.py          # prints metrics, writes docs/comparison.png
pytest -q                         # run the 16-case test suite
```

Minimal example:

```python
import numpy as np
from gantry import GantryParams, LQRController, simulate, trapezoidal_profile

p   = GantryParams()
t   = np.arange(0, 14, 0.005)
ref = trapezoidal_profile(0.0, 4.0, v_max=1.0, a_max=0.6, t=t)
lqr = LQRController(p, np.diag([60, 1, 220, 12]), np.array([[0.012]]))

res = simulate(p, lambda s, r, k: lqr(s, r), ref, t)
print("final position:", res.x[-1], "  residual sway:", res.settling_summary())
```

---

## 10. Modelling Assumptions & Limitations

- Planar (2-D) motion; rigid mass-less cable of fixed length (no hoisting).
- Point-mass payload; viscous-only friction; ideal force actuator (no motor lag).
- LQR/shaper are designed on the linearised model and applied to the full
  nonlinear plant — valid for the moderate angles seen here ($<10°$).

## 11. References

1. Spong, Hutchinson, Vidyasagar, *Robot Modeling and Control* — Lagrangian dynamics.
2. B. R. Murphy & I. Watanabe, *Digital shaping filters for reducing machine vibration*, IEEE T-RA, 1992.
3. Singer & Seering, *Preshaping command inputs to reduce system vibration*, ASME JDSMC, 1990.
4. Anderson & Moore, *Optimal Control: Linear Quadratic Methods* — LQR / Riccati.
