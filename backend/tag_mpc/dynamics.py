"""Point-mass ("ball") dynamics shared by the simulator and the MPC prediction model.

State   x = (px, py, vx, vy)
Control a = (ax, ay),  |a| <= a_max   (enforced by the optimizer, not here)

Discrete-time model (semi-implicit Euler with a velocity limit):

    w      = v_k + a_k * dt            # unconstrained velocity
    v_k+1  = Pi_V(w)                    # project onto the disk |v| <= v_max
    p_k+1  = p_k + v_k+1 * dt

Pi_V is the Euclidean projection onto a disk. It is continuous and differentiable
almost everywhere, so the MPC can back-propagate through it exactly (see
`disk_projection_vjp`). Plain Python floats are used on purpose: for 2-vectors they
are much faster than numpy and the code maps 1:1 onto the C++ version.
"""
from __future__ import annotations

import math

State = tuple[float, float, float, float]


def project_disk(x: float, y: float, r: float) -> tuple[float, float]:
    """Euclidean projection of (x, y) onto the disk of radius r centred at 0."""
    n2 = x * x + y * y
    if n2 <= r * r:
        return x, y
    s = r / math.sqrt(n2)
    return x * s, y * s


def disk_projection_vjp(wx: float, wy: float, r: float, gx: float, gy: float) -> tuple[float, float]:
    """Vector-Jacobian product  D Pi(w)^T g  for the disk projection.

    Inside the disk the projection is the identity. Outside it is w -> r w/|w|, whose
    Jacobian is (r/|w|) (I - u u^T) with u = w/|w|.  The Jacobian is symmetric, so the
    transpose is the same matrix.
    """
    n2 = wx * wx + wy * wy
    if n2 <= r * r:
        return gx, gy
    n = math.sqrt(n2)
    ux, uy = wx / n, wy / n
    dot = ux * gx + uy * gy
    s = r / n
    return s * (gx - dot * ux), s * (gy - dot * uy)


def step(state: State, ax: float, ay: float, dt: float, v_max: float) -> State:
    px, py, vx, vy = state
    vx, vy = project_disk(vx + ax * dt, vy + ay * dt, v_max)
    return px + vx * dt, py + vy * dt, vx, vy


def clamp_to_arena(state: State, half: float, radius: float) -> State:
    """Hard walls used by the *simulator*: keep the ball inside the square arena and
    kill the velocity component that points into the wall (inelastic contact)."""
    px, py, vx, vy = state
    lim = half - radius
    if px > lim:
        px, vx = lim, min(vx, 0.0)
    elif px < -lim:
        px, vx = -lim, max(vx, 0.0)
    if py > lim:
        py, vy = lim, min(vy, 0.0)
    elif py < -lim:
        py, vy = -lim, max(vy, 0.0)
    return px, py, vx, vy
