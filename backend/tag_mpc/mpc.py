"""Nonlinear MPC for one ball (pursuer or evader).

Each control tick we solve, over a horizon of N steps,

    minimise_{a_0..a_{N-1}}   J(a) = sum_{k=1..N} w_k * l_role(p_k, q_k)        (task)
                                   + sum_{k=1..N} B(p_k)                       (soft walls)
                                   + rho * sum_{k=0..N-1} |a_k|^2              (effort)
    subject to                 x_{k+1} = f(x_k, a_k)   (dynamics.step, incl. |v|<=v_max)
                               |a_k| <= a_max

where q_k is the *predicted* opponent position. The problem is solved by single
shooting (the states are eliminated by rolling out the dynamics), an exact adjoint
gradient (reverse-mode differentiation through the rollout) and projected gradient
descent with a Beck-Teboulle backtracking line search. The acceleration constraint is
a disk per time step, so the projection is trivial. Only the first control a_0 is
applied (receding horizon) and the remaining plan warm-starts the next solve.

See docs/MPC_EXPLAINED.md for the derivation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .dynamics import State, disk_projection_vjp, project_disk

PURSUER = "pursuer"
EVADER = "evader"

Vec2 = tuple[float, float]


@dataclass
class AgentParams:
    v_max: float
    a_max: float
    radius: float = 0.3


@dataclass
class MPCConfig:
    horizon: int = 15            # N steps
    dt: float = 0.1              # model step [s]  (horizon * dt = look-ahead time)
    max_iters: int = 25          # projected-gradient iterations per solve
    tol: float = 1e-3            # stop when the gradient-mapping norm drops below this
    effort_weight: float = 0.002 # rho
    wall_weight: float = 40.0    # beta
    wall_margin: float = 0.5     # walls start "pushing" this far from the hard wall [m]
    terminal_weight: float = 3.0 # extra weight on the last stage
    evader_weight: float = 1.0   # scales the evader's -log(distance^2) term
    n_seeds: int = 8             # extra constant-acceleration initial guesses
    smoothing: float = 0.05      # delta: smooths |p-q| near 0


@dataclass
class Solution:
    controls: list[Vec2]
    states: list[State]          # x_1 .. x_N
    cost: float
    iters: int
    grad_norm: float = 0.0


@dataclass
class _Workspace:
    """Per-step quantities stored during the forward pass for the backward pass."""
    w: list[Vec2] = field(default_factory=list)      # pre-projection velocities
    states: list[State] = field(default_factory=list)


class MPC:
    def __init__(self, role: str, params: AgentParams, cfg: MPCConfig, arena_half: float):
        if role not in (PURSUER, EVADER):
            raise ValueError(role)
        self.role = role
        self.params = params
        self.cfg = cfg
        self.arena_half = arena_half
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self) -> None:
        self.U: list[Vec2] = [(0.0, 0.0)] * self.cfg.horizon
        self.alpha = 1.0
        self.last: Solution | None = None

    def _resize(self) -> None:
        n = self.cfg.horizon
        if len(self.U) != n:
            self.U = (self.U + [self.U[-1] if self.U else (0.0, 0.0)] * n)[:n]

    # ----------------------------------------------------------- cost pieces
    def _stage(self, px: float, py: float, qx: float, qy: float, weight: float):
        """Stage cost l(p, q) + B(p) and its gradient w.r.t. p."""
        cfg = self.cfg
        dx, dy = px - qx, py - qy
        d2 = dx * dx + dy * dy + cfg.smoothing * cfg.smoothing
        if self.role == PURSUER:
            # Smoothed Euclidean distance: unit-size gradient everywhere, so the
            # pursuer chases equally hard whether the target is near or far.
            d = math.sqrt(d2)
            c = weight * d
            gx, gy = weight * dx / d, weight * dy / d
        else:
            # -log(distance^2): strong repulsion when close, weak when far, so a
            # safe evader is happy to drift back toward open space.
            we = weight * cfg.evader_weight
            c = -we * math.log(d2)
            gx, gy = -2.0 * we * dx / d2, -2.0 * we * dy / d2

        # Soft walls: quadratic penalty once the centre is within `wall_margin` of
        # where the hard wall would stop it.
        lim = self.arena_half - self.params.radius - cfg.wall_margin
        beta = cfg.wall_weight
        for i, p in enumerate((px, py)):
            e = abs(p) - lim
            if e > 0.0:
                c += beta * e * e
                g = 2.0 * beta * e * (1.0 if p > 0 else -1.0)
                if i == 0:
                    gx += g
                else:
                    gy += g
        return c, gx, gy

    def _weight(self, k: int) -> float:
        # k is 1-based stage index
        return self.cfg.terminal_weight if k == self.cfg.horizon else 1.0

    # --------------------------------------------------------------- rollout
    def _rollout(self, x0: State, U: list[Vec2], ws: _Workspace | None = None) -> list[State]:
        dt, vmax = self.cfg.dt, self.params.v_max
        px, py, vx, vy = x0
        out: list[State] = []
        for ax, ay in U:
            wx, wy = vx + ax * dt, vy + ay * dt
            vx, vy = project_disk(wx, wy, vmax)
            px, py = px + vx * dt, py + vy * dt
            if ws is not None:
                ws.w.append((wx, wy))
            out.append((px, py, vx, vy))
        if ws is not None:
            ws.states = out
        return out

    def cost(self, x0: State, U: list[Vec2], Q: list[Vec2]) -> float:
        states = self._rollout(x0, U)
        J = 0.0
        rho = self.cfg.effort_weight
        for k, ((px, py, _, _), (qx, qy), (ax, ay)) in enumerate(zip(states, Q, U), start=1):
            c, _, _ = self._stage(px, py, qx, qy, self._weight(k))
            J += c + rho * (ax * ax + ay * ay)
        return J

    def cost_and_grad(self, x0: State, U: list[Vec2], Q: list[Vec2]) -> tuple[float, list[Vec2]]:
        """J(U) and dJ/dU by the adjoint (reverse-mode) method.  O(N) work."""
        cfg = self.cfg
        dt, vmax, rho, N = cfg.dt, self.params.v_max, cfg.effort_weight, cfg.horizon
        ws = _Workspace()
        states = self._rollout(x0, U, ws)

        J = 0.0
        stage_grads: list[Vec2] = []
        for k, ((px, py, _, _), (qx, qy), (ax, ay)) in enumerate(zip(states, Q, U), start=1):
            c, gx, gy = self._stage(px, py, qx, qy, self._weight(k))
            J += c + rho * (ax * ax + ay * ay)
            stage_grads.append((gx, gy))

        # Backward sweep.  lam_p = dJ/dp_{k+1}, lam_v = dJ/dv_{k+1} through later steps.
        G: list[Vec2] = [(0.0, 0.0)] * N
        lpx = lpy = 0.0
        lvx = lvy = 0.0
        for k in range(N - 1, -1, -1):
            gx, gy = stage_grads[k]          # dl/dp_{k+1}
            lpx += gx
            lpy += gy
            # v_{k+1} feeds p_{k+1} = p_k + v_{k+1} dt   and   later velocities
            tvx, tvy = lvx + dt * lpx, lvy + dt * lpy
            wx, wy = ws.w[k]
            gwx, gwy = disk_projection_vjp(wx, wy, vmax, tvx, tvy)   # dJ/dw_k
            ax, ay = U[k]
            G[k] = (dt * gwx + 2.0 * rho * ax, dt * gwy + 2.0 * rho * ay)
            lvx, lvy = gwx, gwy              # w_k = v_k + a_k dt  =>  dJ/dv_k = dJ/dw_k
            # lam_p carries over unchanged: p_{k+1} = p_k + ...
        return J, G

    # ----------------------------------------------------------------- solve
    def _project(self, U: list[Vec2]) -> list[Vec2]:
        amax = self.params.a_max
        return [project_disk(ax, ay, amax) for ax, ay in U]

    def _seeds(self) -> list[list[Vec2]]:
        """Warm start (previous plan shifted by one) plus constant-acceleration guesses
        in evenly spaced directions. Cheap global exploration for a non-convex cost."""
        N, amax = self.cfg.horizon, self.params.a_max
        shifted = self.U[1:] + [self.U[-1]]
        seeds = [shifted, [(0.0, 0.0)] * N]
        for j in range(self.cfg.n_seeds):
            th = 2.0 * math.pi * j / self.cfg.n_seeds
            seeds.append([(amax * math.cos(th), amax * math.sin(th))] * N)
        return seeds

    def solve(self, x0: State, Q: list[Vec2]) -> Solution:
        """Solve the MPC problem from state x0 given opponent prediction Q (len N)."""
        cfg = self.cfg
        self._resize()
        N = cfg.horizon
        if len(Q) != N:
            raise ValueError(f"opponent prediction has {len(Q)} points, expected {N}")

        U = min(self._seeds(), key=lambda S: self.cost(x0, S, Q))
        J, G = self.cost_and_grad(x0, U, Q)
        alpha = self.alpha
        it = 0
        gnorm = float("inf")
        for it in range(1, cfg.max_iters + 1):
            # Beck-Teboulle backtracking for projected gradient:
            #   accept U+ = Pi(U - alpha G) if
            #   J(U+) <= J(U) + <G, U+ - U> + |U+ - U|^2 / (2 alpha)
            for _ in range(30):
                Un = self._project([(ux - alpha * gx, uy - alpha * gy) for (ux, uy), (gx, gy) in zip(U, G)])
                lin = 0.0
                d2 = 0.0
                for (ux, uy), (nx, ny), (gx, gy) in zip(U, Un, G):
                    ex, ey = nx - ux, ny - uy
                    lin += gx * ex + gy * ey
                    d2 += ex * ex + ey * ey
                Jn = self.cost(x0, Un, Q)
                if Jn <= J + lin + d2 / (2.0 * alpha) + 1e-12:
                    break
                alpha *= 0.5
            gnorm = math.sqrt(d2) / alpha        # norm of the gradient mapping
            U = Un
            J, G = self.cost_and_grad(x0, U, Q)
            if gnorm < cfg.tol:
                break
            alpha *= 1.5                         # let the step grow again
        self.alpha = min(max(alpha, 1e-4), 1e3)
        self.U = U
        sol = Solution(controls=U, states=self._rollout(x0, U), cost=J, iters=it, grad_norm=gnorm)
        self.last = sol
        return sol
