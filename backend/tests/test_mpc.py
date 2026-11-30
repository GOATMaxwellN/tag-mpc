"""Self-checks. Run with:  .venv\\Scripts\\python -m tests.test_mpc   (from backend/)"""
from __future__ import annotations

import math
import random
import time

from tag_mpc import EVADER, MPC, PURSUER, AgentParams, Game, GameConfig, MPCConfig


def check_gradient(role: str) -> float:
    """Compare the adjoint gradient with central finite differences."""
    rng = random.Random(1)
    cfg = MPCConfig(horizon=12)
    m = MPC(role, AgentParams(v_max=2.0, a_max=6.0), cfg, arena_half=5.0)
    # Start near a wall and fast, so velocity saturation and wall penalties are active.
    x0 = (4.0, -3.5, 1.9, -0.4)
    U = [(rng.uniform(-5, 5), rng.uniform(-5, 5)) for _ in range(cfg.horizon)]
    Q = [(1.0 + 0.1 * k, 0.5 - 0.05 * k) for k in range(cfg.horizon)]
    _, G = m.cost_and_grad(x0, U, Q)
    eps, worst = 1e-6, 0.0
    for k in range(cfg.horizon):
        for i in range(2):
            Up = [list(u) for u in U]
            Um = [list(u) for u in U]
            Up[k][i] += eps
            Um[k][i] -= eps
            fd = (m.cost(x0, [tuple(u) for u in Up], Q) - m.cost(x0, [tuple(u) for u in Um], Q)) / (2 * eps)
            worst = max(worst, abs(fd - G[k][i]) / max(1.0, abs(fd)))
    return worst


def run_game(prediction: str, seconds: float = 60.0, seed: int = 0) -> dict:
    cfg = GameConfig(prediction=prediction)
    g = Game(cfg, seed=seed)
    ticks = int(seconds / cfg.blue_mpc.dt)
    t0 = time.perf_counter()
    min_d = math.inf
    for _ in range(ticks):
        g.tick()
        min_d = min(min_d, g.distance())
    wall = time.perf_counter() - t0
    return {
        "mode": prediction,
        "captures": g.captures,
        "mean_capture_s": round(sum(g.capture_times) / len(g.capture_times), 2) if g.capture_times else None,
        "ms_per_tick": round(1000 * wall / ticks, 2),
    }


if __name__ == "__main__":
    for role in (PURSUER, EVADER):
        err = check_gradient(role)
        print(f"gradient check {role:8s}: max rel err = {err:.2e}")
        assert err < 1e-4, "adjoint gradient disagrees with finite differences"
    for mode in ("constant_velocity", "last_plan", "best_response"):
        print(run_game(mode))
