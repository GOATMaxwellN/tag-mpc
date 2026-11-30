"""Pursuit-evasion game: one MPC per ball, plus the opponent-prediction logic.

Each controller needs a forecast q_1..q_N of the opponent. Three models are offered:

* ``constant_velocity`` - opponent keeps its current velocity (cheapest, naive).
* ``last_plan``         - opponent's most recent MPC plan, shifted one step.  This is
                          what you get if the two controllers broadcast their plans.
* ``best_response``     - each agent *simulates the opponent's MPC* against its own
                          previous plan, then optimises against that forecast. One round
                          of iterated best response; the most "strategic" mode.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass, field, fields, is_dataclass

from .dynamics import State, clamp_to_arena, step
from .mpc import EVADER, MPC, PURSUER, AgentParams, MPCConfig, Solution, Vec2

PREDICTION_MODES = ("constant_velocity", "last_plan", "best_response")


@dataclass
class GameConfig:
    arena_half: float = 5.0
    blue: AgentParams = field(default_factory=lambda: AgentParams(v_max=3.0, a_max=5.0, radius=0.3))
    red: AgentParams = field(default_factory=lambda: AgentParams(v_max=2.7, a_max=7.0, radius=0.3))
    blue_mpc: MPCConfig = field(default_factory=MPCConfig)
    red_mpc: MPCConfig = field(default_factory=MPCConfig)
    prediction: str = "best_response"
    substeps: int = 5            # physics steps per control step (control is held)
    auto_reset: bool = True
    min_spawn_distance: float = 5.0


def update_dataclass(obj, patch: dict) -> None:
    """Recursively apply a JSON patch onto nested dataclasses, casting to field types."""
    for f in fields(obj):
        if f.name not in patch:
            continue
        cur = getattr(obj, f.name)
        val = patch[f.name]
        if is_dataclass(cur) and isinstance(val, dict):
            update_dataclass(cur, val)
        elif isinstance(cur, bool):
            setattr(obj, f.name, bool(val))
        elif isinstance(cur, int):
            setattr(obj, f.name, int(val))
        elif isinstance(cur, float):
            setattr(obj, f.name, float(val))
        else:
            setattr(obj, f.name, val)


def _shift(traj: list[Vec2], n: int) -> list[Vec2]:
    """Drop the step just executed and pad by repeating the last point."""
    if not traj:
        return []
    t = traj[1:] + [traj[-1]]
    return (t + [t[-1]] * n)[:n]


class Game:
    def __init__(self, cfg: GameConfig | None = None, seed: int | None = None):
        self.cfg = cfg or GameConfig()
        self.rng = random.Random(seed)
        self._build_controllers()
        self.reset()

    def _build_controllers(self) -> None:
        c = self.cfg
        # The agents' own controllers ...
        self.blue_mpc = MPC(PURSUER, c.blue, c.blue_mpc, c.arena_half)
        self.red_mpc = MPC(EVADER, c.red, c.red_mpc, c.arena_half)
        # ... and each agent's internal model of its opponent's controller
        # (used by best_response; kept separate so warm starts don't interfere).
        self.blue_model_of_red = MPC(EVADER, c.red, c.red_mpc, c.arena_half)
        self.red_model_of_blue = MPC(PURSUER, c.blue, c.blue_mpc, c.arena_half)

    def _all_mpcs(self) -> list[MPC]:
        return [self.blue_mpc, self.red_mpc, self.blue_model_of_red, self.red_model_of_blue]

    # ------------------------------------------------------------- control
    def reset(self, blue: Vec2 | None = None, red: Vec2 | None = None) -> None:
        c = self.cfg
        if blue is None or red is None:
            lim = c.arena_half - 1.0
            for _ in range(200):
                b = (self.rng.uniform(-lim, lim), self.rng.uniform(-lim, lim))
                r = (self.rng.uniform(-lim, lim), self.rng.uniform(-lim, lim))
                if math.dist(b, r) >= min(c.min_spawn_distance, 1.4 * lim):
                    break
            blue, red = blue or b, red or r
        self.blue: State = (blue[0], blue[1], 0.0, 0.0)
        self.red: State = (red[0], red[1], 0.0, 0.0)
        self.t = 0.0
        self.round_start = 0.0
        self.blue_sol: Solution | None = None
        self.red_sol: Solution | None = None
        self.blue_pred_of_red: list[Vec2] = []
        self.red_pred_of_blue: list[Vec2] = []
        self.blue_a: Vec2 = (0.0, 0.0)
        self.red_a: Vec2 = (0.0, 0.0)
        self.solve_ms = 0.0
        self.captured_flash = 0.0
        for m in self._all_mpcs():
            m.reset()
        if not hasattr(self, "captures"):
            self.captures = 0
            self.capture_times: list[float] = []

    def set_positions(self, blue: Vec2 | None, red: Vec2 | None) -> None:
        if blue is not None:
            self.blue = (blue[0], blue[1], 0.0, 0.0)
        if red is not None:
            self.red = (red[0], red[1], 0.0, 0.0)
        for m in self._all_mpcs():
            m.reset()

    def apply_config(self, patch: dict) -> None:
        update_dataclass(self.cfg, patch)
        if self.cfg.prediction not in PREDICTION_MODES:
            self.cfg.prediction = "best_response"
        # Controllers hold references to the same config objects; just fix sizes.
        for m in self._all_mpcs():
            m.arena_half = self.cfg.arena_half
            m._resize()

    # ---------------------------------------------------------- prediction
    def _cv_prediction(self, x: State, n: int, dt: float, radius: float) -> list[Vec2]:
        px, py, vx, vy = x
        out = []
        for _ in range(n):
            px, py, vx, vy = clamp_to_arena((px + vx * dt, py + vy * dt, vx, vy), self.cfg.arena_half, radius)
            out.append((px, py))
        return out

    def _predict(self, me: str) -> list[Vec2]:
        """Forecast of the opponent's positions, as seen by agent `me`."""
        c = self.cfg
        if me == "blue":
            my_state, opp_state, my_mpc, opp_params = self.blue, self.red, self.blue_mpc, c.red
            opp_model, opp_last = self.blue_model_of_red, self.red_sol
        else:
            my_state, opp_state, my_mpc, opp_params = self.red, self.blue, self.red_mpc, c.blue
            opp_model, opp_last = self.red_model_of_blue, self.blue_sol
        n, dt = my_mpc.cfg.horizon, my_mpc.cfg.dt

        mode = c.prediction
        if mode == "last_plan" and opp_last is not None:
            return _shift([(s[0], s[1]) for s in opp_last.states], n)
        if mode == "best_response":
            # What I think I will do: my previous plan (or standing still).
            if my_mpc.last is not None:
                mine = _shift([(s[0], s[1]) for s in my_mpc.last.states], opp_model.cfg.horizon)
            else:
                mine = self._cv_prediction(my_state, opp_model.cfg.horizon, opp_model.cfg.dt, 0.0)
            sol = opp_model.solve(opp_state, mine)
            pts = [(s[0], s[1]) for s in sol.states]
            return (pts + [pts[-1]] * n)[:n]
        return self._cv_prediction(opp_state, n, dt, opp_params.radius)

    # ---------------------------------------------------------------- step
    def tick(self) -> dict:
        """Advance one control period (one MPC solve per ball)."""
        c = self.cfg
        t0 = time.perf_counter()
        self.blue_pred_of_red = self._predict("blue")
        self.red_pred_of_blue = self._predict("red")
        self.blue_sol = self.blue_mpc.solve(self.blue, self.blue_pred_of_red)
        self.red_sol = self.red_mpc.solve(self.red, self.red_pred_of_blue)
        self.solve_ms = (time.perf_counter() - t0) * 1000.0
        self.blue_a = self.blue_sol.controls[0]
        self.red_a = self.red_sol.controls[0]

        # Zero-order hold of the first control over `substeps` finer physics steps.
        captured = False
        h = c.blue_mpc.dt / max(1, c.substeps)
        for _ in range(max(1, c.substeps)):
            self.blue = clamp_to_arena(step(self.blue, *self.blue_a, h, c.blue.v_max), c.arena_half, c.blue.radius)
            self.red = clamp_to_arena(step(self.red, *self.red_a, h, c.red.v_max), c.arena_half, c.red.radius)
            self.t += h
            if self.distance() <= c.blue.radius + c.red.radius:
                captured = True
                break

        event = None
        if captured:
            self.captures += 1
            dur = self.t - self.round_start
            self.capture_times.append(dur)
            event = {"type": "capture", "time": dur}
            if c.auto_reset:
                caps, times, t = self.captures, self.capture_times, self.t
                self.reset()
                self.captures, self.capture_times, self.t = caps, times, t
                self.round_start = t
        return {"event": event}

    def distance(self) -> float:
        return math.hypot(self.blue[0] - self.red[0], self.blue[1] - self.red[1])

    # ------------------------------------------------------------ snapshot
    def snapshot(self) -> dict:
        def agent(x: State, a: Vec2, sol: Solution | None, pred: list[Vec2]) -> dict:
            return {
                "p": [x[0], x[1]],
                "v": [x[2], x[3]],
                "a": [a[0], a[1]],
                "plan": [[s[0], s[1]] for s in sol.states] if sol else [],
                "opponent_prediction": [[q[0], q[1]] for q in pred],
                "cost": sol.cost if sol else 0.0,
                "iters": sol.iters if sol else 0,
            }

        times = self.capture_times
        return {
            "type": "state",
            "t": self.t,
            "round_time": self.t - self.round_start,
            "distance": self.distance(),
            "captures": self.captures,
            "mean_capture_time": sum(times) / len(times) if times else None,
            "solve_ms": self.solve_ms,
            "blue": agent(self.blue, self.blue_a, self.blue_sol, self.blue_pred_of_red),
            "red": agent(self.red, self.red_a, self.red_sol, self.red_pred_of_blue),
        }

    def config_dict(self) -> dict:
        return asdict(self.cfg)
