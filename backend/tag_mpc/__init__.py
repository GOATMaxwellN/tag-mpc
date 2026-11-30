"""MPC pursuit-evasion ("tag") between two velocity/acceleration-limited balls."""
from .dynamics import clamp_to_arena, project_disk, step
from .game import Game, GameConfig
from .mpc import EVADER, MPC, PURSUER, AgentParams, MPCConfig, Solution

__all__ = [
    "AgentParams", "EVADER", "Game", "GameConfig", "MPC", "MPCConfig", "PURSUER",
    "Solution", "clamp_to_arena", "project_disk", "step",
]
