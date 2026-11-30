"""Print a coarse trace of one headless game:  python -m tests.trace [mode] [seconds]"""
import sys

from tag_mpc import Game, GameConfig

mode = sys.argv[1] if len(sys.argv) > 1 else "best_response"
secs = float(sys.argv[2]) if len(sys.argv) > 2 else 30
g = Game(GameConfig(prediction=mode), seed=0)
for i in range(int(secs / g.cfg.blue_mpc.dt)):
    g.tick()
    if i % 10 == 0:
        b, r = g.blue, g.red
        print(f"t={g.t:5.1f} blue=({b[0]:5.2f},{b[1]:5.2f}) red=({r[0]:5.2f},{r[1]:5.2f}) "
              f"|v_r|={(r[2]**2 + r[3]**2) ** 0.5:4.2f} d={g.distance():4.2f} caps={g.captures}")
