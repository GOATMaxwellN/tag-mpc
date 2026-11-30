"""WebSocket server: runs the game in (scaled) real time and streams state to the UI.

Messages from the client (JSON):
    {"type": "config", "patch": {...}}          partial GameConfig update
    {"type": "reset"}                           new random round, clears score
    {"type": "pause", "value": true|false}
    {"type": "step"}                            single tick while paused
    {"type": "speed", "value": 1.0}             real-time multiplier
    {"type": "set_positions", "blue": [x,y], "red": [x,y]}   (either optional)

Messages to the client:
    {"type": "config", "config": {...}}         sent on connect and after changes
    {"type": "state", ...}                      every tick (see Game.snapshot)
    {"type": "capture", "time": s}
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

import websockets

from .game import Game


class Server:
    def __init__(self) -> None:
        self.game = Game()
        self.paused = False
        self.speed = 1.0
        self.clients: set = set()
        self.single_step = False

    async def broadcast(self, msg: dict) -> None:
        if not self.clients:
            return
        data = json.dumps(msg)
        await asyncio.gather(*(c.send(data) for c in list(self.clients)), return_exceptions=True)

    async def handler(self, ws) -> None:
        self.clients.add(ws)
        try:
            await ws.send(json.dumps({"type": "config", "config": self.game.config_dict(),
                                      "paused": self.paused, "speed": self.speed}))
            await ws.send(json.dumps(self.game.snapshot()))
            async for raw in ws:
                try:
                    await self.on_message(json.loads(raw))
                except Exception as exc:  # keep the server alive on bad input
                    await ws.send(json.dumps({"type": "error", "message": str(exc)}))
        finally:
            self.clients.discard(ws)

    async def on_message(self, msg: dict) -> None:
        kind = msg.get("type")
        g = self.game
        if kind == "config":
            g.apply_config(msg.get("patch", {}))
        elif kind == "reset":
            g.captures = 0
            g.capture_times = []
            g.reset()
        elif kind == "pause":
            self.paused = bool(msg.get("value", not self.paused))
        elif kind == "step":
            self.single_step = True
        elif kind == "speed":
            self.speed = max(0.05, min(8.0, float(msg.get("value", 1.0))))
        elif kind == "set_positions":
            g.set_positions(msg.get("blue"), msg.get("red"))
        await self.broadcast({"type": "config", "config": g.config_dict(),
                              "paused": self.paused, "speed": self.speed})
        await self.broadcast(g.snapshot())

    async def run_loop(self) -> None:
        next_t = time.perf_counter()
        while True:
            period = self.game.cfg.blue_mpc.dt / self.speed
            if not self.paused or self.single_step:
                self.single_step = False
                out = self.game.tick()
                if out["event"]:
                    await self.broadcast(out["event"])
                await self.broadcast(self.game.snapshot())
            next_t += period
            delay = next_t - time.perf_counter()
            if delay < -0.5:          # fell far behind (slow solve): resync
                next_t = time.perf_counter()
                delay = 0
            await asyncio.sleep(max(0.0, delay))


async def main(host: str, port: int) -> None:
    srv = Server()
    async with websockets.serve(srv.handler, host, port):
        print(f"tag-mpc server listening on ws://{host}:{port}", flush=True)
        await srv.run_loop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    try:
        asyncio.run(main(args.host, args.port))
    except KeyboardInterrupt:
        pass
