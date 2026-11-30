import { useCallback, useEffect, useRef, useState } from "react";
import type { GameConfig, Patch, Snapshot, Vec2 } from "./types";

const URL = `ws://127.0.0.1:${import.meta.env.VITE_TAG_MPC_PORT ?? 8765}`;

export interface SimApi {
  connected: boolean;
  config: GameConfig | null;
  paused: boolean;
  speed: number;
  /** Latest two snapshots + arrival time, for interpolation in the renderer. */
  frames: React.MutableRefObject<{ prev: Snapshot | null; cur: Snapshot | null; at: number }>;
  latest: Snapshot | null;
  history: React.MutableRefObject<{ t: number; d: number }[]>;
  trails: React.MutableRefObject<{ blue: Vec2[]; red: Vec2[] }>;
  captureFlash: React.MutableRefObject<number>;
  send: (msg: object) => void;
  patch: (p: Patch<GameConfig>) => void;
  setPositions: (blue?: Vec2, red?: Vec2) => void;
}

/** WebSocket connection to the Python MPC server, with auto-reconnect. */
export function useSim(): SimApi {
  const ws = useRef<WebSocket | null>(null);
  const [connected, setConnected] = useState(false);
  const [config, setConfig] = useState<GameConfig | null>(null);
  const [paused, setPaused] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [latest, setLatest] = useState<Snapshot | null>(null);
  const frames = useRef<{ prev: Snapshot | null; cur: Snapshot | null; at: number }>({ prev: null, cur: null, at: 0 });
  const history = useRef<{ t: number; d: number }[]>([]);
  const captureFlash = useRef(0);
  const trails = useRef<{ blue: Vec2[]; red: Vec2[] }>({ blue: [], red: [] });

  useEffect(() => {
    let alive = true;
    let timer: number | undefined;
    let lastUi = 0;
    const connect = () => {
      const sock = new WebSocket(URL);
      ws.current = sock;
      sock.onopen = () => setConnected(true);
      sock.onclose = () => {
        setConnected(false);
        if (alive) timer = window.setTimeout(connect, 700);
      };
      sock.onerror = () => sock.close();
      sock.onmessage = (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === "state") {
          const s = msg as Snapshot;
          const f = frames.current;
          // A big jump (reset / drag) should not be interpolated.
          const moved = (a: Vec2, b: Vec2) => Math.hypot(a[0] - b[0], a[1] - b[1]) > 1.5;
          const jumped = f.cur !== null && (s.t < f.cur.t || moved(s.blue.p, f.cur.blue.p) || moved(s.red.p, f.cur.red.p));
          const newRound = jumped || (f.cur !== null && s.round_time < f.cur.round_time);
          frames.current = { prev: newRound ? s : f.cur ?? s, cur: s, at: performance.now() };
          // Trails are accumulated here (every message), not in the render loop, so a
          // throttled/hidden window can't skip the respawn frame and join two rounds.
          const tr = trails.current;
          if (newRound) { tr.blue = []; tr.red = []; }
          tr.blue.push(s.blue.p); tr.red.push(s.red.p);
          if (tr.blue.length > 30) { tr.blue.shift(); tr.red.shift(); }
          const h = history.current;
          if (h.length && s.t < h[h.length - 1].t) h.length = 0;
          h.push({ t: s.t, d: s.distance });
          while (h.length && s.t - h[0].t > 30) h.shift();
          const now = performance.now();
          if (now - lastUi > 100) { // throttle React re-renders of the stats panel
            lastUi = now;
            setLatest(s);
          }
        } else if (msg.type === "config") {
          setConfig(msg.config);
          setPaused(msg.paused);
          setSpeed(msg.speed);
        } else if (msg.type === "capture") {
          captureFlash.current = performance.now();
        }
      };
    };
    connect();
    return () => {
      alive = false;
      window.clearTimeout(timer);
      ws.current?.close();
    };
  }, []);

  const send = useCallback((msg: object) => {
    if (ws.current?.readyState === WebSocket.OPEN) ws.current.send(JSON.stringify(msg));
  }, []);
  const patch = useCallback((p: Patch<GameConfig>) => send({ type: "config", patch: p }), [send]);
  const setPositions = useCallback((blue?: Vec2, red?: Vec2) => send({ type: "set_positions", blue, red }), [send]);

  return { connected, config, paused, speed, frames, latest, history, trails, captureFlash, send, patch, setPositions };
}
