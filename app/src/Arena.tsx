import { useEffect, useRef } from "react";
import type { SimApi } from "./useSim";
import type { AgentSnapshot, Snapshot, Vec2 } from "./types";

export interface Layers {
  plans: boolean;
  predictions: boolean;
  vectors: boolean;
  trails: boolean;
}

const COLORS = {
  bg: "#0f1115",
  floor: "#151821",
  grid: "#232838",
  wall: "#3a4156",
  margin: "rgba(255, 196, 0, 0.06)",
  blue: "#4c8dff",
  blueSoft: "rgba(76, 141, 255, 0.55)",
  red: "#ff5a5f",
  redSoft: "rgba(255, 90, 95, 0.55)",
  accel: "#e8e8e8",
};

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const lerpV = (a: Vec2, b: Vec2, t: number): Vec2 => [lerp(a[0], b[0], t), lerp(a[1], b[1], t)];

export function Arena({ sim, layers }: { sim: SimApi; layers: Layers }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const layersRef = useRef(layers);
  layersRef.current = layers;
  const simRef = useRef(sim);
  simRef.current = sim;
  const drag = useRef<{ who: "blue" | "red"; pos: Vec2 } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;
    let raf = 0;

    const view = () => {
      const s = simRef.current;
      const L = s.config?.arena_half ?? 5;
      const w = canvas.clientWidth, h = canvas.clientHeight;
      const pad = 24;
      const scale = (Math.min(w, h) - 2 * pad) / (2 * L);
      const cx = w / 2, cy = h / 2;
      return {
        L, scale,
        toPx: ([x, y]: Vec2): Vec2 => [cx + x * scale, cy - y * scale],
        toWorld: (px: number, py: number): Vec2 => [(px - cx) / scale, -(py - cy) / scale],
      };
    };

    const draw = () => {
      raf = requestAnimationFrame(draw);
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth, h = canvas.clientHeight;
      if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
        canvas.width = Math.round(w * dpr);
        canvas.height = Math.round(h * dpr);
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = COLORS.bg;
      ctx.fillRect(0, 0, w, h);

      const s = simRef.current;
      const { L, scale, toPx } = view();
      const lay = layersRef.current;

      // Floor, soft-wall margin band, grid, hard walls.
      const [x0, y0] = toPx([-L, L]);
      const side = 2 * L * scale;
      ctx.fillStyle = COLORS.floor;
      ctx.fillRect(x0, y0, side, side);
      if (s.config) {
        const inner = L - s.config.blue.radius - s.config.blue_mpc.wall_margin;
        const [ix, iy] = toPx([-inner, inner]);
        ctx.fillStyle = COLORS.margin;
        ctx.fillRect(x0, y0, side, side);
        ctx.fillStyle = COLORS.floor;
        ctx.fillRect(ix, iy, 2 * inner * scale, 2 * inner * scale);
      }
      ctx.strokeStyle = COLORS.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let g = Math.ceil(-L); g <= Math.floor(L); g++) {
        const [gx] = toPx([g, 0]);
        const [, gy] = toPx([0, g]);
        ctx.moveTo(gx, y0); ctx.lineTo(gx, y0 + side);
        ctx.moveTo(x0, gy); ctx.lineTo(x0 + side, gy);
      }
      ctx.stroke();
      ctx.strokeStyle = COLORS.wall;
      ctx.lineWidth = 3;
      ctx.strokeRect(x0, y0, side, side);

      const { prev, cur, at } = s.frames.current;
      if (!cur || !s.config) return;
      const period = (s.config.blue_mpc.dt * 1000) / Math.max(0.05, s.speed);
      const a = s.paused ? 1 : Math.min(1, (performance.now() - at) / period);
      const p0 = prev ?? cur;
      const bluePos = drag.current?.who === "blue" ? drag.current.pos : lerpV(p0.blue.p, cur.blue.p, a);
      const redPos = drag.current?.who === "red" ? drag.current.pos : lerpV(p0.red.p, cur.red.p, a);

      // Trails (last ~3 s), accumulated in useSim.
      const tr = s.trails.current;
      if (lay.trails) {
        drawPath(ctx, tr.blue.map(toPx), COLORS.blueSoft, 2, [], 0.35);
        drawPath(ctx, tr.red.map(toPx), COLORS.redSoft, 2, [], 0.35);
      }

      const agent = (snap: AgentSnapshot, pos: Vec2, color: string, soft: string, oppSoft: string, radius: number) => {
        if (lay.predictions && snap.opponent_prediction.length) {
          drawPath(ctx, snap.opponent_prediction.map(toPx), oppSoft, 1.5, [5, 5], 0.8);
        }
        if (lay.plans && snap.plan.length) {
          const pts = [pos, ...snap.plan].map(toPx);
          drawPath(ctx, pts, soft, 2, [], 1);
          ctx.fillStyle = soft;
          for (const [px, py] of pts.slice(1)) { ctx.beginPath(); ctx.arc(px, py, 2.2, 0, Math.PI * 2); ctx.fill(); }
        }
        const [px, py] = toPx(pos);
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(px, py, Math.max(4, radius * scale), 0, Math.PI * 2);
        ctx.fill();
        if (lay.vectors) {
          arrow(ctx, px, py, px + snap.v[0] * scale * 0.5, py - snap.v[1] * scale * 0.5, color, 2.5);
          arrow(ctx, px, py, px + snap.a[0] * scale * 0.1, py - snap.a[1] * scale * 0.1, COLORS.accel, 1.2);
        }
      };
      agent(cur.red, redPos, COLORS.red, COLORS.redSoft, COLORS.blueSoft, s.config.red.radius);
      agent(cur.blue, bluePos, COLORS.blue, COLORS.blueSoft, COLORS.redSoft, s.config.blue.radius);

      // Capture flash.
      const since = performance.now() - s.captureFlash.current;
      if (since < 600) {
        ctx.fillStyle = `rgba(255,255,255,${0.18 * (1 - since / 600)})`;
        ctx.fillRect(x0, y0, side, side);
        ctx.fillStyle = `rgba(255,255,255,${1 - since / 600})`;
        ctx.font = "600 28px system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("TAG!", w / 2, y0 + 48);
      }
    };
    raf = requestAnimationFrame(draw);

    // ---- Dragging balls to reposition them.
    const pick = (ev: PointerEvent): "blue" | "red" | null => {
      const cur = simRef.current.frames.current.cur as Snapshot | null;
      if (!cur) return null;
      const { toWorld } = view();
      const r = canvas.getBoundingClientRect();
      const w = toWorld(ev.clientX - r.left, ev.clientY - r.top);
      const db = Math.hypot(w[0] - cur.blue.p[0], w[1] - cur.blue.p[1]);
      const dr = Math.hypot(w[0] - cur.red.p[0], w[1] - cur.red.p[1]);
      const grab = 0.6;
      if (Math.min(db, dr) > grab) return null;
      return db < dr ? "blue" : "red";
    };
    const worldOf = (ev: PointerEvent): Vec2 => {
      const { toWorld, L } = view();
      const r = canvas.getBoundingClientRect();
      const [x, y] = toWorld(ev.clientX - r.left, ev.clientY - r.top);
      const lim = L - 0.3;
      return [Math.max(-lim, Math.min(lim, x)), Math.max(-lim, Math.min(lim, y))];
    };
    const down = (ev: PointerEvent) => {
      const who = pick(ev);
      if (!who) return;
      canvas.setPointerCapture(ev.pointerId);
      drag.current = { who, pos: worldOf(ev) };
    };
    let lastSend = 0;
    const move = (ev: PointerEvent) => {
      canvas.style.cursor = drag.current ? "grabbing" : pick(ev) ? "grab" : "default";
      if (!drag.current) return;
      drag.current.pos = worldOf(ev);
      const now = performance.now();
      if (now - lastSend > 50) {
        lastSend = now;
        const d = drag.current;
        simRef.current.setPositions(d.who === "blue" ? d.pos : undefined, d.who === "red" ? d.pos : undefined);
      }
    };
    const up = () => {
      const d = drag.current;
      if (d) simRef.current.setPositions(d.who === "blue" ? d.pos : undefined, d.who === "red" ? d.pos : undefined);
      drag.current = null;
    };
    canvas.addEventListener("pointerdown", down);
    canvas.addEventListener("pointermove", move);
    canvas.addEventListener("pointerup", up);
    canvas.addEventListener("pointercancel", up);
    return () => {
      cancelAnimationFrame(raf);
      canvas.removeEventListener("pointerdown", down);
      canvas.removeEventListener("pointermove", move);
      canvas.removeEventListener("pointerup", up);
      canvas.removeEventListener("pointercancel", up);
    };
  }, []);

  return <canvas ref={canvasRef} className="arena" />;
}

function drawPath(ctx: CanvasRenderingContext2D, pts: Vec2[], color: string, width: number, dash: number[], alpha: number) {
  if (pts.length < 2) return;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.setLineDash(dash);
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (const [x, y] of pts.slice(1)) ctx.lineTo(x, y);
  ctx.stroke();
  ctx.restore();
}

function arrow(ctx: CanvasRenderingContext2D, x0: number, y0: number, x1: number, y1: number, color: string, width: number) {
  const len = Math.hypot(x1 - x0, y1 - y0);
  if (len < 3) return;
  const ang = Math.atan2(y1 - y0, x1 - x0);
  const head = Math.min(8, len * 0.4);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - head * Math.cos(ang - 0.45), y1 - head * Math.sin(ang - 0.45));
  ctx.lineTo(x1 - head * Math.cos(ang + 0.45), y1 - head * Math.sin(ang + 0.45));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}
