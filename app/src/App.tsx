import { useState } from "react";
import { Arena, type Layers } from "./Arena";
import { Sparkline } from "./Sparkline";
import { useSim } from "./useSim";
import type { GameConfig, PredictionMode } from "./types";

const MODES: { value: PredictionMode; label: string; hint: string }[] = [
  { value: "constant_velocity", label: "Constant velocity", hint: "Each ball assumes the other keeps its current velocity." },
  { value: "last_plan", label: "Opponent's last plan", hint: "Each ball sees the other's most recent MPC plan (as if plans were broadcast)." },
  { value: "best_response", label: "Best response", hint: "Each ball runs a copy of the opponent's MPC against its own last plan, then optimises against that forecast." },
];

export default function App() {
  const sim = useSim();
  const [layers, setLayers] = useState<Layers>({ plans: true, predictions: true, vectors: true, trails: true });
  const { config: cfg, latest } = sim;

  return (
    <div className="app">
      <main className="stage">
        <Arena sim={sim} layers={layers} />
        {!sim.connected && <div className="overlay">Connecting to MPC server on ws://127.0.0.1:8765 …</div>}
        <div className="legend">
          <span><i className="dot blue" />Pursuer (blue) plan</span>
          <span><i className="dash red" />…its forecast of red</span>
          <span><i className="dot red" />Evader (red) plan</span>
          <span><i className="dash blue" />…its forecast of blue</span>
          <span className="muted">Drag a ball to move it</span>
        </div>
      </main>

      <aside className="panel">
        <h1>Tag MPC</h1>

        <section className="row buttons">
          <button onClick={() => sim.send({ type: "pause", value: !sim.paused })}>{sim.paused ? "▶ Play" : "⏸ Pause"}</button>
          <button onClick={() => sim.send({ type: "step" })} disabled={!sim.paused}>Step</button>
          <button onClick={() => sim.send({ type: "reset" })}>Reset</button>
        </section>

        <section className="stats">
          <Stat label="Distance" value={latest ? `${latest.distance.toFixed(2)} m` : "–"} />
          <Stat label="Round time" value={latest ? `${latest.round_time.toFixed(1)} s` : "–"} />
          <Stat label="Tags" value={latest ? String(latest.captures) : "–"} />
          <Stat label="Mean time to tag" value={latest?.mean_capture_time != null ? `${latest.mean_capture_time.toFixed(1)} s` : "–"} />
          <Stat label="Solve time / tick" value={latest ? `${latest.solve_ms.toFixed(1)} ms` : "–"} />
          <Stat label="Iters (blue / red)" value={latest ? `${latest.blue.iters} / ${latest.red.iters}` : "–"} />
        </section>
        <Sparkline history={sim.history} threshold={cfg ? cfg.blue.radius + cfg.red.radius : 0.6} />

        {cfg && (
          <>
            <h2>Opponent prediction</h2>
            <select value={cfg.prediction} onChange={(e) => sim.patch({ prediction: e.target.value as PredictionMode })}>
              {MODES.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
            </select>
            <p className="hint">{MODES.find((m) => m.value === cfg.prediction)?.hint}</p>

            <h2 className="blue-text">Blue · pursuer</h2>
            <AgentControls cfg={cfg} who="blue" patch={sim.patch} />
            <h2 className="red-text">Red · evader</h2>
            <AgentControls cfg={cfg} who="red" patch={sim.patch} />

            <h2>Shared MPC settings</h2>
            <Slider label="Model step dt" unit="s" min={0.05} max={0.25} step={0.01} value={cfg.blue_mpc.dt}
              onChange={(v) => sim.patch({ blue_mpc: { dt: v }, red_mpc: { dt: v } })} />
            <Slider label="Wall weight β" min={0} max={200} step={5} value={cfg.blue_mpc.wall_weight}
              onChange={(v) => sim.patch({ blue_mpc: { wall_weight: v }, red_mpc: { wall_weight: v } })} />
            <Slider label="Wall margin" unit="m" min={0} max={2} step={0.1} value={cfg.blue_mpc.wall_margin}
              onChange={(v) => sim.patch({ blue_mpc: { wall_margin: v }, red_mpc: { wall_margin: v } })} />
            <Slider label="Arena half-size" unit="m" min={2} max={10} step={0.5} value={cfg.arena_half}
              onChange={(v) => sim.patch({ arena_half: v })} />
            <Slider label="Sim speed" unit="×" min={0.1} max={4} step={0.1} value={sim.speed}
              onChange={(v) => sim.send({ type: "speed", value: v })} />
            <label className="check">
              <input type="checkbox" checked={cfg.auto_reset} onChange={(e) => sim.patch({ auto_reset: e.target.checked })} />
              Respawn after a tag
            </label>

            <h2>Show</h2>
            {(Object.keys(layers) as (keyof Layers)[]).map((k) => (
              <label key={k} className="check">
                <input type="checkbox" checked={layers[k]} onChange={(e) => setLayers({ ...layers, [k]: e.target.checked })} />
                {{ plans: "MPC plans", predictions: "Opponent forecasts", vectors: "Velocity / accel vectors", trails: "Trails" }[k]}
              </label>
            ))}
          </>
        )}
      </aside>
    </div>
  );
}

function AgentControls({ cfg, who, patch }: { cfg: GameConfig; who: "blue" | "red"; patch: ReturnType<typeof useSim>["patch"] }) {
  const p = cfg[who];
  const m = who === "blue" ? cfg.blue_mpc : cfg.red_mpc;
  const mk = who === "blue" ? "blue_mpc" : "red_mpc";
  return (
    <>
      <Slider label="Max speed" unit="m/s" min={0.5} max={6} step={0.1} value={p.v_max} onChange={(v) => patch({ [who]: { v_max: v } })} />
      <Slider label="Max accel" unit="m/s²" min={0.5} max={15} step={0.5} value={p.a_max} onChange={(v) => patch({ [who]: { a_max: v } })} />
      <Slider label="Horizon N" min={3} max={40} step={1} value={m.horizon} onChange={(v) => patch({ [mk]: { horizon: v } })} />
      <Slider label="Solver iterations" min={1} max={80} step={1} value={m.max_iters} onChange={(v) => patch({ [mk]: { max_iters: v } })} />
      <Slider label="Effort weight ρ" min={0} max={0.05} step={0.001} value={m.effort_weight} onChange={(v) => patch({ [mk]: { effort_weight: v } })} />
    </>
  );
}

function Slider({ label, unit, min, max, step, value, onChange }: {
  label: string; unit?: string; min: number; max: number; step: number; value: number; onChange: (v: number) => void;
}) {
  const digits = step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3;
  return (
    <label className="slider">
      <span className="slider-head">
        <span>{label}</span>
        <span className="value">{value.toFixed(digits)}{unit ? ` ${unit}` : ""}</span>
      </span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
    </label>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
    </div>
  );
}
