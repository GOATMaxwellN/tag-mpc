// Mirrors the JSON produced by backend/tag_mpc/game.py and server.py.
export type Vec2 = [number, number];

export interface AgentSnapshot {
  p: Vec2;
  v: Vec2;
  a: Vec2;
  plan: Vec2[];                 // this agent's MPC plan p_1..p_N
  opponent_prediction: Vec2[];  // what this agent believes the opponent will do
  cost: number;
  iters: number;
}

export interface Snapshot {
  type: "state";
  t: number;
  round_time: number;
  distance: number;
  captures: number;
  mean_capture_time: number | null;
  solve_ms: number;
  blue: AgentSnapshot;
  red: AgentSnapshot;
}

export interface AgentParams {
  v_max: number;
  a_max: number;
  radius: number;
}

export interface MPCConfig {
  horizon: number;
  dt: number;
  max_iters: number;
  tol: number;
  effort_weight: number;
  wall_weight: number;
  wall_margin: number;
  terminal_weight: number;
  evader_weight: number;
  n_seeds: number;
  smoothing: number;
}

export type PredictionMode = "constant_velocity" | "last_plan" | "best_response";

export interface GameConfig {
  arena_half: number;
  blue: AgentParams;
  red: AgentParams;
  blue_mpc: MPCConfig;
  red_mpc: MPCConfig;
  prediction: PredictionMode;
  substeps: number;
  auto_reset: boolean;
  min_spawn_distance: number;
}

// Deep-partial patch sent to the server.
export type Patch<T> = { [K in keyof T]?: T[K] extends object ? Patch<T[K]> : T[K] };
