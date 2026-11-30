# How the Tag MPC works

This document explains the math behind the two controllers and points to the code
that implements each piece. The Python files in `backend/tag_mpc/` are the working
implementation; `cpp/src/tag_mpc.cpp` is a line-for-line C++ equivalent.

| Concept | Python | C++ |
|---|---|---|
| Dynamics, velocity limit, walls | `dynamics.py` | `projectDisk`, `step`, `clampToArena` |
| Cost functions | `MPC._stage` | `MPC::stage` |
| Rollout + adjoint gradient | `MPC._rollout`, `MPC.cost_and_grad` | `MPC::rollout`, `MPC::costAndGrad` |
| Solver | `MPC.solve` | `MPC::solve` |
| Opponent prediction, simulation loop | `game.py` | `Game::predict`, `Game::tick` |

---

## 1. The model

Each ball is a point mass in the plane with state and input

$$
x = (p, v) \in \mathbb{R}^4, \qquad a \in \mathbb{R}^2,
$$

and two limits: $\|v\| \le v_{\max}$ and $\|a\| \le a_{\max}$. Both limits are
**disks** (Euclidean norms), not boxes, so a ball can't go faster by moving diagonally.

In discrete time with step $\Delta t$ (semi-implicit Euler):

$$
\begin{aligned}
w_k &= v_k + a_k\,\Delta t &&\text{(velocity before the limit)}\\
v_{k+1} &= \Pi_V(w_k) &&\text{(clip to } \|v\|\le v_{\max})\\
p_{k+1} &= p_k + v_{k+1}\,\Delta t
\end{aligned}
$$

$\Pi_V$ is the projection onto the disk of radius $v_{\max}$:

$$
\Pi_V(w) = \begin{cases} w & \|w\| \le v_{\max} \\ v_{\max}\, w/\|w\| & \text{otherwise.}\end{cases}
$$

The velocity limit is part of the model, not a constraint the optimizer has to
enforce. That's on purpose. It's a physical property of the ball (like drag that
caps top speed), and keeping it in the model means the MPC predicts exactly what
the simulator will do. It costs nothing in the gradient (§3), because $\Pi_V$ has
a simple Jacobian.

The arena is the square $[-L, L]^2$. The **simulator** has hard walls
(`clamp_to_arena`): the ball's centre stays inside $[-(L-r), L-r]$, and any velocity
pointing into a wall is zeroed. The **MPC** doesn't model hard walls, which would
be non-smooth. It uses a soft penalty instead (§2.3).

## 2. The optimal control problem

At each control tick a ball looks $N$ steps ahead (default $N = 15$,
$\Delta t = 0.1\,$s, so 1.5 s) and solves

$$
\min_{a_0,\dots,a_{N-1}} \; J(a) = \sum_{k=1}^{N} \Big[ \omega_k\, \ell(p_k, q_k) + B(p_k) \Big] + \rho \sum_{k=0}^{N-1} \|a_k\|^2
\quad \text{s.t.}\quad x_{k+1} = f(x_k, a_k),\;\; \|a_k\| \le a_{\max}.
$$

- $q_k$ is the predicted opponent position at step $k$ (§5).
- $\omega_k = 1$, except for $\omega_N$, the terminal weight (default 3). Without
  it the controller is short-sighted near the end of the horizon.
- $\rho$ is a small effort penalty. It keeps the plan smooth and the problem
  well-conditioned.

### 2.1 Pursuer (blue): minimize distance

$$
\ell_P(p, q) = \sqrt{\|p - q\|^2 + \delta^2}, \qquad
\nabla_p \ell_P = \frac{p - q}{\ell_P}.
$$

This is the distance, smoothed by a small $\delta$ so it's differentiable at
$p = q$. Plain distance is used rather than squared distance because its gradient
has unit length everywhere. The pursuer chases just as hard at 8 m as at 0.5 m,
and the line search doesn't need to rescale as the gap closes.

### 2.2 Evader (red): maximize distance, as a barrier

$$
\ell_E(p, q) = -\,\lambda_E \log\!\big(\|p - q\|^2 + \delta^2\big), \qquad
\nabla_p \ell_E = -\frac{2\lambda_E\,(p - q)}{\|p - q\|^2 + \delta^2}.
$$

The evader cost is the negative log of the distance, not just $-\|p-q\|$, for two
reasons:

1. **It's a barrier.** The repulsion grows like $1/d$ as the pursuer gets close, so
   a near-tag dominates every other term.
2. **It saturates.** When the pursuer is far away the gradient is weak, so the
   wall term wins and the evader drifts back to open space. With $-\|p-q\|$ the
   evader would always run to the far corner, which is the worst place to be
   trapped.

### 2.3 Soft walls

Let $s = L - r - m$, where $m$ is the *wall margin*. Per axis:

$$
B(p) = \beta \sum_{i\in\{x,y\}} \max\!\big(0,\; |p_i| - s\big)^2,
\qquad \frac{\partial B}{\partial p_i} = 2\beta\,\max(0, |p_i| - s)\,\operatorname{sign}(p_i).
$$

This is zero in the interior and grows quadratically inside the margin band (the
faint yellow band in the UI). It's $C^1$, which is enough for a gradient method.
Both balls have it: for the evader it means "don't get cornered", and for the
pursuer it just keeps the predictions consistent with the hard walls.

## 3. Single shooting and the adjoint gradient

**Single shooting** means the only decision variables are the controls
$U = (a_0, \dots, a_{N-1})$, which is $2N = 30$ numbers. The states are not
variables: they're computed by rolling the dynamics forward from the measured state
$x_0$. The dynamics constraint is then satisfied automatically, and the only
constraint left is $\|a_k\| \le a_{\max}$.

To compute $\nabla_U J$ we use **reverse-mode differentiation through the rollout**
(the adjoint method, which is backpropagation through time). The cost is
$O(N)$, the same as one rollout. Finite differences would cost $O(N^2)$.

Define the adjoints

$$
\lambda^p_{k} = \frac{\partial J}{\partial p_{k}}, \qquad
\lambda^v_{k} = \frac{\partial J}{\partial v_{k}}\Big|_{\text{through } w_k},
$$

where each is the total sensitivity through everything that happens after step
$k$. Then, going backward from $k = N-1$ to $0$, with $\lambda^p = \lambda^v = 0$
at the start:

$$
\begin{aligned}
\lambda^p &\leftarrow \lambda^p + \omega_{k+1}\nabla_p \ell(p_{k+1}, q_{k+1}) + \nabla B(p_{k+1}) && \text{stage cost at } k{+}1\\
g_v &= \lambda^v + \Delta t\,\lambda^p && \partial J/\partial v_{k+1}\text{, since } p_{k+1} = p_k + v_{k+1}\Delta t\\
g_w &= D\Pi_V(w_k)^{\!\top} g_v && \text{back through the velocity limit}\\
\frac{\partial J}{\partial a_k} &= \Delta t\, g_w + 2\rho\, a_k && w_k = v_k + a_k \Delta t\\
\lambda^v &\leftarrow g_w && w_k \text{ depends on } v_k \text{ with identity}
\end{aligned}
$$

$\lambda^p$ carries over unchanged between steps because
$\partial p_{k+1}/\partial p_k = I$.

The Jacobian of the disk projection is

$$
D\Pi_V(w) = \begin{cases} I & \|w\| \le v_{\max} \\[2pt]
\dfrac{v_{\max}}{\|w\|}\big(I - u u^\top\big),\; u = \tfrac{w}{\|w\|} & \text{otherwise.}\end{cases}
$$

It's symmetric. At top speed it removes the component of the gradient along the
velocity, because pushing harder in the direction you're already moving does
nothing. That's how the MPC "knows" that at top speed the only useful acceleration
is sideways, to turn.

This is `MPC.cost_and_grad` (Python) / `MPC::costAndGrad` (C++).
`tests/test_mpc.py` checks it against central finite differences from a state where
the speed limit and the wall penalty are both active. The relative error is about
$10^{-7}$.

## 4. The solver: projected gradient with backtracking

The feasible set is a product of $N$ disks, $\mathcal{A} = \{U : \|a_k\| \le a_{\max}\}$,
and projecting onto it is just `project_disk` applied to each $a_k$. That makes
**projected gradient descent** the natural method:

$$
U^{+} = \Pi_{\mathcal{A}}\big(U - \alpha \nabla J(U)\big).
$$

The step size $\alpha$ comes from the **Beck–Teboulle backtracking** rule. The
candidate is accepted if

$$
J(U^+) \le J(U) + \nabla J(U)^\top (U^+ - U) + \frac{1}{2\alpha}\|U^+ - U\|^2,
$$

and otherwise $\alpha$ is halved. After each accepted step $\alpha$ is multiplied by
1.5, so the step size tracks the local curvature. The last $\alpha$ is kept for the
next solve. The solver stops when the **gradient mapping**
$\|U^+ - U\| / \alpha$ (the constrained version of $\|\nabla J\|$) falls below
`tol`, or after `max_iters` iterations.

### Initial guess and warm start

The evader's problem is **non-convex**: dodging left and dodging right are two
separate local minima, and gradient descent finds the one nearest its starting
point. A few candidate starting points are therefore scored by cost alone (one
rollout each, which is cheap), and the best one is used:

1. **Warm start:** the previous plan shifted by one step, $(a_1, \dots, a_{N-1}, a_{N-1})$.
   This is the standard MPC trick. Consecutive problems are almost the same, so
   last tick's answer is usually close to this tick's.
2. Zero acceleration.
3. Constant full acceleration $a_{\max}(\cos\theta_j, \sin\theta_j)$ in `n_seeds`
   evenly spaced directions.

This acts as a cheap global search. Without it the evader commits to one escape
direction and can't switch even when the other side opens up.

### Receding horizon

Only $a_0$ is applied. The simulator holds it for one control period
(`substeps` = 5 finer physics steps of $\Delta t/5$). Then both balls measure the
new state and solve again. Re-solving every tick is what turns an open-loop plan
into a **feedback** controller. It corrects for model error (the physics runs at a
finer step than the MPC model, and the hard walls aren't in the model) and, more
importantly, for the opponent not doing what was predicted.

## 5. Predicting the opponent

The cost depends on $q_{1..N}$, the opponent's future positions, which neither ball
knows. This is what makes the problem a **game** rather than plain optimal control.
The UI offers three prediction models (`Game._predict`):

| Mode | Forecast $q_k$ | Cost per tick |
|---|---|---|
| `constant_velocity` | $q_k = q_0 + k\Delta t\, v_q$, clipped to the arena | 2 solves |
| `last_plan` | The opponent's most recent MPC plan, shifted one step (as if the two controllers broadcast their plans) | 2 solves |
| `best_response` | Each ball runs **its own copy of the opponent's MPC**, using the opponent's cost and limits, against its own previous plan, then optimizes against the result | 4 solves |

`best_response` is one round of **iterated best response**. If you repeated it
until nothing changed you'd get a Nash equilibrium of the finite-horizon game, if
one exists. One round per tick is enough in practice, because the warm starts carry
the iteration forward across ticks.

**What to look for in the UI:** the dashed lines are each ball's forecast of the
other. With `constant_velocity` the forecast is a straight ray. The pursuer aims at
where the evader *would* be if it kept going straight, while the evader, which has
more acceleration, keeps turning. The two often settle into a **stable orbit** where
the pursuer never closes the gap. Over six seeded 60 s headless runs, it got 0–6
tags per run (mean 2.5), against 9–14 for `last_plan` and `best_response`. This is
a clear example of why the opponent
model matters as much as the optimizer. With `best_response` the pursuer's forecast
curves away from it, which is the evader's actual escape, and it cuts the corner.

**A quirk of one-round best response.** The forecast is the opponent's best
response to *your previous plan*. When the evader is cornered and switches its
escape direction from one tick to the next, its forecast of the pursuer can point
the "wrong" way for a tick, toward where the evader *was* going to run. This is the
classic oscillation of best-response dynamics in a non-convex game, not a bug. More
rounds per tick (or averaging successive forecasts, as in fictitious play) would
damp it.

## 6. Tuning notes

- **Who wins** depends mostly on $v_{\max}$ and $a_{\max}$. A pursuer with higher
  top speed eventually wins in a bounded arena. An evader with higher acceleration
  can out-turn it and stretch out the chase. The defaults (blue 3.0 m/s and 5 m/s²,
  red 2.7 m/s and 7 m/s²) give chases of a few seconds.
- **Horizon $N\Delta t$:** too short and the evader can't see that it's about to be
  cornered. Too long and predictions far ahead are unreliable, and solves get slower.
- **Wall weight and margin:** if they're too small the evader hugs the walls and
  gets pinned. If they're too large the arena effectively shrinks.
- **Solve time** is a few ms per tick in pure Python (about 4 ms for two solves,
  about 7 ms for `best_response`), well inside the 100 ms control period. The
  solver usually runs all `max_iters` iterations rather than reaching `tol`. That's
  fine for MPC, where a good-enough answer on time beats an exact one late, and the
  warm start carries the work forward to the next tick.

## 7. Why not a QP or IPOPT?

The problem is small and smooth, and the constraints are easy to project onto. A
hand-written first-order method with an exact gradient is fast enough, has no
dependencies, and shows every step of the algorithm. Production MPCs usually use
**SQP** or **interior-point** solvers (acados, IPOPT, OSQP on a linearized QP),
often with **multiple shooting** for better conditioning over long horizons. The
cost, model and constraints written here would carry over directly to any of them.
