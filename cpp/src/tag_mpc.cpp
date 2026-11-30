#include "tag_mpc.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tag {

namespace {
constexpr double kPi = 3.14159265358979323846;

std::vector<Vec2> positions(const std::vector<State>& xs) {
    std::vector<Vec2> out;
    out.reserve(xs.size());
    for (const auto& s : xs) out.push_back(s.p);
    return out;
}

// Drop the step just executed and pad to length n by repeating the last point.
template <class T>
std::vector<T> shifted(const std::vector<T>& v, size_t n) {
    std::vector<T> out;
    if (v.empty()) return out;
    out.assign(v.begin() + 1, v.end());
    out.push_back(v.back());
    out.resize(n, out.back());
    return out;
}
}  // namespace

// ================================================================ dynamics
Vec2 projectDisk(Vec2 w, double r) {
    const double n2 = dot(w, w);
    if (n2 <= r * r) return w;
    return (r / std::sqrt(n2)) * w;
}

Vec2 diskProjectionVJP(Vec2 w, double r, Vec2 g) {
    const double n2 = dot(w, w);
    if (n2 <= r * r) return g;  // identity inside the disk
    const double n = std::sqrt(n2);
    const Vec2 u = (1.0 / n) * w;
    // (r/|w|) (I - u u^T) g
    return (r / n) * (g - dot(u, g) * u);
}

State step(const State& x, Vec2 a, double dt, double vMax) {
    State y;
    y.v = projectDisk(x.v + dt * a, vMax);  // semi-implicit Euler with |v| <= vMax
    y.p = x.p + dt * y.v;
    return y;
}

State clampToArena(State x, double half, double radius) {
    const double lim = half - radius;
    if (x.p.x > lim) { x.p.x = lim; x.v.x = std::min(x.v.x, 0.0); }
    if (x.p.x < -lim) { x.p.x = -lim; x.v.x = std::max(x.v.x, 0.0); }
    if (x.p.y > lim) { x.p.y = lim; x.v.y = std::min(x.v.y, 0.0); }
    if (x.p.y < -lim) { x.p.y = -lim; x.v.y = std::max(x.v.y, 0.0); }
    return x;
}

// ===================================================================== MPC
MPC::MPC(Role role, AgentParams params, MPCConfig cfg, double arenaHalf)
    : role_(role), params_(params), cfg_(cfg), arenaHalf_(arenaHalf) {
    reset();
}

void MPC::reset() {
    U_.assign(cfg_.horizon, Vec2{});
    alpha_ = 1.0;
    hasLast_ = false;
}

MPC::Stage MPC::stage(Vec2 p, Vec2 q, double w) const {
    const Vec2 d = p - q;
    const double d2 = dot(d, d) + cfg_.smoothing * cfg_.smoothing;
    Stage s{};
    if (role_ == Role::Pursuer) {
        const double dist = std::sqrt(d2);  // smoothed distance: unit-norm gradient
        s.c = w * dist;
        s.g = (w / dist) * d;
    } else {
        const double we = w * cfg_.evaderWeight;  // -log(dist^2): repulsive barrier
        s.c = -we * std::log(d2);
        s.g = (-2.0 * we / d2) * d;
    }
    // Soft walls: beta * max(0, |p_i| - lim)^2 per axis.
    const double lim = arenaHalf_ - params_.radius - cfg_.wallMargin;
    const double beta = cfg_.wallWeight;
    const double e[2] = {std::abs(p.x) - lim, std::abs(p.y) - lim};
    if (e[0] > 0) { s.c += beta * e[0] * e[0]; s.g.x += 2 * beta * e[0] * (p.x > 0 ? 1 : -1); }
    if (e[1] > 0) { s.c += beta * e[1] * e[1]; s.g.y += 2 * beta * e[1] * (p.y > 0 ? 1 : -1); }
    return s;
}

std::vector<State> MPC::rollout(const State& x0, const std::vector<Vec2>& U,
                                std::vector<Vec2>* wOut) const {
    std::vector<State> xs;
    xs.reserve(U.size());
    if (wOut) wOut->clear();
    State x = x0;
    for (const Vec2& a : U) {
        const Vec2 w = x.v + cfg_.dt * a;  // pre-projection velocity
        x.v = projectDisk(w, params_.vMax);
        x.p = x.p + cfg_.dt * x.v;
        if (wOut) wOut->push_back(w);
        xs.push_back(x);
    }
    return xs;
}

double MPC::cost(const State& x0, const std::vector<Vec2>& U, const std::vector<Vec2>& Q) const {
    const auto xs = rollout(x0, U);
    double J = 0;
    for (int k = 0; k < cfg_.horizon; ++k)
        J += stage(xs[k].p, Q[k], weight(k + 1)).c + cfg_.effortWeight * dot(U[k], U[k]);
    return J;
}

double MPC::costAndGrad(const State& x0, const std::vector<Vec2>& U, const std::vector<Vec2>& Q,
                        std::vector<Vec2>& G) const {
    const int N = cfg_.horizon;
    const double dt = cfg_.dt, rho = cfg_.effortWeight;
    std::vector<Vec2> W;
    const auto xs = rollout(x0, U, &W);

    double J = 0;
    std::vector<Vec2> dl(N);  // dl_k / dp_k
    for (int k = 0; k < N; ++k) {
        const Stage s = stage(xs[k].p, Q[k], weight(k + 1));
        J += s.c + rho * dot(U[k], U[k]);
        dl[k] = s.g;
    }

    // Adjoint sweep: lamP = dJ/dp_{k+1}, lamV = dJ/dv_{k+1} via later steps.
    G.assign(N, Vec2{});
    Vec2 lamP{}, lamV{};
    for (int k = N - 1; k >= 0; --k) {
        lamP = lamP + dl[k];
        const Vec2 totalV = lamV + dt * lamP;                     // dJ/dv_{k+1}
        const Vec2 gw = diskProjectionVJP(W[k], params_.vMax, totalV);  // dJ/dw_k
        G[k] = dt * gw + (2.0 * rho) * U[k];                       // dJ/da_k
        lamV = gw;                                                 // dJ/dv_k
    }
    return J;
}

void MPC::project(std::vector<Vec2>& U) const {
    for (auto& a : U) a = projectDisk(a, params_.aMax);
}

const Solution& MPC::solve(const State& x0, const std::vector<Vec2>& Q) {
    const int N = cfg_.horizon;
    if (static_cast<int>(Q.size()) != N) throw std::invalid_argument("bad prediction length");

    // Initial guess: best of {warm start, zero, constant max-accel in nSeeds dirs}.
    std::vector<std::vector<Vec2>> seeds;
    seeds.push_back(shifted(U_, N));
    seeds.emplace_back(N, Vec2{});
    for (int j = 0; j < cfg_.nSeeds; ++j) {
        const double th = 2 * kPi * j / cfg_.nSeeds;
        seeds.emplace_back(N, Vec2{params_.aMax * std::cos(th), params_.aMax * std::sin(th)});
    }
    std::vector<Vec2> U = seeds[0];
    double best = std::numeric_limits<double>::infinity();
    for (const auto& s : seeds) {
        const double c = cost(x0, s, Q);
        if (c < best) { best = c; U = s; }
    }

    std::vector<Vec2> G, Un(N);
    double J = costAndGrad(x0, U, Q, G);
    double alpha = alpha_;
    int it = 0;
    for (it = 1; it <= cfg_.maxIters; ++it) {
        double d2 = 0;
        // Beck-Teboulle backtracking:
        //   accept U+ = Pi(U - alpha G) if J(U+) <= J + <G, U+-U> + |U+-U|^2/(2 alpha)
        for (int bt = 0; bt < 30; ++bt) {
            double lin = 0;
            d2 = 0;
            for (int k = 0; k < N; ++k) {
                Un[k] = projectDisk(U[k] - alpha * G[k], params_.aMax);
                const Vec2 e = Un[k] - U[k];
                lin += dot(G[k], e);
                d2 += dot(e, e);
            }
            if (cost(x0, Un, Q) <= J + lin + d2 / (2 * alpha) + 1e-12) break;
            alpha *= 0.5;
        }
        const double gradMapNorm = std::sqrt(d2) / alpha;
        U = Un;
        J = costAndGrad(x0, U, Q, G);
        if (gradMapNorm < cfg_.tol) break;
        alpha *= 1.5;
    }
    alpha_ = std::clamp(alpha, 1e-4, 1e3);
    U_ = U;
    last_ = Solution{U, rollout(x0, U), J, std::min(it, cfg_.maxIters)};
    hasLast_ = true;
    return last_;
}

// ==================================================================== Game
Game::Game(GameConfig cfg)
    : cfg_(cfg),
      blueMPC_(Role::Pursuer, cfg.blue, cfg.mpc, cfg.arenaHalf),
      redMPC_(Role::Evader, cfg.red, cfg.mpc, cfg.arenaHalf),
      blueModelOfRed_(Role::Evader, cfg.red, cfg.mpc, cfg.arenaHalf),
      redModelOfBlue_(Role::Pursuer, cfg.blue, cfg.mpc, cfg.arenaHalf) {
    reset({-3, -3}, {3, 3});
}

void Game::reset(Vec2 bluePos, Vec2 redPos) {
    blue_ = {bluePos, {}};
    red_ = {redPos, {}};
    t_ = 0;
    for (MPC* m : {&blueMPC_, &redMPC_, &blueModelOfRed_, &redModelOfBlue_}) m->reset();
}

double Game::distance() const {
    const Vec2 d = blue_.p - red_.p;
    return std::sqrt(dot(d, d));
}

std::vector<Vec2> Game::constantVelocity(const State& x0, int n, double dt, double radius) const {
    std::vector<Vec2> out;
    State x = x0;
    for (int k = 0; k < n; ++k) {
        x.p = x.p + dt * x.v;
        x = clampToArena(x, cfg_.arenaHalf, radius);
        out.push_back(x.p);
    }
    return out;
}

std::vector<Vec2> Game::predict(bool forBlue) {
    MPC& mine = forBlue ? blueMPC_ : redMPC_;
    MPC& oppModel = forBlue ? blueModelOfRed_ : redModelOfBlue_;
    const MPC& oppReal = forBlue ? redMPC_ : blueMPC_;
    const State& me = forBlue ? blue_ : red_;
    const State& opp = forBlue ? red_ : blue_;
    const AgentParams& oppParams = forBlue ? cfg_.red : cfg_.blue;
    const int N = mine.config().horizon;
    const double dt = mine.config().dt;

    switch (cfg_.prediction) {
        case Prediction::LastPlan:
            if (oppReal.last()) return shifted(positions(oppReal.last()->states), N);
            break;
        case Prediction::BestResponse: {
            // Simulate the opponent's MPC against my own previous plan.
            const std::vector<Vec2> myGuess = mine.last()
                                                  ? shifted(positions(mine.last()->states), N)
                                                  : constantVelocity(me, N, dt, 0.0);
            return positions(oppModel.solve(opp, myGuess).states);
        }
        case Prediction::ConstantVelocity:
            break;
    }
    return constantVelocity(opp, N, dt, oppParams.radius);
}

bool Game::tick() {
    // Predict first (both from the same time instant), then solve both MPCs.
    const auto blueSees = predict(true);
    const auto redSees = predict(false);
    const Vec2 aBlue = blueMPC_.solve(blue_, blueSees).controls.front();
    const Vec2 aRed = redMPC_.solve(red_, redSees).controls.front();

    // Zero-order hold over finer physics steps; walls are hard in the simulator.
    const int sub = std::max(1, cfg_.substeps);
    const double h = cfg_.mpc.dt / sub;
    for (int i = 0; i < sub; ++i) {
        blue_ = clampToArena(step(blue_, aBlue, h, cfg_.blue.vMax), cfg_.arenaHalf, cfg_.blue.radius);
        red_ = clampToArena(step(red_, aRed, h, cfg_.red.vMax), cfg_.arenaHalf, cfg_.red.radius);
        t_ += h;
        if (distance() <= cfg_.blue.radius + cfg_.red.radius) return true;
    }
    return false;
}

}  // namespace tag
