// Reference C++17 implementation of the pursuit-evasion MPC.
//
// It mirrors backend/tag_mpc/{dynamics,mpc,game}.py line for line so the two can be
// read side by side. No dependencies beyond the standard library: the problem is
// small (2*N decision variables) and the solver is a hand-written projected gradient
// method with an exact adjoint gradient, so there is no need for Eigen or a QP/NLP
// library. See docs/MPC_EXPLAINED.md for the math.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace tag {

struct Vec2 {
    double x = 0, y = 0;
};
inline Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator*(double s, Vec2 a) { return {s * a.x, s * a.y}; }
inline double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }

struct State {
    Vec2 p, v;
};

// ---------------------------------------------------------------- dynamics
Vec2 projectDisk(Vec2 w, double r);
// D Pi(w)^T g  for the disk projection (Jacobian is symmetric).
Vec2 diskProjectionVJP(Vec2 w, double r, Vec2 g);
State step(const State& x, Vec2 a, double dt, double vMax);
State clampToArena(State x, double half, double radius);

// --------------------------------------------------------------------- MPC
enum class Role { Pursuer, Evader };

struct AgentParams {
    double vMax = 3.0;
    double aMax = 5.0;
    double radius = 0.3;
};

struct MPCConfig {
    int horizon = 15;
    double dt = 0.1;
    int maxIters = 25;
    double tol = 1e-3;
    double effortWeight = 0.002;
    double wallWeight = 40.0;
    double wallMargin = 0.5;
    double terminalWeight = 3.0;
    double evaderWeight = 1.0;
    int nSeeds = 8;
    double smoothing = 0.05;
};

struct Solution {
    std::vector<Vec2> controls;  // a_0 .. a_{N-1}
    std::vector<State> states;   // x_1 .. x_N
    double cost = 0;
    int iters = 0;
};

class MPC {
public:
    MPC(Role role, AgentParams params, MPCConfig cfg, double arenaHalf);

    void reset();
    // Solve from x0 given the opponent's predicted positions q_1..q_N.
    const Solution& solve(const State& x0, const std::vector<Vec2>& Q);

    double cost(const State& x0, const std::vector<Vec2>& U, const std::vector<Vec2>& Q) const;
    double costAndGrad(const State& x0, const std::vector<Vec2>& U, const std::vector<Vec2>& Q,
                       std::vector<Vec2>& G) const;

    const Solution* last() const { return hasLast_ ? &last_ : nullptr; }
    const MPCConfig& config() const { return cfg_; }
    Role role() const { return role_; }

private:
    struct Stage {
        double c;
        Vec2 g;
    };
    Stage stage(Vec2 p, Vec2 q, double weight) const;
    double weight(int k) const { return k == cfg_.horizon ? cfg_.terminalWeight : 1.0; }
    std::vector<State> rollout(const State& x0, const std::vector<Vec2>& U,
                               std::vector<Vec2>* wOut = nullptr) const;
    void project(std::vector<Vec2>& U) const;

    Role role_;
    AgentParams params_;
    MPCConfig cfg_;
    double arenaHalf_;
    std::vector<Vec2> U_;
    double alpha_ = 1.0;
    Solution last_;
    bool hasLast_ = false;
};

// -------------------------------------------------------------------- game
enum class Prediction { ConstantVelocity, LastPlan, BestResponse };

struct GameConfig {
    double arenaHalf = 5.0;
    AgentParams blue{3.0, 5.0, 0.3};
    AgentParams red{2.7, 7.0, 0.3};
    MPCConfig mpc;
    Prediction prediction = Prediction::BestResponse;
    int substeps = 5;
};

class Game {
public:
    explicit Game(GameConfig cfg);
    void reset(Vec2 bluePos, Vec2 redPos);
    // One control period. Returns true if blue touched red.
    bool tick();
    double distance() const;
    const State& blue() const { return blue_; }
    const State& red() const { return red_; }
    double time() const { return t_; }

private:
    std::vector<Vec2> predict(bool forBlue);
    std::vector<Vec2> constantVelocity(const State& x, int n, double dt, double radius) const;

    GameConfig cfg_;
    MPC blueMPC_, redMPC_, blueModelOfRed_, redModelOfBlue_;
    State blue_, red_;
    double t_ = 0;
};

}  // namespace tag
