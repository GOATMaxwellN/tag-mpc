// Headless demo: run one round of tag and print a CSV trajectory to stdout.
//   ./tag_demo > run.csv
#include <cstdio>

#include "tag_mpc.hpp"

int main() {
    tag::GameConfig cfg;
    cfg.prediction = tag::Prediction::BestResponse;
    tag::Game game(cfg);
    game.reset({-3.5, -3.5}, {3.0, 2.0});

    std::printf("t,blue_x,blue_y,red_x,red_y,distance\n");
    const int maxTicks = 600;  // 60 s at dt = 0.1
    for (int i = 0; i < maxTicks; ++i) {
        const bool caught = game.tick();
        const auto& b = game.blue();
        const auto& r = game.red();
        std::printf("%.2f,%.4f,%.4f,%.4f,%.4f,%.4f\n", game.time(), b.p.x, b.p.y, r.p.x, r.p.y,
                    game.distance());
        if (caught) {
            std::fprintf(stderr, "blue caught red after %.2f s\n", game.time());
            return 0;
        }
    }
    std::fprintf(stderr, "red survived %d ticks\n", maxTicks);
    return 0;
}
