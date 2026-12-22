#include <iomanip>
#include <iostream>
#include <memory>

#include "haste/tracking/haste_difference_star_tracker.hpp"

int main() {
    float seed_x, seed_y;
    if (!(std::cin >> seed_x >> seed_y)) {
        return 1;
    }
    auto tracker = std::make_unique<haste::HasteDifferenceStarTracker>(0.0f, seed_x, seed_y, 0.0f);
    std::cout << "time_s,x_px,y_px\n" << std::setprecision(10);
    float time, x, y;
    while (std::cin >> time >> x >> y) {
        if (tracker->pushEvent(time, x, y) == haste::HypothesisPatchTracker::kStateEvent) {
            std::cout << tracker->t() << ',' << tracker->x() << ',' << tracker->y() << '\n';
        }
    }
}
