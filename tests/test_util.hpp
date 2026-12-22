// Minimal test harness, to keep the project free of third-party dependencies.
#pragma once

#include <cmath>
#include <iostream>
#include <utility>
#include <vector>

#include "spectral/graph.hpp"

inline int g_failures = 0;

#define CHECK(condition)                                                              \
    do {                                                                              \
        if (!(condition)) {                                                           \
            std::cerr << __FILE__ << ':' << __LINE__ << ": failed: " #condition "\n"; \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                                          \
    do {                                                                                               \
        const double a_ = (a), b_ = (b);                                                               \
        if (!(std::fabs(a_ - b_) <= (eps))) {                                                          \
            std::cerr << __FILE__ << ':' << __LINE__ << ": " #a " = " << a_ << ", expected " << b_     \
                      << "\n";                                                                         \
            ++g_failures;                                                                              \
        }                                                                                              \
    } while (0)

#define CHECK_THROWS(expression)                                                       \
    do {                                                                               \
        bool threw_ = false;                                                           \
        try {                                                                          \
            (void)(expression);                                                        \
        } catch (const std::exception&) {                                              \
            threw_ = true;                                                             \
        }                                                                              \
        if (!threw_) {                                                                 \
            std::cerr << __FILE__ << ':' << __LINE__ << ": no throw: " #expression "\n"; \
            ++g_failures;                                                              \
        }                                                                              \
    } while (0)

inline spectral::Graph path_graph(int n) {
    std::vector<spectral::Edge> e;
    for (int i = 0; i + 1 < n; ++i) e.emplace_back(i, i + 1);
    return spectral::build_graph(n, e);
}

inline spectral::Graph cycle_graph(int n) {
    std::vector<spectral::Edge> e;
    for (int i = 0; i < n; ++i) e.emplace_back(i, (i + 1) % n);
    return spectral::build_graph(n, e);
}

inline spectral::Graph grid_graph(int w, int h) {
    std::vector<spectral::Edge> e;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            if (x + 1 < w) e.emplace_back(y * w + x, y * w + x + 1);
            if (y + 1 < h) e.emplace_back(y * w + x, (y + 1) * w + x);
        }
    return spectral::build_graph(w * h, e);
}
