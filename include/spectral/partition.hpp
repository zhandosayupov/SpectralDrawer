// Spectral bisection by a sweep cut.
#pragma once

#include <vector>

#include "spectral/graph.hpp"

namespace spectral {

struct Bisection {
    std::vector<int> side;     // 0 or 1 per vertex
    std::size_t cut_edges = 0;
    double conductance = 0.0;  // of the largest component: cut / min(volume of either side)
};

// In every connected component, orders the vertices by `values` and takes the prefix with the
// smallest conductance as side 1. Pass the Fiedler vector (Layout::x) as `values`.
// Throws std::invalid_argument if values.size() != g.n.
Bisection sweep_cut(const Graph& g, const std::vector<double>& values);

}  // namespace spectral
