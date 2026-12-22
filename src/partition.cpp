#include "spectral/partition.hpp"

#include <algorithm>
#include <stdexcept>

namespace spectral {

Bisection sweep_cut(const Graph& g, const std::vector<double>& values) {
    if (values.size() != static_cast<std::size_t>(g.n))
        throw std::invalid_argument("need one value per vertex");

    Bisection result;
    result.side.assign(g.n, 0);
    std::vector<char> inside(g.n, 0);
    bool largest = true;
    for (auto& order : connected_components(g)) {
        if (order.size() < 2) continue;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return values[a] < values[b]; });

        long long total = 0;
        for (int v : order) total += g.degree(v);

        long long volume = 0, cut = 0, best_cut = 0;
        double best = 0.0;
        std::size_t best_size = 0;
        for (std::size_t i = 0; i + 1 < order.size(); ++i) {
            const int v = order[i];
            inside[v] = 1;
            volume += g.degree(v);
            for (int k = g.row_ptr[v]; k < g.row_ptr[v + 1]; ++k) cut += inside[g.col[k]] ? -1 : 1;
            const double conductance = static_cast<double>(cut) / std::min(volume, total - volume);
            if (best_size == 0 || conductance < best) {
                best = conductance;
                best_cut = cut;
                best_size = i + 1;
            }
        }
        for (std::size_t i = 0; i < best_size; ++i) result.side[order[i]] = 1;
        result.cut_edges += static_cast<std::size_t>(best_cut);
        if (largest) result.conductance = best;
        largest = false;
    }
    return result;
}

}  // namespace spectral
