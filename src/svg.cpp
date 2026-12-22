#include "spectral/svg.hpp"

#include <algorithm>
#include <cmath>
#include <ostream>

namespace spectral {

void write_svg(std::ostream& out, const Graph& g, const Layout& layout, const std::vector<int>& side) {
    constexpr double kSize = 1000.0, kMargin = 20.0;
    std::vector<double> px = layout.x, py = layout.y;
    if (!layout.z.empty()) {
        for (int i = 0; i < g.n; ++i) {
            px[i] = (layout.x[i] - layout.z[i]) * std::sqrt(0.5);
            py[i] = (2 * layout.y[i] - layout.x[i] - layout.z[i]) / std::sqrt(6.0);
        }
    }

    double low_x = 0, low_y = 0, scale = 0;
    if (g.n > 0) {
        const auto [min_x, max_x] = std::minmax_element(px.begin(), px.end());
        const auto [min_y, max_y] = std::minmax_element(py.begin(), py.end());
        const double span = std::max(*max_x - *min_x, *max_y - *min_y);
        low_x = *min_x;
        low_y = *min_y;
        scale = span > 0 ? (kSize - 2 * kMargin) / span : 0;
    }
    for (int i = 0; i < g.n; ++i) {
        px[i] = kMargin + (px[i] - low_x) * scale;
        py[i] = kSize - kMargin - (py[i] - low_y) * scale;  // SVG's y axis points down
    }

    const double radius = std::max(0.5, std::min(5.0, 120.0 / std::sqrt(g.n + 1.0)));
    out << "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1000 1000\">\n"
           "<rect width=\"1000\" height=\"1000\" fill=\"white\"/>\n"
           "<g stroke-width=\"" << radius / 4 << "\">\n";
    for (int u = 0; u < g.n; ++u)
        for (int k = g.row_ptr[u]; k < g.row_ptr[u + 1]; ++k) {
            const int v = g.col[k];
            if (v < u) continue;
            const bool cut = !side.empty() && side[u] != side[v];
            out << "<line x1=\"" << px[u] << "\" y1=\"" << py[u] << "\" x2=\"" << px[v] << "\" y2=\"" << py[v]
                << "\" stroke=\"" << (cut ? "#ff7f0e" : "#1f77b4") << "\"/>\n";
        }
    out << "</g>\n<g>\n";
    for (int i = 0; i < g.n; ++i)
        out << "<circle cx=\"" << px[i] << "\" cy=\"" << py[i] << "\" r=\"" << radius << "\" fill=\""
            << (!side.empty() && side[i] ? "#2ca02c" : "#d62728") << "\"/>\n";
    out << "</g>\n</svg>\n";
}

}  // namespace spectral
