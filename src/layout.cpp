#include "spectral/layout.hpp"

#include <algorithm>
#include <cmath>

namespace spectral {
namespace {

struct Component {
    std::vector<double> axis[2];
    std::vector<double> eigenvalues;
    bool converged = true;
    int matvecs = 0;
};

void normalize(std::vector<double>& u) {
    double sum = 0.0;
    std::size_t peak = 0;
    for (std::size_t i = 0; i < u.size(); ++i) {
        sum += u[i] * u[i];
        if (std::fabs(u[i]) > std::fabs(u[peak])) peak = i;
    }
    // Eigenvectors are defined up to sign; make the largest entry positive.
    const double factor = std::copysign(1.0 / std::sqrt(sum), u[peak]);
    for (double& v : u) v *= factor;
}

// Turns the smallest Laplacian eigenpairs into the largest ones of a shifted operator:
//   normalized:    M = I + D^-1/2 A D^-1/2,  lambda = 2 - mu,      trivial vector ~ D^1/2 1
//   unnormalized:  M = c I - L, c = 2 dmax,  lambda = c - mu,      trivial vector ~ 1
Component draw_component(const Graph& g, const LayoutOptions& options) {
    const int n = g.n;
    Component out;
    out.axis[0].assign(n, 0.0);
    out.axis[1].assign(n, 0.0);
    if (n < 2) return out;

    const bool normalized = options.laplacian == Laplacian::normalized;
    int max_degree = 0;
    for (int i = 0; i < n; ++i) max_degree = std::max(max_degree, g.degree(i));
    const double shift = normalized ? 2.0 : 2.0 * max_degree;

    std::vector<double> root_degree(n);
    for (int i = 0; i < n; ++i) root_degree[i] = std::sqrt(static_cast<double>(g.degree(i)));

    Csr m;
    m.n = n;
    m.row_ptr.reserve(n + 1);
    m.col.reserve(g.col.size() + n);
    m.val.reserve(g.col.size() + n);
    for (int i = 0; i < n; ++i) {
        bool diagonal_done = false;
        auto add_diagonal = [&] {
            m.col.push_back(i);
            m.val.push_back(normalized ? 1.0 : shift - g.degree(i));
            diagonal_done = true;
        };
        for (int k = g.row_ptr[i]; k < g.row_ptr[i + 1]; ++k) {
            const int j = g.col[k];
            if (!diagonal_done && j > i) add_diagonal();
            m.col.push_back(j);
            m.val.push_back(normalized ? 1.0 / (root_degree[i] * root_degree[j]) : 1.0);
        }
        if (!diagonal_done) add_diagonal();
        m.row_ptr.push_back(static_cast<int>(m.col.size()));
    }

    std::vector<double> trivial = normalized ? root_degree : std::vector<double>(n, 1.0);
    normalize(trivial);

    const int count = std::min(2, n - 1);
    EigenPairs pairs = largest_eigenpairs(m, shift, count, {trivial}, options.solver);
    out.converged = pairs.converged;
    out.matvecs = pairs.matvecs;
    for (int d = 0; d < count; ++d) {
        out.eigenvalues.push_back(shift - pairs.values[d]);
        out.axis[d] = std::move(pairs.vectors[d]);
        if (normalized)
            for (int i = 0; i < n; ++i) out.axis[d][i] /= root_degree[i];
        normalize(out.axis[d]);
    }
    return out;
}

}  // namespace

Layout spectral_layout(const Graph& g, const LayoutOptions& options) {
    Layout layout;
    layout.x.assign(g.n, 0.0);
    layout.y.assign(g.n, 0.0);

    const auto components = connected_components(g);
    layout.components = static_cast<int>(components.size());
    const bool single = components.size() == 1;

    // Shelf packing: rows about as wide as the square root of the total area.
    const double row_width = 1.2 * std::sqrt(2.0 * g.n);
    double left = 0.0, top = 0.0, row_height = 0.0;

    for (std::size_t c = 0; c < components.size(); ++c) {
        const auto& vertices = components[c];
        Component part = draw_component(single ? g : component_subgraph(g, vertices), options);
        layout.converged = layout.converged && part.converged;
        layout.matvecs += part.matvecs;
        if (c == 0) layout.eigenvalues = part.eigenvalues;

        if (single) {
            layout.x = std::move(part.axis[0]);
            layout.y = std::move(part.axis[1]);
            break;
        }

        const double side = std::sqrt(static_cast<double>(vertices.size()));
        if (left > 0.0 && left + side > row_width) {
            left = 0.0;
            top += row_height + 1.0;
            row_height = 0.0;
        }
        double low[2], span = 0.0;
        for (int d = 0; d < 2; ++d) {
            const auto [mn, mx] = std::minmax_element(part.axis[d].begin(), part.axis[d].end());
            low[d] = *mn;
            span = std::max(span, *mx - *mn);
        }
        const double factor = span > 0.0 ? side / span : 0.0;
        for (std::size_t i = 0; i < vertices.size(); ++i) {
            layout.x[vertices[i]] = left + (part.axis[0][i] - low[0]) * factor;
            layout.y[vertices[i]] = top + (part.axis[1][i] - low[1]) * factor;
        }
        left += side + 1.0;
        row_height = std::max(row_height, side);
    }
    return layout;
}

}  // namespace spectral
