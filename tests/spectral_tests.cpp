#include <algorithm>
#include <random>
#include <sstream>

#include "spectral/layout.hpp"
#include "test_util.hpp"

using namespace spectral;

namespace {

const double kPi = std::acos(-1.0);

Graph parse(const std::string& text) {
    std::istringstream in(text);
    return read_graph(in);
}

void test_build_graph() {
    const Graph g = build_graph(4, {{0, 1}, {1, 0}, {0, 1}, {2, 2}, {3, 1}});
    CHECK(g.edge_count() == 2);
    CHECK(g.degree(0) == 1 && g.degree(1) == 2 && g.degree(2) == 0 && g.degree(3) == 1);
    CHECK((g.col == std::vector<int>{1, 0, 3, 1}));
    CHECK_THROWS(build_graph(2, {{0, 2}}));
    CHECK_THROWS(build_graph(2, {{-1, 0}}));
}

void test_read_graph() {
    const Graph g = parse("# comment\n% other\n\n0 1 0.5\r\n  1\t2  \n");
    CHECK(g.n == 3 && g.edge_count() == 2);
    CHECK(parse("").n == 0);
    // A bad line must be reported, not silently truncate the graph.
    CHECK_THROWS(parse("0 1\nx y\n2 3\n"));
    CHECK_THROWS(parse("0\n"));
    CHECK_THROWS(parse("0 -1\n"));
    CHECK_THROWS(parse("0 1.5\n"));
    CHECK_THROWS(parse("0 99999999999\n"));
    CHECK_THROWS(read_graph_file("/nonexistent/graph.txt"));
}

void test_components() {
    const Graph g = build_graph(6, {{4, 5}, {0, 2}, {2, 3}});
    const auto c = connected_components(g);
    CHECK(c.size() == 3);
    CHECK((c[0] == std::vector<int>{0, 2, 3}));
    CHECK((c[1] == std::vector<int>{4, 5}));
    const Graph sub = component_subgraph(g, c[0]);
    CHECK(sub.n == 3 && sub.edge_count() == 2 && sub.degree(1) == 2);
}

void test_jacobi() {
    const int n = 12;
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> d(-1, 1);
    std::vector<double> a(n * n), values, v;
    for (int i = 0; i < n; ++i)
        for (int j = i; j < n; ++j) a[i + j * n] = a[j + i * n] = d(rng);
    symmetric_eigen(n, a, values, v);
    CHECK(std::is_sorted(values.rbegin(), values.rend()));
    for (int c = 0; c < n; ++c) {
        for (int r = 0; r < n; ++r) {
            double av = 0;
            for (int k = 0; k < n; ++k) av += a[r + k * n] * v[k + c * n];
            CHECK_NEAR(av, values[c] * v[r + c * n], 1e-12);
        }
        for (int c2 = 0; c2 <= c; ++c2) {
            double dot = 0;
            for (int k = 0; k < n; ++k) dot += v[k + c * n] * v[k + c2 * n];
            CHECK_NEAR(dot, c == c2 ? 1.0 : 0.0, 1e-12);
        }
    }
}

// Sizes above the OpenMP threshold, so the parallel paths are exercised.
void test_cpu_backend() {
    const int n = 25003, cols = 6;
    Csr a;
    a.n = n;
    for (int i = 0; i < n; ++i) {
        a.col.push_back(i);
        a.val.push_back(2.0);
        if (i + 1 < n) {
            a.col.push_back(i + 1);
            a.val.push_back(-1.0);
        }
        a.row_ptr.push_back(static_cast<int>(a.col.size()));
    }
    auto b = make_cpu_backend(a, cols);
    std::mt19937 rng(5);
    std::uniform_real_distribution<double> d(-1, 1);
    std::vector<std::vector<double>> v(cols, std::vector<double>(n));
    for (int c = 0; c < cols; ++c) {
        for (double& x : v[c]) x = d(rng);
        b->set_column(c, v[c].data());
    }
    std::vector<double> out(n);

    b->apply(0, 5);
    b->get_column(5, out.data());
    for (int i = 0; i < n; ++i) CHECK_NEAR(out[i], 2 * v[0][i] - (i + 1 < n ? v[0][i + 1] : 0.0), 1e-12);
    b->set_column(5, v[5].data());

    const double q[6] = {1, 2, 3, -1, 0.5, 0};  // 3-by-2
    b->rotate(1, 3, 2, q);
    for (int c = 0; c < 2; ++c) {
        b->get_column(1 + c, out.data());
        for (int i = 0; i < n; ++i)
            CHECK_NEAR(out[i], q[3 * c] * v[1][i] + q[3 * c + 1] * v[2][i] + q[3 * c + 2] * v[3][i], 1e-12);
    }

    std::vector<double> w(n), coeffs(3);
    b->get_column(4, w.data());
    std::vector<std::vector<double>> basis(3, std::vector<double>(n));
    for (int c = 0; c < 3; ++c) b->get_column(c, basis[c].data());
    b->project_out(3, 4, coeffs.data());
    b->get_column(4, out.data());
    for (int c = 0; c < 3; ++c) {
        double dot = 0;
        for (int i = 0; i < n; ++i) dot += basis[c][i] * w[i];
        CHECK_NEAR(coeffs[c], dot, 1e-9);
    }
    for (int i = 0; i < n; ++i)
        CHECK_NEAR(out[i], w[i] - coeffs[0] * basis[0][i] - coeffs[1] * basis[1][i] - coeffs[2] * basis[2][i], 1e-9);

    b->scale(4, 2.0);
    b->copy_column(4, 0);
    double sum = 0;
    for (double x : out) sum += 4 * x * x;
    CHECK_NEAR(b->norm(0), std::sqrt(sum), 1e-9);
}

// ||L u - lambda M u|| with M = D (normalized) or I.
double residual(const Graph& g, const std::vector<double>& u, double lambda, Laplacian kind) {
    double sum = 0;
    for (int i = 0; i < g.n; ++i) {
        double lu = g.degree(i) * u[i];
        for (int k = g.row_ptr[i]; k < g.row_ptr[i + 1]; ++k) lu -= u[g.col[k]];
        const double r = lu - lambda * (kind == Laplacian::normalized ? g.degree(i) : 1) * u[i];
        sum += r * r;
    }
    return std::sqrt(sum);
}

void check_spectrum(const Graph& g, Laplacian kind, double lambda2, double lambda3) {
    LayoutOptions options;
    options.laplacian = kind;
    const Layout layout = spectral_layout(g, options);
    CHECK(layout.converged);
    CHECK(layout.eigenvalues.size() == 2);
    if (layout.eigenvalues.size() != 2) return;
    CHECK_NEAR(layout.eigenvalues[0], lambda2, 1e-6);
    CHECK_NEAR(layout.eigenvalues[1], lambda3, 1e-6);
    CHECK(residual(g, layout.x, layout.eigenvalues[0], kind) < 1e-5);
    CHECK(residual(g, layout.y, layout.eigenvalues[1], kind) < 1e-5);
}

void test_known_spectra() {
    const auto N = Laplacian::normalized, U = Laplacian::unnormalized;
    for (int n : {3, 10, 41, 500}) {
        check_spectrum(path_graph(n), N, 1 - std::cos(kPi / (n - 1)), 1 - std::cos(2 * kPi / (n - 1)));
        check_spectrum(path_graph(n), U, 2 - 2 * std::cos(kPi / n), 2 - 2 * std::cos(2 * kPi / n));
    }
    // Repeated eigenvalues: both copies must be found.
    for (int n : {8, 100, 1001}) {
        const double l = 1 - std::cos(2 * kPi / n);
        check_spectrum(cycle_graph(n), N, l, l);
    }
    const double g = 2 - 2 * std::cos(kPi / 30);
    check_spectrum(grid_graph(30, 30), U, g, g);

    std::vector<Edge> complete, star;
    for (int i = 0; i < 20; ++i)
        for (int j = i + 1; j < 20; ++j) complete.emplace_back(i, j);
    for (int i = 1; i < 20; ++i) star.emplace_back(0, i);
    check_spectrum(build_graph(20, complete), N, 20.0 / 19, 20.0 / 19);
    check_spectrum(build_graph(20, star), N, 1, 1);
}

void test_layout_shapes() {
    CHECK(spectral_layout(Graph{}).x.empty());
    const Layout one = spectral_layout(build_graph(1, {}));
    CHECK(one.x.size() == 1 && one.x[0] == 0 && one.y[0] == 0);
    const Layout two = spectral_layout(path_graph(2));
    CHECK(two.eigenvalues.size() == 1);
    CHECK_NEAR(two.eigenvalues[0], 2.0, 1e-9);
    CHECK(std::fabs(two.x[0] - two.x[1]) > 1);

    // A path is drawn in order along x.
    const Layout path = spectral_layout(path_graph(50));
    const bool increasing = path.x[0] < path.x[49];
    for (int i = 0; i + 1 < 50; ++i) CHECK((path.x[i] < path.x[i + 1]) == increasing);
}

void test_disconnected() {
    std::vector<Edge> edges;
    for (int i = 0; i < 9; ++i) edges.emplace_back(i, (i + 1) % 9);
    for (int i = 9; i < 14; ++i) edges.emplace_back(i, i + 1);
    const Graph g = build_graph(17, edges);  // cycle, path and two isolated vertices
    const Layout layout = spectral_layout(g);
    CHECK(layout.components == 4);
    CHECK(layout.converged);

    // Bounding boxes of different components do not overlap, and no two vertices coincide.
    const auto parts = connected_components(g);
    auto box = [&](const std::vector<int>& c) {
        std::vector<double> x, y;
        for (int v : c) {
            x.push_back(layout.x[v]);
            y.push_back(layout.y[v]);
        }
        return std::vector<double>{*std::min_element(x.begin(), x.end()), *std::max_element(x.begin(), x.end()),
                                   *std::min_element(y.begin(), y.end()), *std::max_element(y.begin(), y.end())};
    };
    for (std::size_t i = 0; i < parts.size(); ++i)
        for (std::size_t j = i + 1; j < parts.size(); ++j) {
            const auto a = box(parts[i]), b = box(parts[j]);
            CHECK(a[1] < b[0] || b[1] < a[0] || a[3] < b[2] || b[3] < a[2]);
        }
    for (int i = 0; i < g.n; ++i)
        for (int j = i + 1; j < g.n; ++j) CHECK(std::hypot(layout.x[i] - layout.x[j], layout.y[i] - layout.y[j]) > 1e-6);
}

void test_solver_options() {
    const Graph g = grid_graph(60, 50);
    const Layout a = spectral_layout(g), b = spectral_layout(g);
    CHECK(a.x == b.x && a.y == b.y);

    LayoutOptions limited;
    limited.solver.max_matvecs = 10;
    limited.solver.subspace = 5;
    CHECK(!spectral_layout(g, limited).converged);

    LayoutOptions tiny;
    tiny.solver.subspace = 1;
    CHECK_THROWS(spectral_layout(g, tiny));
    Csr one;
    one.n = 1;
    one.row_ptr = {0, 0};
    CHECK_THROWS(largest_eigenpairs(one, 1.0, 2, {}, SolverOptions{}));
}

}  // namespace

int main() {
    test_build_graph();
    test_read_graph();
    test_components();
    test_jacobi();
    test_cpu_backend();
    test_known_spectra();
    test_layout_shapes();
    test_disconnected();
    test_solver_options();
    std::cout << (g_failures ? "FAILED" : "OK") << " (" << g_failures << " failures)\n";
    return g_failures ? 1 : 0;
}
