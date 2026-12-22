#include "spectral/eigen.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>

namespace spectral {

void symmetric_eigen(int n, std::vector<double> a, std::vector<double>& values, std::vector<double>& vectors) {
    std::vector<double> v(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) v[i + i * n] = 1.0;
    auto at = [&](int r, int c) -> double& { return a[r + c * n]; };

    double total = 0.0;
    for (double x : a) total += x * x;
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) off += at(p, q) * at(p, q);
        if (off <= 1e-30 * total) break;

        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                if (at(p, q) == 0.0) continue;
                const double theta = (at(q, q) - at(p, p)) / (2.0 * at(p, q));
                const double t = std::copysign(1.0, theta) / (std::fabs(theta) + std::hypot(theta, 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;
                for (int k = 0; k < n; ++k) {  // A = A * J
                    const double akp = at(k, p), akq = at(k, q);
                    at(k, p) = c * akp - s * akq;
                    at(k, q) = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {  // A = J^T * A
                    const double apk = at(p, k), aqk = at(q, k);
                    at(p, k) = c * apk - s * aqk;
                    at(q, k) = s * apk + c * aqk;
                }
                for (int k = 0; k < n; ++k) {
                    const double vkp = v[k + p * n], vkq = v[k + q * n];
                    v[k + p * n] = c * vkp - s * vkq;
                    v[k + q * n] = s * vkp + c * vkq;
                }
            }
        }
    }

    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return at(i, i) > at(j, j); });
    values.resize(n);
    vectors.resize(v.size());
    for (int c = 0; c < n; ++c) {
        values[c] = at(order[c], order[c]);
        std::copy_n(v.begin() + static_cast<std::ptrdiff_t>(order[c]) * n, n,
                    vectors.begin() + static_cast<std::ptrdiff_t>(c) * n);
    }
}

namespace {

// Orthogonalises column j against columns [0, count) twice ("twice is enough") and
// accumulates the coefficients. Returns the norm of what is left.
double orthogonalize(Backend& b, int count, int j, std::vector<double>& coeffs) {
    coeffs.assign(count, 0.0);
    std::vector<double> pass(count);
    for (int i = 0; i < 2; ++i) {
        b.project_out(count, j, pass.data());
        for (int c = 0; c < count; ++c) coeffs[c] += pass[c];
    }
    return b.norm(j);
}

}  // namespace

EigenPairs largest_eigenpairs(const Csr& a, double norm_bound, int count,
                              const std::vector<std::vector<double>>& deflate, const SolverOptions& options) {
    const int n = a.n;
    const int fixed = static_cast<int>(deflate.size());
    if (count < 0 || fixed + count > n) throw std::invalid_argument("more eigenpairs requested than exist");
    if (options.subspace < 2) throw std::invalid_argument("subspace must be at least 2");

    EigenPairs result;
    if (count == 0) return result;

    const int subspace = std::min(options.subspace, n - fixed);
    const int columns = fixed + count + subspace + 1;
    auto backend = make_backend(options.device, a, columns);
    for (int i = 0; i < fixed; ++i) backend->set_column(i, deflate[i].data());

    std::mt19937_64 rng(options.seed);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    std::vector<double> host(n), coeffs;
    const double breakdown = 1e-12 * norm_bound;

    for (int found = 0; found < count; ++found) {
        const int base = fixed + found;  // columns [0, base) are locked
        const int m = std::min(subspace, n - base);

        for (double& x : host) x = uniform(rng);
        backend->set_column(base, host.data());
        backend->scale(base, 1.0 / orthogonalize(*backend, base, base, coeffs));

        std::vector<double> t(static_cast<std::size_t>(m) * m, 0.0);
        std::vector<double> theta, s;
        int kept = 0;
        int used = 0;
        for (;;) {
            int size = m;
            double beta = 0.0;
            for (int j = kept; j < m; ++j) {
                const int w = base + j + 1;
                backend->apply(base + j, w);
                ++used;
                beta = orthogonalize(*backend, w, w, coeffs);
                for (int i = 0; i <= j; ++i) t[i + j * m] = t[j + i * m] = coeffs[base + i];
                if (beta <= breakdown) {  // invariant subspace: the Ritz pairs are exact
                    size = j + 1;
                    beta = 0.0;
                    break;
                }
                backend->scale(w, 1.0 / beta);
            }

            std::vector<double> active(static_cast<std::size_t>(size) * size);
            for (int c = 0; c < size; ++c)
                for (int r = 0; r < size; ++r) active[r + c * size] = t[r + c * m];
            symmetric_eigen(size, std::move(active), theta, s);

            const double residual = beta * std::fabs(s[size - 1]);
            const bool done = residual <= options.tolerance * norm_bound || size == n - base;
            if (done || used >= options.max_matvecs) {
                result.converged = result.converged && done;
                backend->rotate(base, size, 1, s.data());
                break;
            }

            // Thick restart: keep the leading Ritz vectors and continue from the residual.
            kept = std::max(1, std::min(size / 2, size - 1));
            backend->rotate(base, size, kept, s.data());
            backend->copy_column(base + size, base + kept);
            std::fill(t.begin(), t.end(), 0.0);
            for (int i = 0; i < kept; ++i) t[i + i * m] = theta[i];
        }

        backend->scale(base, 1.0 / backend->norm(base));
        backend->get_column(base, host.data());
        result.values.push_back(theta[0]);
        result.vectors.push_back(host);
        result.matvecs += used;
    }
    return result;
}

}  // namespace spectral
