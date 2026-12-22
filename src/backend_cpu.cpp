// OpenMP backend. Parallel loops are skipped for small problems, where forking costs more than it saves.
#include <algorithm>
#include <cmath>
#include <cstddef>

#include "spectral/backend.hpp"

namespace spectral {
namespace {

constexpr int kParallelRows = 20000;
constexpr int kBlock = 2048;  // rows per cache-sized block in the dense kernels

class CpuBackend final : public Backend {
public:
    CpuBackend(const Csr& a, int columns)
        : a_(a), n_(a.n), v_(static_cast<std::size_t>(a.n) * columns, 0.0) {}

    void set_column(int j, const double* host) override { std::copy(host, host + n_, column(j)); }
    void get_column(int j, double* host) const override { std::copy(column(j), column(j) + n_, host); }

    void apply(int src, int dst) override {
        const double* x = column(src);
        double* y = column(dst);
        const int* ptr = a_.row_ptr.data();
        const int* col = a_.col.data();
        const double* val = a_.val.data();
#pragma omp parallel for schedule(guided) if (n_ > kParallelRows)
        for (int i = 0; i < n_; ++i) {
            double sum = 0.0;
            for (int k = ptr[i]; k < ptr[i + 1]; ++k) sum += val[k] * x[col[k]];
            y[i] = sum;
        }
    }

    void project_out(int count, int j, double* coeffs) override {
        double* w = column(j);
        std::fill(coeffs, coeffs + count, 0.0);
#pragma omp parallel if (n_ > kParallelRows)
        {
            std::vector<double> local(count, 0.0);
#pragma omp for schedule(static)
            for (int begin = 0; begin < n_; begin += kBlock) {
                const int end = std::min(n_, begin + kBlock);
                for (int c = 0; c < count; ++c) {
                    const double* v = column(c);
                    double sum = 0.0;
#pragma omp simd reduction(+ : sum)
                    for (int i = begin; i < end; ++i) sum += v[i] * w[i];
                    local[c] += sum;
                }
            }
#pragma omp critical
            for (int c = 0; c < count; ++c) coeffs[c] += local[c];
#pragma omp barrier
#pragma omp for schedule(static)
            for (int begin = 0; begin < n_; begin += kBlock) {
                const int end = std::min(n_, begin + kBlock);
                for (int c = 0; c < count; ++c) {
                    const double* v = column(c);
                    const double h = coeffs[c];
#pragma omp simd
                    for (int i = begin; i < end; ++i) w[i] -= h * v[i];
                }
            }
        }
    }

    double norm(int j) const override {
        const double* w = column(j);
        double sum = 0.0;
#pragma omp parallel for simd reduction(+ : sum) if (n_ > kParallelRows)
        for (int i = 0; i < n_; ++i) sum += w[i] * w[i];
        return std::sqrt(sum);
    }

    void scale(int j, double alpha) override {
        double* w = column(j);
#pragma omp parallel for simd if (n_ > kParallelRows)
        for (int i = 0; i < n_; ++i) w[i] *= alpha;
    }

    void rotate(int first, int m, int keep, const double* q) override {
#pragma omp parallel if (n_ > kParallelRows)
        {
            std::vector<double> tmp(static_cast<std::size_t>(kBlock) * keep);
#pragma omp for schedule(static)
            for (int begin = 0; begin < n_; begin += kBlock) {
                const int len = std::min(n_ - begin, kBlock);
                std::fill(tmp.begin(), tmp.end(), 0.0);
                for (int c = 0; c < keep; ++c) {
                    double* out = tmp.data() + static_cast<std::size_t>(c) * kBlock;
                    for (int s = 0; s < m; ++s) {
                        const double* v = column(first + s) + begin;
                        const double h = q[s + c * m];
#pragma omp simd
                        for (int i = 0; i < len; ++i) out[i] += h * v[i];
                    }
                }
                for (int c = 0; c < keep; ++c) {
                    const double* out = tmp.data() + static_cast<std::size_t>(c) * kBlock;
                    std::copy(out, out + len, column(first + c) + begin);
                }
            }
        }
    }

    void copy_column(int src, int dst) override { std::copy(column(src), column(src) + n_, column(dst)); }

private:
    double* column(int j) { return v_.data() + static_cast<std::size_t>(j) * n_; }
    const double* column(int j) const { return v_.data() + static_cast<std::size_t>(j) * n_; }

    Csr a_;
    int n_;
    std::vector<double> v_;
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend(const Csr& a, int columns) {
    return std::make_unique<CpuBackend>(a, columns);
}

}  // namespace spectral
