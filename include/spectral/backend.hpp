// The linear algebra the eigensolver needs, so that the same solver runs on CPU and GPU.
//
// A backend owns a sparse symmetric operator A of size n and a dense n-by-columns
// matrix V stored column-major. All vectors are columns of V and stay on the device.
#pragma once

#include <memory>
#include <string>
#include <vector>

namespace spectral {

// CSR matrix with explicit values.
struct Csr {
    int n = 0;
    std::vector<int> row_ptr{0};
    std::vector<int> col;
    std::vector<double> val;
};

class Backend {
public:
    virtual ~Backend() = default;

    virtual void set_column(int j, const double* host) = 0;
    virtual void get_column(int j, double* host) const = 0;
    // V[:, dst] = A * V[:, src]; src != dst.
    virtual void apply(int src, int dst) = 0;
    // coeffs = V[:, 0..count)^T * V[:, j]; then V[:, j] -= V[:, 0..count) * coeffs.
    virtual void project_out(int count, int j, double* coeffs) = 0;
    virtual double norm(int j) const = 0;
    virtual void scale(int j, double alpha) = 0;
    // V[:, first..first+keep) = V[:, first..first+m) * q, q being m-by-keep column-major, keep <= m.
    virtual void rotate(int first, int m, int keep, const double* q) = 0;
    virtual void copy_column(int src, int dst) = 0;
};

enum class Device { cpu, cuda };

// True if the library was built with CUDA and a GPU is usable.
bool cuda_available();

std::unique_ptr<Backend> make_cpu_backend(const Csr& a, int columns);
// Throws std::runtime_error if CUDA is not available.
std::unique_ptr<Backend> make_cuda_backend(const Csr& a, int columns);
std::unique_ptr<Backend> make_backend(Device device, const Csr& a, int columns);

}  // namespace spectral
