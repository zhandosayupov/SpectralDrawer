// Eigensolvers: a dense one for the small projected problem and a restarted Lanczos for the graph.
#pragma once

#include <cstdint>
#include <vector>

#include "spectral/backend.hpp"

namespace spectral {

// Cyclic Jacobi for a small symmetric n-by-n column-major matrix.
// Eigenvalues come out in descending order, eigenvectors as matching columns.
void symmetric_eigen(int n, std::vector<double> a, std::vector<double>& values, std::vector<double>& vectors);

struct SolverOptions {
    int subspace = 40;           // Krylov basis size before a restart
    int max_matvecs = 100000;    // per eigenpair
    double tolerance = 1e-8;     // residual relative to the operator norm
    std::uint64_t seed = 1;
    Device device = Device::cpu;
};

struct EigenPairs {
    std::vector<double> values;               // descending
    std::vector<std::vector<double>> vectors;  // unit norm
    bool converged = true;
    int matvecs = 0;
};

// Largest `count` eigenpairs of the symmetric matrix `a` in the orthogonal complement of the
// unit vectors in `deflate` (which must be mutually orthogonal). `norm_bound` >= ||a||_2.
// Pairs are found one at a time with deflation, so repeated eigenvalues are handled.
EigenPairs largest_eigenpairs(const Csr& a, double norm_bound, int count,
                              const std::vector<std::vector<double>>& deflate, const SolverOptions& options);

}  // namespace spectral
