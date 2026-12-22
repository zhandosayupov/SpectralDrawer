// Spectral graph drawing: coordinates from the low Laplacian eigenvectors.
#pragma once

#include <vector>

#include "spectral/eigen.hpp"
#include "spectral/graph.hpp"

namespace spectral {

enum class Laplacian {
    normalized,    // L u = lambda D u (degree-normalised, the usual choice for drawing)
    unnormalized,  // L u = lambda u
};

struct LayoutOptions {
    Laplacian laplacian = Laplacian::normalized;
    int dimensions = 2;  // 2 or 3
    SolverOptions solver;
};

struct Layout {
    std::vector<double> x, y;
    std::vector<double> z;  // empty for a 2D layout
    // lambda_2, lambda_3 (and lambda_4 in 3D) of the largest component, fewer if it is too small.
    std::vector<double> eigenvalues;
    int components = 0;
    int matvecs = 0;
    bool converged = true;
};

// Each connected component is drawn separately; with several of them the drawings
// are packed side by side, each sized by the square root of its vertex count.
Layout spectral_layout(const Graph& g, const LayoutOptions& options = {});

}  // namespace spectral
