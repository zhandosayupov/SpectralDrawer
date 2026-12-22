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
    SolverOptions solver;
};

struct Layout {
    std::vector<double> x, y;
    // lambda_2 and lambda_3 of the largest component (fewer if it has under 3 vertices).
    std::vector<double> eigenvalues;
    int components = 0;
    int matvecs = 0;
    bool converged = true;
};

// Each connected component is drawn separately; with several of them the drawings
// are packed side by side, each sized by the square root of its vertex count.
Layout spectral_layout(const Graph& g, const LayoutOptions& options = {});

}  // namespace spectral
