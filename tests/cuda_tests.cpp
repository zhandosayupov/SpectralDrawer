// The CUDA backend must reproduce the CPU one. Exit code 77 = skipped (no GPU).
#include <algorithm>

#include "spectral/layout.hpp"
#include "test_util.hpp"

using namespace spectral;

int main() {
    if (!cuda_available()) {
        std::cout << "SKIPPED: no CUDA device or CUDA support not built\n";
        return 77;
    }
    for (const Graph& g : {path_graph(2), path_graph(7), grid_graph(40, 30), grid_graph(200, 150)}) {
        for (Laplacian kind : {Laplacian::normalized, Laplacian::unnormalized}) {
            LayoutOptions options;
            options.laplacian = kind;
            const Layout cpu = spectral_layout(g, options);
            options.solver.device = Device::cuda;
            const Layout gpu = spectral_layout(g, options);
            CHECK(cpu.converged && gpu.converged);
            CHECK(cpu.eigenvalues.size() == gpu.eigenvalues.size());
            for (std::size_t i = 0; i < std::min(cpu.eigenvalues.size(), gpu.eigenvalues.size()); ++i)
                CHECK_NEAR(gpu.eigenvalues[i], cpu.eigenvalues[i], 1e-6);
            double worst = 0;
            for (int i = 0; i < g.n; ++i)
                worst = std::max({worst, std::fabs(cpu.x[i] - gpu.x[i]), std::fabs(cpu.y[i] - gpu.y[i])});
            CHECK(worst < 1e-3);
        }
    }
    std::cout << (g_failures ? "FAILED" : "OK") << '\n';
    return g_failures ? 1 : 0;
}
