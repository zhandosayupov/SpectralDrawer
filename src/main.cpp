#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "spectral/layout.hpp"
#include "spectral/partition.hpp"
#include "spectral/svg.hpp"

namespace {

constexpr const char* kUsage =
    "usage: spectral_draw [graph.txt] [options]\n"
    "  -o, --output FILE          coordinates, one \"x y\" line per vertex (embedding.txt)\n"
    "  --dim 2|3                  number of coordinates (2)\n"
    "  --svg FILE                 also draw the graph as SVG\n"
    "  --partition FILE           split in two by a spectral sweep cut, one 0/1 line per vertex\n"
    "  --device auto|cpu|cuda     where to run the eigensolver (auto)\n"
    "  --laplacian normalized|unnormalized   (normalized)\n"
    "  --tol X                    relative residual tolerance (1e-8)\n"
    "  --subspace N               Lanczos basis size (40)\n"
    "  --max-matvecs N            limit per eigenvector (100000)\n"
    "  --seed N                   random start vector seed (1)\n";

template <class T>
T parse(const std::string& name, const std::string& text) {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("bad value for " + name + ": " + text);
    return value;
}

template <class Body>
void write_file(const std::string& path, Body body) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot write " + path);
    body(out);
    out.close();
    if (!out) throw std::runtime_error("error while writing " + path);
}

}  // namespace

int main(int argc, char** argv) {
    using namespace spectral;
    try {
        std::string input = "graph.txt", output = "embedding.txt", device = "auto";
        std::string svg, partition;
        LayoutOptions options;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "-h" || arg == "--help") {
                std::cout << kUsage;
                return 0;
            }
            if (arg.empty() || arg[0] != '-') {
                input = arg;
                continue;
            }
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
            const std::string value = argv[++i];
            if (arg == "-o" || arg == "--output") output = value;
            else if (arg == "--device") device = value;
            else if (arg == "--dim") options.dimensions = parse<int>(arg, value);
            else if (arg == "--svg") svg = value;
            else if (arg == "--partition") partition = value;
            else if (arg == "--tol") options.solver.tolerance = parse<double>(arg, value);
            else if (arg == "--subspace") options.solver.subspace = parse<int>(arg, value);
            else if (arg == "--max-matvecs") options.solver.max_matvecs = parse<int>(arg, value);
            else if (arg == "--seed") options.solver.seed = parse<std::uint64_t>(arg, value);
            else if (arg == "--laplacian" && value == "normalized") options.laplacian = Laplacian::normalized;
            else if (arg == "--laplacian" && value == "unnormalized") options.laplacian = Laplacian::unnormalized;
            else throw std::invalid_argument("unknown option: " + arg + " " + value);
        }
        if (device == "auto") options.solver.device = cuda_available() ? Device::cuda : Device::cpu;
        else if (device == "cuda") options.solver.device = Device::cuda;
        else if (device != "cpu") throw std::invalid_argument("unknown device: " + device);

        const Graph graph = read_graph_file(input);
        const auto start = std::chrono::steady_clock::now();
        const Layout layout = spectral_layout(graph, options);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

        write_file(output, [&](std::ostream& out) {
            out.precision(12);
            for (int i = 0; i < graph.n; ++i) {
                out << layout.x[i] << ' ' << layout.y[i];
                if (!layout.z.empty()) out << ' ' << layout.z[i];
                out << '\n';
            }
        });

        // The x axis is the Fiedler vector (shifted and scaled per component), so it orders the sweep.
        Bisection cut;
        if (!partition.empty()) {
            cut = sweep_cut(graph, layout.x);
            write_file(partition, [&](std::ostream& out) {
                for (int side : cut.side) out << side << '\n';
            });
            std::cerr << "partition: " << cut.cut_edges << " edges cut, conductance " << cut.conductance << '\n';
        }
        if (!svg.empty())
            write_file(svg, [&](std::ostream& out) { write_svg(out, graph, layout, cut.side); });

        std::cerr << graph.n << " vertices, " << graph.edge_count() << " edges, " << layout.components
                  << " component(s), " << (options.solver.device == Device::cuda ? "cuda" : "cpu") << ", "
                  << layout.matvecs << " matvecs, " << seconds << " s\n";
        for (std::size_t i = 0; i < layout.eigenvalues.size(); ++i)
            std::cerr << "lambda_" << i + 2 << " = " << layout.eigenvalues[i] << '\n';
        if (!layout.converged) {
            std::cerr << "warning: not converged; raise --max-matvecs or --subspace\n";
            return 2;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n' << kUsage;
        return 1;
    }
}
