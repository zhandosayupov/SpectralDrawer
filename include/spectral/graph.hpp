// Graph loading and the CSR representation shared by all backends.
#pragma once

#include <iosfwd>
#include <string>
#include <utility>
#include <vector>

namespace spectral {

using Edge = std::pair<int, int>;

// Undirected simple graph in CSR form; every edge is stored in both directions.
struct Graph {
    int n = 0;
    std::vector<int> row_ptr{0};  // size n + 1
    std::vector<int> col;         // neighbours, sorted within each row

    int degree(int v) const { return row_ptr[v + 1] - row_ptr[v]; }
    std::size_t edge_count() const { return col.size() / 2; }
};

// Drops self-loops and duplicate edges (in either direction).
// Throws std::invalid_argument for endpoints outside [0, n).
Graph build_graph(int n, const std::vector<Edge>& edges);

// Reads "u v" lines. Blank lines and lines starting with '#' or '%' are skipped,
// extra columns (e.g. weights) are ignored. The vertex count is max id + 1.
// Input starting with "%%MatrixMarket" is read as a square coordinate matrix instead:
// ids are 1-based, the size line gives the vertex count, values are ignored.
// Throws std::runtime_error on malformed input.
Graph read_graph(std::istream& in);
Graph read_graph_file(const std::string& path);

// Vertex lists of the connected components, largest first.
std::vector<std::vector<int>> connected_components(const Graph& g);

// Induced subgraph; vertices[i] becomes vertex i. `vertices` must be a union of components.
Graph component_subgraph(const Graph& g, const std::vector<int>& vertices);

}  // namespace spectral
