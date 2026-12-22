#include "spectral/graph.hpp"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace spectral {

Graph build_graph(int n, const std::vector<Edge>& edges) {
    if (n < 0) throw std::invalid_argument("negative vertex count");
    if (edges.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 2)
        throw std::invalid_argument("too many edges for 32-bit CSR");

    // Counting sort into rows, then sort and deduplicate each row.
    std::vector<int> start(n + 1, 0);
    for (auto [u, v] : edges) {
        if (u < 0 || v < 0 || u >= n || v >= n) throw std::invalid_argument("vertex id out of range");
        if (u == v) continue;
        ++start[u + 1];
        ++start[v + 1];
    }
    for (int i = 0; i < n; ++i) start[i + 1] += start[i];

    std::vector<int> col(start[n]);
    std::vector<int> pos(start.begin(), start.end() - 1);
    for (auto [u, v] : edges) {
        if (u == v) continue;
        col[pos[u]++] = v;
        col[pos[v]++] = u;
    }

    Graph g;
    g.n = n;
    g.row_ptr.assign(n + 1, 0);
    g.col.reserve(col.size());
    for (int i = 0; i < n; ++i) {
        auto first = col.begin() + start[i];
        auto last = col.begin() + start[i + 1];
        std::sort(first, last);
        g.col.insert(g.col.end(), first, std::unique(first, last));
        g.row_ptr[i + 1] = static_cast<int>(g.col.size());
    }
    return g;
}

Graph read_graph(std::istream& in) {
    std::vector<Edge> edges;
    int max_id = -1;
    std::string line;
    // Matrix Market state: size stays -1 until the size line has been read.
    bool matrix_market = false;
    int size = -1;
    int entries = 0;
    for (std::size_t number = 1; std::getline(in, line); ++number) {
        const char* p = line.data();
        const char* end = p + line.size();
        auto skip_space = [&] { while (p != end && std::isspace(static_cast<unsigned char>(*p))) ++p; };
        auto fail = [&](const char* what) {
            throw std::runtime_error("line " + std::to_string(number) + ": " + what);
        };
        auto read_int = [&](const char* what) {
            skip_space();
            int value = 0;
            auto [next, error] = std::from_chars(p, end, value);
            const bool separated = next == end || std::isspace(static_cast<unsigned char>(*next));
            if (error != std::errc{} || !separated || value < 0 || value == std::numeric_limits<int>::max())
                fail(what);
            p = next;
            return value;
        };

        if (number == 1 && line.rfind("%%MatrixMarket", 0) == 0) {
            if (line.find("matrix coordinate") == std::string::npos) fail("only coordinate matrices are supported");
            matrix_market = true;
            continue;
        }
        skip_space();
        if (p == end || *p == '#' || *p == '%') continue;

        if (matrix_market && size < 0) {
            const char* what = "expected \"rows columns entries\"";
            size = read_int(what);
            if (read_int(what) != size) fail("the matrix must be square");
            entries = read_int(what);
            continue;
        }

        int id[2];
        for (int& value : id) value = read_int("expected two non-negative vertex ids");
        if (matrix_market) {
            for (int& value : id) {
                if (value < 1 || value > size) fail("index outside the matrix");
                --value;
            }
        }
        max_id = std::max({max_id, id[0], id[1]});
        edges.emplace_back(id[0], id[1]);
    }
    if (in.bad()) throw std::runtime_error("read error");
    if (matrix_market) {
        if (size < 0 || edges.size() != static_cast<std::size_t>(entries))
            throw std::runtime_error("truncated or inconsistent Matrix Market file");
        return build_graph(size, edges);
    }
    return build_graph(max_id + 1, edges);
}

Graph read_graph_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    return read_graph(in);
}

std::vector<std::vector<int>> connected_components(const Graph& g) {
    std::vector<std::vector<int>> components;
    std::vector<char> seen(g.n, 0);
    for (int root = 0; root < g.n; ++root) {
        if (seen[root]) continue;
        seen[root] = 1;
        std::vector<int> queue{root};
        for (std::size_t head = 0; head < queue.size(); ++head) {
            const int u = queue[head];
            for (int k = g.row_ptr[u]; k < g.row_ptr[u + 1]; ++k) {
                const int v = g.col[k];
                if (!seen[v]) {
                    seen[v] = 1;
                    queue.push_back(v);
                }
            }
        }
        std::sort(queue.begin(), queue.end());
        components.push_back(std::move(queue));
    }
    std::stable_sort(components.begin(), components.end(),
                     [](const auto& a, const auto& b) { return a.size() > b.size(); });
    return components;
}

Graph component_subgraph(const Graph& g, const std::vector<int>& vertices) {
    // `vertices` is sorted, so relabelling keeps each row sorted.
    Graph sub;
    sub.n = static_cast<int>(vertices.size());
    sub.row_ptr.assign(sub.n + 1, 0);
    for (int i = 0; i < sub.n; ++i) {
        const int u = vertices[i];
        for (int k = g.row_ptr[u]; k < g.row_ptr[u + 1]; ++k) {
            const auto it = std::lower_bound(vertices.begin(), vertices.end(), g.col[k]);
            sub.col.push_back(static_cast<int>(it - vertices.begin()));
        }
        sub.row_ptr[i + 1] = static_cast<int>(sub.col.size());
    }
    return sub;
}

}  // namespace spectral
