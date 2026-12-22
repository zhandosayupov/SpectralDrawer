// Dependency-free SVG rendering of a layout.
#pragma once

#include <iosfwd>
#include <vector>

#include "spectral/layout.hpp"

namespace spectral {

// 3D layouts are shown in an isometric projection. `side` (from sweep_cut) colours the
// vertices and highlights the cut edges; pass an empty vector for a single colour.
void write_svg(std::ostream& out, const Graph& g, const Layout& layout, const std::vector<int>& side);

}  // namespace spectral
