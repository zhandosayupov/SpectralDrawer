# SpectralDrawer

Draws graphs using the eigenvectors of their Laplacian: vertex `v` is placed at
(`u₂[v]`, `u₃[v]`), where `u₂` and `u₃` belong to the two smallest non-zero eigenvalues.

<img src="docs/grid.png" alt="Spectral drawing of a 30 by 30 grid graph" width="400">

*A 30×30 grid, drawn from its edge list alone.*

## Features

- C++17 library and command-line tool with no third-party C++ dependencies
- Restarted Lanczos solver that handles repeated eigenvalues
- Multithreaded CPU backend (OpenMP) and an optional CUDA backend (cuSPARSE, cuBLAS)
- Disconnected graphs are drawn component by component
- 2D or 3D coordinates, built-in SVG export
- Spectral bisection (sweep cut) to split a graph into two weakly connected halves
- Reads edge lists and Matrix Market files
- Unit, CPU/GPU parity and end-to-end tests

## Quick start

```sh
cmake -S . -B build && cmake --build build -j
python3 scripts/generate.py 10000 4 --seed 1
build/spectral_draw graph.txt -o embedding.txt
python3 scripts/draw.py graph.txt embedding.txt -o graph.png   # needs numpy, matplotlib
```

Needs CMake 3.18+ and a C++17 compiler.

### More options

```sh
build/spectral_draw graph.mtx --dim 3                        # Matrix Market input, x y z output
build/spectral_draw graph.txt --svg graph.svg                # picture without Python
build/spectral_draw graph.txt --partition side.txt --svg graph.svg   # two halves, coloured
```

`--partition` orders each component along its Fiedler vector and takes the prefix with the lowest
conductance. With the default normalised Laplacian, Cheeger's inequality bounds that conductance
by `√(2·λ₂)`. It writes one `0` or `1` per vertex.

## Performance

CPU only, 4 cores, default settings:

| Graph | Vertices | Edges | Solve time, 1 thread | Solve time, 4 threads |
| --- | --- | --- | --- | --- |
| 300×300 grid | 90,000 | 179,400 | 19.4 s | 5.3 s |
| random | 100,000 | 400,000 | 3.2 s | 0.9 s |

The CUDA backend has not been benchmarked or run on a GPU yet.

## Build and test

```sh
cmake -S . -B build                      # add -DSPECTRAL_CUDA=ON for the GPU backend
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Options: `-DSPECTRAL_CUDA=ON` (built against CUDA toolkit 12.0; not yet run on a GPU), `-DSPECTRAL_NATIVE=ON` (`-march=native`).
The `cuda_parity` test is reported as skipped without a GPU. The end-to-end test uses numpy and
matplotlib if installed.

## Input and output

Input: one `u v` pair of non-negative ids per line; `#`/`%` comments are allowed, extra columns are
ignored, self-loops and duplicate edges are dropped. Output line `i` holds the coordinates of vertex `i`.
Files starting with `%%MatrixMarket` are read as square coordinate matrices: indices are 1-based, so
row `k` is output line `k` counting from 1, and values are ignored.

Exit code: 0 on success, 1 on bad input or arguments, 2 if the solver did not converge
(coordinates are still written).

## Method

- By default the degree-normalised problem `L u = λ D u` is solved (Koren, *Drawing graphs by
  eigenvectors*, 2005); `--laplacian unnormalized` solves `L u = λ u`.
- The wanted smallest eigenvalues are mapped to the largest ones of a shifted operator, and the
  trivial eigenvector is deflated.
- Thick-restart Lanczos with full reorthogonalisation finds one eigenpair at a time, so repeated
  eigenvalues (grids, cycles) are handled.
- Connected components are drawn separately and packed next to each other. Ids that never occur
  in the input below the maximum id become isolated vertices.

## Layout of the code

| Path | Contents |
| --- | --- |
| `src/graph.cpp` | parsing, CSR, connected components |
| `src/eigen.cpp` | Lanczos and the small dense Jacobi solver |
| `src/backend_cpu.cpp`, `src/backend_cuda.cpp` | the linear algebra behind `Backend` |
| `src/layout.cpp` | operator construction and packing |
| `src/partition.cpp`, `src/svg.cpp` | sweep cut, SVG output |

GPU memory use peaks at roughly `8·n·(1.5·subspace + 4)` bytes for vectors plus the matrix.
