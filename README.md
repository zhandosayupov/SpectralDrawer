# SpectralDrawer

Spectral graph drawing: vertex coordinates are the 2nd and 3rd eigenvectors of the graph Laplacian.
C++17 with no third-party dependencies; OpenMP on CPU, optional CUDA (cuSPARSE + cuBLAS) on GPU.

## Build and test

```sh
cmake -S . -B build                      # add -DSPECTRAL_CUDA=ON for the GPU backend
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Options: `-DSPECTRAL_CUDA=ON` (built against CUDA toolkit 12.0; not yet run on a GPU), `-DSPECTRAL_NATIVE=ON` (`-march=native`).
The `cuda_parity` test is reported as skipped without a GPU. The end-to-end test uses numpy and
matplotlib if installed.

## Use

```sh
python3 scripts/generate.py 10000 4 --seed 1          # writes graph.txt
build/spectral_draw graph.txt -o embedding.txt        # --help lists the options
python3 scripts/draw.py graph.txt embedding.txt -o graph.png
```

Input: one `u v` pair of non-negative ids per line; `#`/`%` comments are allowed, extra columns are
ignored, self-loops and duplicate edges are dropped. Output line `i` holds the coordinates of vertex `i`.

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

GPU memory use peaks at roughly `8·n·(1.5·subspace + 4)` bytes for vectors plus the matrix.
