#!/usr/bin/env python3
"""Plot a graph using the coordinates produced by spectral_draw (needs numpy, matplotlib)."""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection


def read_edges(path):
    edges = []
    with open(path) as f:
        matrix_market = f.readline().startswith("%%MatrixMarket")
        f.seek(0)
        for line in f:
            parts = line.split()
            if parts and parts[0][0] not in "#%":
                edges.append((int(parts[0]), int(parts[1])))
    if matrix_market:  # drop the size line, make ids 0-based
        edges = [(u - 1, v - 1) for u, v in edges[1:]]
    return np.array(edges, dtype=int).reshape(-1, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", nargs="?", default="graph.txt")
    parser.add_argument("embedding", nargs="?", default="embedding.txt")
    parser.add_argument("-o", "--output", default="graph.png")
    parser.add_argument("--labels", action="store_true", help="write vertex ids")
    parser.add_argument("--size", type=float, default=12, help="figure side in inches")
    args = parser.parse_args()

    coords = np.loadtxt(args.embedding, ndmin=2)
    edges = read_edges(args.graph)

    three_d = coords.shape[1] == 3
    fig = plt.figure(figsize=(args.size, args.size))
    ax = fig.add_subplot(projection="3d" if three_d else None)
    lines = Line3DCollection if three_d else LineCollection
    ax.add_collection(lines(coords[edges], colors="tab:blue", linewidths=0.5, alpha=0.6))
    ax.scatter(*coords.T, c="tab:red", s=max(0.2, min(20, 4000 / len(coords))), zorder=2)
    if args.labels:
        for i, point in enumerate(coords):
            ax.text(*point, str(i), fontsize=8, ha="right")
    ax.autoscale()
    if not three_d:
        ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
