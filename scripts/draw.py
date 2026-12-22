#!/usr/bin/env python3
"""Plot a graph using the coordinates produced by spectral_draw (needs numpy, matplotlib)."""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection


def read_edges(path):
    edges = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if parts and parts[0][0] not in "#%":
                edges.append((int(parts[0]), int(parts[1])))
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

    fig, ax = plt.subplots(figsize=(args.size, args.size))
    ax.add_collection(LineCollection(coords[edges], colors="tab:blue", linewidths=0.5, alpha=0.6))
    ax.scatter(coords[:, 0], coords[:, 1], c="tab:red", s=max(0.2, min(20, 4000 / len(coords))), zorder=2)
    if args.labels:
        for i, (x, y) in enumerate(coords):
            ax.text(x, y, str(i), fontsize=8, ha="right")
    ax.autoscale()
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    fig.savefig(args.output, dpi=200, bbox_inches="tight")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
