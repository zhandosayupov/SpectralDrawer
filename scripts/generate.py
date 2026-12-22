#!/usr/bin/env python3
"""Generate a random connected graph as an edge list."""
import argparse
import random


def generate_random_connected_graph(n_nodes, avg_degree, seed=None):
    """A chain (for connectivity) plus random edges up to the requested average degree."""
    rng = random.Random(seed)
    edges = {(i, i + 1) for i in range(n_nodes - 1)}
    target = min(int(avg_degree * n_nodes / 2), n_nodes * (n_nodes - 1) // 2)
    while len(edges) < target:
        u, v = rng.randrange(n_nodes), rng.randrange(n_nodes)
        if u != v:
            edges.add((min(u, v), max(u, v)))
    return sorted(edges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("num_nodes", type=int)
    parser.add_argument("avg_degree", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("-o", "--output", default="graph.txt")
    args = parser.parse_args()

    edges = generate_random_connected_graph(args.num_nodes, args.avg_degree, args.seed)
    with open(args.output, "w") as f:
        f.writelines(f"{u} {v}\n" for u, v in edges)
    print(f"saved {args.num_nodes} nodes, {len(edges)} edges to {args.output}")


if __name__ == "__main__":
    main()
