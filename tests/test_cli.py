"""End-to-end tests of the spectral_draw binary and the scripts."""
import math
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
from generate import generate_random_connected_graph  # noqa: E402

BINARY = sys.argv[1]


def run(*args, expect=0):
    result = subprocess.run([BINARY, *map(str, args)], capture_output=True, text=True)
    assert result.returncode == expect, (args, result.returncode, result.stderr)
    return result


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        edges = generate_random_connected_graph(300, 4, seed=7)
        assert edges == generate_random_connected_graph(300, 4, seed=7)
        assert len(edges) == 600
        assert len(generate_random_connected_graph(4, 100, seed=1)) == 6  # capped, no hang

        graph, out = tmp / "graph.txt", tmp / "embedding.txt"
        graph.write_text("".join(f"{u} {v}\n" for u, v in edges))
        log = run(graph, "-o", out, "--device", "cpu").stderr
        coords = [tuple(map(float, line.split())) for line in out.read_text().splitlines()]
        assert len(coords) == 300 and all(math.isfinite(c) for p in coords for c in p)

        run(tmp / "missing.txt", expect=1)
        run(graph, "--device", "tpu", expect=1)
        run(graph, "--tol", "abc", expect=1)
        run(graph, "-o", tmp / "no" / "dir.txt", expect=1)
        run(graph, "-o", out, "--max-matvecs", 5, "--subspace", 4, expect=2)
        run("--help")
        (tmp / "bad.txt").write_text("0 1\noops\n")
        assert "line 2" in run(tmp / "bad.txt", "-o", out, expect=1).stderr

        svg, part = tmp / "graph.svg", tmp / "part.txt"
        cube = tmp / "cube.txt"
        run(graph, "-o", cube, "--dim", 3, "--svg", svg, "--partition", part)
        assert all(len(line.split()) == 3 for line in cube.read_text().splitlines())
        sides = part.read_text().split()
        assert len(sides) == 300 and set(sides) == {"0", "1"}
        assert svg.read_text().count("<circle ") == 300
        run(graph, "-o", out, "--dim", 4, expect=1)

        mtx = tmp / "graph.mtx"
        mtx.write_text("%%MatrixMarket matrix coordinate pattern symmetric\n300 300 600\n"
                       + "".join(f"{v + 1} {u + 1}\n" for u, v in edges))
        run(mtx, "-o", tmp / "mtx.txt", "--device", "cpu")
        run(graph, "-o", out, "--device", "cpu")  # `out` was overwritten by the unconverged run
        assert (tmp / "mtx.txt").read_text() == (tmp / "embedding.txt").read_text()

        try:
            import numpy as np
        except ImportError:
            print("numpy not installed: skipped the dense cross-check")
        else:
            check_against_dense(np, edges, log)

        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("matplotlib not installed: skipped draw.py")
        else:
            run(graph, "-o", out)
            png = tmp / "graph.png"
            subprocess.run([sys.executable, SCRIPTS / "draw.py", graph, out, "-o", png], check=True)
            assert png.stat().st_size > 1000
            for source, embedding in ((mtx, out), (graph, cube)):
                png.unlink()
                subprocess.run([sys.executable, SCRIPTS / "draw.py", source, embedding, "-o", png], check=True)
                assert png.stat().st_size > 1000
    print("OK")


def check_against_dense(np, edges, log):
    """Eigenvalues must match a dense solver on the normalized Laplacian."""
    a = np.zeros((300, 300))
    for u, v in edges:
        a[u, v] = a[v, u] = 1
    d = a.sum(1)
    exact = np.linalg.eigvalsh(np.eye(300) - a / np.sqrt(np.outer(d, d)))
    found = [float(line.split()[-1]) for line in log.splitlines() if line.startswith("lambda_")]
    assert np.allclose(found, exact[1:3], rtol=1e-4), (found, exact[1:3])


if __name__ == "__main__":
    main()
