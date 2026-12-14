"""Small reproducible insert, filter, delete and reload example."""
import tempfile
from pathlib import Path
import numpy as np
from kairon import HNSWIndex, KDIndex, IVFIndex


def main():
    rng = np.random.default_rng(42)
    points = rng.normal(size=(80, 6))
    ids = list(range(1000, 1080))
    with tempfile.TemporaryDirectory() as directory:
        for kind in (HNSWIndex, KDIndex, IVFIndex):
            index = kind.build(points, ids=ids, seed=42)
            index.add_metadata([{"group": "a" if i % 2 else "b"} for i in ids])
            index.delete(1000)
            index.add([[0.] * 6], ids=[9000])
            index.add_metadata([{"group": "a"}], ids=[9000])
            expected = index.search(np.zeros(6), k=5, filters={"group": {"eq": "a"}})
            path = Path(directory) / f"{kind.__name__}.json"
            index.save(path)
            restored = kind.load(path)
            assert restored.search(np.zeros(6), k=5, filters={"group": {"eq": "a"}}) == expected
            assert expected[0] == (9000, 0.0)
            print(kind.__name__, "80 vectors; delete/filter/reload verified:", expected)


if __name__ == "__main__":
    main()

