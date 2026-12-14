# Kairon

Three vector-search indexes in readable Python and NumPy: HNSW, KD-tree, and IVF.

Kairon makes their search behavior explicit. HNSW uses seeded random levels, greedy descent, and bounded best-first search. The KD-tree uses median splits and bounding-box pruning. IVF trains coarse centroids with seeded k-means++ and exposes the number of lists searched through `nprobe`.

Each index supports external integer IDs, insertion, physical deletion, metadata filters, batch queries, and versioned JSON checkpoints. HNSW deletion and KD-tree updates rebuild their structures; IVF updates its fitted lists. Saving uses atomic replacement, and loading uses a fixed type whitelist.

## Run

Python 3.10+; NumPy is the only runtime dependency.

```bash
python -m pip install -e . pytest
python examples/basic_demo.py
python bench/run_bench.py --n 200 --dim 6 --n-queries 12
python -m pytest -q
```

The demo exercises the index lifecycle. The seeded benchmark compares all three structures with a brute-force oracle and reports recall, build time, and query latency.

## Verified behavior

[CI passed 41 tests on Python 3.10 and 3.12](https://github.com/salma2vec/kairon/actions/runs/49376353912), plus lifecycle demos, benchmark runs, and wheel builds. Tests cover independent-query oracle comparisons, exact KD-tree and full-probe IVF results, sparse filters, arbitrary IDs, deletion, and checkpoint recovery.

L2 distances are squared Euclidean; cosine uses `1 - similarity`. Filtered and hybrid queries deliberately scan eligible vectors exactly. All vectors and index structures reside in RAM; HNSW and partial-probe IVF trade recall for search work.

[Design](docs/DESIGN.md) / [API quick start](docs/QUICKSTART.md) / [Tuning](docs/TUNING.md) / [MIT license](LICENSE).
