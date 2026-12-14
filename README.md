# Kairon

A small, in-process vector search toolkit implemented in Python and NumPy.

Kairon implements three different search structures: a layered HNSW graph, a balanced KD-tree and an IVF index with seeded k-means++ training. It is a readable reference implementation for experimenting with search quality and indexing tradeoffs. It is not a network database or an out-of-core engine.

## Install and verify

```bash
python -m pip install -e . pytest
python -m pytest -q
python examples/basic_demo.py
python bench/run_bench.py --n 200 --dim 6 --n-queries 12
```

Python 3.10 or newer is required. NumPy is the only runtime dependency.

## Example

```python
import numpy as np
from kairon import HNSWIndex

rng = np.random.default_rng(42)
vectors = rng.normal(size=(100, 16))
ids = list(range(1000, 1100))
index = HNSWIndex.build(vectors, ids=ids, M=12, ef_construct=100, seed=42)
index.add_metadata([{"group": "a" if i % 2 else "b"} for i in ids])

print(index.search(vectors[0], k=5, ef_search=80))
print(index.search(vectors[0], k=5, filters={"group": {"eq": "a"}}))

index.delete([1000])
index.add([[0.] * 16], ids=[5000])
index.save("index.json")
restored = HNSWIndex.load("index.json")
assert restored.ntotal == 100
```

Search returns `(external_id, distance)` pairs ordered by distance, then ID. L2 means **squared Euclidean distance**. Cosine means `1 - cosine_similarity`; a zero vector has cosine distance one. Pass `distance="cosine"` when building an index.

## Implemented behavior

| Structure | Search mechanism | Updates |
| --- | --- | --- |
| HNSW | Seeded random levels, greedy descent, bounded best-first search on layer zero | Incremental insertion; physical deletion rebuilds the graph |
| KD-tree | Bounding-box branch-and-bound with median splits | Additions and deletions rebuild the balanced tree |
| IVF | K-means++ coarse centroids, inverted lists, explicit `nprobe` | Insert into fitted lists; deletion removes IDs from lists |

KD-tree search is exact. Its cosine mode searches normalized coordinates, with an explicit exact scan when zero vectors are present. IVF with `nprobe >= nlist` is exact. HNSW and partial-probe IVF trade recall for search work; measure them against an exact baseline on your data.

All structures support arbitrary integer IDs, incremental additions, physical deletion, metadata filters, batch search and versioned JSON save/load. IDs must be unique; delete an ID before replacing its vector. Automatically assigned IDs increase beyond the largest previously assigned nonnegative ID, including after deletion and reload.

## Filters and metadata costs

Filters support `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `prefix` and `in`, combined with `and`, `or` and `not`. Unknown operators raise an error. Indexed equality fields are updated when metadata changes.

**Filtered and hybrid queries use an explicit exact fallback across eligible vectors.** This preserves sparse-filter completeness but can be slower than an ordinary ANN query.

`hybrid_weight=w` ranks by:

```text
w * min(distance / 100, 1) + (1 - w) * clip(metadata["score"], 0, 1)
```

The metadata field `score` is a **cost**, so lower values rank first. Its default is zero. This is a simple user-supplied scalar combination, not BM25 or a learned ranker.

## Persistence and scope

Checkpoints store vectors, external IDs, metadata and index parameters. HNSW also stores its graph and random-generator state; IVF stores fitted centroids. Saving uses a temporary file and atomic replacement. Loading uses a fixed type whitelist and JSON, without pickle or executable deserialization.

The new JSON format is versioned; earlier incomplete formats are not migrated automatically. Writes and reads should be coordinated by the caller. Concurrent mutation, replication, sharding, compression, product quantization and a Rust backend are not implemented. All vectors and index structures reside in memory; JSON checkpoints prioritize inspectability over compactness.

The test suite includes the original HNSW recall checks plus independent-query oracle comparisons, KD-tree exactness, full-probe IVF exactness, sparse filters, external IDs, deletion, invalid input and persistence regressions. Benchmark outputs describe the current machine and synthetic sample; they are not production performance guarantees.

See [design](docs/DESIGN.md), [quick start](docs/QUICKSTART.md) and [tuning](docs/TUNING.md).

