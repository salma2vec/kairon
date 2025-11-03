<div align="center">
<table border="0">
<tr>
<td align="left" width="70%">

# 🧭 Kairon

**A practical vector database from first principles. Built for clarity, correctness, and performance**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)

**Kairon** — derived from *Kairos* (καιρός), the Ancient Greek word for *the right or opportune moment* — embodies precision and timing in computation.  
It is a production-quality vector database designed from first principles, implementing multiple indexing strategies (HNSW, KD-Tree, IVF) with deterministic testing, reproducibility, and practical features like metadata filtering and hybrid search.

</td>
<td align="right" width="30%">
<img src="assets/kairon-logo.png" alt="Kairon logo" width="200">
</td>
</tr>
</table>
</div>

## Quick Start

```python
from kairon import HNSWIndex
import numpy as np

# Generate some vectors
points = np.random.randn(1000, 128).astype(np.float32)

# Build index
index = HNSWIndex.build(points, M=16, ef_construct=200)

# Save index
index.save('models/hnsw.idx')

# Search
query = np.random.randn(128).astype(np.float32)
results = index.search(query, k=10, ef_search=100)
print(results)  # List of (id, distance) tuples
```

## Features

- **Multiple Index Types**: HNSW, KD-Tree, and IVF (Inverted File Index)
- **Metadata Filtering**: Filter results by metadata predicates
- **Hybrid Search**: Combine vector similarity with metadata scores
- **Persistence**: Save and load indices with versioned format
- **Incremental Updates**: Add and delete vectors from indices
- **Deterministic**: All operations use seeded RNG for reproducibility
- **Benchmarks**: Comprehensive benchmark harness with recall/QPS metrics

## Repository Structure

```
/kairon/
  /python-ref/           # Pure Python reference implementation
    kairon/             # Main package
    examples/            # Usage examples
    tests/              # Test suite
  /bench/               # Benchmark scripts and datasets
  /docs/                # Design documentation
```

## Installation

```bash
cd python-ref
pip install -e .
```

## Index Types

### HNSW (Hierarchical Navigable Small World)

Fast approximate nearest neighbor search using multi-layer graphs. Recommended for high-dimensional data.

```python
index = HNSWIndex.build(points, M=16, ef_construct=200)
results = index.search(query, k=10, ef_search=100)
```

### KD-Tree

Balanced binary tree with dimension-based splits. Good for low-dimensional data (< 10 dimensions).

```python
from kairon import KDIndex

index = KDIndex.build(points, leaf_size=10)
results = index.search(query, k=10)
```

### IVF (Inverted File Index)

Coarse quantization with inverted lists. Efficient for very large datasets.

```python
from kairon import IVFIndex

index = IVFIndex.build(points, nlist=100, nprobe=10)
results = index.search(query, k=10, nprobe=10)
```

## Metadata and Hybrid Search

```python
# Add metadata to vectors
metadata = [
    {"severity": "P1", "service": "auth", "timestamp": 1680000000},
    {"severity": "P2", "service": "api", "timestamp": 1680001000},
    # ...
]
index.add_metadata(metadata)

# Filter by metadata
filters = {"severity": {"eq": "P1"}, "service": {"eq": "auth"}}
results = index.search(query, k=10, filters=filters)

# Hybrid search: combine vector similarity + metadata score
results = index.search(query, k=10, hybrid_weight=0.7)
```

## Benchmarks

Run benchmarks to evaluate performance:

```bash
cd bench
python run_bench.py --dataset synthetic --n 10000 --dim 128
```

This produces `bench_results.json` and visualization PNGs in `bench/output/`.

## Testing

```bash
cd python-ref
pytest tests/
```

All tests use deterministic seeds for reproducibility.

## Documentation

- [DESIGN.md](docs/DESIGN.md) - Architecture and design decisions
- [TUNING.md](docs/TUNING.md) - Tuning guide for production workloads
- [API.md](docs/API.md) - Complete API reference

## License

MIT

## References

- Malkov, Y. A., & Yashunin, D. A. (2018). Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. IEEE transactions on pattern analysis and machine intelligence.
- Jégou, H., Douze, M., & Schmid, C. (2010). Product quantization for nearest neighbor search. IEEE transactions on pattern analysis and machine intelligence.

