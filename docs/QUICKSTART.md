# Kairon Quick Start Guide

Get started with Kairon in 5 minutes.

## Installation

```bash
cd python-ref
pip install -e .
```

## Basic Usage

### 1. Simple Vector Search

```python
from kairon import HNSWIndex
import numpy as np

# Generate some vectors
np.random.seed(42)
points = np.random.randn(1000, 128).astype(np.float32)

# Build index
index = HNSWIndex.build(points, M=16, ef_construct=200)

# Search
query = np.random.randn(128).astype(np.float32)
results = index.search(query, k=10, ef_search=100)

print(f"Found {len(results)} neighbors:")
for i, (id, dist) in enumerate(results, 1):
    print(f"  {i}. ID={id}, distance={dist:.4f}")
```

### 2. With Metadata Filtering

```python
# Add metadata
metadata = [
    {"category": "tech", "priority": i % 3}
    for i in range(1000)
]
index.add_metadata(metadata)

# Enable fast filtering
index.metadata_store.enable_indexing("category")

# Search with filter
filters = {"category": {"eq": "tech"}}
results = index.search(query, k=10, filters=filters)
```

### 3. Hybrid Search

```python
# Combine vector similarity + metadata
results = index.search(
    query, 
    k=10, 
    hybrid_weight=0.7  # 70% vector, 30% metadata
)
```

### 4. Save and Load

```python
# Save
index.save("my_index.idx")

# Load
loaded = HNSWIndex.load("my_index.idx")
results = loaded.search(query, k=10)
```

### 5. Using Different Index Types

```python
from kairon import KDIndex, IVFIndex

# KD-Tree (for low dimensions)
kd = KDIndex.build(points, leaf_size=10)
results = kd.search(query, k=10)

# IVF (for large datasets)
ivf = IVFIndex.build(points, nlist=100, nprobe=10)
results = ivf.search(query, k=10, nprobe=10)
```

## Next Steps

- Read [API.md](API.md) for complete API reference
- Check [TUNING.md](TUNING.md) for performance tuning
- See [examples/](python-ref/examples/) for more demos



