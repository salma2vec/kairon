"""
Kairon - A practical vector database from first principles.

This package provides implementations of HNSW, KD-Tree, and IVF indices
with support for metadata filtering and hybrid search.
"""

from kairon.index_base import Index, DistanceMetric
from kairon.hnsw import HNSWIndex
from kairon.kd import KDIndex, SplitStrategy
from kairon.ivf import IVFIndex

__all__ = [
    "Index",
    "DistanceMetric",
    "HNSWIndex",
    "KDIndex",
    "SplitStrategy",
    "IVFIndex",
]

__version__ = "0.1.0"
__all__ = [
    "Index",
    "DistanceMetric",
    "HNSWIndex",
    "KDIndex",
    "IVFIndex",
]

