# KD-tree: Friedman et al. 1977
from typing import List, Optional, Dict, Tuple, Any
import numpy as np
from enum import Enum

from kairon.index_base import Index, DistanceMetric


class SplitStrategy(Enum):
    KD-Tree index for approximate nearest neighbor search.

    KD-Tree recursively partitions space by splitting along dimensions.
    Efficient for low-dimensional data (< 10 dims); suffers from curse of
    dimensionality in high dimensions.

    Parameters:
        leaf_size: Maximum points per leaf node (default: 10)
        split_strategy: How to choose split dimension (default: MEDIAN)
