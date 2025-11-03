# HNSW: Malkov & Yashunin 2018
from typing import List, Optional, Dict, Tuple, Any
import numpy as np
import heapq
from collections import defaultdict

from kairon.index_base import Index, DistanceMetric


class HNSWIndex(Index):
