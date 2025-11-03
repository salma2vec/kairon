from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Tuple, Any
import numpy as np
from enum import Enum


class DistanceMetric(Enum):
    Base class for all vector indices.

    All indices implement this interface, ensuring consistent API across
    different indexing strategies.
