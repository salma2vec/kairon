"""
Persistent storage for vector indices.

Implements versioned binary format with:
- Header containing schema version and metadata
- Vectors stored as numpy arrays (memory-mapped for large indices)
- Graph structures serialized efficiently
- Metadata store persisted alongside vectors

Format:
  [HEADER_SIZE: uint32]
  [HEADER: JSON with version, type, params]
  [VECTORS: numpy array serialized]
  [GRAPH: index-specific serialization]
  [METADATA: JSON serialization]
"""

import json
import struct
import numpy as np
from typing import Dict, Any, Optional
from pathlib import Path

# Current format version
STORAGE_VERSION = 1


def save_hnsw_index(index: "HNSWIndex", path: str) -> None:
    """
    Save HNSW index to disk.

    Format:
    - Header (JSON): version, type, dimensions, params
    - Vectors (numpy .npy format)
    - Graph structure (JSON): nodes, levels, entry_point
    - Metadata (JSON, optional)

    Args:
        index: HNSWIndex to save
        path: File path to save to
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    header = {
        "version": STORAGE_VERSION,
        "type": "hnsw",
        "d": index.d,
        "distance": index.distance.value,
        "seed": index.seed,
        "M": index.M,
        "ef_construct": index.ef_construct,
        "level_lambda": index.level_lambda,
        "max_level": index.max_level,
        "ntotal": index.ntotal,
        "next_id": index.next_id,
    }

    # Serialize vectors: id -> vector mapping
    vectors_data = {str(id): vector.tolist() for id, vector in index.vectors.items()}

    # Serialize graph: convert defaultdict to regular dict
    graph_data = {}
    for level, level_nodes in index.nodes.items():
        graph_data[str(level)] = {
            str(node_id): neighbors for node_id, neighbors in level_nodes.items()
        }

    graph_data["entry_point"] = index.entry_point
    graph_data["node_levels"] = {
        str(id): level for id, level in index.node_levels.items()
    }

    # Metadata if available
    metadata_data = None
    if hasattr(index, "metadata_store") and index.metadata_store:
        metadata_data = index.metadata_store.to_dict()

    # Write header first (as JSON)
    header_json = json.dumps(header, indent=2)
    header_bytes = header_json.encode("utf-8")
    header_size = len(header_bytes)

    with open(path, "wb") as f:
        # Write header size and header
        f.write(struct.pack(">I", header_size))  # Big-endian uint32
        f.write(header_bytes)

        # Write vectors (as JSON for now; could use numpy.savez for efficiency)
        vectors_json = json.dumps(vectors_data)
        vectors_bytes = vectors_json.encode("utf-8")
        f.write(struct.pack(">I", len(vectors_bytes)))
        f.write(vectors_bytes)

        # Write graph
        graph_json = json.dumps(graph_data)
        graph_bytes = graph_json.encode("utf-8")
        f.write(struct.pack(">I", len(graph_bytes)))
        f.write(graph_bytes)

        # Write metadata if present
        if metadata_data:
            metadata_json = json.dumps(metadata_data)
            metadata_bytes = metadata_json.encode("utf-8")
            f.write(struct.pack(">I", len(metadata_bytes)))
            f.write(metadata_bytes)
        else:
            f.write(struct.pack(">I", 0))  # Zero size indicates no metadata


def load_hnsw_index(path: str) -> "HNSWIndex":
    """
    Load HNSW index from disk.

    Args:
        path: File path to load from

    Returns:
        Loaded HNSWIndex instance
    """
    from kairon.hnsw import HNSWIndex
    from kairon.index_base import DistanceMetric

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Index file not found: {path}")

    with open(path, "rb") as f:
        # Read header
        header_size_bytes = f.read(4)
        if len(header_size_bytes) < 4:
            raise ValueError("Invalid index file: truncated header size")
        header_size = struct.unpack(">I", header_size_bytes)[0]

        header_json = f.read(header_size).decode("utf-8")
        header = json.loads(header_json)

        # Validate version
        if header["version"] != STORAGE_VERSION:
            raise ValueError(
                f"Unsupported storage version: {header['version']}, "
                f"expected {STORAGE_VERSION}"
            )

        if header["type"] != "hnsw":
            raise ValueError(f"Invalid index type: {header['type']}, expected 'hnsw'")

        # Read vectors
        vectors_size = struct.unpack(">I", f.read(4))[0]
        vectors_json = f.read(vectors_size).decode("utf-8")
        vectors_data = json.loads(vectors_json)

        # Read graph
        graph_size = struct.unpack(">I", f.read(4))[0]
        graph_json = f.read(graph_size).decode("utf-8")
        graph_data = json.loads(graph_json)

        # Read metadata (optional)
        metadata_size = struct.unpack(">I", f.read(4))[0]
        metadata_data = None
        if metadata_size > 0:
            metadata_json = f.read(metadata_size).decode("utf-8")
            metadata_data = json.loads(metadata_json)

    # Reconstruct index
    distance = DistanceMetric(header["distance"])
    index = HNSWIndex(
        d=header["d"],
        M=header["M"],
        ef_construct=header["ef_construct"],
        level_lambda=header["level_lambda"],
        max_level=header["max_level"],
        distance=distance,
        seed=header["seed"],
    )

    # Restore vectors
    index.vectors = {
        int(id): np.array(vector, dtype=np.float32)
        for id, vector in vectors_data.items()
    }

    # Restore graph
    from collections import defaultdict

    index.nodes = defaultdict(lambda: defaultdict(list))
    for level_str, level_nodes in graph_data.items():
        if level_str in ("entry_point", "node_levels"):
            continue
        level = int(level_str)
        for node_id_str, neighbors in level_nodes.items():
            node_id = int(node_id_str)
            index.nodes[level][node_id] = [int(n) for n in neighbors]

    index.entry_point = graph_data.get("entry_point")
    index.node_levels = {
        int(id): int(level) for id, level in graph_data.get("node_levels", {}).items()
    }

    index.ntotal = header["ntotal"]
    index.next_id = header.get("next_id", index.ntotal)

    # Restore metadata if present
    if metadata_data:
        from kairon.metadata import MetadataStore

        index.metadata_store = MetadataStore.from_dict(metadata_data)
    else:
        index.metadata_store = None

    return index


# Generic save/load wrappers
def save_index(index: "Index", path: str) -> None:
    """
    Save any index type to disk (delegates to type-specific save).

    Args:
        index: Index to save
        path: File path
    """
    from kairon.hnsw import HNSWIndex

    if isinstance(index, HNSWIndex):
        save_hnsw_index(index, path)
    else:
        raise NotImplementedError(f"Save not implemented for {type(index).__name__}")


def load_index(path: str, index_type: Optional[str] = None) -> "Index":
    """
    Load index from disk (auto-detects type from header).

    Args:
        path: File path
        index_type: Optional type hint (not needed, auto-detected)

    Returns:
        Loaded Index instance
    """
    # Peek at header to determine type
    path = Path(path)
    with open(path, "rb") as f:
        header_size = struct.unpack(">I", f.read(4))[0]
        header_json = f.read(header_size).decode("utf-8")
        header = json.loads(header_json)

    index_type_str = header.get("type", "hnsw")

    if index_type_str == "hnsw":
        return load_hnsw_index(path)
    else:
        raise NotImplementedError(f"Load not implemented for type: {index_type_str}")

