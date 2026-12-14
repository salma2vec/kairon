"""Atomic, versioned JSON checkpoints; no pickle or executable payloads."""
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from .metadata import MetadataStore


def save_index(index, path):
    data = {"format": "kairon-json", "version": 1, "type": type(index).__name__,
            "parameters": index._parameters(), "next_id": index._next_id,
            "ids": list(index.vectors),
            "vectors": [vector.tolist() for vector in index.vectors.values()],
            "metadata": index.metadata_store.to_dict(), "structure": index._dump_structure()}
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_index(path, index_type=None):
    from .hnsw import HNSWIndex
    from .kd import KDIndex
    from .ivf import IVFIndex
    classes = {c.__name__: c for c in (HNSWIndex, KDIndex, IVFIndex)}
    aliases = {"hnsw": "HNSWIndex", "kd": "KDIndex", "ivf": "IVFIndex"}
    with open(path, encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or data.get("format") != "kairon-json" or data.get("version") != 1 or data.get("type") not in classes:
        raise ValueError("unsupported Kairon checkpoint format, version or type")
    if index_type and aliases.get(index_type, index_type) != data["type"]:
        raise ValueError("checkpoint index type mismatch")
    obj = classes[data["type"]](**data["parameters"])
    points = np.asarray(data["vectors"], dtype=np.float64)
    if not data["ids"]:
        if data["vectors"]:
            raise ValueError("vectors without IDs")
        points = np.empty((0, obj.d))
    points, ids = obj._prepare_add(points, data["ids"])
    for i, vector in zip(ids, points):
        obj._store(i, vector)
    if type(data["next_id"]) is not int or data["next_id"] < obj._next_id:
        raise ValueError("invalid next ID")
    obj._next_id = data["next_id"]
    obj.metadata_store = MetadataStore.from_dict(data["metadata"])
    if not set(obj.metadata_store.metadata) <= set(obj.vectors):
        raise ValueError("metadata references unknown vector IDs")
    obj._restore_structure(data["structure"])
    return obj


def save_hnsw_index(index, path):
    save_index(index, path)


def load_hnsw_index(path):
    return load_index(path, "hnsw")
