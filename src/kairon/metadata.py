"""JSON metadata, composable predicates, and explicit cost-based hybrid ranking."""
from collections import defaultdict
from copy import deepcopy
import json
import math


class MetadataStore:
    def __init__(self):
        self.metadata = {}
        self.indexed_fields = set()
        self.inverted_index = defaultdict(lambda: defaultdict(set))

    @staticmethod
    def _checked(metadata):
        if not isinstance(metadata, dict) or any(not isinstance(k, str) for k in metadata):
            raise ValueError("metadata must be a dictionary with string keys")
        json.dumps(metadata, allow_nan=False)
        return deepcopy(metadata)

    def add(self, id, metadata):
        metadata = self._checked(metadata)
        self.delete(id)
        self.metadata[id] = metadata
        for field in self.indexed_fields:
            value = metadata.get(field)
            if field in metadata and isinstance(value, (str, int, float, bool, type(None))):
                self.inverted_index[field][value].add(id)

    def add_batch(self, ids, metadata_list):
        ids, metadata_list = list(ids), list(metadata_list)
        if len(ids) != len(metadata_list):
            raise ValueError("metadata length mismatch")
        checked = [self._checked(m) for m in metadata_list]
        for id, metadata in zip(ids, checked):
            self.add(id, metadata)

    def get(self, id):
        return deepcopy(self.metadata.get(id))

    def delete(self, id):
        previous = self.metadata.pop(id, None)
        if previous is not None:
            for field in self.indexed_fields:
                for matches in self.inverted_index[field].values():
                    matches.discard(id)

    def enable_indexing(self, field):
        if not isinstance(field, str):
            raise ValueError("index field must be a string")
        self.indexed_fields.add(field)
        self.reindex_all()

    def reindex_all(self):
        self.inverted_index = defaultdict(lambda: defaultdict(set))
        for id, metadata in self.metadata.items():
            for field in self.indexed_fields:
                value = metadata.get(field)
                if field in metadata and isinstance(value, (str, int, float, bool, type(None))):
                    self.inverted_index[field][value].add(id)

    def filter_ids(self, filter_expr, candidate_ids=None):
        ids = set(self.metadata) if candidate_ids is None else set(candidate_ids)
        return FilterEvaluator(self.metadata, self.inverted_index).evaluate(filter_expr, ids)

    def to_dict(self):
        return {"metadata": deepcopy(self.metadata), "indexed_fields": sorted(self.indexed_fields)}

    @classmethod
    def from_dict(cls, data):
        store = cls()
        for key, metadata in data["metadata"].items():
            store.add(int(key), metadata)
        for field in data.get("indexed_fields", []):
            store.enable_indexing(field)
        return store


class FilterEvaluator:
    OPERATORS = {"eq", "ne", "gt", "gte", "lt", "lte", "prefix", "in"}

    def __init__(self, metadata, inverted_index):
        self.metadata, self.inverted_index = metadata, inverted_index

    @classmethod
    def validate(cls, expr):
        if not isinstance(expr, dict):
            raise ValueError("filter must be a dictionary")
        for field, predicate in expr.items():
            if field in {"and", "or"}:
                if not isinstance(predicate, list):
                    raise ValueError("and/or operands must be lists")
                for child in predicate:
                    cls.validate(child)
            elif field == "not":
                cls.validate(predicate)
            elif isinstance(predicate, dict):
                if not predicate or not set(predicate) <= cls.OPERATORS:
                    raise ValueError("unknown or empty filter predicate")
                for op, value in predicate.items():
                    if op in {"gt", "gte", "lt", "lte"} and (type(value) not in (int, float) or not math.isfinite(value)):
                        raise ValueError("range operands must be finite numbers")
                    if op == "prefix" and not isinstance(value, str):
                        raise ValueError("prefix needs a string")
                    if op == "in" and not isinstance(value, (list, tuple)):
                        raise ValueError("in needs a list")

    def evaluate(self, expr, candidate_ids):
        self.validate(expr)
        candidates = set(candidate_ids)
        result = set(candidates)
        for field, predicate in expr.items():
            if field == "and":
                matched = set(candidates)
                for child in predicate:
                    matched &= self.evaluate(child, candidates)
            elif field == "or":
                matched = set()
                for child in predicate:
                    matched |= self.evaluate(child, candidates)
            elif field == "not":
                matched = candidates - self.evaluate(predicate, candidates)
            else:
                pred = predicate if isinstance(predicate, dict) else {"eq": predicate}
                matched = self._evaluate_field_predicate(field, pred, candidates)
            result &= matched
        return result

    def _evaluate_field_predicate(self, field, predicate, candidates):
        result = set()
        if set(predicate) == {"eq"} and field in self.inverted_index and isinstance(predicate["eq"], (str, int, float, bool, type(None))):
            return candidates & self.inverted_index[field].get(predicate["eq"], set())
        for id in candidates:
            meta = self.metadata.get(id, {})
            if field not in meta:
                continue
            value = meta[field]
            matched = True
            for op, target in predicate.items():
                if op == "eq":
                    good = value == target
                elif op == "ne":
                    good = value != target
                elif op == "in":
                    good = value in target
                elif op == "prefix":
                    good = isinstance(value, str) and value.startswith(target)
                else:
                    if type(value) not in (int, float):
                        good = False
                    else:
                        good = {"gt": lambda: value > target, "gte": lambda: value >= target,
                                "lt": lambda: value < target, "lte": lambda: value <= target}[op]()
                matched = matched and good
            if matched:
                result.add(id)
        return result


def hybrid_score(vector_dist, metadata_score, vector_weight=0.7, normalize=True):
    """Lower is better. Metadata 'score' is a cost, not positive relevance.

    The legacy heuristic clips squared/vector distance at 100 and metadata cost
    at one. It is intentionally explicit rather than a learned ranking model.
    """
    values = (vector_dist, metadata_score, vector_weight)
    if any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError("hybrid costs and weight must be finite numbers")
    if vector_dist < 0 or not 0 <= vector_weight <= 1:
        raise ValueError("distance must be nonnegative and weight must be in [0,1]")
    metadata_norm = max(0.0, min(1.0, metadata_score)) if normalize else metadata_score
    return vector_weight * min(vector_dist / 100.0, 1.0) + (1.0 - vector_weight) * metadata_norm
