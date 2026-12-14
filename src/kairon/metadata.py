"""JSON metadata, composable predicates, and explicit cost-based hybrid ranking."""
from collections import defaultdict
from copy import deepcopy
import json
import math
import hashlib
from dataclasses import dataclass


def _scalar_key(value):
    # JSON booleans are not numeric labels; Python's True == 1 must not merge postings.
    if value is None:
        return ("null", None)
    if isinstance(value, bool):
        return ("boolean", value)
    if isinstance(value, (int, float)):
        return ("number", value)
    if isinstance(value, str):
        return ("string", value)
    return None


def _equal(first, second):
    a, b = _scalar_key(first), _scalar_key(second)
    if a is not None or b is not None:
        return a == b
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(_equal(a, b) for a, b in zip(first, second))
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(_equal(first[k], second[k]) for k in first)
    return False


class StaleFilterError(ValueError):
    pass


@dataclass(frozen=True)
class FilterPlan:
    expression_json: str
    ids: frozenset
    owner: int
    index_revision: int
    metadata_revision: int
    indexed_lookups: int
    metadata_rows_tested: int

    @property
    def expression(self):
        return json.loads(self.expression_json)

    def check(self, index):
        if (id(index) != self.owner or index.revision != self.index_revision
                or index.metadata_store.revision != self.metadata_revision):
            raise StaleFilterError("compiled filter belongs to a different or changed index")
        return self.ids

    def to_dict(self):
        return {"expression": self.expression,
                "expression_sha256": hashlib.sha256(self.expression_json.encode()).hexdigest(),
                "eligible": len(self.ids), "index_revision": self.index_revision,
                "metadata_revision": self.metadata_revision, "indexed_lookups": self.indexed_lookups,
                "metadata_rows_tested": self.metadata_rows_tested}


def compile_filter(index, expression):
    canonical = json.dumps(expression, sort_keys=True, separators=(",", ":"), allow_nan=False)
    ids, stats = index.metadata_store.filter_ids_with_stats(json.loads(canonical), set(index.vectors))
    return FilterPlan(canonical, frozenset(ids), id(index), index.revision,
                      index.metadata_store.revision, **stats)


class MetadataStore:
    def __init__(self):
        self.metadata = {}
        self.indexed_fields = set()
        self.inverted_index = defaultdict(lambda: defaultdict(set))
        self.revision = 0

    @staticmethod
    def _checked(metadata):
        if not isinstance(metadata, dict) or any(not isinstance(k, str) for k in metadata):
            raise ValueError("metadata must be a dictionary with string keys")
        return json.loads(json.dumps(metadata, allow_nan=False))

    def add(self, id, metadata):
        metadata = self._checked(metadata)
        self.delete(id)
        self.metadata[id] = metadata
        self.revision += 1
        for field in self.indexed_fields:
            value = metadata.get(field)
            key = _scalar_key(value)
            if field in metadata and key is not None:
                self.inverted_index[field][key].add(id)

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
            self.revision += 1
            for field in self.indexed_fields:
                for matches in self.inverted_index[field].values():
                    matches.discard(id)

    def enable_indexing(self, field):
        if not isinstance(field, str):
            raise ValueError("index field must be a string")
        self.indexed_fields.add(field)
        self.reindex_all()
        self.revision += 1

    def reindex_all(self):
        self.inverted_index = defaultdict(lambda: defaultdict(set))
        for id, metadata in self.metadata.items():
            for field in self.indexed_fields:
                value = metadata.get(field)
                key = _scalar_key(value)
                if field in metadata and key is not None:
                    self.inverted_index[field][key].add(id)

    def filter_ids(self, filter_expr, candidate_ids=None):
        return self.filter_ids_with_stats(filter_expr, candidate_ids)[0]

    def filter_ids_with_stats(self, filter_expr, candidate_ids=None):
        ids = set(self.metadata) if candidate_ids is None else set(candidate_ids)
        evaluator = FilterEvaluator(self.metadata, self.inverted_index)
        matched = evaluator.evaluate(filter_expr, ids)
        return matched, dict(evaluator.statistics)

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
        self.statistics = {"indexed_lookups": 0, "metadata_rows_tested": 0}

    @classmethod
    def validate(cls, expr, depth=0):
        if depth > 32:
            raise ValueError("filter expression exceeds 32 nested levels")
        if not isinstance(expr, dict):
            raise ValueError("filter must be a dictionary")
        for field, predicate in expr.items():
            if field in {"and", "or"}:
                if not isinstance(predicate, list):
                    raise ValueError("and/or operands must be lists")
                for child in predicate:
                    cls.validate(child, depth + 1)
            elif field == "not":
                cls.validate(predicate, depth + 1)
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
        if set(predicate) == {"eq"} and field in self.inverted_index and _scalar_key(predicate["eq"]) is not None:
            self.statistics["indexed_lookups"] += 1
            return candidates & self.inverted_index[field].get(_scalar_key(predicate["eq"]), set())
        for id in candidates:
            self.statistics["metadata_rows_tested"] += 1
            meta = self.metadata.get(id, {})
            if field not in meta:
                continue
            value = meta[field]
            matched = True
            for op, target in predicate.items():
                if op == "eq":
                    good = _equal(value, target)
                elif op == "ne":
                    good = not _equal(value, target)
                elif op == "in":
                    good = any(_equal(value, item) for item in target)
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
