"""Content-bound empirical budget selection and disjoint held-out auditing."""
from dataclasses import dataclass
import hashlib
import json
from numbers import Integral
import numpy as np
from .query import SearchBudget


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def index_fingerprint(index):
    """Hash vectors, predicates and search topology; this costs O(index size)."""
    return _digest({'type': type(index).__name__, 'parameters': index._parameters(),
                    'vectors': [[i, index.vectors[i].tolist()] for i in sorted(index.vectors)],
                    'metadata': index.metadata_store.to_dict(), 'structure': index._dump_structure()})


def _cases(index, cases):
    output = []
    ids, fingerprints = set(), set()
    for case in cases:
        if not isinstance(case, dict) or not set(case) <= {'id', 'query', 'k', 'filters'}:
            raise ValueError('case fields must be id, query, k and filters')
        if not isinstance(case.get('id'), str) or not case['id'] or case['id'] in ids:
            raise ValueError('case IDs must be unique nonempty strings')
        query, k = index._query(case['query'], case.get('k', 10))
        filters = case.get('filters')
        index.compile_filter({} if filters is None else filters)
        clean = {'query': query.tolist(), 'k': k, 'filters': filters}
        fingerprint = _digest(clean)
        if fingerprint in fingerprints:
            raise ValueError('duplicate query/filter/k payload in cases')
        ids.add(case['id']); fingerprints.add(fingerprint)
        output.append({'id': case['id'], **clean, 'fingerprint': fingerprint})
    if not output:
        raise ValueError('at least one query case is required')
    return output


def recall(results, exact):
    expected = {i for i, _ in exact}
    return len(expected & {i for i, _ in results}) / len(expected) if expected else 1.


@dataclass(frozen=True)
class EmpiricalPolicy:
    fingerprint: str
    strategy: str
    max_distances: int
    target_recall: float
    calibration_ids: tuple
    calibration_fingerprints: tuple
    evidence: tuple
    bridge_mode: str = 'two_hop'

    def to_dict(self):
        return {'format': 'kairon-empirical-policy', 'version': 1,
                'fingerprint': self.fingerprint, 'strategy': self.strategy,
                'max_distances': self.max_distances, 'target_recall': self.target_recall,
                'calibration_ids': list(self.calibration_ids),
                'calibration_fingerprints': list(self.calibration_fingerprints),
                'evidence': list(self.evidence), 'bridge_mode': self.bridge_mode,
                'scope': 'empirical calibration only; no future-query recall guarantee'}

    @classmethod
    def from_dict(cls, data):
        if data.get('format') != 'kairon-empirical-policy' or data.get('version') != 1:
            raise ValueError('unsupported policy format')
        if data.get('strategy') not in {'exact', 'graph', 'ivf'}:
            raise ValueError('invalid policy strategy')
        SearchBudget(data['max_distances'])
        if not 0 < data['target_recall'] <= 1:
            raise ValueError('invalid target recall')
        return cls(data['fingerprint'], data['strategy'], data['max_distances'], data['target_recall'],
                   tuple(data['calibration_ids']), tuple(data['calibration_fingerprints']),
                   tuple(data['evidence']), data['bridge_mode'])

    def _check(self, index):
        if index_fingerprint(index) != self.fingerprint:
            raise ValueError('index content or topology changed; recalibrate policy')

    def search(self, index, query, k=10, *, filters=None):
        self._check(index)
        return index.search_report(query, k, filters=filters, strategy=self.strategy,
                                   budget=SearchBudget(self.max_distances), bridge_mode=self.bridge_mode)

    def audit(self, index, cases):
        self._check(index)
        cases = _cases(index, cases)
        if ({c['id'] for c in cases} & set(self.calibration_ids)
                or {c['fingerprint'] for c in cases} & set(self.calibration_fingerprints)):
            raise ValueError('audit cases must be disjoint from calibration IDs and query payloads')
        rows = []
        for case in cases:
            report = index.search_report(case['query'], case['k'], filters=case['filters'], strategy=self.strategy,
                                         budget=SearchBudget(self.max_distances), bridge_mode=self.bridge_mode)
            exact = index.search_exact(case['query'], case['k'], filters=case['filters'])
            rows.append({'id': case['id'], 'recall': recall(report.results, exact.results),
                         'work': report.stats['distance_evaluations'], 'status': report.status})
        return {'scope': 'held-out empirical audit; no distribution-free recall guarantee',
                'queries': len(rows), 'mean_recall': float(np.mean([r['recall'] for r in rows])),
                'minimum_recall': min(r['recall'] for r in rows),
                'target_met_fraction': sum(r['recall'] >= self.target_recall for r in rows) / len(rows), 'rows': rows}


def calibrate(index, cases, budgets, *, strategy='graph', target_recall=.95, bridge_mode='two_hop'):
    if isinstance(target_recall, bool) or not isinstance(target_recall, (int, float)) or not 0 < target_recall <= 1:
        raise ValueError('target_recall must be in (0,1]')
    budgets = list(budgets)
    if not budgets or any(isinstance(b, bool) or not isinstance(b, Integral) or b < 0 for b in budgets):
        raise ValueError('budgets must be nonempty nonnegative integers')
    cases = _cases(index, cases)
    truth = {c['id']: index.search_exact(c['query'], c['k'], filters=c['filters']).results for c in cases}
    evidence = []
    selected = None
    for limit in sorted(set(int(b) for b in budgets)):
        rows = []
        for case in cases:
            report = index.search_report(case['query'], case['k'], filters=case['filters'], strategy=strategy,
                                         budget=SearchBudget(limit), bridge_mode=bridge_mode)
            rows.append({'id': case['id'], 'recall': recall(report.results, truth[case['id']]),
                         'work': report.stats['distance_evaluations'], 'status': report.status})
        evidence.append({'budget': limit, 'rows': rows})
        if selected is None and all(r['recall'] >= target_recall for r in rows):
            selected = limit
    if selected is None:
        raise ValueError('no tested budget met the recall target on every calibration query')
    return EmpiricalPolicy(index_fingerprint(index), strategy, selected, float(target_recall),
                           tuple(c['id'] for c in cases), tuple(c['fingerprint'] for c in cases),
                           tuple(evidence), bridge_mode)
