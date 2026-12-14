"""Seeded filter/correlation/lifecycle panel against an independent L2 oracle."""
from pathlib import Path
import csv
import hashlib
import json
import math
import platform
import time
import tempfile
import numpy as np
from . import HNSWIndex, IVFIndex, SearchBudget
from .calibration import index_fingerprint, calibrate


def oracle(index, query, k, eligible):
    values = [(i, math.fsum((float(x) - float(y)) ** 2 for x, y in zip(index.vectors[i], query)))
              for i in eligible]
    return sorted(values, key=lambda item: (item[1], item[0]))[:k]


def run_suite(output, *, seed=20261215, size=160):
    if size < 100:
        raise ValueError('size must be at least 100 for the selectivity panel')
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('benchmark output must be new or empty')
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(size, 6))
    points[:, 0] += np.linspace(-4, 4, size)
    ids = np.arange(size) * 7 + 11
    metadata = [{'rank': int(i)} for i in range(size)]
    graph = HNSWIndex.build(points, ids=ids, M=6, ef_construct=60, seed=seed)
    ivf = IVFIndex.build(points, ids=ids, nlist=10, seed=seed)
    indexes = {'graph': graph, 'ivf': ivf}
    for index in indexes.values():
        index.add_metadata(metadata, ids)
        index.metadata_store.enable_indexing('rank')
    cases = []
    for fraction in [.01, .1, .5, 1.]:
        count = max(1, int(size * fraction))
        for relation in ['aligned', 'opposed', 'independent']:
            origin = 0 if relation == 'aligned' else size - 1
            query = rng.normal(size=6) if relation == 'independent' else points[origin] + rng.normal(0, .15, 6)
            cases.append({'id': f'{fraction}:{relation}', 'fraction': fraction, 'relation': relation,
                          'count': count, 'query': query.tolist()})
    rows, fingerprints = [], {}
    with tempfile.TemporaryDirectory() as temporary:
        for phase in ['initial', 'upsert', 'delete', 'reopen']:
            if phase == 'upsert':
                replacement = rng.normal(2, 1.5, size=(20, 6))
                for index in indexes.values():
                    index.upsert(replacement, ids[:20])
            elif phase == 'delete':
                for index in indexes.values():
                    index.delete(ids[::9])
            elif phase == 'reopen':
                for name, index in list(indexes.items()):
                    path = Path(temporary) / f'{name}.json'; index.save(path)
                    indexes[name] = type(index).load(path)
            fingerprints[phase] = {name: index_fingerprint(index) for name, index in indexes.items()}
            for case in cases:
                for strategy in ['exact', 'graph', 'two_hop', 'ivf']:
                    index = indexes['ivf' if strategy == 'ivf' else 'graph']
                    eligible = {i for i in index.vectors if index.metadata_store.get(i)['rank'] < case['count']}
                    truth = oracle(index, case['query'], 5, eligible)
                    for budget in [16, 64, size + 10]:
                        before = time.perf_counter()
                        report = index.search_report(case['query'], 5, filters={'rank': {'lt': case['count']}},
                                                     strategy='graph' if strategy == 'two_hop' else strategy,
                                                     bridge_mode='two_hop' if strategy == 'two_hop' else 'score',
                                                     budget=SearchBudget(budget))
                        seconds = time.perf_counter() - before
                        truth_ids = {i for i, _ in truth}
                        hit = len(truth_ids & {i for i, _ in report.results}) / len(truth_ids) if truth_ids else 1.
                        if report.exact and [i for i, _ in report.results] != [i for i, _ in truth]:
                            raise AssertionError('an exact report disagreed with the independent oracle')
                        if report.stats['distance_evaluations'] > budget:
                            raise AssertionError('distance budget exceeded')
                        rows.append({'phase': phase, 'case': case['id'], 'selectivity_requested': case['fraction'],
                                     'eligible': len(eligible), 'correlation': case['relation'], 'strategy': strategy,
                                     'budget': budget, 'recall_at_5': hit, 'status': report.status,
                                     'distance_evaluations': report.stats['distance_evaluations'],
                                     'expansions': report.stats['expansions'], 'seconds': seconds,
                                     'result_ids': [i for i, _ in report.results], 'oracle_ids': [i for i, _ in truth]})
        # Freeze a policy on one query stream, audit a separate stream without retuning.
        index = indexes['graph']
        policy_cases = [{'id': f'cal-{i}', 'query': q.tolist(), 'k': 5} for i, q in enumerate(rng.normal(size=(8, 6)))]
        held_cases = [{'id': f'held-{i}', 'query': q.tolist(), 'k': 5} for i, q in enumerate(rng.normal(size=(8, 6)))]
        policy = calibrate(index, policy_cases, [16, 64, size], target_recall=.9)
        audit = policy.audit(index, held_cases)
    source_files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    protocol = {'version': 1, 'seed': seed, 'size': size, 'dimensions': 6, 'k': 5,
                'distribution': 'seeded Gaussian with ordered first-coordinate offset',
                'scope': 'small synthetic CPU panel; not a production latency or recall guarantee',
                'oracle': 'independent Python math.fsum squared L2 with external-ID ties',
                'phases': list(fingerprints), 'fingerprints': fingerprints, 'queries': cases,
                'policy_calibration_queries': policy_cases, 'policy_heldout_queries': held_cases,
                'python': platform.python_version(), 'numpy': np.__version__, 'source_sha256': source_files}
    groups = []
    for strategy in ['exact', 'graph', 'two_hop', 'ivf']:
        for budget in [16, 64, size + 10]:
            selected = [r for r in rows if r['strategy'] == strategy and r['budget'] == budget]
            groups.append({'strategy': strategy, 'budget': budget, 'queries': len(selected),
                           'mean_recall': float(np.mean([r['recall_at_5'] for r in selected])),
                           'minimum_recall': min(r['recall_at_5'] for r in selected),
                           'exact_reports': sum(r['status'] == 'exact' for r in selected),
                           'mean_distances': float(np.mean([r['distance_evaluations'] for r in selected]))})
    summary = {'rows': len(rows), 'exact_oracle_mismatches': 0, 'budget_violations': 0,
               'groups': groups, 'policy': policy.to_dict(), 'heldout_policy': audit}
    for name, content in [('protocol.json', protocol), ('rows.json', rows), ('summary.json', summary)]:
        (output / name).write_text(json.dumps(content, indent=2, allow_nan=False) + '\n')
    with (output / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(groups[0])); writer.writeheader(); writer.writerows(groups)
    return summary
