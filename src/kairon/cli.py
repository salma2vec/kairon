"""JSON command-line interface for bounded search and reproducible experiments."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
from . import Index, HNSWIndex, IVFIndex, KDIndex, SearchBudget
from .calibration import calibrate, EmpiricalPolicy, _cases


def read_json(path):
    path = Path(path)
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError('input exceeds 32 MiB limit')
    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError('duplicate JSON key')
            value[key] = item
        return value
    def invalid(value):
        raise ValueError('nonfinite JSON number')
    return json.loads(path.read_text(), object_pairs_hook=pairs, parse_constant=invalid)


def write_json(data, path=None):
    payload = json.dumps(data, indent=2, allow_nan=False) + '\n'
    if path is None:
        print(payload, end='')
        return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.')
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(json.dumps({'output': str(path)}))


def main(argv=None):
    parser = argparse.ArgumentParser(prog='kairon')
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('build'); build.add_argument('input'); build.add_argument('--kind', choices=['hnsw', 'ivf', 'kd'], default='hnsw'); build.add_argument('--output', required=True); build.add_argument('--seed', type=int, default=42)
    for name in ['query', 'calibrate', 'audit']:
        cmd = sub.add_parser(name); cmd.add_argument('index'); cmd.add_argument('queries'); cmd.add_argument('--output')
        if name == 'query':
            cmd.add_argument('--strategy', choices=['auto', 'exact', 'graph', 'ivf'], default='auto'); cmd.add_argument('--max-distances', type=int); cmd.add_argument('--max-expansions', type=int)
        elif name == 'calibrate':
            cmd.add_argument('--budgets', type=int, nargs='+', required=True); cmd.add_argument('--strategy', choices=['graph', 'ivf', 'exact'], default='graph'); cmd.add_argument('--target-recall', type=float, default=.95)
        else:
            cmd.add_argument('--policy', required=True)
    bench = sub.add_parser('benchmark'); bench.add_argument('--output', required=True); bench.add_argument('--seed', type=int, default=20261215); bench.add_argument('--size', type=int, default=160)
    args = parser.parse_args(argv)
    try:
        if args.command == 'build':
            data = read_json(args.input)
            if not isinstance(data, dict) or not set(data) <= {'vectors', 'ids', 'metadata'} or 'vectors' not in data:
                raise ValueError('build input fields are vectors, ids and metadata')
            cls = {'hnsw': HNSWIndex, 'ivf': IVFIndex, 'kd': KDIndex}[args.kind]
            index = cls.build(data['vectors'], ids=data.get('ids'), seed=args.seed)
            if 'metadata' in data:
                index.add_metadata(data['metadata'])
            index.save(args.output)
            print(json.dumps({'output': args.output, 'vectors': index.ntotal, 'type': type(index).__name__}))
        elif args.command == 'benchmark':
            from .benchmark import run_suite
            report = run_suite(args.output, seed=args.seed, size=args.size)
            print(json.dumps({'output': args.output, 'rows': report['rows'], 'exact_oracle_mismatches': report['exact_oracle_mismatches'], 'budget_violations': report['budget_violations']}))
        else:
            index = Index.load(args.index)
            cases = read_json(args.queries)
            if args.command == 'query':
                cases = _cases(index, cases)
                rows = [{'id': case['id'], **index.search_report(case['query'], case['k'], filters=case['filters'], strategy=args.strategy,
                         budget=SearchBudget(args.max_distances, args.max_expansions)).to_dict()} for case in cases]
                write_json({'queries': rows}, args.output)
            elif args.command == 'calibrate':
                policy = calibrate(index, cases, args.budgets, strategy=args.strategy, target_recall=args.target_recall)
                write_json(policy.to_dict(), args.output)
            else:
                policy = EmpiricalPolicy.from_dict(read_json(args.policy))
                write_json(policy.audit(index, cases), args.output)
        return 0
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as error:
        print(json.dumps({'error': str(error)}), file=sys.stderr)
        return 2
