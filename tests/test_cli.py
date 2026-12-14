import json
import subprocess
import sys
from pathlib import Path


def run(*args):
    return subprocess.run([sys.executable, '-m', 'kairon', *map(str, args)], capture_output=True, text=True)


def test_build_query_calibrate_audit(tmp_path):
    corpus = tmp_path / 'corpus.json'; corpus.write_text(json.dumps({'vectors': [[0.], [2.], [4.]], 'ids': [20, 4, 8], 'metadata': [{'tag': 'a'}, {'tag': 'b'}, {'tag': 'a'}]}))
    index = tmp_path / 'index.json'
    assert run('build', corpus, '--kind', 'ivf', '--output', index).returncode == 0
    queries = tmp_path / 'queries.json'; queries.write_text('[{"id":"one","query":[1.0],"k":2}]')
    result = run('query', index, queries, '--strategy', 'exact', '--max-distances', 1)
    row = json.loads(result.stdout)['queries'][0]
    assert result.returncode == 0 and row['status'] == 'budget_exhausted'
    assert row['stats']['distance_evaluations'] == 1
    policy = tmp_path / 'policy.json'
    assert run('calibrate', index, queries, '--strategy', 'exact', '--budgets', 1, 3, '--output', policy).returncode == 0
    leaked = run('audit', index, queries, '--policy', policy)
    assert leaked.returncode == 2 and 'disjoint' in leaked.stderr
    queries.write_text('[{"id":"held","query":[3.0],"k":2}]')
    result = run('audit', index, queries, '--policy', policy)
    assert result.returncode == 0
    assert json.loads(result.stdout)['mean_recall'] == 1.


def test_invalid_json_no_output(tmp_path):
    source = tmp_path / 'bad.json'; source.write_text('{"vectors":[],"vectors":[[1]]}')
    output = tmp_path / 'index.json'
    result = run('build', source, '--output', output)
    assert result.returncode == 2 and 'duplicate' in result.stderr
    assert not output.exists()
