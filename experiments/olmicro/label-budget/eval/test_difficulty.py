"""difficulty_summary.py -> difficulty_merge.py on synthetic records (no bucket, no TPU): the packed table round-trips
through capped chunk reads, the checks refuse bad input, and the per-problem file and both figures are written.
  cd experiments/olmicro/label-budget/eval && uv run --no-project --with pytest,pandas,pyarrow,matplotlib,numpy python -I -m pytest -q test_difficulty.py
"""
import gzip
import hashlib
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import difficulty_merge as dm  # noqa: E402  pylint: disable=wrong-import-position
import difficulty_summary as ds  # noqa: E402  pylint: disable=wrong-import-position

SCHEMA, N, PARTS, MAXN = 'olmicro-base-difficulty-b20k-v1', 4, 2, 16384
CKPT = 'bucket/base/0/items'
SOURCES = ['cn_k12'] * 50 + ['olympiads'] * 30 + ['cn_contest'] * 10 + ['amc_aime'] * 10


def result_for(label, recs, sha):
  m = lambda xs: float(np.mean(xs))  # noqa: E731
  return dict(label=label, protocol=SCHEMA, checkpoint=CKPT, protocol_sha256=sha, summary={'b20k': dict(
      problems=len({r['problem_id'] for r in recs}), samples=len(recs), correct=sum(r['correct'] for r in recs),
      truncated=round(100 * m([not r['finished'] for r in recs]), 1),
      format_valid=round(100 * m([r['format_valid'] for r in recs]), 1),
      mean_new_tokens=round(m([r['new_tokens'] for r in recs])))})


@pytest.fixture
def world(tmp_path, monkeypatch):
  rng = np.random.default_rng(0)
  pool = pd.DataFrame(dict(problem_id=[f'{i:016x}' for i in range(120)], uuid='u', problem='p', answer='1',
                           source=SOURCES + ['cn_k12'] * 20, prompt_tokens=rng.integers(600, 900, 120)))
  pool['tokens'] = pool.prompt_tokens + rng.integers(500, 15000, 120)
  pool.to_parquet(tmp_path / 'pool.parquet')
  b = pool.iloc[:100]
  shas = [hashlib.sha256(f'proto{k}'.encode()).hexdigest() for k in range(PARTS)]
  labels = [dict(label=f'base-difficulty-b0k-p{k}', protocol_sha12=shas[k][:12]) for k in range(PARTS)]
  manifest = dict(pool=str(tmp_path / 'pool.parquet'),
                  pool_sha256=hashlib.sha256((tmp_path / 'pool.parquet').read_bytes()).hexdigest(), problems=100,
                  partitions=PARTS, n=N, ckpt=CKPT, labels=labels,
                  partition_of={pid: i % PARTS for i, pid in enumerate(b.problem_id)})
  (tmp_path / 'data').mkdir()
  (tmp_path / 'data' / 'manifest.json').write_text(json.dumps(manifest))
  blobs, truth = {}, {}
  for k in range(PARTS):
    recs = []
    for i, pid in enumerate(b.problem_id):
      if i % PARTS != k:
        continue
      for s in range(N):
        fin = bool(rng.random() < 0.8)
        cor = fin and bool(rng.random() < 0.4)
        recs.append(dict(id=f'{pid}#{s}', benchmark='b20k', problem_id=pid, sample=s, finished=fin,
                         new_tokens=int(rng.integers(100, MAXN)) if fin else MAXN, text='x',
                         format_valid=fin and bool(rng.random() < 0.5), correct=cor))
        truth.setdefault(pid, []).append(cor)
    blobs[f'pfx{k}/result.json'] = json.dumps(result_for(labels[k]['label'], recs, shas[k])).encode()
    blobs[f'pfx{k}/records.jsonl.gz'] = gzip.compress(('\n'.join(json.dumps(r) for r in recs[::-1]) + '\n').encode())
  monkeypatch.setattr(ds, 'cat', lambda url: blobs[url])
  monkeypatch.setattr(ds, 'CHUNK', 1000)   # several chunks even for this small table
  monkeypatch.setattr(dm, 'MIN_BIN', 3)
  return tmp_path, blobs, truth, labels


def run(monkeypatch, capsys, *argv):
  monkeypatch.setattr(sys, 'argv', ['difficulty_summary.py', *argv])
  rc = ds.main()
  return rc, capsys.readouterr().out.strip().splitlines()[-1]


def capture(tmp, monkeypatch, capsys, labels, name='capture.txt'):
  """pack, then every chunk, as the VM reads would be appended to one file."""
  rc, head = run(monkeypatch, capsys, 'pack', '--schema', SCHEMA, '--n', str(N), '--max-new', str(MAXN),
                 '--out', str(tmp / 'packed.b64'), *[f"{l['label']}=pfx{k}" for k, l in enumerate(labels)])
  lines = [head]
  if rc == 0:
    for i in range(int(head.split(' ')[3])):
      rc2, line = run(monkeypatch, capsys, 'chunk', str(tmp / 'packed.b64'), str(i))
      assert rc2 == 0 and len(line) < 65536
      lines.append(line)
  (tmp / name).write_text('\n'.join(lines) + '\n')
  return rc, head, tmp / name


def test_round_trip_and_outputs(world, monkeypatch, capsys):
  tmp, _, truth, labels = world
  rc, head, cap = capture(tmp, monkeypatch, capsys, labels)
  assert rc == 0 and head.startswith('DIFFSUM ') and int(head.split(' ')[3]) > 1
  monkeypatch.setattr(sys, 'argv', ['difficulty_merge.py', str(cap), str(tmp / 'data'), str(tmp / 'out')])
  dm.main()
  d = pd.read_parquet(tmp / 'out' / 'per_problem.parquet')
  assert len(d) == 100 and list(d.pool_row) == list(range(100))
  for r in d.itertuples():
    assert r.correct == ''.join('01'[x] for x in truth[r.problem_id]) and r.n_correct == sum(truth[r.problem_id])
    assert r.pass_rate == r.n_correct / N and r.trace_tokens == r.sft_tokens - r.prompt_tokens
  for f in ('difficulty_by_source.pdf', 'difficulty_vs_trace_length.pdf', 'per_problem.csv', 'summary.json'):
    assert (tmp / 'out' / f).stat().st_size > 0
  s = json.loads((tmp / 'out' / 'summary.json').read_text())
  assert s['rows']['All']['problems'] == 100 and set(s['rows']) == {'All', 'cn_k12', 'olympiads', 'cn_contest', 'amc_aime'}


@pytest.mark.parametrize('breakage', ['correct_count', 'missing_sample', 'unfinished_valid', 'float_sample', 'wrong_id',
                                      'nan_truncated', 'bool_correct'])
def test_pack_refuses_bad_records(world, monkeypatch, capsys, breakage):
  tmp, blobs, _, labels = world
  recs = [json.loads(l) for l in gzip.decompress(blobs['pfx1/records.jsonl.gz']).decode().splitlines()]
  if breakage == 'correct_count':
    res = json.loads(blobs['pfx0/result.json'])
    res['summary']['b20k']['correct'] += 1
    blobs['pfx0/result.json'] = json.dumps(res).encode()
  elif breakage in ('nan_truncated', 'bool_correct'):
    res = json.loads(blobs['pfx0/result.json'])
    if breakage == 'nan_truncated':
      res['summary']['b20k']['truncated'] = float('nan')
    else:
      res['summary']['b20k']['correct'] = False
    blobs['pfx0/result.json'] = json.dumps(res).encode()
  elif breakage == 'missing_sample':
    recs = recs[1:]
  elif breakage == 'unfinished_valid':
    r = next(r for r in recs if not r['finished'])
    r['format_valid'] = True
  elif breakage == 'float_sample':
    recs[0]['sample'] = float(recs[0]['sample'])
  elif breakage == 'wrong_id':
    recs[0]['id'] = 'other#0'
  blobs['pfx1/records.jsonl.gz'] = gzip.compress(('\n'.join(json.dumps(r) for r in recs) + '\n').encode())
  rc, head, _ = capture(tmp, monkeypatch, capsys, labels)
  assert rc == 1 and head.startswith('DIFFSUM_FAIL')


def test_merge_refuses_bad_captures(world, monkeypatch, capsys):
  tmp, blobs, _, labels = world
  _, head, cap = capture(tmp, monkeypatch, capsys, labels)
  lines = cap.read_text().splitlines()
  bad = tmp / 'bad.txt'
  for text in (
      '\n'.join([head.replace(head.split(' ')[1], '0' * 64)] + lines[1:]),   # wrong sha
      '\n'.join(lines[:-1]),                                                   # a chunk missing
      '\n'.join(lines + ['DIFFSUM_FAIL RuntimeError: later attempt']),        # a later failure wins
      '\n'.join(lines + [lines[1].replace('DIFFCHUNK 0 ', 'DIFFCHUNK 0 A')])):  # a chunk read twice, differently
    bad.write_text(text + '\n')
    with pytest.raises(SystemExit):
      dm.read_table(bad)
  # a failed chunk read followed by a good retry is fine, and so is a repeated identical chunk
  bad.write_text('\n'.join(lines[:-1] + ['DIFFCHUNK_FAIL OSError: x', lines[-1]]) + '\n')
  assert len(dm.read_table(bad)[1]) == 100
  # a repeated identical chunk is fine
  bad.write_text('\n'.join(lines + [lines[1]]) + '\n')
  meta, t = dm.read_table(bad)
  assert len(t) == 100
  manifest = json.loads((tmp / 'data' / 'manifest.json').read_text())
  # another checkpoint in result.json
  with pytest.raises(SystemExit):
    dm.check_meta({l: dict(m, checkpoint='bucket/other') for l, m in meta.items()}, manifest)
  for ps in (lambda m: m[:12], lambda m: m + 'x', lambda m: m.upper()):   # only the full lowercase sha256
    with pytest.raises(SystemExit):
      dm.check_meta({l: dict(m, protocol_sha256=ps(m['protocol_sha256'])) for l, m in meta.items()}, manifest)
  dm.check_meta(meta, manifest)
  # swapped partition labels: every problem under the other label
  t['label'] = t.label.map({labels[0]['label']: labels[1]['label'], labels[1]['label']: labels[0]['label']})
  with pytest.raises(SystemExit):
    dm.per_problem(t, manifest, pd.read_parquet(manifest['pool']))


def test_degenerate_traces_write_nothing(world, monkeypatch, capsys):
  tmp, _, _, labels = world
  _, _, cap = capture(tmp, monkeypatch, capsys, labels)
  manifest = json.loads((tmp / 'data' / 'manifest.json').read_text())
  pool = pd.read_parquet(manifest['pool'])
  pool['tokens'] = pool.prompt_tokens + 700
  pool.to_parquet(tmp / 'pool.parquet')
  manifest['pool_sha256'] = hashlib.sha256((tmp / 'pool.parquet').read_bytes()).hexdigest()
  (tmp / 'data' / 'manifest.json').write_text(json.dumps(manifest))
  (tmp / 'out').mkdir()
  (tmp / 'out' / 'summary.json').write_text('{"old": 1}')
  monkeypatch.setattr(sys, 'argv', ['difficulty_merge.py', str(cap), str(tmp / 'data'), str(tmp / 'out')])
  with pytest.raises(SystemExit):
    dm.main()
  assert (tmp / 'out' / 'summary.json').read_text() == '{"old": 1}' and not (tmp / 'out' / 'per_problem.csv').exists()
