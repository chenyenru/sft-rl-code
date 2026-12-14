"""mh_eval.py without a TPU: key, part format, part index, shard assembly and commit, the committer thread, the plan
of a relaunch and the engine loop. The bucket is an in-memory fake of olmicro_eval.gs (gcloud storage cp/ls/cat).
  cd experiments/olmicro && uv run --no-project --with pytest --with numpy python -I -m pytest -q label-budget/eval/test_mh_eval.py
"""
import fnmatch
import json
import pathlib
import subprocess
import sys
import types

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'tpu-parity' / 'tools'))   # parity.py, step0_probe.py (staged beside it on hosts)
sys.path.insert(0, str(HERE))
import mh_eval as mh  # noqa: E402  pylint: disable=wrong-import-position
import olmicro_eval as oe  # noqa: E402  pylint: disable=wrong-import-position

MAX_NEW, EOS = 8, oe.EOS_ID
KEY = 'k' * 16


class FakeBucket:
  def __init__(self):
    self.objs = {}

  def gs(self, *cmd, check=True):
    args = [c for c in cmd if not c.startswith('-')]
    once = '--if-generation-match=0' in cmd
    rc, out, err = 0, '', ''
    if args[0] == 'cp':
      srcs, dst = args[1:-1], args[-1]
      for src in srcs:
        if dst.startswith('gs://'):
          d = dst.rstrip('/') + '/' + pathlib.Path(src).name if dst.endswith('/') else dst
          if once and d in self.objs:
            rc, err = 1, 'PreconditionFailed'
          else:
            self.objs[d] = pathlib.Path(src).read_bytes()
        elif src in self.objs:
          pathlib.Path(dst).write_bytes(self.objs[src])
        else:
          rc, err = 1, 'not found'
    elif args[0] == 'ls':
      hits = sorted(k for k in self.objs if fnmatch.fnmatch(k, args[1]))
      rc, out, err = (0, '\n'.join(hits) + '\n', '') if hits else (1, '', 'One or more URLs matched no objects.')
    elif args[0] == 'cat':
      if args[1] in self.objs:
        out = self.objs[args[1]].decode()
      else:
        rc, err = 1, 'not found'
    r = subprocess.CompletedProcess(cmd, rc, out, err)
    if check and rc:
      raise subprocess.CalledProcessError(rc, cmd, out, err)
    return r


def proto(shards=2):
  return dict(shards=shards, sampling=dict(max_new_tokens=MAX_NEW))


def make_reqs(n=6):
  return [(f'p{i // 2}#{i % 2}', 'math500', f'p{i // 2}', i % 2, [1, 2, 3]) for i in range(n)]


def line_for(q, toks=(5, 6), finish='stop'):
  toks = list(toks) + ([EOS] if finish == 'stop' else [])
  return mh.row_line(q, toks if finish == 'stop' else [7] * MAX_NEW, finish)


HEAD = dict(schema=mh.PART_SCHEMA, key=KEY, launch='20261206T000000Z-0000000a', engine_seed=10, synced_leaves=144,
            tp=16, ep=2, dp_attention=True, accelerator='v6e-32', versions={'vllm': 'x'})


@pytest.fixture
def env(tmp_path, monkeypatch):
  b = FakeBucket()
  monkeypatch.setattr(oe, 'gs', b.gs)
  monkeypatch.setattr(oe, 'key', lambda args: KEY)
  args = types.SimpleNamespace(out='gs://rebecca_central1/x/eval/lbl', label='lbl')
  wd = tmp_path / 'wd'
  wd.mkdir()
  monkeypatch.setattr(mh, 'log', lambda m: None)
  return b, args, wd


def test_row_line_is_olmicro_eval_format():
  q = ('a#0', 'aime26', 'a', 0, [1, 2])
  assert mh.row_line(q, [5, EOS], 'stop') == json.dumps(dict(id='a#0', benchmark='aime26', problem_id='a', sample=0,
                                                             prompt_tokens=2, tokens=[5, EOS], finish='stop'))


def test_key_parts_adds_this_file_and_layout(tmp_path, monkeypatch):
  monkeypatch.setattr(mh, '_BASE_KEY_PARTS', lambda *a: dict(files={'olmicro_eval.py': 'aa'}, hbm=0.8, max_num_seqs=256))
  (tmp_path / mh.MH_FILE).write_text('x')
  mh.key_parts.cache_clear()
  p = mh.key_parts(str(tmp_path), 'mt', 'ck', 'l', 'o')
  assert p['files'] == {'olmicro_eval.py': 'aa', mh.MH_FILE: oe.sha_file(tmp_path / mh.MH_FILE)}
  assert p['max_num_seqs'] == 64 and p['layout']['tp'] == 16 and p['layout']['accelerator'] == 'v6e-32'
  assert oe.key_parts is mh.key_parts
  mh.key_parts.cache_clear()


def test_part_round_trip_and_checks():
  lines = [line_for(q) for q in make_reqs(2)]
  head = dict(HEAD, seq=1, n=2, wall_s=3)
  blob = mh.part_blob(head, lines)
  name = mh.part_name(HEAD['launch'], 1, blob)
  assert mh.PART_RE.fullmatch(name)
  h, rows = mh.parse_part(name, blob, KEY)
  assert rows == lines and h['n'] == 2
  with pytest.raises(RuntimeError, match='hash'):
    mh.parse_part(name, blob + b'x', KEY)
  with pytest.raises(RuntimeError, match='key'):
    mh.parse_part(name, blob, 'other')


def test_index_part_earliest_wins_and_unknown_rows_fail():
  reqs = make_reqs(2)
  by_id = {q[0]: q for q in reqs}
  rows = {}
  mh.index_part(rows, 'p-a', HEAD, [line_for(reqs[0], (5,))], by_id, MAX_NEW)
  mh.index_part(rows, 'p-b', HEAD, [line_for(reqs[0], (6,)), line_for(reqs[1], finish='length')], by_id, MAX_NEW)
  assert rows[reqs[0][0]][1] == 'p-a' and rows[reqs[1][0]][1] == 'p-b'
  with pytest.raises(RuntimeError, match='no request'):
    mh.index_part(rows, 'p-c', HEAD, [line_for(('zz#0', 'math500', 'zz', 0, [1, 2, 3]))], by_id, MAX_NEW)
  with pytest.raises(RuntimeError):   # a row that fails olmicro_eval.check_rows (stop without EOS)
    mh.index_part(rows, 'p-d', HEAD, [mh.row_line(reqs[1], [5], 'stop')], by_id, MAX_NEW)


def test_todo_order_is_shard_major():
  reqs, p = make_reqs(6), proto(2)
  assert mh.todo_order(reqs, p, set(), set()) == [0, 2, 4, 1, 3, 5]
  assert mh.todo_order(reqs, p, {0}, {reqs[3][0]}) == [1, 5]


def test_commit_complete_assembles_shards_like_cmd_gen(env):
  b, args, wd = env
  reqs, p = make_reqs(6), proto(2)
  rows = {}
  by_id = {q[0]: q for q in reqs}
  mh.index_part(rows, 'p-1', dict(HEAD, engine_seed=1), [line_for(reqs[i]) for i in (4, 0)], by_id, MAX_NEW)
  mh.index_part(rows, 'p-2', dict(HEAD, engine_seed=2), [line_for(reqs[2], finish='length'), line_for(reqs[1])],
                by_id, MAX_NEW)
  assert mh.commit_complete(args, wd, p, reqs, rows, set()) == {0}     # shard 1 lacks rows 3 and 5
  data = (wd / oe.shard_name(0)).read_text().splitlines()
  assert [json.loads(l)['id'] for l in data] == [reqs[i][0] for i in (0, 2, 4)]
  meta = json.loads((wd / f'{oe.shard_name(0)}.meta.json').read_text())
  assert meta['sha256'] == oe.sha_file(wd / oe.shard_name(0)) and meta['n'] == 3 and meta['tp'] == 16
  assert meta['parts'] == ['p-1', 'p-2'] and meta['engine_seeds'] == [1, 2] and meta['accelerator'] == 'v6e-32'
  assert meta['new_tokens'] == 3 + MAX_NEW + 3
  assert set(oe.remote_done(args)) == {0}                                # committed as olmicro_eval commits a shard
  assert f"{args.out}/shard-00-{meta['sha256'][:16]}.jsonl" in b.objs
  assert mh.commit_complete(args, wd, p, reqs, rows, {0}) == set()


def test_commit_complete_refuses_mixed_runtimes(env):
  _, args, wd = env
  reqs, p = make_reqs(2), proto(1)
  rows = {}
  by_id = {q[0]: q for q in reqs}
  mh.index_part(rows, 'p-1', HEAD, [line_for(reqs[0])], by_id, MAX_NEW)
  mh.index_part(rows, 'p-2', dict(HEAD, versions={'vllm': 'y'}), [line_for(reqs[1])], by_id, MAX_NEW)
  with pytest.raises(RuntimeError, match='disagree'):
    mh.commit_complete(args, wd, p, reqs, rows, set())


def test_committer_then_relaunch_plan(env, monkeypatch):
  b, args, wd = env
  reqs, p = make_reqs(6), proto(2)
  c = mh.Committer(args, wd, p, reqs, {}, set(), dict(HEAD))
  c.seal([line_for(reqs[i]) for i in (0, 2)], 10)
  c.seal([line_for(reqs[i]) for i in (4, 1)], 10)
  c.finish()
  assert c.done == {0} and len([k for k in b.objs if '/parts/' in k]) == 2
  # a relaunch on a fresh VM: nothing local; the plan reads key.json/shards (olmicro_eval.sync_prefix) and the parts
  monkeypatch.setattr(oe, 'sync_prefix', lambda a, pp: [s for s in range(pp['shards']) if s not in oe.remote_done(a)])
  wd2 = wd.parent / 'wd2'
  wd2.mkdir()
  todo, rows, done = mh.plan(args, wd2, p, reqs)
  assert done == {0} and todo == [3, 5] and set(rows) == {reqs[i][0] for i in (0, 1, 2, 4)}
  # the relaunch finishes shard 1
  c2 = mh.Committer(args, wd2, p, reqs, rows, done, dict(HEAD, launch='20261206T010000Z-0000000b'))
  c2.seal([line_for(reqs[i]) for i in (5, 3)], 5)
  c2.finish()
  assert set(oe.remote_done(args)) == {0, 1}


def test_committer_error_surfaces(env, monkeypatch):
  _, args, wd = env
  monkeypatch.setattr(mh, 'upload_part', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('bucket down')))
  c = mh.Committer(args, wd, proto(2), make_reqs(2), {}, set(), dict(HEAD))
  c.seal([line_for(make_reqs(2)[0])], 1)
  with pytest.raises(RuntimeError, match='bucket down'):
    c.finish()


def test_upload_part_counts_an_existing_object_and_gives_up(env, monkeypatch):
  b, args, wd = env
  (wd / mh.PARTS).mkdir()
  (wd / mh.PARTS / 'n.jsonl').write_bytes(b'x')
  b.objs[f'{args.out}/{mh.PARTS}/n.jsonl'] = b'x'          # an earlier try landed: the create is refused
  mh.upload_part(args, wd, 'n.jsonl', sleep=lambda s: None)
  monkeypatch.setattr(mh, 'UPLOAD_TRIES', 2)
  monkeypatch.setattr(oe, 'gs', lambda *c, check=True: subprocess.CompletedProcess(c, 1, '', 'boom'))
  with pytest.raises(RuntimeError, match='not uploaded'):
    mh.upload_part(args, wd, 'n.jsonl', sleep=lambda s: None)


def test_run_engine_steps_until_done():
  class Eng:
    def __init__(self):
      self.steps = [[types.SimpleNamespace(finished=False, request_id='0')],
                    [types.SimpleNamespace(finished=True, request_id='1')],
                    [types.SimpleNamespace(finished=True, request_id='0')]]

    def has_unfinished_requests(self):
      return bool(self.steps)

    def step(self):
      return self.steps.pop(0)
  got, flushes = [], []
  n = mh.run_engine(Eng(), {'0': 7, '1': 9}, lambda i, o: got.append(i), flushes.append)
  assert n == 3 and got == [9, 7] and len(flushes) == 3


def test_agreed_flush():
  import numpy as np
  h = 'ab' * 32
  same = lambda v: np.stack([v] * 8)
  assert mh.agreed_flush(same, h, True, 32) is True and mh.agreed_flush(same, h, False, 32) is False

  def edit(fn):
    return lambda v: fn(np.stack([v] * 8))

  def differ(w):
    w[3, 0] += 1
    return w
  with pytest.raises(RuntimeError, match='disagree'):
    mh.agreed_flush(edit(differ), h, True, 32)

  def other_step(w):   # a host one step ahead, or in the final check while the others are periodic
    w[5, 4] += 1
    return w
  with pytest.raises(RuntimeError, match='disagree'):
    mh.agreed_flush(edit(other_step), h, False, 32)

  def p0_flags_only(w):   # only process 0's flush / abort flags count
    w[1:, -2:] = 0
    return w
  assert mh.agreed_flush(edit(p0_flags_only), h, True, 32) is True
  with pytest.raises(RuntimeError, match='aborted'):
    mh.agreed_flush(edit(p0_flags_only), h, False, 32, abort=True)


def test_run_engine_step_counter():
  class Eng:
    def __init__(self):
      self.left = 3

    def has_unfinished_requests(self):
      return self.left > 0

    def step(self):
      self.left -= 1
      return []
  ks = []
  mh.run_engine(Eng(), {}, None, ks.append)
  assert ks == [1, 2, 3]


def test_gen_requires_hash_seed(monkeypatch):
  monkeypatch.delenv('PYTHONHASHSEED', raising=False)
  with pytest.raises(RuntimeError, match='PYTHONHASHSEED'):
    mh.cmd_gen(types.SimpleNamespace(label='l'))
