"""entry.CheckpointPinner (user 2026-12-13 'Yes, keep every 10th'; 2026-12-14 'Pin every 20th step', plus every 50th for
rl_auto_eval): the tests below run with periods=(10,) unless they say otherwise; finalized RL checkpoint weights are
server-side copied to rl-eval-pins/<run>/<step>/ with a PINNED marker written last; other steps, unfinalized steps and
steps vanishing mid-listing are left alone; errors never escape. A fake google-cloud-storage client; no bucket touched.
  python3 -I -m pytest -q test_checkpoint_pinner.py
"""
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import entry  # noqa: E402  pylint: disable=wrong-import-position

GS = 'gs:' + '//'
B = 'rebecca_east5'
OUT = GS + B + '/olmicro-label-budget/rl'
RUN = 'olmicro27b-x'
CK = f'olmicro-label-budget/rl/{RUN}/checkpoints/actor'
PINS = f'olmicro-label-budget/rl-eval-pins/{RUN}'


class Store:
  def __init__(self):
    self.objs = {}            # name -> size
    self.rewrites = 0
    self.partial_once = set()  # names whose first rewrite call returns a token (a large object)

  def add_step(self, step, finalized=True, params=3):
    # the OCDBT layout of a real actor checkpoint (two writer processes), plus `params` data files for process 0
    mp = f'{CK}/{step}/model_params'
    for f in ('_METADATA', 'manifest.ocdbt', 'commit_success.txt', '_sharding', 'array_metadatas/process_0',
              'array_metadatas/process_1', 'ocdbt.process_0/manifest.ocdbt', 'ocdbt.process_1/manifest.ocdbt',
              'ocdbt.process_1/d/aa'):
      self.objs[f'{mp}/{f}'] = 10
    for i in range(params):
      self.objs[f'{mp}/ocdbt.process_0/d/part{i}'] = 100 + i
    self.objs[f'{CK}/{step}/optimizer_state/x'] = 999
    self.objs[f'{CK}/{step}/_CHECKPOINT_METADATA'] = 7
    if finalized:
      self.objs[f'{CK}/{step}/commit_success.txt'] = 1


class Blob:
  def __init__(self, store, name, size=None):
    self.store, self.name, self.size = store, name, size

  def exists(self, timeout=None):
    return self.name in self.store.objs

  def rewrite(self, src, token=None, timeout=None):
    self.store.rewrites += 1
    if src.name not in self.store.objs:
      raise FileNotFoundError(src.name)
    if src.name in self.store.partial_once and token is None:
      return 'tok', 0, src.size
    self.store.objs[self.name] = self.store.objs[src.name]
    return None, src.size, src.size

  def reload(self, timeout=None):
    self.size = self.store.objs.get(self.name)

  def upload_from_string(self, text, content_type=None, timeout=None):
    self.store.objs[self.name] = len(text)
    self.text = text


class Bucket:
  def __init__(self, store):
    self.store = store

  def blob(self, name):
    return Blob(self.store, name)


class Client:
  def __init__(self, store):
    self.store = store

  def bucket(self, name):
    assert name == B
    return Bucket(self.store)

  def list_blobs(self, bucket, prefix='', timeout=None, delimiter=None):
    assert bucket == B
    names = [(n, s) for n, s in sorted(self.store.objs.items()) if n.startswith(prefix)]
    if delimiter is None:
      return [Blob(self.store, n, s) for n, s in names]
    self.store.delimited = getattr(self.store, 'delimited', 0) + 1
    return Listing([Blob(self.store, n, s) for n, s in names if delimiter not in n[len(prefix):]],
                   {prefix + n[len(prefix):].split(delimiter)[0] + delimiter for n, _ in names
                    if delimiter in n[len(prefix):]})


class Listing:
  """Like google.api_core's HTTPIterator for a delimited listing: prefixes fill in only as pages are read."""
  def __init__(self, blobs, prefixes):
    self._blobs, self._all, self.prefixes = blobs, prefixes, set()

  def __iter__(self):
    yield from self._blobs
    self.prefixes |= self._all


def pinner(store, **kw):
  return entry.CheckpointPinner(f'{OUT}/{RUN}/checkpoints/actor', f'{GS}{B}/{PINS}', client=Client(store),
                                is_lead=lambda: True, poll_s=0, **{'periods': (10,), **kw})


def test_pins_every_tenth_finalized_step_weights_only():
  s = Store()
  p = pinner(s)
  for st in (9, 10, 11, 20, 30):   # steps arrive one at a time, polled in between, as in a run
    s.add_step(st, finalized=(st != 30))
    p.poll_once()
  pinned = sorted(n for n in s.objs if n.startswith(PINS))
  want = sorted([n.replace(CK, PINS, 1) for n in s.objs if n.startswith(CK)
                 and int(n[len(CK) + 1:].split('/')[0]) in (10, 20) and '/optimizer_state/' not in n]
                + [f'{PINS}/10/PINNED', f'{PINS}/20/PINNED'])
  assert pinned == want
  assert not any('optimizer_state' in n for n in pinned)   # weights only
  assert p.done == {10, 20} and p.errors == 0 and not p.missed


def test_a_step_older_than_the_two_newest_is_never_copied():
  s = Store()
  for st in (10, 11, 12):   # the pinner first looks after 12 finalized: 10 may be mid-prune
    s.add_step(st)
  p = pinner(s)
  p.poll_once()
  assert not any(n.startswith(PINS) for n in s.objs) and p.missed == {10} and 10 not in p.done


def test_marker_written_last_and_existing_marker_skips():
  s = Store()
  s.add_step(10)
  p = pinner(s)
  order = []
  real = Blob.upload_from_string

  def track(self, text, content_type=None, timeout=None):
    order.append(('marker', sorted(n for n in self.store.objs if n.startswith(PINS))))
    real(self, text, content_type, timeout)
  Blob.upload_from_string = track
  try:
    p.poll_once()
  finally:
    Blob.upload_from_string = real
  assert len(order[0][1]) == 14   # all 14 objects copied before the marker
  n = s.rewrites
  p2 = pinner(s)   # a new launch: the marker makes it skip without copying
  p2.poll_once()
  assert s.rewrites == n and p2.done == {10}


def test_large_object_rewrite_token_loop():
  s = Store()
  s.add_step(10)
  s.partial_once = {f'{CK}/10/model_params/ocdbt.process_0/d/part0'}
  p = pinner(s)
  p.poll_once()
  assert f'{PINS}/10/PINNED' in s.objs and s.rewrites == 15   # 14 objects, one needed a second call


def test_step_vanishing_mid_copy_leaves_no_marker_and_no_exception():
  s = Store()
  s.add_step(10)
  p = pinner(s)
  real = Blob.rewrite

  def vanish(self, src, token=None, timeout=None):
    if src.name.endswith('part1'):
      for k in [k for k in s.objs if k.startswith(f'{CK}/10/')]:
        del s.objs[k]
    return real(self, src, token, timeout)
  Blob.rewrite = vanish
  try:
    p.poll_once()
  finally:
    Blob.rewrite = real
  assert f'{PINS}/10/PINNED' not in s.objs and p.errors == 1 and 10 not in p.done


def test_incomplete_listing_writes_nothing():
  s = Store()
  s.add_step(10)
  del s.objs[f'{CK}/10/_CHECKPOINT_METADATA']   # being deleted: commit marker listed, metadata gone
  p = pinner(s)
  p.poll_once()
  assert not any(n.startswith(PINS) for n in s.objs) and p.errors == 0 and 10 not in p.done


def test_size_mismatch_is_an_error_without_marker(monkeypatch):
  s = Store()
  s.add_step(10)
  p = pinner(s)
  monkeypatch.setattr(Blob, 'reload', lambda self, timeout=None: setattr(self, 'size', -1))
  p.poll_once()
  assert f'{PINS}/10/PINNED' not in s.objs and p.errors == 1


def test_bad_paths_and_other_bucket_refused():
  with pytest.raises(ValueError):
    entry.CheckpointPinner('/local/ckpt', f'{GS}{B}/{PINS}')
  with pytest.raises(ValueError):
    entry.CheckpointPinner(f'{OUT}/{RUN}/checkpoints/actor', f'{GS}rebecca_central1/{PINS}')


def test_install_paths(monkeypatch):
  started = []
  monkeypatch.setattr(entry.CheckpointPinner, 'start', lambda self: started.append((self.bucket_name, self.ckpt, self.pins)) or True)
  p = entry.install_checkpoint_pinner({'OUTPUT': OUT, 'RUN_NAME': RUN})
  assert started == [(B, CK, PINS)] and p is not None
  assert entry.install_checkpoint_pinner({'OUTPUT': '/tmp/x', 'RUN_NAME': RUN}) is None
  assert entry.install_checkpoint_pinner({'OUTPUT': OUT}) is None


def test_not_lead_does_not_start():
  s = Store()
  p = entry.CheckpointPinner(f'{OUT}/{RUN}/checkpoints/actor', f'{GS}{B}/{PINS}', client=Client(s), is_lead=lambda: False)
  assert p.start() is False and p.thread is None


def test_prune_during_copy_is_caught_before_the_commit_marker():
  s = Store()
  s.add_step(10, params=4)
  p = pinner(s)
  real = Blob.rewrite
  copied = []

  def prune_copied(self, src, token=None, timeout=None):
    r = real(self, src, token, timeout)
    copied.append(src.name)
    first = f'{CK}/10/model_params/ocdbt.process_0/d/part0'
    if first in copied and len(copied) == copied.index(first) + 2:   # part0 already copied, then the prune removes it
      s.objs.pop(first, None)
    return r
  Blob.rewrite = prune_copied
  try:
    p.poll_once()
  finally:
    Blob.rewrite = real
  assert f'{PINS}/10/PINNED' not in s.objs and 10 not in p.done and p.errors == 1
  assert f'{PINS}/10/commit_success.txt' not in s.objs   # caught by the listing comparison, before the commit marker
  assert f'{PINS}/10/model_params/commit_success.txt' not in s.objs   # nor the item's own marker


def test_step_two_newer_commits_during_the_copy_is_not_pinned():
  s = Store()
  s.add_step(10)
  s.add_step(11)
  p = pinner(s)
  real = Blob.rewrite

  def commit_12(self, src, token=None, timeout=None):
    if f'{CK}/12/commit_success.txt' not in s.objs:
      s.add_step(12)   # step 12 commits mid-copy: a prune of 10 may begin at any moment
    return real(self, src, token, timeout)
  Blob.rewrite = commit_12
  try:
    p.poll_once()
  finally:
    Blob.rewrite = real
  assert f'{PINS}/10/PINNED' not in s.objs and f'{PINS}/10/commit_success.txt' not in s.objs and p.errors == 1


def test_an_earlier_launch_pin_is_not_logged_as_missed():
  s = Store()
  p = pinner(s)
  s.add_step(10)
  p.poll_once()
  for st in (11, 12):
    s.add_step(st)
  p2 = pinner(s)   # a relaunch sees 10 outside the newest two but already pinned
  p2.poll_once()
  assert p2.done == {10} and not p2.missed


def test_commit_marker_copied_last():
  s = Store()
  s.add_step(10)
  p = pinner(s)
  order = []
  real = Blob.rewrite

  def track(self, src, token=None, timeout=None):
    order.append(src.name.rsplit('/10/', 1)[1])
    return real(self, src, token, timeout)
  Blob.rewrite = track
  try:
    p.poll_once()
  finally:
    Blob.rewrite = real
  assert order[-3:] == ['model_params/commit_success.txt', '_CHECKPOINT_METADATA', 'commit_success.txt']
  assert all(o.startswith('model_params/') and not o.endswith('commit_success.txt') for o in order[:-3])


def test_start_registers_no_exit_hook_and_close_stops(monkeypatch):
  import atexit
  hooks = []
  monkeypatch.setattr(atexit, 'register', lambda *a, **k: hooks.append(a))
  s = Store()
  p = entry.CheckpointPinner(f'{OUT}/{RUN}/checkpoints/actor', f'{GS}{B}/{PINS}', client=Client(s),
                             is_lead=lambda: True, poll_s=3600)
  assert p.start() is True and hooks == []
  p.close()
  p.thread.join(timeout=5)
  assert not p.thread.is_alive()


@pytest.mark.parametrize('gone', ['model_params/_METADATA', 'model_params/manifest.ocdbt', 'model_params/_sharding',
                                  'model_params/commit_success.txt', 'model_params/ocdbt.process_1/d/aa'])
def test_missing_index_file_before_the_first_listing_is_not_pinned(gone):
  s = Store()
  s.add_step(10)
  del s.objs[f'{CK}/10/{gone}']   # a prune that began before the pinner looked
  p = pinner(s)
  p.poll_once()
  assert not any(n.startswith(PINS) for n in s.objs) and 10 not in p.done


def test_a_host_with_no_shards_does_not_block_the_pin():
  s = Store()
  s.add_step(10)
  for f in ('ocdbt.process_1/manifest.ocdbt', 'ocdbt.process_1/d/aa'):   # process 1 wrote metadata only
    del s.objs[f'{CK}/10/model_params/{f}']
  p = pinner(s)
  p.poll_once()
  assert f'{PINS}/10/PINNED' in s.objs and p.done == {10}


def test_complete_copy_whose_marker_upload_failed_is_recovered_on_relaunch(monkeypatch):
  s = Store()
  s.add_step(10)
  p = pinner(s)
  real = Blob.upload_from_string

  def fail_marker(self, text, content_type=None, timeout=None):
    raise OSError('upload failed')
  monkeypatch.setattr(Blob, 'upload_from_string', fail_marker)
  p.poll_once()
  assert f'{PINS}/10/commit_success.txt' in s.objs and f'{PINS}/10/PINNED' not in s.objs
  monkeypatch.setattr(Blob, 'upload_from_string', real)
  for st in (11, 12):
    s.add_step(st)
  p2 = pinner(s)
  p2.poll_once()
  assert f'{PINS}/10/PINNED' in s.objs and p2.done == {10} and not p2.missed


def test_finalized_steps_uses_one_delimited_listing():
  store = Store()
  for st in (8, 9, 10):
    store.add_step(st)
  store.add_step(11, finalized=False)
  p = pinner(store)
  assert p.finalized_steps(Client(store).bucket(B)) == {8, 9, 10}
  assert store.delimited == 1


def test_default_periods_keep_every_20th_and_50th():
  assert entry.CheckpointPinner.PERIODS == (20, 50)
  store = Store()
  p = pinner(store, periods=None)
  for st in range(10, 110, 10):
    store.add_step(st)
    p.poll_once()
  assert p.done == {20, 40, 50, 60, 80, 100} and p.errors == 0


def test_auto_eval_period_is_pinned():
  import re
  src = open(os.path.join(HERE, '..', '..', 'tpu-parity', 'tools', 'rl_auto_eval.py')).read()
  period = int(re.search(r'^PERIOD, POLL_S, MAX_RUNNING, MAX_LAUNCHES = (\d+),', src, re.M).group(1))
  assert any(period % q == 0 for q in entry.CheckpointPinner.PERIODS)


def test_legacy_tenth_copy_gets_its_marker_but_no_new_copy():
  store = Store()
  store.add_step(30)
  pinner(store).pin(Client(store).bucket(B), 30)          # an old every-10th copy ...
  del store.objs[f'{PINS}/30/PINNED']                     # ... whose PINNED upload failed
  store.add_step(70)
  n = store.rewrites
  p = pinner(store, periods=None)
  p.poll_once()
  assert f'{PINS}/30/PINNED' in store.objs and store.rewrites == n
  assert not any(k.startswith(f'{PINS}/70/') for k in store.objs) and not p.missed and p.errors == 0
