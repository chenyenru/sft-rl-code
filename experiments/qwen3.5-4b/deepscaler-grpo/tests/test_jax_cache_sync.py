"""Host-local JAX cache seeded by manifest (CPU, no network: the bucket and gcloud are faked).

The fake bucket has no list method, so any listing from the worker side fails the test.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'worker'))
import jax_cache_sync as jcs  # pylint: disable=wrong-import-position
import launch  # pylint: disable=wrong-import-position

P = jcs.PREFIX


class NotFound(Exception):
  code = 404


class PreconditionFailed(Exception):
  code = 412


class Bucket:
  """In-memory objects {name: (bytes, generation)}; ops records every request as (method, name)."""

  def __init__(self):
    self.objects, self.ops, self.next_generation = {}, [], 1000
    self.before_write = None  # hook to simulate a concurrent writer

  def blob(self, name):
    return Blob(self, name)

  def put(self, name, data):
    self.next_generation += 1
    self.objects[name] = (data, self.next_generation)
    return self.next_generation

  def writes(self):
    return [o for o in self.ops if o[0].startswith('upload')]


class Blob:

  def __init__(self, bucket, name):
    self.bucket, self.name, self.generation = bucket, name, None

  def _get(self, method):
    self.bucket.ops.append((method, self.name))
    if self.name not in self.bucket.objects:
      raise NotFound(self.name)
    data, self.generation = self.bucket.objects[self.name]
    return data

  def download_as_bytes(self, timeout=None):
    return self._get('download_as_bytes')

  def download_to_filename(self, path, timeout=None):
    Path(path).write_bytes(self._get('download_to_filename'))

  def reload(self, timeout=None):
    self._get('reload')

  def _upload(self, method, data, if_generation_match):
    self.bucket.ops.append((method, self.name))
    if self.bucket.before_write:
      hook, self.bucket.before_write = self.bucket.before_write, None
      hook()
    current = self.bucket.objects.get(self.name, (None, 0))[1]
    if if_generation_match is not None and if_generation_match != current:
      raise PreconditionFailed(self.name)
    self.generation = self.bucket.put(self.name, data)

  def upload_from_filename(self, path, if_generation_match=None, timeout=None):
    self._upload('upload_from_filename', Path(path).read_bytes(), if_generation_match)

  def upload_from_string(self, data, content_type=None, if_generation_match=None, timeout=None):
    self._upload('upload_from_string', data.encode() if isinstance(data, str) else data, if_generation_match)


def manifest(bucket):
  return json.loads(bucket.objects[f'{P}/{jcs.MANIFEST}'][0])['entries']


def write(d, name, data):
  d.mkdir(parents=True, exist_ok=True)
  (d / name).write_bytes(data)


def step(bucket, hosts, compiled=None):
  """One update: every host syncs down, process 0 writes `compiled` entries, worker 0 syncs up."""
  downs = [jcs.sync_down(bucket, h) for h in hosts]
  for name, data in (compiled or {}).items():
    write(hosts[0], name, data)
  return downs, jcs.sync_up(bucket, hosts[0], downs[0]['manifest_generation'], downs[0]['manifest'])


def test_first_step_publishes_then_hosts_fetch_then_steady_state_is_read_only(tmp_path):
  b = Bucket()
  hosts = [tmp_path / f'h{i}' for i in range(8)]
  downs, up = step(b, hosts, {'jit_train-aa-cache': b'A' * 10, 'jit_init-bb-cache': b'B' * 3})
  assert all(d['manifest_generation'] == 0 and d['fetched'] == [] for d in downs)
  assert up['uploaded'] == ['jit_init-bb-cache', 'jit_train-aa-cache']
  assert manifest(b) == {'jit_init-bb-cache': {'size': 3}, 'jit_train-aa-cache': {'size': 10}}
  assert b.objects[f'{P}/jit_train-aa-cache'][0] == b'A' * 10

  b.ops.clear()
  downs, up = step(b, hosts)
  assert downs[0]['fetched'] == [] and all(d['fetched'] == ['jit_init-bb-cache', 'jit_train-aa-cache'] for d in downs[1:])
  assert all((h / 'jit_train-aa-cache').read_bytes() == b'A' * 10 for h in hosts)
  assert up == dict(uploaded=[], manifest_generation=downs[0]['manifest_generation']) and b.writes() == []

  b.ops.clear()
  downs, up = step(b, hosts)
  # Steady state: one manifest GET per host, nothing else.
  assert b.ops == [('download_as_bytes', f'{P}/{jcs.MANIFEST}')] * 8
  assert all(d['fetched'] == [] and d['errors'] == {} and d['local_entries'] == 2 for d in downs)


def test_existing_object_is_not_rewritten_and_manifest_keeps_known_entries(tmp_path):
  b = Bucket()
  b.put(f'{P}/old-11-cache', b'old')
  b.put(f'{P}/{jcs.MANIFEST}', json.dumps(dict(entries={'old-11-cache': dict(size=3)})).encode())
  b.put(f'{P}/new-22-cache', b'NN')  # e.g. an upload that succeeded before the manifest write failed
  h = tmp_path / 'h0'
  down, up = step(b, [h], {'new-22-cache': b'NN', 'more-33-cache': b'M'})
  assert down[0]['fetched'] == ['old-11-cache']
  assert up['uploaded'] == ['more-33-cache']
  assert manifest(b) == {'more-33-cache': {'size': 1}, 'new-22-cache': {'size': 2}, 'old-11-cache': {'size': 3}}


def test_manifest_rewrite_is_compare_and_swap_and_merges(tmp_path):
  b = Bucket()
  h = tmp_path / 'h0'
  down = jcs.sync_down(b, h)
  write(h, 'mine-1-cache', b'x')

  def concurrent():  # e.g. a launch.py bootstrap racing worker 0
    b.put(f'{P}/{jcs.MANIFEST}', json.dumps(dict(entries={'theirs-2-cache': dict(size=5)})).encode())
  b.before_write = concurrent
  up = jcs.sync_up(b, h, down['manifest_generation'], down['manifest'])
  assert up['uploaded'] == ['mine-1-cache']
  assert manifest(b) == {'mine-1-cache': {'size': 1}, 'theirs-2-cache': {'size': 5}}
  assert up['manifest_generation'] == b.objects[f'{P}/{jcs.MANIFEST}'][1]


def test_bad_entries_are_reported_and_skipped(tmp_path):
  b = Bucket()
  b.put(f'{P}/good-1-cache', b'good')
  b.put(f'{P}/short-2-cache', b'sh')
  entries = {'good-1-cache': dict(size=4), 'short-2-cache': dict(size=9), 'gone-3-cache': dict(size=1),
             '../escape-cache': dict(size=1), 'sub/dir-cache': dict(size=1), 'k-atime': dict(size=8)}
  b.put(f'{P}/{jcs.MANIFEST}', json.dumps(dict(entries=entries)).encode())
  h = tmp_path / 'h1'
  down = jcs.sync_down(b, h)
  assert down['fetched'] == ['good-1-cache'] and sorted(down['errors']) == ['gone-3-cache', 'short-2-cache']
  assert sorted(p.name for p in h.iterdir()) == ['good-1-cache']  # no partial or temporary files
  assert not (tmp_path / 'escape-cache').exists()
  assert set(down['manifest']) == {'good-1-cache', 'short-2-cache', 'gone-3-cache'}


def test_only_finished_cache_entries_are_published(tmp_path):
  b = Bucket()
  h = tmp_path / 'h0'
  for name in ['k-1-cache', 'k-1-atime', '.lockfile', '.k-2-cache.77.tmp']:
    write(h, name, b'z')
  (h / 'dir-cache').mkdir()
  down = jcs.sync_down(b, h)
  assert jcs.sync_up(b, h, down['manifest_generation'], down['manifest'])['uploaded'] == ['k-1-cache']
  assert manifest(b) == {'k-1-cache': {'size': 1}}


def test_wrong_size_local_entry_is_replaced(tmp_path):
  b = Bucket()
  b.put(f'{P}/k-1-cache', b'full')
  b.put(f'{P}/{jcs.MANIFEST}', json.dumps(dict(entries={'k-1-cache': dict(size=4)})).encode())
  h = tmp_path / 'h3'
  write(h, 'k-1-cache', b'fu')  # truncated by an interrupted copy
  assert jcs.sync_down(b, h)['fetched'] == ['k-1-cache'] and (h / 'k-1-cache').read_bytes() == b'full'


def test_launch_and_worker_agree_on_cache_location():
  assert launch.JAX_CACHE_PREFIX == jcs.PREFIX
  assert launch.JAX_CACHE_ENTRY.pattern == jcs.ENTRY.pattern


class Gcloud:
  """Fake `gcloud storage` for launch.bootstrap_jax_cache_manifest."""

  def __init__(self, describe, listing='', cp_rc=0, cp_err=''):
    self.describe, self.listing, self.cp_rc, self.cp_err, self.calls, self.written = describe, listing, cp_rc, cp_err, [], None

  def __call__(self, cmd, **kw):
    self.calls.append(cmd[2])
    if cmd[2] == 'objects':
      return subprocess.CompletedProcess(cmd, *self.describe)
    if cmd[2] == 'ls':
      assert '-r' not in cmd and '**' not in cmd[-1]  # one delimited listing of the cache folder
      return subprocess.CompletedProcess(cmd, 0, self.listing, '')
    assert cmd[2] == 'cp' and '--if-generation-match=0' in cmd and cmd[-1].endswith('/MANIFEST.json')
    self.written = json.loads(Path(cmd[-2]).read_text())
    return subprocess.CompletedProcess(cmd, self.cp_rc, '', self.cp_err)


URL = f'gs://{launch.BUCKET}/{launch.JAX_CACHE_PREFIX}/'
MISSING = (1, '', f'ERROR: (gcloud.storage.objects.describe) {URL}MANIFEST.json not found: 404.')


def test_bootstrap_creates_manifest_from_listing_once(monkeypatch):
  listing = (f'  786432000  2026-10-12T03:05:11Z  {URL}jit_train_step-0f1e-cache\n'
             f'      12345  2026-10-12T03:05:12Z  {URL}jit__init-9a8b-cache\n'
             f'                                 {URL}sub/\n'
             f'TOTAL: 2 objects, 786444345 bytes (750 MiB)\n')
  g = Gcloud(MISSING, listing)
  monkeypatch.setattr(launch.subprocess, 'run', g)
  launch.bootstrap_jax_cache_manifest(log=lambda m: None)
  assert g.calls == ['objects', 'ls', 'cp']
  assert g.written['entries'] == {'jit__init-9a8b-cache': {'size': 12345}, 'jit_train_step-0f1e-cache': {'size': 786432000}}
  # The worker reads exactly this format.
  b = Bucket()
  b.put(f'{P}/{jcs.MANIFEST}', json.dumps(g.written).encode())
  assert jcs.read_manifest(b)[0] == {'jit__init-9a8b-cache': 12345, 'jit_train_step-0f1e-cache': 786432000}


def test_bootstrap_is_a_single_metadata_read_when_manifest_exists(monkeypatch):
  g = Gcloud((0, '1792300000000000\n', ''))
  monkeypatch.setattr(launch.subprocess, 'run', g)
  assert launch.bootstrap_jax_cache_manifest(log=lambda m: None) is None and g.calls == ['objects']


def test_bootstrap_tolerates_a_concurrent_create_and_fails_on_other_errors(monkeypatch):
  g = Gcloud(MISSING, '', cp_rc=1, cp_err='HTTPError 412: At least one of the pre-conditions you specified did not hold.')
  monkeypatch.setattr(launch.subprocess, 'run', g)
  assert launch.bootstrap_jax_cache_manifest(log=lambda m: None) is None
  monkeypatch.setattr(launch.subprocess, 'run', Gcloud((1, '', 'ERROR: 403 permission denied')))
  try:
    launch.bootstrap_jax_cache_manifest(log=lambda m: None)
    raise AssertionError('a failed manifest check must not look like a missing manifest')
  except RuntimeError as e:
    assert 'check failed' in str(e)


def test_worker_imports_are_tracked_and_cache_is_host_local():
  """Preflight: what agent.py imports from the bundle is committed (git archive stages only tracked files)."""
  import ast
  worker = HERE / 'worker'
  tracked = set(subprocess.run(['git', 'ls-files', '.'], cwd=worker, capture_output=True, text=True, check=True).stdout.split())
  source = (worker / 'agent.py').read_text()
  names = {a.name for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Import) for a in n.names}
  names |= {n.module for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ImportFrom) and n.module}
  local = {n for n in names if (worker / f'{n}.py').exists()}
  assert {'common', 'checkpoint_policy', 'jax_cache_sync'} <= local
  assert not [n for n in local if f'{n}.py' not in tracked]
  assert "JAX_COMPILATION_CACHE_DIR=str(JAX_CACHE)" in source and "JAX_CACHE=T/'jax-cache/trainer'" in source
  assert "JAX_COMPILATION_CACHE_DIR='gs://" not in source
