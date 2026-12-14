"""entry.DurableMetrics default writer and first-event setup (Codex c20261212-053534): uploads go through
google-cloud-storage with a per-request timeout (a fake module here; no bucket is touched), and racing first events start
one writer and register one exit handler.

  python3 -I -m pytest -q test_durable_metrics_gcs.py
"""
import json
import os
import sys
import threading
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
pytest.importorskip('numpy')
import entry  # noqa: E402  pylint: disable=wrong-import-position

BUCKET = 'rebecca_east5'
ROOT = 'gs://' + BUCKET + '/olmicro-label-budget/rl/r1/metrics'


@pytest.fixture
def fake_storage(monkeypatch):
  uploads, clients = [], []

  class Blob:
    def __init__(self, bucket, name):
      self.bucket, self.name = bucket, name

    def upload_from_string(self, text, content_type=None, timeout=None):
      uploads.append(dict(bucket=self.bucket, name=self.name, text=text, content_type=content_type, timeout=timeout))

  class Bucket:
    def __init__(self, name):
      self.name = name

    def blob(self, name):
      return Blob(self.name, name)

  class Client:
    def __init__(self):
      clients.append(self)

    def bucket(self, name):
      return Bucket(name)

  storage = types.ModuleType('google.cloud.storage')
  storage.Client = Client
  cloud = types.ModuleType('google.cloud')
  cloud.storage = storage
  google = sys.modules.get('google') or types.ModuleType('google')
  monkeypatch.setitem(sys.modules, 'google', google)
  monkeypatch.setitem(sys.modules, 'google.cloud', cloud)
  monkeypatch.setitem(sys.modules, 'google.cloud.storage', storage)
  return uploads, clients


def test_default_writer_uses_google_cloud_storage_with_a_timeout(fake_storage):
  uploads, clients = fake_storage
  dm = entry.DurableMetrics(ROOT, 'r1', is_lead=lambda: True, flush_s=3600, launch='L1')
  dm.listener('rewards/train/mean', 0.5, step=3)
  dm.listener('rewards/train/mean', 0.6, step=4)
  dm.close(timeout=5)
  assert [(u['bucket'], u['name']) for u in uploads] == [
      (BUCKET, 'olmicro-label-budget/rl/r1/metrics/rollout_step/0000003.L1.json'),
      (BUCKET, 'olmicro-label-budget/rl/r1/metrics/rollout_step/0000004.L1.json')]
  assert all(u['timeout'] == 30 and u['content_type'] == 'application/json' for u in uploads)
  assert json.loads(uploads[0]['text'])['metrics'] == {'rewards/train/mean': 0.5}
  assert len(clients) == 1                         # one client, reused


def test_a_non_gs_root_is_reported_not_raised(fake_storage, capsys):
  uploads, _ = fake_storage
  dm = entry.DurableMetrics('/tmp/x', 'r1', is_lead=lambda: True, flush_s=3600, launch='L1')
  dm.listener('rewards/train/mean', 0.5, step=1)
  dm.flush()
  assert uploads == [] and 'not a gs:// path' in capsys.readouterr().out
  dm.active = False   # nothing to close


def test_racing_first_events_start_one_writer_and_one_exit_handler(monkeypatch):
  registered = []
  monkeypatch.setattr('atexit.register', registered.append)
  gate = threading.Barrier(8)
  calls = []

  def lead():
    calls.append(1)
    return True
  dm = entry.DurableMetrics(ROOT, 'r1', write=lambda p, t: None, is_lead=lead, flush_s=3600, launch='L1')
  before = {t.ident for t in threading.enumerate() if t.name == 'olmicro-metrics'}

  def fire(i):
    gate.wait()
    dm.listener('rewards/train/mean', float(i), step=i)
  threads = [threading.Thread(target=fire, args=(i,)) for i in range(8)]
  for t in threads:
    t.start()
  for t in threads:
    t.join()
  assert len(registered) == 1 and len(calls) == 1 and dm.active is True
  assert len([t for t in threading.enumerate() if t.name == 'olmicro-metrics' and t.ident not in before]) == 1
  dm.close(timeout=5)
