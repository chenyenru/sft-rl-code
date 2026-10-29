"""The controller makes no Cloud Storage call: every bucket read or write runs on a TPU worker (CPU, no network).

User 2026-10-28: the vis-della controller sits outside Google Cloud, makes no GCS calls and downloads no outputs.
The TPU-side shell is run here against a fake gcloud, so these tests exercise the real scripts.
"""
import argparse
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import launch  # noqa: E402  pylint: disable=wrong-import-position
import supervisor  # noqa: E402  pylint: disable=wrong-import-position

NODE = dict(tpu_name='tpu-test', zone='us-east5-b', accelerator='v6e-64')
REAL_RUN = subprocess.run

FAKE_GCLOUD = r'''#!/bin/bash
echo "$*" >> "$FAKE/calls"
case "$1 $2 $3" in
  "storage buckets describe") cat "$FAKE/location" ;;
  "storage objects describe") grep -qxF "$4" "$FAKE/objects" ;;
  "storage cat"*) cat "$FAKE/metadata" ;;
  "storage cp"*) shift 2; echo "$*" >> "$FAKE/uploads" ;;
  "storage ls"*) cat "$FAKE/listing"; [ -s "$FAKE/listing" ] ;;
  *) exit 64 ;;
esac
'''


@pytest.fixture
def tpu(tmp_path, monkeypatch):
  """Fake TPU: rl.ssh runs the command under bash with a fake gcloud; records which worker ran what."""
  fake = tmp_path / 'fake'
  fake.mkdir()
  bin_dir = tmp_path / 'bin'
  bin_dir.mkdir()
  (bin_dir / 'gcloud').write_text(FAKE_GCLOUD)
  (bin_dir / 'gcloud').chmod(0o755)
  for name, text in (('location', 'US-EAST5\n'), ('objects', ''), ('metadata', 'meta'), ('listing', '')):
    (fake / name).write_text(text)
  run_dir = tmp_path / 'tpu-run'
  run_dir.mkdir()
  monkeypatch.setattr(launch, 'RUN', str(run_dir))
  workers = []

  def ssh(command, worker='all', timeout=900, check=True, stdin=None, identity=None):
    assert identity == NODE
    workers.append(worker)
    return REAL_RUN(['bash', '-c', command], capture_output=True, text=True,
                    env={'PATH': f'{bin_dir}:/usr/bin:/bin', 'FAKE': str(fake)})

  def no_controller_storage(command, *args, **kwargs):
    assert 'storage' not in command, f'controller ran a Cloud Storage command: {command}'
    return REAL_RUN(command, *args, **kwargs)

  monkeypatch.setattr(launch.rl, 'ssh', ssh)
  monkeypatch.setattr(subprocess, 'run', no_controller_storage)
  return argparse.Namespace(fake=fake, run_dir=run_dir, workers=workers)


def test_object_exists_and_bucket_region_run_on_worker_0(tpu):
  (tpu.fake / 'objects').write_text('gs://b/ckpt/_METADATA\n')
  assert launch.object_exists('gs://b/ckpt/_METADATA', NODE) is True
  assert launch.object_exists('gs://b/other/_METADATA', NODE) is False
  assert launch.bucket_region('rebecca_east5', NODE) == 'us-east5'
  assert tpu.workers == [0, 0, 0]


def test_lost_ssh_raises_instead_of_reading_as_missing(tpu, monkeypatch):
  monkeypatch.setattr(launch.rl, 'ssh', lambda *a, **k: subprocess.CompletedProcess(a, 255, stdout='', stderr='lost'))
  with pytest.raises(RuntimeError, match='TPU command failed'):
    launch.object_exists('gs://b/ckpt/_METADATA', NODE)
  with pytest.raises(RuntimeError, match='TPU command failed'):
    launch.checkpoint_checksum('gs://b/ckpt/_CHECKPOINT_METADATA', NODE)


def test_checkpoint_checksum_is_computed_on_the_tpu(tpu):
  assert launch.checkpoint_checksum('gs://b/ckpt/_CHECKPOINT_METADATA', NODE) == \
      'sha256:' + hashlib.sha256(b'meta').hexdigest()
  assert 'storage cat gs://b/ckpt/_CHECKPOINT_METADATA' in (tpu.fake / 'calls').read_text()


def test_final_checkpoint_is_the_step_directory(tpu):
  out = launch.RECIPE['output']
  step_dir = f'{out["base_output_directory"]}/{out["run_name"]}/checkpoints/{supervisor.FINAL}'
  assert supervisor.final_checkpoint_exists(NODE) is None
  (tpu.fake / 'objects').write_text(step_dir + '/_CHECKPOINT_METADATA\n')
  assert supervisor.final_checkpoint_exists(NODE) == step_dir
  # The checksum reads that step's _CHECKPOINT_METADATA once, not a doubled path.
  assert "launch.checkpoint_checksum(uri + '/_CHECKPOINT_METADATA', node)" in (HERE / 'supervisor.py').read_text()


def collect(tpu, monkeypatch, hosts=2):
  for name in ('sft-worker.log', 'sft-worker-status.json', 'budget-cumulative-worker-0.json'):
    (Path(launch.RUN) / name).write_text('x')
  (tpu.run_dir / 'launch-state.json').write_text(json.dumps(dict(run_id='run-1234')))
  monkeypatch.setattr(launch, 'identity', lambda resource_id=None: NODE)
  monkeypatch.setattr(launch.rl, 'HOSTS', hosts, raising=False)  # identity() sets it at run time
  return launch.cmd_collect(argparse.Namespace(run_dir=str(tpu.run_dir)))


def test_collect_uploads_from_every_host_and_downloads_nothing(tpu, monkeypatch):
  out = launch.RECIPE['output']
  prefix = f'{out["base_output_directory"]}/{out["run_name"]}'
  (tpu.fake / 'listing').write_text(f'{prefix}/token-distribution/u0001.npz\n{prefix}/token-distribution/u0002.npz\n'
                                    f'{prefix}/token-distribution/README\n')
  receipt = collect(tpu, monkeypatch)
  assert receipt['bucket'] == f'{prefix}/run-outputs/run-1234'
  assert receipt['files_per_worker'] == [3, 3]
  assert receipt['token_distribution_files'] == 2
  uploads = (tpu.fake / 'uploads').read_text().splitlines()
  assert [line.split()[-1] for line in uploads] == [f'{prefix}/run-outputs/run-1234/worker-00/',
                                                    f'{prefix}/run-outputs/run-1234/worker-01/']
  assert tpu.workers == [0, 1, 0]
  # Only the small receipt is written on the controller; no output file came down.
  local = tpu.run_dir / 'outputs' / 'run-1234'
  assert sorted(p.name for p in local.iterdir()) == ['collect-receipt.json']


def test_collect_with_no_token_files_records_zero(tpu, monkeypatch):
  assert collect(tpu, monkeypatch, hosts=1)['token_distribution_files'] == 0


def test_collect_refuses_a_bucket_in_another_region(tpu, monkeypatch):
  (tpu.fake / 'location').write_text('EUROPE-WEST4\n')
  with pytest.raises(RuntimeError, match='REGION_MISMATCH'):
    collect(tpu, monkeypatch)
  assert not (tpu.fake / 'uploads').exists()


def test_sources_build_no_controller_side_storage_command():
  """No `['gcloud', 'storage', ...]` argument list remains: storage commands exist only inside TPU shell text."""
  for name in ('launch.py', 'supervisor.py'):
    for node in ast.walk(ast.parse((HERE / name).read_text())):
      if isinstance(node, ast.List) and len(node.elts) >= 2:
        head = [e.value for e in node.elts[:2] if isinstance(e, ast.Constant)]
        assert head != ['gcloud', 'storage'], f'{name}:{node.lineno} builds a controller-side storage command'


def test_every_recipe_layout_has_a_host_count():
  """rl.per_worker sizes by rl.HOSTS_BY_ACCELERATOR; the europe-west4 v6e-16 (4 hosts) is not in rl's own table."""
  for accelerator, layout in launch.RECIPE['layouts'].items():
    assert launch.rl.hosts(dict(accelerator=accelerator)) == layout['processes']
  assert launch.rl.hosts(dict(accelerator='v6e-16')) == 4
