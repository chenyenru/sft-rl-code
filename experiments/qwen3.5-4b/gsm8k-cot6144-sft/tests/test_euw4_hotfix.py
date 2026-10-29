"""The europe-west4 v6e-16 supervisor can select its slice and record completion (CPU, no TPU, no network)."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import launch  # noqa: E402  pylint: disable=wrong-import-position
import supervisor  # noqa: E402  pylint: disable=wrong-import-position


def test_every_recipe_layout_has_a_host_count():
  """rl.per_worker sizes by rl.HOSTS_BY_ACCELERATOR; the europe-west4 v6e-16 (4 hosts) is not in rl's own table."""
  for accelerator, layout in launch.RECIPE['layouts'].items():
    assert launch.rl.hosts(dict(accelerator=accelerator)) == layout['processes']
  assert launch.rl.hosts(dict(accelerator='v6e-16')) == 4


def test_completion_checksum_reads_the_metadata_object_once(monkeypatch):
  out = launch.RECIPE['output']
  metadata = f'{out["base_output_directory"]}/{out["run_name"]}/checkpoints/{supervisor.FINAL}/_CHECKPOINT_METADATA'
  read = []

  def run(cmd, **kwargs):
    read.append(cmd)
    return subprocess.CompletedProcess(cmd, 0 if metadata in cmd else 1, stdout=b'meta')
  monkeypatch.setattr(launch.subprocess, 'run', run)
  monkeypatch.setattr(supervisor.subprocess, 'run', run)
  uri = supervisor.final_checkpoint_exists()
  assert uri == metadata
  launch.checkpoint_checksum(uri)
  assert read[-1] == ['gcloud', 'storage', 'cat', metadata]
  assert "launch.checkpoint_checksum(uri)," in (HERE / 'supervisor.py').read_text()
