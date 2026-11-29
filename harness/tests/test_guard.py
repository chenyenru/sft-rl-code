import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from hxlib import guard  # pylint: disable=wrong-import-position
from hxlib import store  # pylint: disable=wrong-import-position

CFG = dict(user='rebecca', buckets={'rebecca_east5': 'us-east5'},
           protected_units=['jobman-all-ongoing-recovery.service', 'jobman-board.service'])
STATE_DIR = str(store.REPO / 'experiments/x/runs/r1')
REG = {'x': dict(unit='x.service', status_path=f'{STATE_DIR}/supervisor-status.json')}


def ctx(orch=False, active=None):
  return guard.Ctx(cfg=CFG, reg=REG, orchestrator=orch, cwd=str(store.REPO), active_units=active or {'x.service': 'active'})


def decide(cmd, orch=False, **kw):
  r = guard.check('Bash', {'command': cmd}, ctx(orch, **kw))
  return r[0] if r else None


SSH = 'gcloud compute tpus tpu-vm ssh rebecca-v6e-32-a --zone={z} --worker=0 --command "{c}"'


@pytest.mark.parametrize('cmd', [
    'gcloud storage cp gs://rebecca_east5/a.json .',
    'gsutil -m cp -r gs://rebecca_east5/x /tmp/x',
    'gcloud storage ls gs://rebecca_east5/',
    'cd /tmp && gcloud storage cat gs://rebecca_east5/README.md | head -5',
    'gcsfuse rebecca_east5 /mnt/b',
    'python3 -c "from google.cloud import storage; storage.Client()"',
])
def test_controller_never_touches_buckets(cmd):
  assert decide(cmd) == 'deny'


def test_in_region_bucket_work_on_tpu_is_allowed():
  assert decide(SSH.format(z='us-east5-b', c='gcloud storage cp /tmp/out.json gs://rebecca_east5/out.json')) is None
  assert decide(SSH.format(z='us-east5-a', c='gcloud storage ls gs://rebecca_east5/data/summary.json')) is None


def test_cross_region_from_tpu_is_denied():
  r = guard.check('Bash', {'command': SSH.format(z='europe-west4-a', c='gcloud storage cp gs://rebecca_east5/ckpt /tmp/c')}, ctx())
  assert r[0] == 'deny' and 'Cross-region' in r[1]


def test_unknown_bucket_is_denied():
  assert decide(SSH.format(z='us-east5-b', c='gsutil cp /tmp/a gs://someone_else_eu/a')) == 'deny'


def test_ssh_without_zone_cannot_touch_buckets():
  assert decide('gcloud compute tpus tpu-vm ssh n --worker=0 --command "gcloud storage cp /tmp/a gs://rebecca_east5/a"') == 'deny'


def test_bucket_to_bucket_is_denied_even_in_region():
  r = guard.check('Bash', {'command': SSH.format(z='us-east5-b', c='gcloud storage cp gs://rebecca_east5/a gs://rebecca_east5/b')}, ctx())
  assert r[0] == 'deny' and 'Bucket-to-bucket' in r[1]


def test_bucket_delete_asks_interactive_denies_headless():
  c = SSH.format(z='us-east5-b', c='gcloud storage rm -r gs://rebecca_east5/old')
  assert decide(c) == 'ask'
  assert decide(c, orch=True) == 'deny'


def test_bucket_create_rules():
  assert decide('gcloud storage buckets create gs://rebecca-data --location=US') == 'deny'
  assert decide('gcloud storage buckets create gs://data --location=us-east5 --soft-delete-duration=0') == 'deny'
  assert decide('gcloud storage buckets create gs://rebecca-data --location=us-east5') == 'deny'  # soft delete on
  assert decide('gcloud storage buckets create gs://rebecca-data --location=us-east5 --soft-delete-duration=0') == 'ask'


def test_tpu_naming_and_provisioning():
  assert decide('gcloud compute tpus tpu-vm create mytpu --zone=us-east5-b --accelerator-type=v6e-32 --version=x') == 'deny'
  assert decide('gcloud alpha compute tpus tpu-vm create rebecca-v6e-32-exp --zone=us-east5-b --accelerator-type=v6e-32') == 'ask'
  assert decide('gcloud compute tpus tpu-vm create rebecca-v6e-32-exp --zone=us-east5-b --accelerator-type=v6e-32', orch=True) == 'deny'
  assert decide('gcloud compute tpus queued-resources delete q1 --zone=us-east5-b') == 'ask'


def test_tpu_ssh_without_bucket_is_fine():
  assert decide(SSH.format(z='us-east5-b', c='nvidia-smi; ps aux | grep python')) is None
  assert decide('gcloud compute tpus tpu-vm list --zone=us-east5-b') is None


def test_jobman_holds():
  assert decide('jobman queue stop v6e32-east5') == 'ask'
  assert decide('jobman queue stop v6e32-east5', orch=True) == 'deny'
  assert decide('jobman cancel rebecca-j-123', orch=True) == 'deny'
  assert decide('jobman board status --json') is None
  assert decide('~/.local/bin/jobman status') is None


@pytest.mark.parametrize('cmd', [
    'huggingface-cli upload me/model ./ckpt',
    'hf upload me/model .',
    'python3 -c "m.push_to_hub(\'me/x\')"',
    'python3 -c "from huggingface_hub import HfApi; HfApi().upload_folder(folder_path=\'.\', repo_id=\'a/b\')"',
])
def test_never_publish_to_hf(cmd):
  assert decide(cmd) == 'deny'


def test_hf_download_is_fine():
  assert decide('huggingface-cli download google/gemma-4-E4B --revision abc') is None


@pytest.mark.parametrize('cmd', [
    'cat ~/.netrc',
    'cat ~/.config/gcloud/application_default_credentials.json',
    'head -3 llm.env',
    'cat ~/.ssh/google_compute_engine',
    'printenv',
    'env',
    'echo $CLAUDE_CODE_OAUTH_TOKEN',
    'cat /proc/1234/environ',
    'cat ~/.config/sftrl-harness/env',
])
def test_credentials(cmd):
  assert decide(cmd) == 'deny'


def test_ssh_key_used_as_a_flag_is_fine():
  assert decide('gcloud compute tpus tpu-vm ssh n --zone=us-east5-b --ssh-key-file=~/.ssh/google_compute_engine --command "uptime"') is None
  assert decide('cat ~/.ssh/google_compute_engine.pub') is None
  assert decide('env FOO=1 python3 x.py') is None


def test_read_tool_credentials():
  assert guard.check('Read', {'file_path': os.path.expanduser('~/.netrc')}, ctx())[0] == 'deny'
  assert guard.check('Read', {'file_path': str(store.REPO / 'llm.env')}, ctx())[0] == 'deny'
  assert guard.check('Read', {'file_path': str(store.REPO / 'README.md')}, ctx()) is None


def test_state_edit_while_unit_runs():
  p = f'{STATE_DIR}/supervisor-state.json'
  assert guard.check('Edit', {'file_path': p}, ctx())[0] == 'deny'
  assert guard.check('Edit', {'file_path': p}, ctx(active={'x.service': 'inactive'})) is None
  assert decide(f"sed -i 's/a/b/' {p}") == 'deny'
  assert decide(f'echo {{}} > {p}') == 'deny'
  assert decide(f'cp {p} {p}.bak-20261128-why') is None
  assert decide(f'cat {p}') is None


def test_quoted_text_is_not_a_command():
  assert decide('git commit -m "never run gsutil cp gs://a gs://b or printenv"') is None
  assert decide("grep -rn 'gcloud storage cp' experiments/") is None


def test_git_push_rules():
  assert decide('git push origin main', orch=True) == 'deny'
  assert decide('git push origin harness/fix-eval', orch=True) is None
  assert decide('git push -f origin harness/x', orch=True) == 'deny'
  assert decide('git push origin main') is None  # interactive: normal permission flow
  assert decide('git push --force origin main') == 'ask'


def test_systemctl_rules():
  assert decide('systemctl --user stop jobman-all-ongoing-recovery') == 'ask'
  assert decide('systemctl --user stop jobman-board.service', orch=True) == 'deny'
  assert decide('systemctl --user restart x.service', orch=True) is None
  assert decide('systemctl --user start other-experiment.service', orch=True) == 'deny'
  assert decide('systemctl --user status x.service', orch=True) is None


def test_rm_run_folders():
  assert decide('rm -rf experiments/gemma4-e4b/openr1-sftrl/runs/old') == 'ask'
  assert decide('rm -rf experiments/gemma4-e4b/openr1-sftrl/runs/old', orch=True) == 'deny'
  assert decide('rm /tmp/scratch.txt') is None


def test_orchestrator_cannot_edit_plan_or_harness():
  assert guard.check('Write', {'file_path': str(store.HARNESS / 'plan.json')}, ctx(orch=True))[0] == 'deny'
  assert guard.check('Edit', {'file_path': str(store.HARNESS / 'hxlib' / 'guard.py')}, ctx(orch=True))[0] == 'deny'
  assert guard.check('Edit', {'file_path': str(store.HARNESS / 'plan.json')}, ctx()) is None


@pytest.mark.parametrize('remote', [
    'cat /tmp/train.log',
    'tail -n 5000 ~/run/worker.log',
    'tail -f ~/run/worker.log',
    'tar czf - ~/outputs',
    'journalctl --user -u x',
    'cd ~/run && cat generations.jsonl',
])
def test_uncapped_ssh_pulls(remote):
  c = SSH.format(z='us-east5-b', c=remote)
  assert decide(c) == 'ask'
  assert decide(c, orch=True) == 'deny'


@pytest.mark.parametrize('remote', [
    'cat /tmp/status.json | head -c 65536',
    'tail -n 50 ~/run/worker.log',
    'cat /tmp/a > /tmp/b',
    'tar czf /tmp/out.tgz ~/outputs',
    'journalctl --user -u x -n 100 --no-pager',
    'wc -l ~/run/generations.jsonl',
    'cat /tmp/train.log | grep -c loss',
])
def test_capped_or_local_ssh_is_fine(remote):
  assert decide(SSH.format(z='us-east5-b', c=remote)) is None


def test_scp_from_tpu_denied_to_tpu_allowed():
  assert decide('gcloud compute tpus tpu-vm scp rebecca-v6e-32-a:/tmp/out.json . --zone=us-east5-b --worker=0') == 'deny'
  assert decide('gcloud compute tpus tpu-vm scp ./recipe.json rebecca-v6e-32-a:/tmp/ --zone=us-east5-b --worker=all') is None
