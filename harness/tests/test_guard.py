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


def patch(*headers):
  return {'command': '*** Begin Patch\n' + ''.join(f'*** {h}\n+x\n' for h in headers) + '*** End Patch'}


def test_codex_apply_patch_paths():
  p = patch('Add File: a.txt', 'Update File: dir/b.py', 'Delete File: c.md')['command'] + '\n*** Move to: d.py'
  assert guard.patch_paths(p) == ['a.txt', 'dir/b.py', 'c.md', 'd.py']


def test_codex_apply_patch_rules():
  state = f'{STATE_DIR}/supervisor-state.json'
  assert guard.check('apply_patch', patch(f'Update File: {state}'), ctx())[0] == 'deny'
  assert guard.check('apply_patch', patch('Update File: llm.env'), ctx())[0] == 'deny'
  assert guard.check('apply_patch', patch('Update File: harness/plan.json'), ctx(orch=True))[0] == 'deny'
  assert guard.check('apply_patch', patch('Update File: .codex/hooks.json'), ctx(orch=True))[0] == 'deny'
  assert guard.check('apply_patch', patch('Add File: .claude/agents/new.md'), ctx(orch=True))[0] == 'deny'
  assert guard.check('apply_patch', patch('Update File: experiments/x/README.md'), ctx(orch=True)) is None
  assert guard.check('apply_patch', patch('Update File: harness/plan.json'), ctx()) is None  # the user may edit it


# ---- review findings (Fable, 2026-11-28): bypasses that must now be caught in headless runs

@pytest.mark.parametrize('cmd', [
    'for z in a b; do gsutil ls gs://rebecca_east5/x; done',
    'if true; then gsutil ls gs://rebecca_east5/x; fi',
    '{ gsutil ls gs://rebecca_east5/x; }',
    '! gsutil ls gs://rebecca_east5/x',
    'bash -lc "gsutil ls gs://rebecca_east5/x"',
    "sh -c 'gcloud storage cp gs://rebecca_east5/a .'",
    'eval "gsutil ls gs://rebecca_east5/"',
    'echo "$(gsutil ls gs://rebecca_east5/)"',
    'echo `gsutil ls gs://rebecca_east5/`',
    'gcloud --account foo storage ls gs://rebecca_east5/',
    'curl -s https://storage.googleapis.com/rebecca_east5/x.json',
    'python3 -c "import gcsfs; gcsfs.GCSFileSystem().ls(\'gs://rebecca_east5\')"',
])
def test_hidden_controller_bucket_calls(cmd):
  assert decide(cmd, orch=True) == 'deny'


@pytest.mark.parametrize('cmd', [
    'gcloud compute tpus tpu-vm ssh vm --zone=us-east5-a -- gsutil cp gs://rebecca_europe_west4/x /tmp/',
    SSH.format(z='us-east5-a', c='for f in a b; do gsutil cp gs://rebecca_europe_west4/$f /tmp/; done'),
    SSH.format(z='us-east5-a', c="bash -lc 'gsutil cp gs://rebecca_europe_west4/x /tmp/'"),
    'ssh 10.0.0.5 gsutil cp gs://rebecca_east5/x /tmp/',  # plain ssh: zone unknown
])
def test_hidden_remote_bucket_calls(cmd):
  assert decide(cmd, orch=True) == 'deny'


@pytest.mark.parametrize('cmd', [
    SSH.format(z='us-east5-a', c='cat /var/log/big.log 2>/dev/null'),
    SSH.format(z='us-east5-a', c='tail -n +1 /var/log/big.log'),
    SSH.format(z='us-east5-a', c='head -c 10M /var/log/big.log'),
    SSH.format(z='us-east5-a', c='grep -r step /var/log'),
    'gcloud compute tpus tpu-vm ssh vm --zone=us-east5-a -- cat /var/log/big.log',
    'ssh vm cat /big',
    'scp vm:/x .',
    'rsync -a vm:/x ./x',
    'gcloud compute scp vm:/x . --zone=us-east5-a',
    'gcloud compute tpus tpu-vm ssh vm --zone=us-east5-a',  # interactive
])
def test_egress_shapes(cmd):
  assert decide(cmd, orch=True) == 'deny'


def test_egress_capped_reads_still_fine():
  for c in ['tail -n 50 /var/log/x.log 2>/dev/null', 'head -c 64K /var/log/x', 'grep -rc step /var/log',
            'cat /tmp/a > /tmp/b 2>&1', 'journalctl -n 100 --no-pager']:
    assert decide(SSH.format(z='us-east5-a', c=c), orch=True) is None, c
  assert decide('scp ./recipe.json vm:/tmp/') is None
  assert decide('scp -i ~/.ssh/google_compute_engine ./a vm:/tmp/') is None


def test_git_global_options_and_bulk_pushes():
  assert decide('git -C /home/chenyenru/repo/sft-rl-code push origin main', orch=True) == 'deny'
  assert decide('git -c user.name=x push origin main', orch=True) == 'deny'
  assert decide('git push --all origin', orch=True) == 'deny'
  assert decide('git push --tags origin', orch=True) == 'deny'


def test_git_push_head_resolves_branch(monkeypatch):
  monkeypatch.setattr(guard.Ctx, 'git_branch', lambda self, cwd=None: 'harness/x')
  assert decide('git push origin HEAD', orch=True) is None
  monkeypatch.setattr(guard.Ctx, 'git_branch', lambda self, cwd=None: 'main')
  assert decide('git push origin HEAD', orch=True) == 'deny'


def test_git_operations_that_remove_the_harness(monkeypatch):
  monkeypatch.setattr(guard.Ctx, 'rev_has_harness', lambda self, rev, cwd=None: False)  # a branch without the harness
  assert decide('git checkout main') == 'ask'
  assert decide('git switch main', orch=True) == 'deny'
  assert decide('git checkout main -- harness/hxlib/guard.py', orch=True) == 'deny'
  assert decide('git stash', orch=True) == 'deny'
  assert decide('git reset --hard', orch=True) == 'deny'
  assert decide('git clean -fdx', orch=True) == 'deny'
  assert decide('git checkout -b harness/new-fix') is None
  assert decide('git checkout -- experiments/x/README.md') is None
  assert decide('git stash list') is None


def test_state_edits_via_cd_and_python():
  run = STATE_DIR.removeprefix(str(store.REPO) + '/')
  assert decide(f'cd {run} && sed -i s/a/b/ supervisor-state.json') == 'deny'
  assert decide(f'python3 -c "import json; json.dump({{}}, open(\'{STATE_DIR}/supervisor-state.json\',\'w\'))"') == 'deny'
  assert decide(f'cd {run} && cp supervisor-state.json supervisor-state.json.bak-x') is None


def test_state_edit_with_unknown_directory_while_any_supervisor_runs():
  assert decide('sed -i s/a/b/ /some/other/place/supervisor-state.json') == 'deny'
  assert decide('sed -i s/a/b/ /some/other/place/supervisor-state.json', active={'x.service': 'inactive'}) is None


@pytest.mark.parametrize('cmd', [
    'cat ~/.codex/auth.json', 'cat ~/.claude/.credentials.json', 'cat ~/.boto', 'cat ~/.kaggle/kaggle.json',
    'diff ~/.netrc /dev/null', 'sort ~/.netrc', 'python3 -c "print(open(\'/home/u/.netrc\').read())"',
    'python3 -c "import os; print(os.environ)"', 'python3 -c "import os,json; print(json.dumps(dict(os.environ)))"',
])
def test_more_credentials(cmd):
  assert decide(cmd) == 'deny'


def test_grep_tool_on_credential_dirs():
  for p in ['~/.config/gcloud', os.path.expanduser('~/.ssh'), '~/.codex']:
    assert guard.check('Grep', {'path': p, 'pattern': 'x'}, ctx())[0] == 'deny', p


def test_harness_self_protection():
  for f in ['harness/hx.py', 'harness/ORCHESTRATOR.md', '.claude/settings.local.json', 'harness/systemd/x.service']:
    assert decide(f'echo x > {f}', orch=True) == 'deny', f
  assert decide('python3 -c "open(\'harness/plan.json\',\'w\').write(\'{}\')"', orch=True) == 'deny'
  assert decide('HARNESS_ORCHESTRATOR= python3 harness/hx.py plan set X ready --note x', orch=True) == 'deny'
  assert decide('env -u HARNESS_ORCHESTRATOR python3 harness/hx.py status', orch=True) == 'deny'
  assert decide('python3 harness/hx.py plan set X ready --note x', orch=True) == 'deny'
  assert decide('python3 harness/hx.py plan set X done --note x', orch=True) is None


def test_other_review_shapes():
  assert decide('pkill -f jobman', orch=True) == 'deny'
  assert decide('pkill -f supervise_60k', orch=False) == 'ask'
  assert decide('~/.venvs/jobman-v4/bin/python -m jobman queue stop q1', orch=True) == 'deny'
  assert decide('systemd-run --user --unit=adhoc python3 x.py', orch=True) == 'deny'
  assert decide('systemd-run --user --unit=x.service python3 x.py', orch=True) is None
  assert decide('find experiments/a/runs -name "*.tmp" -delete') == 'ask'


# ---- review findings: false positives that must now pass

@pytest.mark.parametrize('cmd', [
    'set -x', 'set -euo pipefail', 'grep -rn push_to_hub experiments', 'git commit -m "drop push_to_hub"',
    'grep -rn HF_TOKEN .', 'rm -rf experiments/foo/__pycache__', 'grep -rn "gs://" experiments/',
    'rm -rf /tmp/scratch-dir',
])
def test_former_false_positives(cmd):
  assert decide(cmd, orch=True) is None


def test_heredoc_bodies_are_data():
  msg = "git commit -q -F - <<'EOF'\nUse `gsutil cp gs://a gs://b` never.\nprintenv\nrm -rf runs/x\nEOF"
  assert decide(msg, orch=True) is None
  expanding = "cat > /tmp/x <<EOF\n$(gsutil ls gs://rebecca_east5/)\nEOF"
  assert decide(expanding, orch=True) == 'deny'


def test_single_quoted_substitutions_are_literal():
  assert decide("grep -rn '$(gsutil ls)' experiments", orch=True) is None
  assert decide('git commit -m "run `gsutil ls gs://rebecca_east5`"', orch=True) == 'deny'  # bash runs this


# ---- second review (Fable, 2026-11-28)

def test_heredoc_fed_interpreters_are_code():
  s = f'{STATE_DIR}/supervisor-state.json'
  assert decide(f"python3 - <<'EOF'\nimport json\njson.dump({{}}, open('{s}','w'))\nEOF") == 'deny'
  assert decide("python3 - <<'EOF'\nfrom google.cloud import storage\nstorage.Client()\nEOF", orch=True) == 'deny'
  assert decide("python3 <<'EOF'\nprint(open('/home/u/.netrc').read())\nEOF") == 'deny'
  assert decide("bash <<'EOF'\ngsutil ls gs://rebecca_east5/\nEOF", orch=True) == 'deny'
  assert decide("cat <<'EOF' | python3 -\nimport os; print(os.environ)\nEOF") == 'deny'
  assert decide("gcloud compute tpus tpu-vm ssh vm --zone=us-east5-a --command 'bash -s' <<'EOF'\n"
                "gsutil cp gs://rebecca_europe_west4/x /tmp/\nEOF", orch=True) == 'deny'
  assert decide("gcloud compute tpus tpu-vm ssh vm --zone=us-east5-a --command 'bash -s' <<'EOF'\ncat /var/log/big.log\nEOF",
                orch=True) == 'deny'


def test_heredoc_data_stays_data():
  assert decide("git commit -F - <<'EOF'\nmention gsutil, printenv and ~/.netrc in prose\nEOF", orch=True) is None
  assert decide("cat > /tmp/notes.md <<'EOF'\ngcloud storage cp gs://a gs://b\nEOF", orch=True) is None
  assert decide("python3 script.py <<'EOF'\nprint(open('/home/u/.netrc').read())\nEOF", orch=True) is None  # stdin data


def test_here_strings_and_quoted_shifts_do_not_hide_lines():
  assert decide('grep foo <<< "hello"\ngsutil ls gs://rebecca_east5', orch=True) == 'deny'
  assert decide('python3 -c "print(1 << 3)"\ngsutil ls gs://rebecca_east5', orch=True) == 'deny'
  assert decide("cat <<EOF\nno closing delimiter\ngsutil ls gs://rebecca_east5", orch=True) == 'deny'


@pytest.mark.parametrize('cmd', [
    'python3 harness/hx.py journal "checkpoint 468 is in gs://rebecca_east5/ckpt"',
    'python3 harness/hx.py ack abc --note "reads ~/.netrc failed on host"',
    'python3 harness/hx.py journal "we did not push_to_hub"',
    'python3 harness/hx.py notify "eval written to gs://rebecca_east5/evals/x.json"',
    'python3 harness/hx.py codex "fix the eval writer for gs://rebecca_east5 paths"',
    'python3 experiments/x/supervisor.py --bucket gs://rebecca_east5/x',
])
def test_harness_notes_and_script_arguments_are_not_code(cmd):
  assert decide(cmd, orch=True) is None


def test_script_given_a_credential_path_is_still_caught():
  assert decide('python3 tools/read.py ~/.netrc') == 'deny'


def test_git_checkout_files_vs_branches(monkeypatch):
  assert decide('git checkout README.md') is None
  assert decide('git checkout harness/README.md', orch=True) == 'deny'  # discards harness edits
  monkeypatch.setattr(guard.Ctx, 'rev_has_harness', lambda self, rev, cwd=None: rev == 'harness/other')
  assert decide('git checkout harness/other', orch=True) is None
  assert decide('git checkout main', orch=True) == 'deny'


@pytest.mark.parametrize('cmd', ['cp -r ~/.ssh /tmp/x', 'tar czf /tmp/x.tgz ~/.ssh', 'grep -r token ~/.codex',
                                 'rsync -a ~/.config/gcloud/ /tmp/g/'])
def test_credential_folders_via_bash(cmd):
  assert decide(cmd) == 'deny'


@pytest.mark.parametrize('remote', [
    "sudo bash -c 'cat /big'", 'python3 -c "print(open(\'/big\').read())"', 'sed -n 1,100000p /big', 'sed s/a/b/ /big',
    'ls -R /', 'find / -name x',
])
def test_more_egress_shapes(remote):
  assert decide(SSH.format(z='us-east5-a', c=remote.replace('"', '\\"')), orch=True) == 'deny'


@pytest.mark.parametrize('remote', ['sed -n 1,50p /var/log/x.log', 'sed -n 10p /f', 'ls -la /tmp', 'find ~/run -maxdepth 2 -name "*.json"'])
def test_small_remote_reads_fine(remote):
  assert decide(SSH.format(z='us-east5-a', c=remote.replace('"', '\\"')), orch=True) is None


def test_small_items():
  assert decide('echo 2 > harness/plan.json', orch=True) == 'deny'  # 2 is an argument, not an fd
  assert decide('ls 2>/dev/null', orch=True) is None
  assert decide('kill $(pgrep -f jobman)', orch=True) == 'deny'
  assert decide('grep -rn "\\.env" .', orch=True) is None
  assert decide('grep -rn "sftrl-harness/env" harness', orch=True) is None
  assert decide('rm -rf /tmp/scratch/results', orch=True) is None
  assert guard.check('Bash', {'command': None}, ctx(orch=True)) is None
