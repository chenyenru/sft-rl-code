"""Stage and run the Qwen3.5-4B GSM8K synthetic-CoT SFT (Gemma cot6144 recipe mirror) on the us-east5-a v5p-64.

Reuses the GSM8K GRPO launcher (../gsm8k-grpo/launch.py) for bundle staging, runtime setup, TPU identity and
SSH: same repository bundle, same pinned runtime, same slice. Adds the training data copy (hash-checked), the
Jobman claim and one tracked MaxText train_sft process per host (tracked_entry.py: local log + atomic status).

  launch.py stage | setup | start | status | stop --reason R | sync-wandb
"""
import argparse
import hashlib
import importlib.util
import json
import shlex
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The GRPO launcher is also named launch.py: load it under its own module name.
_spec = importlib.util.spec_from_file_location('qwen35_gsm8k_grpo_launch', HERE.parent / 'gsm8k-grpo' / 'launch.py')
rl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rl)

EXPERIMENT_ID = 'qwen35-4b-base-gsm8k-cot6144-sft-20261012'
RL_EXPERIMENT_ID = 'qwen35-4b-base-gsm8k-grpo-20261012'
RESOURCE_ID = 'east5-v5p64-extra-20260915:0'
RECIPE = json.loads((HERE / 'recipe.json').read_text())
RUN = rl.BASE + '/sft-run'
DATA = rl.BASE + '/data/gsm8k-distilled/train.jsonl'
WORKER_REL = 'experiments/qwen3.5-4b/gsm8k-cot6144-sft/worker'
SHARD = 'production'


def load_state(args):
  p = Path(args.run_dir) / 'launch-state.json'
  return json.loads(p.read_text()) if p.exists() else {}


def save_state(args, state):
  p = Path(args.run_dir) / 'launch-state.json'
  t = p.with_suffix('.tmp')
  t.write_text(json.dumps(state, indent=2, default=str))
  t.replace(p)


def identity():
  return rl.node(RESOURCE_ID)


def rl_lifecycle():
  code = ('import sys;from jobman.database import Database;db=Database()\n'
          'with db.transaction() as c:r=c.execute("SELECT lifecycle FROM experiment_states WHERE experiment_id=?",(sys.argv[1],)).fetchone()\n'
          'print(r[0] if r else "")')
  return subprocess.run([rl.JOBMAN_PY, '-c', code, RL_EXPERIMENT_ID], check=True, capture_output=True, text=True).stdout.strip()


def cmd_stage(args):
  rl.RESOURCE_ID = RESOURCE_ID
  rl.cmd_stage(args)  # writes bundle_key/src/staged_node into this run dir's launch-state.json
  node = identity()
  digest = RECIPE['train_jsonl_sha256']
  src = Path(RECIPE['train_jsonl'])
  assert hashlib.sha256(src.read_bytes()).hexdigest() == digest
  remote = f'/tmp/qwen35g-sft-train-{digest[:12]}.jsonl'
  subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', str(src), f'{node["tpu_name"]}:{remote}', f'--project={rl.PROJECT}',
                  f'--zone={node["zone"]}', '--worker=all', f'--ssh-key-file={rl.SSH_KEY}', '--quiet'],
                 check=True, capture_output=True, timeout=1800)
  place = (f'set -e; test "$(sha256sum {remote} | cut -c1-64)" = {digest}; mkdir -p $(dirname {DATA}) {RUN}; '
           f'mv {remote} {DATA}; echo "$(hostname) data ok"')
  for line in rl.per_worker(lambda w: rl.ssh(place, worker=w, identity=node).stdout.strip().splitlines()[-1]):
    print(line)
  state = load_state(args)
  state.update(data_staged_node_id=state.get('staged_node_id'))
  save_state(args, state)


def cmd_setup(args):
  rl.RESOURCE_ID = RESOURCE_ID
  rl.cmd_setup(args)


def setup_status(state, node=None):
  rl.RESOURCE_ID = RESOURCE_ID
  return rl.setup_status(state, node)


def claim_rows():
  code = ('import json;from jobman.database import Database;from jobman.external import ExternalRuns;'
          'print(json.dumps([dict(experiment_id=r["experiment_id"],resource_id=r["resource_id"],state=r["state"]) for r in ExternalRuns(Database()).rows() '
          'if r["state"] in ("RUNNING","UNKNOWN","LAUNCHING")]))')
  return json.loads(subprocess.run([rl.JOBMAN_PY, '-c', code], check=True, capture_output=True, text=True).stdout)


def jobman(state_name, state, detail, output_uri=None):
  code = ('import json,sys;from jobman.database import Database;from jobman.external import ExternalRuns;'
          'q=json.loads(sys.stdin.read());S=ExternalRuns(Database());'
          'S.observe(q["token"],q["state"],detail=json.dumps(q["detail"]),**({"output_uri":q["uri"]} if q.get("uri") else {}))')
  subprocess.run([rl.JOBMAN_PY, '-c', code], check=True, capture_output=True, text=True,
                 input=json.dumps(dict(token=state['claim']['claim_token'], state=state_name, detail=detail, uri=output_uri)))


def claim_state(state):
  rl.RESOURCE_ID = RESOURCE_ID
  return rl.claim_state(state)


def maxtext_command(state, worker):
  src = state['src']
  py = f'{rl.RUNTIME}/venv/bin/python'
  out = RECIPE['output']
  args = [f'{src}/third_party/maxtext/src/maxtext/configs/post_train/sft.yml'] + RECIPE['maxtext_args'] + [
      f'tokenizer_path={rl.BASE}/model', f'chat_template_path={src}/{WORKER_REL}/chat-template.jinja',
      f'hf_train_files={DATA}', f'load_parameters_path={RECIPE["base_checkpoint"]}',
      f'base_output_directory={out["base_output_directory"]}', f'run_name={out["run_name"]}',
      f'jax_cache_dir=gs://{out["bucket"]}/qwen35-gsm8k-grpo/jax-cache/sft']
  tracked = [py, f'{src}/{WORKER_REL}/tracked_entry.py', '--log', f'{RUN}/sft-worker.log', '--status', f'{RUN}/sft-worker-status.json',
             '--run-id', state['run_id'], '--job-id', EXPERIMENT_ID, '--worker', str(worker), '--total-steps', str(RECIPE['optimizer_updates']),
             '--wandb-project', RECIPE['tracking']['wandb_project'], '--wandb-run-name', RECIPE['tracking']['wandb_run_name'], '--']
  return tracked + [py, '-u', f'{src}/{WORKER_REL}/run_train.py'] + args


def cmd_start(args):
  state = load_state(args)
  if state.get('running'):
    raise SystemExit('Already started; use status/stop.')
  if rl_lifecycle() != 'COMPLETED':
    raise SystemExit(f'{RL_EXPERIMENT_ID} has not completed; the SFT runs after it on this slice (user 2026-10-12).')
  node = identity()
  if any(not s.startswith('READY') for s in setup_status(state, node)):
    raise SystemExit('Runtime setup is not READY on every host.')
  described = rl.describe(node)
  idle = rl.devices_idle(node)
  if described.get('state') != 'READY' or described.get('health') not in (None, 'HEALTHY') or idle != ['IDLE'] * rl.HOSTS:
    raise SystemExit(f'Slice not launchable: {described.get("state")} {described.get("health")} {idle}')
  if any(r['resource_id'] == RESOURCE_ID for r in claim_rows()):
    raise SystemExit('Another active claim holds the slice.')
  rl.RESOURCE_ID = RESOURCE_ID
  rl.EXPERIMENT_ID = EXPERIMENT_ID  # jobman_claim reads these module globals
  state['shard'] = SHARD
  claim = rl.jobman_claim(state, node, f'Qwen3.5-4B GSM8K CoT SFT on {node["tpu_name"]}; bundle {state["src"]}')
  state.update(claim=claim, run_id=claim['run_id'], tpu_name=node['tpu_name'], zone=node['zone'], node_id=str(described.get('id')))
  state.pop('claim_closed', None)
  save_state(args, state)
  env = dict(HOME='/home/rebecca', PYTHONUNBUFFERED='1', JAX_PLATFORMS='tpu', NEW_MODEL_DESIGN='1', TOKENIZERS_PARALLELISM='false',
             HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=f'{state["src"]}/{WORKER_REL}', WANDB_MODE='offline',
             WANDB_SILENT='true', WANDB_DIR=RUN, SFT_DATA=DATA, SFT_RUN_DIR=RUN, SFT_RUN_ID=claim['run_id'],
             MAXTEXT_ROOT=f'{state["src"]}/third_party/maxtext')
  tag = claim['run_id'][:8]

  def start(w):
    # A new attempt keeps the previous attempt's files beside it; MaxText resumes from the bucket checkpoints.
    prep = (f'mkdir -p {RUN}; cd {RUN}; for f in sft-worker.log sft-worker-status.json progress-worker-{w}.json; do '
            f'test -f $f && mv $f $f.before-{tag}; done; true; ')
    command = maxtext_command(state, w)
    unit = f'qwen35g-sft-{tag}-w{w}'
    run = rl.systemd_run(unit, command, dict(env, SFT_WORKER=str(w)), f'{RUN}/sft-unit.log', f'{state["src"]}/third_party/maxtext')
    return rl.ssh(prep + run, worker=w, identity=node).stdout.strip().splitlines()[-1]
  units = rl.per_worker(start)
  state.update(units=units, running=time.time())
  save_state(args, state)
  jobman('RUNNING', state, dict(phase='STARTING', units=units, tracking=dict(root=RUN, status=f'{RUN}/sft-worker-status.json',
                                                                                wandb_project=RECIPE['tracking']['wandb_project'])))
  print(json.dumps(dict(run_id=claim['run_id'], units=units), indent=2))


def read_status(state, node=None):
  node = node or identity()
  code = ('import json,pathlib,glob;r=pathlib.Path(%r);out={}\n'
          'for n in ("sft-worker-status.json",):\n'
          ' p=r/n\n'
          ' out[n]=json.loads(p.read_text()) if p.exists() else None\n'
          'print(json.dumps(out))') % RUN

  def probe(w):
    p = rl.ssh('python3 -c ' + shlex.quote(code), worker=w, check=False, identity=node, timeout=120)
    try:
      return json.loads(p.stdout.strip().splitlines()[-1]).get('sft-worker-status.json')
    except (IndexError, json.JSONDecodeError):
      return {'ssh_error': (p.stderr or p.stdout)[-300:]}
  return rl.per_worker(probe)


def cmd_status(args):
  state = load_state(args)
  for w, s in enumerate(read_status(state)):
    print(w, json.dumps({k: (s or {}).get(k) for k in ('state', 'phase', 'optimizer_step', 'updated_at', 'exit_code', 'budget')})[:600])


def cmd_stop(args):
  state = load_state(args)
  node = identity()
  tag = state['run_id'][:8]
  pattern = WORKER_REL.replace('/worker', '/[w]orker') + '/(run_train|tracked_entry).py'
  rl.per_worker(lambda w: rl.ssh(f'sudo -n systemctl stop qwen35g-sft-{tag}-w{w} 2>/dev/null || true; pkill -u rebecca -f "{pattern}" || true',
                                 worker=w, check=False, identity=node))
  if state.get('claim') and not state.get('claim_closed'):
    for attempt in range(25):
      jobman('ABSENT', state, dict(phase='STOPPED', reason=args.reason, observation=attempt + 1))
      if claim_state(state) == 'LOST':
        break
      time.sleep(35)
    else:
      raise SystemExit('Jobman did not close the claim.')
    state['claim_closed'] = time.time()
  state['stopped'] = dict(at=time.time(), reason=args.reason)
  state.pop('running', None)
  save_state(args, state)
  print('stopped')


def cmd_sync_wandb(args):
  """W&B runs offline on JAX process 0 (any host); copy every host's offline runs and sync them."""
  node = identity()
  local = Path(args.run_dir) / 'wandb-offline'
  local.mkdir(parents=True, exist_ok=True)
  for w in range(rl.HOSTS):
    tar = local / f'worker-{w}.tar'
    with tar.open('wb') as f:
      p = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', node['tpu_name'], f'--project={rl.PROJECT}', f'--zone={node["zone"]}',
                          f'--worker={w}', f'--ssh-key-file={rl.SSH_KEY}', '--quiet', f'--command=cd {RUN} && test -d wandb && tar -cf - wandb || true'],
                         stdout=f, timeout=600)
    if tar.stat().st_size:
      subprocess.run(['tar', '-xf', str(tar), '-C', str(local)], check=True)
  for run in sorted((local / 'wandb').glob('offline-run-*')) if (local / 'wandb').exists() else []:
    p = subprocess.run([rl.WANDB_CLI, 'sync', '--include-synced', str(run)], capture_output=True, cwd=local, text=True)
    print(run.name, p.returncode)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--run-dir', default='/home/rebecca/qwen35-4b-gsm8k-cot6144-sft-20261012')
  parser.add_argument('--tmp', default='/tmp')
  sub = parser.add_subparsers(dest='cmd', required=True)
  for name in ('stage', 'setup', 'start', 'status', 'sync-wandb'):
    sub.add_parser(name)
  p = sub.add_parser('stop')
  p.add_argument('--reason', required=True)
  args = parser.parse_args()
  Path(args.run_dir).mkdir(parents=True, exist_ok=True)
  globals()['cmd_' + args.cmd.replace('-', '_')](args)


if __name__ == '__main__':
  main()
