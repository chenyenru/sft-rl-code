"""Stage, set up, start and observe the DAPO recipe on a multi-host TPU slice.

Run from the us-east5 controller. Subcommands are idempotent:

  launch.py stage   build a pinned bundle (committed repo + submodules + data,
                    model assets, tpu-inference sdist) and unpack it on every host
  launch.py setup   build the runtime on every host (runtime/host_setup.sh)
  launch.py start   claim the slice in Jobman and start one tracked worker per host
  launch.py status  per-host phase, optimizer step and log tail; Jobman heartbeat
  launch.py stop    stop the workers and release the claim
  launch.py collect copy logs, audit files and offline W&B runs back

State lives in the run directory (--run-dir, default the experiment run dir).
Workers log W&B offline; collect + `wandb sync` from the controller uploads it,
so no credential is copied to the TPU hosts.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXPERIMENT_ID = 'gemma4-26b-a4b-deepscaler-dapo-20261008'
PROJECT = 'vision-mix'
# Jobman slots this run may use, in order of preference; one active placement at a time. The node name
# is the last known one; supervise.py follows Jobman replacements.
PLACEMENTS = {
    'east5-v5p32': dict(resource_id='east5-v5p32-extra-20260915:0', accelerator='v5p-32', hosts=4, zone='us-east5-a',
                        node='rebecca-jobman-east5-v5p32-extra-202609-rf5b286ed8aa89d9fe0fb'),
    # Added 2026-10-10 at the user's request (the us-east5-b v6e-32 not used by the Qwen3.5 GRPO run).
    'east5b-v6e32': dict(resource_id='us-east5-v6e32-five-20260914:2', accelerator='v6e-32', hosts=8,
                         zone='us-east5-b', node='rebecca-jobman-us-east5-v6e32-five-2026-ree2942c018b22e614a0e'),
}
PLACEMENT = NODE = ZONE = RESOURCE_ID = ACCELERATOR = HOSTS = None


def use(name, node=None, zone=None):
  """Point the module at a placement (optionally at its current node)."""
  global PLACEMENT, NODE, ZONE, RESOURCE_ID, ACCELERATOR, HOSTS  # pylint: disable=global-statement
  p = PLACEMENTS[name]
  PLACEMENT, RESOURCE_ID, ACCELERATOR, HOSTS = name, p['resource_id'], p['accelerator'], p['hosts']
  NODE, ZONE = node or p['node'], zone or p['zone']


use('east5-v5p32')
HOST_ROOT = '/home/rebecca/sft-rl'
RUNTIME = HOST_ROOT + '/runtime'
OUTPUT = 'gs://rebecca_east5/afterpretraining/deepscaler-dapo/gemma4-26b-a4b'
ASSETS_SRC = Path('/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets')
DATA_SRC = Path('/home/rebecca/gemma4-deepscaler-dapo-20261008/data/deepscaler-train.parquet')
TPU_INFERENCE_SRC = Path('/home/rebecca/grpo-gsm8k-20260912/tpu_inference-0.0.0.post2.tar.gz')
WANDB_PROJECT = 'gemma4-deepscaler-dapo'
SSH_KEY = '/home/rebecca/.ssh/google_compute_engine'
JOBMAN_PY = '/home/rebecca/.venvs/jobman-v4/bin/python'


def git(*args, cwd=REPO):
  return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def bundle_key(heads=None):
  """Key of the bundle built from `heads` (repo, maxtext, tunix commits), by default the clean HEADs."""
  if heads is None:
    if git('status', '--porcelain', '--ignore-submodules=none'):
      raise SystemExit('Commit the repo (and submodules) first: the bundle is built from HEAD.')
    heads = [git('rev-parse', 'HEAD')] + [git('rev-parse', 'HEAD', cwd=REPO / m)
                                           for m in ('third_party/maxtext', 'third_party/tunix')]
  return hashlib.sha256(' '.join(heads).encode()).hexdigest()[:16], heads


def ssh(command, worker='all', timeout=600, check=True, stdin=None):
  cmd = ['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', NODE, f'--project={PROJECT}', f'--zone={ZONE}',
         f'--worker={worker}', f'--ssh-key-file={SSH_KEY}', '--quiet', f'--command={command}']
  p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, input=stdin)
  if check and p.returncode:
    raise RuntimeError(f'ssh worker {worker} failed ({p.returncode}): {p.stderr[-2000:]}{p.stdout[-2000:]}')
  return p


def per_worker(fn):
  with concurrent.futures.ThreadPoolExecutor(HOSTS) as ex:
    return list(ex.map(fn, range(HOSTS)))


def node_state():
  p = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', NODE, f'--project={PROJECT}',
                      f'--zone={ZONE}', '--format=json'], capture_output=True, text=True, check=True)
  n = json.loads(p.stdout)
  return n.get('state'), n.get('health'), str(n.get('id'))


def devices_idle():
  code = ('d=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
          'if sudo -n fuser $d >/dev/null 2>&1; then echo BUSY; else echo IDLE; fi')
  out = per_worker(lambda w: ssh(code, worker=w).stdout.strip().splitlines()[-1])
  return out


def cmd_stage(args):
  key, heads = bundle_key(getattr(args, 'heads', None))
  src = f'{HOST_ROOT}/src/{key}'
  with tempfile.TemporaryDirectory(dir=args.run_dir) as tmp:
    tar_path = Path(tmp) / f'bundle-{key}.tar'
    with tarfile.open(tar_path, 'w') as tar:
      for (rel, cwd), head in zip((('', REPO), ('third_party/maxtext/', REPO / 'third_party/maxtext'),
                                   ('third_party/tunix/', REPO / 'third_party/tunix')), heads):
        archive = subprocess.run(['git', 'archive', '--format=tar', f'--prefix=src/{rel}', head], cwd=cwd,
                                 check=True, capture_output=True).stdout
        part = Path(tmp) / 'part.tar'
        part.write_bytes(archive)
        with tarfile.open(part) as p:
          for m in p.getmembers():
            tar.addfile(m, p.extractfile(m) if m.isfile() else None)
      tar.add(DATA_SRC, arcname='src/experiments/gemma4-26b-a4b/deepscaler-dapo/data/deepscaler-train.parquet')
      for f in sorted(ASSETS_SRC.iterdir()):
        tar.add(f, arcname=f'runtime/assets/{f.name}')
      tar.add(TPU_INFERENCE_SRC, arcname=f'runtime/{TPU_INFERENCE_SRC.name}')
    digest = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    print(f'bundle {key}: {tar_path.stat().st_size / 1e6:.0f} MB sha256 {digest[:16]}', flush=True)
    remote_tar = f'/tmp/sft-rl-bundle-{key}.tar'
    subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', str(tar_path), f'{NODE}:{remote_tar}',
                    f'--project={PROJECT}', f'--zone={ZONE}', '--worker=all', f'--ssh-key-file={SSH_KEY}',
                    '--quiet'], check=True, capture_output=True, timeout=1800)
  unpack = (f'set -e; test "$(sha256sum {remote_tar} | cut -c1-64)" = {digest}; '
            f'mkdir -p {src} {RUNTIME}; tmp=$(mktemp -d {HOST_ROOT}/unpack.XXXX); tar -xf {remote_tar} -C $tmp; '
            f'rm -rf {src}; mv $tmp/src {src}; cp -r $tmp/runtime/. {RUNTIME}/; rm -rf $tmp {remote_tar}; '
            f'echo "$(hostname) staged {key}"')
  for line in per_worker(lambda w: ssh(unpack, worker=w).stdout.strip().splitlines()[-1]):
    print(line)
  state = load_state(args)
  state.update(bundle_key=key, heads=heads, bundle_sha256=digest, src=src, staged_at=time.time())
  save_state(args, state)


def cmd_setup(args):
  state = load_state(args)
  key, src = state['bundle_key'], state['src']
  unit = f'sft-rl-setup-{key[:8]}'
  start = (f'sudo -n systemctl reset-failed {unit} 2>/dev/null; '
           f'test -f {RUNTIME}/setup-{key}.json && echo READY && exit 0; '
           f'systemctl is-active --quiet {unit} && echo RUNNING && exit 0; '
           f'sudo -n systemd-run --uid=rebecca --collect --unit={unit} '
           f'--setenv=REPO={src} --setenv=RUNTIME={RUNTIME} --setenv=SETUP_KEY={key} --setenv=HOME=/home/rebecca '
           f'--property=StandardOutput=append:{RUNTIME}/setup-{key}.log '
           f'--property=StandardError=append:{RUNTIME}/setup-{key}.log '
           f'bash {src}/experiments/gemma4-26b-a4b/deepscaler-dapo/runtime/host_setup.sh && echo STARTED')
  for w, out in enumerate(per_worker(lambda w: ssh(start, worker=w).stdout.strip().splitlines()[-1])):
    print(f'worker {w}: {out}')
  state['setup_unit'] = unit
  save_state(args, state)


def setup_status(state):
  key, unit = state['bundle_key'], state.get('setup_unit', '')
  probe = (f'if test -f {RUNTIME}/setup-{key}.json; then echo READY; '
           f'elif systemctl is-active --quiet {unit}; then echo "RUNNING $(grep -o "SETUP_PHASE=[a-z_]*" '
           f'{RUNTIME}/setup-{key}.log | tail -1)"; else echo "STOPPED"; tail -5 {RUNTIME}/setup-{key}.log; fi')
  return per_worker(lambda w: ssh(probe, worker=w, check=False).stdout.strip())


def jobman_claim(state, run_note):
  """Assign the slice to this experiment on the board and take a Jobman claim."""
  code = r'''
import json, sys, time, yaml
from jobman.database import Database
from jobman.external import ExternalRuns
from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
q = json.loads(sys.stdin.read())
DB = Database(); STORE = ExternalRuns(DB)
active = {'RUNNING', 'UNKNOWN', 'LAUNCHING'}
for r in STORE.rows():
    if r['resource_id'] == q['rid'] and r['state'] in active:
        raise SystemExit('Active claim on the slice: %s %s' % (r['experiment_id'], r['state']))
path = default_registry_path(DB); data = yaml.safe_load(path.read_text())
mine = next((x for x in data['experiments'] if x['id'] == q['experiment']), None)
already = (mine is not None and q['rid'] in mine.get('assigned_resource_ids', [])
           and not any(q['rid'] in x.get('assigned_resource_ids', []) for x in data['experiments'] if x['id'] != q['experiment']))
if already:
    # The board already assigns the slice to this experiment alone: only the claim (a DB transaction with
    # its own conflict check) is needed. The board request lock guards registry edits and can be held for
    # long stretches by queue-recovery workers that make paced Cloud API calls under it.
    DB.set_experiment_lifecycle(q['experiment'], 'ACTIVE', note=q['note'])
    DB.register_experiment_shards(q['experiment'], [q['shard']])
    c = STORE.claim(q['experiment'], q['shard'], q['rid'], expected_tpu_name=q['node'])
    print(json.dumps(dict(run_id=c['run_id'], claim_token=c['claim_token'], registry_backup=None)))
    raise SystemExit(0)
with request_lock(DB.root):
    path = default_registry_path(DB); data = yaml.safe_load(path.read_text())
    backup = path.with_name(path.name + '.before-' + q['experiment'] + '-' + str(int(time.time())))
    backup.write_text(path.read_text())
    for other in data['experiments']:
        if other['id'] != q['experiment'] and q['rid'] in other.get('assigned_resource_ids', []):
            other['assigned_resource_ids'].remove(q['rid'])
    e = next((x for x in data['experiments'] if x['id'] == q['experiment']), None)
    if e is None:
        e = dict(id=q['experiment'], title=q['title'], task_kind='training', portable_task=q['task'],
                 compatible_accelerators=['v5p-32'], allowed_regions=['us-east5'],
                 artifact_buckets={'us-east5': ['rebecca_east5']}, assigned_resource_ids=[], priority='high',
                 checkpoint_id=q['checkpoint'])
        data['experiments'].append(e)
    e['assigned_resource_ids'] = list(dict.fromkeys(e.get('assigned_resource_ids', []) + [q['rid']]))
    e['compatible_accelerators'] = list(dict.fromkeys(e.get('compatible_accelerators', []) + [q['accelerator']]))
    BoardRegistry.model_validate(data)
    tmp = path.with_suffix('.tmp'); tmp.write_text(yaml.safe_dump(data, sort_keys=False)); tmp.replace(path)
    DB.set_experiment_lifecycle(q['experiment'], 'ACTIVE', note=q['note'])
    DB.register_experiment_shards(q['experiment'], [q['shard']])
    c = STORE.claim(q['experiment'], q['shard'], q['rid'], expected_tpu_name=q['node'])
print(json.dumps(dict(run_id=c['run_id'], claim_token=c['claim_token'], registry_backup=str(backup))))
'''
  q = dict(rid=RESOURCE_ID, accelerator=ACCELERATOR, experiment=EXPERIMENT_ID, shard=state['shard'], node=NODE, note=run_note,
           title='Gemma 4 26B-A4B base · DeepScaleR · DAPO (16 prompts x 16, 8 per update, 8,192 tokens)',
           task=str(HERE / 'launch.py'),
           checkpoint='gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/items')
  p = subprocess.run([JOBMAN_PY, '-c', code], input=json.dumps(q), capture_output=True, text=True)
  if p.returncode:
    raise SystemExit('Jobman claim failed: ' + p.stderr[-1500:] + p.stdout[-500:])
  return json.loads(p.stdout.strip().splitlines()[-1])


def jobman_observe(state, observed, detail):
  code = ('import json,sys;from jobman.database import Database;from jobman.external import ExternalRuns;'
          'q=json.loads(sys.stdin.read());S=ExternalRuns(Database());'
          'S.observe(q["token"],q["state"],detail=json.dumps(q["detail"]))')
  subprocess.run([JOBMAN_PY, '-c', code], check=True, capture_output=True, text=True,
                 input=json.dumps(dict(token=state['claim']['claim_token'], state=observed, detail=detail)))


def claim_state(state):
  code = ('import sys;from jobman.database import Database;from jobman.external import ExternalRuns;'
          'print(next(r["state"] for r in ExternalRuns(Database()).rows() if r["claim_token"]==sys.argv[1]))')
  return subprocess.run([JOBMAN_PY, '-c', code, state['claim']['claim_token']], check=True, capture_output=True,
                        text=True).stdout.strip()


def cmd_start(args):
  state = load_state(args)
  if state.get('workers_started'):
    raise SystemExit('Workers already started for this run directory; use status/stop.')
  if any(not s.startswith('READY') for s in setup_status(state)):
    raise SystemExit('Runtime setup is not READY on every host.')
  st, health, node_id = node_state()
  idle = devices_idle()
  if st != 'READY' or health not in (None, 'HEALTHY') or idle != ['IDLE'] * HOSTS:
    raise SystemExit(f'Slice not launchable: {st} {health} {idle}')
  state['node_id'] = node_id
  state['shard'] = args.shard
  claim = jobman_claim(state, f'DAPO {args.shard} on {ACCELERATOR}: {args.rollout_steps} rollout steps; '
                              f'{state["src"]}; run dir {args.run_dir}')
  state['claim'] = claim
  run_id = claim['run_id']
  job_id = f'{EXPERIMENT_ID}-{args.shard}'
  # A stable path to the staged bundle: config paths (part of the rollout cache key) then do not
  # change when the bundle is restaged.
  src = f'{HOST_ROOT}/src/current'
  per_worker(lambda w: ssh(f'ln -sfn {state["src"]} {src}.tmp && mv -T {src}.tmp {src}', worker=w))
  experiment = f'{src}/experiments/gemma4-26b-a4b/deepscaler-dapo'
  run = f'{HOST_ROOT}/runs/{run_id}'
  sys.path.insert(0, str(HERE / 'runtime'))
  import layouts  # pylint: disable=import-outside-toplevel
  layout = layouts.LAYOUTS[ACCELERATOR]
  recipe = ((HERE / 'recipe.yml').read_text().replace('${EXPERIMENT}', experiment)
            .replace('${ASSETS}', RUNTIME + '/assets').replace('${LOGPS_CHUNK}', str(layout['logps_chunk'])))
  updates = args.rollout_steps * (16 // layouts.PROMPTS_PER_UPDATE)  # 16 prompts per rollout step
  command = [f'{RUNTIME}/venv/bin/python', f'{experiment}/runtime/entry.py', f'{run}/recipe.yml',
             f'run_name={job_id}', f'base_output_directory={OUTPUT}', f'num_batches={args.rollout_steps}',
             f'enable_checkpointing={str(args.checkpoint).lower()}', f'wandb_run_name={job_id}',
             *layouts.command_args(layout)]
  env = dict(TPU_ACCELERATOR=ACCELERATOR, TPU_ZONE=ZONE, TPU_WORKER_COUNT=str(HOSTS), GEMMA_GRPO_PRODUCTION='1',
             GEMMA_GRPO_MEMORY_FIXES='1', GEMMA_GRPO_HOST_OPTIMIZER='0', JOB_ID=job_id, GRPO_RUN_ID=run_id,
             TOTAL_OPTIMIZER_STEPS=str(updates), RECIPE_SHA256=hashlib.sha256(recipe.encode()).hexdigest(),
             WANDB_MODE='offline', WANDB_DIR=f'{run}/wandb', WANDB_PROJECT=WANDB_PROJECT, WANDB_SILENT='true',
             MAXTEXT_VLLM_GLOBAL_MESH='1', VLLM_ENABLE_V1_MULTIPROCESSING='0', NEW_MODEL_DESIGN='1',
             NUM_PRECOMPILE_WORKERS='1', TOKENIZERS_PARALLELISM='false', JAX_PLATFORMS='tpu,cpu',
             PYTHONUNBUFFERED='1', PYTHONPATH=f'{experiment}/runtime:{experiment}',
             JAX_COMPILATION_CACHE_DIR=f'{run}/jax-cache', VLLM_XLA_CACHE_PATH=f'{run}/jax-cache',
             TPU_LOG_DIR=f'{run}/tpu_logs', HOME='/home/rebecca', GRPO_CACHE_ROOT=RUNTIME)

  def start(w):
    unit = f'sft-rl-dapo-{run_id[:12]}-w{w}'
    wenv = dict(env, GRPO_WORKER=str(w), GRPO_AUDIT_DIR=f'{run}/worker-{w}.audit')
    setenv = ' '.join('--setenv=' + shlex.quote(f'{k}={v}') for k, v in wenv.items())
    tracked = [f'{RUNTIME}/venv/bin/python', f'{experiment}/runtime/tracked_entry.py',
               '--log', f'{run}/worker-{w}.log', '--status', f'{run}/worker-{w}.status.json',
               '--run-id', run_id, '--job-id', job_id, '--worker', str(w), '--total-steps', str(updates),
               '--wandb-project', WANDB_PROJECT, '--wandb-run-name', job_id, '--', *command]
    script = (f'set -e; mkdir -p {run}/wandb {run}/jax-cache {run}/tpu_logs; '
              f'cat > {run}/recipe.yml; '
              # A reused host can keep another job's libtpu lockfile; clear it only when the chips are idle.
              f'd=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
              f'if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $d >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi; '
              f'sudo -n systemd-run --uid=rebecca --collect --unit={unit} '
              f'--property=WorkingDirectory={src}/third_party/maxtext --property=LimitMEMLOCK=infinity '
              f'--property=LimitNOFILE=1048576 {setenv} ' + ' '.join(shlex.quote(c) for c in tracked) +
              f' && echo {unit}')
    return ssh(script, worker=w, stdin=recipe).stdout.strip().splitlines()[-1]

  units = per_worker(start)
  state.update(run_id=run_id, job_id=job_id, run=run, units=units, command=command, rollout_steps=args.rollout_steps,
               optimizer_updates=updates, workers_started=time.time())
  save_state(args, state)
  jobman_observe(state, 'RUNNING', dict(phase='STARTING', run=run, units=units, tracking=dict(
      root=run, job_id=job_id, total_steps=updates, wandb_project=WANDB_PROJECT, wandb_mode='offline')))
  print(json.dumps(dict(run_id=run_id, units=units), indent=2))


def cmd_status(args):
  state = load_state(args)
  if not state.get('workers_started'):
    for w, s in enumerate(setup_status(state)):
      print(f'worker {w} setup: {s}')
    return
  run = state['run']
  probe = (f'python3 -c "import json,sys;s=json.load(open(sys.argv[1]));'
           f'print(s.get(\'state\'),s.get(\'phase\'),s.get(\'optimizer_step\'),s.get(\'exit_code\'),round(s.get(\'updated_at\') or 0))" '
           f'{run}/worker-$W.status.json 2>/dev/null; '
           f'cat {run}/worker-$W.audit/production-progress.json 2>/dev/null; echo; '
           f'grep -aE "GRPO_PRODUCTION_|DAPO_|Traceback|Error|RESOURCE_EXHAUSTED|GRPO_SPLIT|PRECISION_CENSUS" '
           f'{run}/worker-$W.log | tail -{args.lines}')
  outs = per_worker(lambda w: ssh(f'W={w}; ' + probe, worker=w, check=False).stdout.strip())
  for w, out in enumerate(outs):
    print(f'===== worker {w}\n{out}')
  observed = outs[0].splitlines()[0] if outs[0] else ''
  if state.get('claim') and not state.get('stopped'):
    jobman_observe(state, 'RUNNING', dict(phase='OBSERVED', worker0=observed, observed_at=time.time(),
                                          tracking=dict(root=run, job_id=state['job_id'],
                                                        total_steps=state['optimizer_updates'])))


def cmd_stop(args):
  """Stop the workers, confirm they are gone, and close the Jobman claim.

  Jobman finalises a claim as LOST only after two ABSENT observations at least
  30 s apart, each a positive check that no worker unit is running.
  """
  state = load_state(args)
  units = state.get('units', [])
  for w, unit in enumerate(units):
    ssh(f'sudo -n systemctl stop {unit} || true', worker=w, check=False)

  def all_gone():
    probes = per_worker(lambda w: ssh(f'systemctl is-active --quiet {units[w]} && echo ACTIVE || echo GONE',
                                      worker=w, check=False).stdout.strip().splitlines()[-1:])
    return all(p == ['GONE'] for p in probes)
  if state.get('claim') and not state.get('claim_closed'):
    for attempt in range(2):
      if not all_gone():
        raise SystemExit('A worker unit is still active; claim left open.')
      jobman_observe(state, 'ABSENT', dict(phase='STOPPED', reason=args.reason, observation=attempt + 1))
      if claim_state(state) == 'LOST':  # an earlier absence report counted as the first
        break
      if attempt == 0:
        time.sleep(35)
    state['claim_closed'] = time.time()
  state['stopped'] = dict(at=time.time(), reason=args.reason)
  save_state(args, state)
  print('stopped; claim closed' if state.get('claim_closed') else 'stopped')


def cmd_collect(args):
  state = load_state(args)
  dest = Path(args.run_dir) / 'collected' / state['run_id']
  dest.mkdir(parents=True, exist_ok=True)

  def pull(w):
    out = dest / f'worker-{w}.tar'
    with out.open('wb') as f:
      p = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', NODE, f'--project={PROJECT}', f'--zone={ZONE}',
                          f'--worker={w}', f'--ssh-key-file={SSH_KEY}', '--quiet',
                          f'--command=cd {state["run"]} && tar -cf - --exclude=jax-cache --exclude=tpu_logs '
                          f'--exclude="*/intermediate-cache" .'], stdout=f, stderr=subprocess.PIPE, timeout=1800)
    return w, p.returncode, out.stat().st_size
  for row in per_worker(pull):
    print('collected worker %d rc=%d %.1f MB' % (row[0], row[1], row[2] / 1e6))


def load_state(args):
  p = Path(args.run_dir) / 'launch-state.json'
  return json.loads(p.read_text()) if p.exists() else {}


def save_state(args, state):
  p = Path(args.run_dir) / 'launch-state.json'
  t = p.with_suffix('.tmp')
  t.write_text(json.dumps(state, indent=2, default=str))
  t.replace(p)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--run-dir', default='/home/rebecca/gemma4-deepscaler-dapo-20261008/runs/verify-v5p32')
  parser.add_argument('--placement', choices=sorted(PLACEMENTS), default='east5-v5p32')
  parser.add_argument('--node', help='current TPU name, if Jobman replaced the placement\'s last known node')
  sub = parser.add_subparsers(dest='cmd', required=True)
  sub.add_parser('stage')
  sub.add_parser('setup')
  p = sub.add_parser('start')
  p.add_argument('--shard', default='verify-v5p32')
  p.add_argument('--rollout-steps', type=int, default=2)
  p.add_argument('--checkpoint', action='store_true')
  p = sub.add_parser('status')
  p.add_argument('--lines', type=int, default=8)
  p = sub.add_parser('stop')
  p.add_argument('--reason', required=True)
  sub.add_parser('collect')
  args = parser.parse_args()
  use(args.placement, node=args.node)
  Path(args.run_dir).mkdir(parents=True, exist_ok=True)
  globals()['cmd_' + args.cmd](args)


if __name__ == '__main__':
  main()
