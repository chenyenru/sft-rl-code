"""Stage, set up, convert, check and run the Qwen3.5-4B-Base DeepScaleR GRPO recipe on a v6e-32 or v5p-64.

Run from the us-east5 controller. Subcommands are idempotent:

  launch.py stage    build a pinned bundle (committed repo + submodules + tpu-inference sdist)
                     and unpack it on every host
  launch.py setup    build the runtime and fetch the pinned model/dataset on every host
  launch.py convert  HF -> MaxText (unscanned, BF16) checkpoint in the regional bucket, once
  launch.py parity   MaxText vs HF transformers log-probs on worker 0
  launch.py start    claim the slice in Jobman; start the coordinator and one agent per host
  launch.py status   coordinator phase/step and per-host agent phases
  launch.py stop     stop coordinator and agents and close the Jobman claim

The TPU is resolved from the Jobman resource each time, so a recovery replacement under
the same resource ID is followed. Workers log W&B offline; `launch.py sync-wandb` (and the
supervisor) copies the offline run back and syncs it, so no credential reaches the hosts.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
EXPERIMENT_ID = 'qwen35-4b-base-deepscaler-grpo-20261009'
TITLE = 'Qwen3.5-4B-Base · DeepScaleR-10k · RL-zero GRPO (arXiv 2609.13443 Table 5, 8x16, 8,192 tokens, synchronous)'
PROJECT = 'vision-mix'
# Idle us-east5 slots this experiment may use, one at a time (spot capacity: a
# preempted slice is replaced by its queue under the same resource ID, or the run moves).
# The us-east5-a v5p-64 comes first (user, 2026-10-09: run there; Gemma4 GRPO paused for it).
# Then the v6e-32s: :3 is this experiment's board assignment; extra:0 is assigned to a paused
# experiment, and :1/:4 to gemma4-26b-a4b-gsm8k-grpo-base-start-20260912-r1, so those come last.
# User 2026-10-10: capacity stays requested; only its experiment association changes. So the candidate slots are this
# experiment's board assignment (control-board.yaml assigned_resource_ids), read at each selection, in board order.
RESOURCE_ID = 'east5-v5p64-extra-20260915:0'  # replaced by launch-state.json's resource_id in load_state
ACCELERATORS = ('v5p-64', 'v6e-32')  # both 8 hosts x 4 chips; worker/topology.py sets the per-slice layout
HOSTS = 8
BASE = '/home/rebecca/qwen35-grpo'
RUNTIME = BASE + '/runtime'
RUN = BASE + '/run'
BUCKET = 'rebecca_east5'
CHECKPOINT_ROOT = f'gs://{BUCKET}/afterpretraining/qwen3.5-4b/base-maxtext-1001bb4d'
CHECKPOINT = CHECKPOINT_ROOT + '/0/items'
TPU_INFERENCE_SRC = Path('/home/rebecca/grpo-gsm8k-20260912/tpu_inference-0.0.0.post2.tar.gz')
SSH_KEY = '/home/rebecca/.ssh/google_compute_engine'
JOBMAN_PY = '/home/rebecca/.venvs/jobman-v4/bin/python'
WANDB_CLI = '/home/rebecca/gemma4-26b-gsm8k-20260911/wandb-observer-venv/bin/wandb'  # 0.30, reads 0.28 offline runs
WORKER_REL = 'experiments/qwen3.5-4b/deepscaler-grpo/worker'
# Trainer JAX persistent cache: workers keep it host-local and sync it by MANIFEST.json (worker/jax_cache_sync.py).
JAX_CACHE_PREFIX = 'qwen35-deepscaler-grpo/jax-cache/trainer'
JAX_CACHE_ENTRY = re.compile(r'[A-Za-z0-9_.\-]+-cache')


def git(*args, cwd=REPO):
  return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def bundle_key():
  if git('status', '--porcelain', '--ignore-submodules=none'):
    raise SystemExit('Commit the repo (and submodules) first: the bundle is built from HEAD.')
  heads = [git('rev-parse', 'HEAD')] + [git('rev-parse', 'HEAD', cwd=REPO / m)
                                         for m in ('third_party/maxtext', 'third_party/tunix')]
  return hashlib.sha256(' '.join(heads).encode()).hexdigest()[:16], heads


def node(resource_id=None):
  """The TPU currently bound to the Jobman resource (follows replacements)."""
  resource_id = resource_id or RESOURCE_ID
  code = ('import json,sys;from jobman.database import Database;'
          'print(json.dumps(Database().resource_observation_identity(sys.argv[1])))')
  identity = json.loads(subprocess.run([JOBMAN_PY, '-c', code, resource_id], check=True, capture_output=True,
                                       text=True).stdout)
  if not identity or identity['accelerator'] not in ACCELERATORS:
    raise SystemExit(f'No {"/".join(ACCELERATORS)} bound to {resource_id}: {identity}')
  return dict(identity, resource_id=resource_id)


def resource_candidates():
  """This experiment's board-assigned resource IDs (Jobman control-board registry), in board order."""
  code = ('import json,sys;from jobman.database import Database;from jobman.board import default_registry_path,load_registry;'
          'reg=load_registry(default_registry_path(Database()));'
          'print(json.dumps(next(e.assigned_resource_ids for e in reg.experiments if e.id==sys.argv[1])))')
  return json.loads(subprocess.run([JOBMAN_PY, '-c', code, EXPERIMENT_ID], check=True, capture_output=True,
                                   text=True).stdout)


def select_resource(args):
  """Bind the run to the first candidate slot that is READY with idle chips and no active claim."""
  global RESOURCE_ID
  code = ('import json;from jobman.database import Database;from jobman.external import ExternalRuns;'
          'print(json.dumps([r["resource_id"] for r in ExternalRuns(Database()).rows() '
          'if r["state"] in ("RUNNING","UNKNOWN","LAUNCHING")]))')
  claimed = set(json.loads(subprocess.run([JOBMAN_PY, '-c', code], check=True, capture_output=True,
                                          text=True).stdout))
  for rid in resource_candidates():
    if rid in claimed:
      continue
    try:
      identity = node(rid)
      described = describe(identity)
      if described.get('state') != 'READY' or described.get('health') not in (None, 'HEALTHY'):
        continue
      if devices_idle(identity) != ['IDLE'] * HOSTS:
        continue
    except (SystemExit, subprocess.CalledProcessError, RuntimeError, subprocess.TimeoutExpired):
      continue
    state = load_state(args)
    if state.get('resource_id') != rid:
      state.update(resource_id=rid, staged_node=None, staged_node_id=None, setup_unit=None)
    save_state(args, state)
    RESOURCE_ID = rid
    print('selected', rid, identity['tpu_name'])
    return identity
  return None


def ssh(command, worker='all', timeout=900, check=True, stdin=None, identity=None):
  identity = identity or node()
  cmd = ['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', identity['tpu_name'], f'--project={PROJECT}',
         f'--zone={identity["zone"]}', f'--worker={worker}', f'--ssh-key-file={SSH_KEY}', '--quiet',
         f'--command={command}']
  p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, input=stdin)
  if check and p.returncode:
    raise RuntimeError(f'ssh worker {worker} failed ({p.returncode}): {p.stderr[-2000:]}{p.stdout[-2000:]}')
  return p


def per_worker(fn):
  with concurrent.futures.ThreadPoolExecutor(HOSTS) as ex:
    return list(ex.map(fn, range(HOSTS)))


def describe(identity):
  p = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', identity['tpu_name'], f'--project={PROJECT}',
                      f'--zone={identity["zone"]}', '--format=json'], capture_output=True, text=True, check=True)
  return json.loads(p.stdout)


def devices_idle(identity):
  code = ('d=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
          'if sudo -n fuser $d >/dev/null 2>&1; then echo BUSY; else echo IDLE; fi')
  return per_worker(lambda w: ssh(code, worker=w, identity=identity).stdout.strip().splitlines()[-1])


def systemd_run(unit, command, env, log, workdir):
  setenv = ' '.join('--setenv=' + shlex.quote(f'{k}={v}') for k, v in env.items())
  return (f'sudo -n systemctl reset-failed {unit} 2>/dev/null; '
          f'sudo -n systemd-run --uid=rebecca --collect --unit={unit} --property=WorkingDirectory={workdir} '
          f'--property=LimitMEMLOCK=infinity --property=LimitNOFILE=1048576 '
          f'--property=StandardOutput=append:{log} --property=StandardError=append:{log} {setenv} '
          + ' '.join(shlex.quote(c) for c in command) + f' && echo {unit}')


def cmd_select(args):
  if not select_resource(args):
    raise SystemExit('No candidate slice is READY with idle chips.')


def cmd_stage(args):
  key, heads = bundle_key()
  identity = node()
  src = f'{BASE}/src/{key}'
  with tempfile.TemporaryDirectory(dir=args.tmp) as tmp:
    tar_path = Path(tmp) / f'bundle-{key}.tar'
    with tarfile.open(tar_path, 'w') as tar:
      for rel, cwd in (('', REPO), ('third_party/maxtext/', REPO / 'third_party/maxtext'),
                       ('third_party/tunix/', REPO / 'third_party/tunix')):
        archive = subprocess.run(['git', 'archive', '--format=tar', f'--prefix=src/{rel}', 'HEAD'], cwd=cwd,
                                 check=True, capture_output=True).stdout
        part = Path(tmp) / 'part.tar'
        part.write_bytes(archive)
        with tarfile.open(part) as p:
          for m in p.getmembers():
            tar.addfile(m, p.extractfile(m) if m.isfile() else None)
        part.unlink()
      tar.add(TPU_INFERENCE_SRC, arcname=f'runtime/{TPU_INFERENCE_SRC.name}')
    digest = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    print(f'bundle {key}: {tar_path.stat().st_size / 1e6:.0f} MB sha256 {digest[:16]}', flush=True)
    remote_tar = f'/tmp/qwen35-bundle-{key}.tar'
    subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', str(tar_path), f'{identity["tpu_name"]}:{remote_tar}',
                    f'--project={PROJECT}', f'--zone={identity["zone"]}', '--worker=all',
                    f'--ssh-key-file={SSH_KEY}', '--quiet'], check=True, capture_output=True, timeout=1800)
  unpack = (f'set -e; test "$(sha256sum {remote_tar} | cut -c1-64)" = {digest}; '
            f'mkdir -p {src} {RUNTIME} {RUN}; tmp=$(mktemp -d {BASE}/unpack.XXXX); tar -xf {remote_tar} -C $tmp; '
            f'rm -rf {src}; mv $tmp/src {src}; cp -r $tmp/runtime/. {RUNTIME}/; rm -rf $tmp {remote_tar}; '
            f'echo "$(hostname) staged {key}"')
  for line in per_worker(lambda w: ssh(unpack, worker=w, identity=identity).stdout.strip().splitlines()[-1]):
    print(line)
  state = load_state(args)
  state.update(bundle_key=key, heads=heads, bundle_sha256=digest, src=src, staged_at=time.time(),
               staged_node=identity['tpu_name'], staged_node_id=str(describe(identity).get('id')))
  save_state(args, state)


def cmd_setup(args):
  state = load_state(args)
  key, src = state['bundle_key'], state['src']
  identity = node()
  unit = f'qwen35-setup-{key[:8]}'
  log = f'{RUNTIME}/setup-{key}.log'
  start = (f'test -f {RUNTIME}/setup-{key}.json && echo READY && exit 0; '
           f'systemctl is-active --quiet {unit} && echo RUNNING && exit 0; '
           + systemd_run(unit, ['bash', f'{src}/experiments/qwen3.5-4b/deepscaler-grpo/runtime/host_setup.sh'],
                         dict(REPO=src, GRPO_BASE=BASE, SETUP_KEY=key, HOME='/home/rebecca'), log, src))
  for w, out in enumerate(per_worker(lambda w: ssh(start, worker=w, identity=identity).stdout.strip().splitlines()[-1])):
    print(f'worker {w}: {out}')
  state['setup_unit'] = unit
  save_state(args, state)


def setup_status(state, identity=None):
  key, unit = state['bundle_key'], state.get('setup_unit', '')
  probe = (f'if test -f {RUNTIME}/setup-{key}.json; then echo READY; '
           f'elif systemctl is-active --quiet {unit}; then echo "RUNNING $(grep -o "SETUP_PHASE=[a-z_]*" '
           f'{RUNTIME}/setup-{key}.log | tail -1)"; else echo "STOPPED"; tail -5 {RUNTIME}/setup-{key}.log; fi')
  return per_worker(lambda w: ssh(probe, worker=w, check=False, identity=identity).stdout.strip())


def checkpoint_exists():
  p = subprocess.run(['gcloud', 'storage', 'objects', 'describe', CHECKPOINT + '/_METADATA', '--format=value(name)'],
                     capture_output=True, text=True)
  return p.returncode == 0


def tool_unit(state, name, command, worker=0, extra_env=None):
  """Run a one-off tool as a systemd unit on one host and wait for it."""
  identity = node()
  src = state['src']
  unit = f'qwen35-{name}-{state["bundle_key"][:8]}'
  log = f'{RUN}/{name}.log'
  env = dict(GRPO_BASE=BASE, GRPO_RUN_DIR=RUN, HOME='/home/rebecca', PYTHONUNBUFFERED='1',
             TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', **(extra_env or {}))
  print(ssh(f'mkdir -p {RUN}; ' + systemd_run(unit, command, env, log, f'{src}/third_party/maxtext'),
            worker=worker, identity=identity).stdout.strip())
  while True:
    time.sleep(30)
    out = ssh(f'systemctl is-active {unit}; tail -3 {log}', worker=worker, check=False, identity=identity).stdout
    if not out.startswith(('active', 'activating')):
      result = ssh(f'systemctl show {unit} -p Result -p ExecMainStatus 2>/dev/null; tail -40 {log}', worker=worker,
                   check=False, identity=identity).stdout
      return out, result
    print(time.strftime('%H:%M:%S'), out.strip().splitlines()[-1][:200], flush=True)


def cmd_convert(args):
  state = load_state(args)
  if checkpoint_exists():
    print('checkpoint exists:', CHECKPOINT)
    return
  py = f'{RUNTIME}/venv/bin/python'
  command = [py, '-m', 'maxtext.checkpoint_conversion.to_maxtext', 'src/maxtext/configs/base.yml',
             'model_name=qwen3.5-4b', 'scan_layers=false', f'base_output_directory={CHECKPOINT_ROOT}',
             'hardware=cpu', 'skip_jax_distributed_system=true', f'--hf_model_path={BASE}/model',
             '--lazy_load_tensors=true', '--save_dtype=bfloat16']
  out, result = tool_unit(state, 'convert', command, extra_env=dict(JAX_PLATFORMS='cpu'))
  print(result)
  if not checkpoint_exists():
    raise SystemExit('conversion did not produce ' + CHECKPOINT)
  state['checkpoint'] = CHECKPOINT
  save_state(args, state)


def cmd_parity(args):
  state = load_state(args)
  src = state['src']
  out_json = f'{RUN}/parity.json'
  command = [f'{RUNTIME}/venv/bin/python', f'{src}/experiments/qwen3.5-4b/deepscaler-grpo/tools/parity.py',
             CHECKPOINT, out_json]
  out, result = tool_unit(state, 'parity', command,
                          extra_env=dict(JAX_PLATFORMS='tpu,cpu', TPU_PROCESS_BOUNDS='1,1,1',
                                         TPU_CHIPS_PER_PROCESS_BOUNDS='2,2,1', TPU_VISIBLE_CHIPS='0,1,2,3',
                                         NEW_MODEL_DESIGN='1'))
  print(result)
  report = ssh(f'cat {out_json}', worker=0, check=False).stdout
  if report:
    (Path(args.run_dir) / 'parity.json').write_text(report)
    print(report)


def jobman_claim(state, identity, note):
  code = r'''
import json, sys
from jobman.database import Database
from jobman.external import ExternalRuns
q = json.loads(sys.stdin.read())
DB = Database(); STORE = ExternalRuns(DB)
active = {'RUNNING', 'UNKNOWN', 'LAUNCHING'}
for r in STORE.rows():
    if r['resource_id'] == q['rid'] and r['state'] in active:
        raise SystemExit('Active claim on the slice: %s %s' % (r['experiment_id'], r['state']))
DB.set_experiment_lifecycle(q['experiment'], 'ACTIVE', note=q['note'])
DB.register_experiment_shards(q['experiment'], [q['shard']])
c = STORE.claim(q['experiment'], q['shard'], q['rid'], expected_tpu_name=q['node'])
print(json.dumps(dict(run_id=c['run_id'], claim_token=c['claim_token'])))
'''
  q = dict(rid=RESOURCE_ID, experiment=EXPERIMENT_ID, shard=state['shard'], node=identity['tpu_name'], note=note)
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


def resume_point(args, protocol):
  """Latest durable commit of this lineage in the regional bucket, else the converted base checkpoint."""
  lineage = {protocol['protocol_hash'], *protocol.get('lineage', {}).get('predecessor_protocol_hashes', [])}
  state = load_state(args)
  latest = state.get('latest_durable')
  if latest:
    p = subprocess.run(['gcloud', 'storage', 'cat', latest], capture_output=True, text=True)
    if p.returncode == 0:
      record = json.loads(p.stdout)
      assert record['protocol_hash'] in lineage, 'durable checkpoint is from another protocol'
      return record
  return dict(step=0, weights=CHECKPOINT, training=None, next_cursor=0)


def cmd_start(args):
  state = load_state(args)
  if state.get('running'):
    raise SystemExit('Already started for this run directory; use status/stop.')
  identity = node()
  if any(not s.startswith('READY') for s in setup_status(state, identity)):
    raise SystemExit('Runtime setup is not READY on every host.')
  if not checkpoint_exists():
    raise SystemExit('Converted checkpoint missing; run convert first.')
  described = describe(identity)
  idle = devices_idle(identity)
  if described.get('state') != 'READY' or described.get('health') not in (None, 'HEALTHY') or idle != ['IDLE'] * HOSTS:
    raise SystemExit(f'Slice not launchable: {described.get("state")} {described.get("health")} {idle}')
  protocol = json.loads((HERE / 'worker/protocol.json').read_text())
  start_point = resume_point(args, protocol)
  state['shard'] = args.shard
  claim = jobman_claim(state, identity, f'GRPO {args.shard} on {identity["tpu_name"]}; bundle {state["src"]}; '
                                        f'from step {start_point["step"]}')
  run_id = claim['run_id']
  state.update(claim=claim, run_id=run_id)
  state.pop('claim_closed', None)
  save_state(args, state)
  coordinator = described['networkEndpoints'][0]['ipAddress']
  claim_json = dict(run_id=run_id, claim_token=claim['claim_token'], coordinator=coordinator,
                    experiment_id=EXPERIMENT_ID, resource_id=RESOURCE_ID,
                    identity=dict(accelerator=identity['accelerator'], tpu_name=identity['tpu_name'], zone=identity['zone'],
                                  node_id=str(described.get('id'))))
  imported = dict(start_point, bucket=BUCKET, prefix=f'qwen35-deepscaler-grpo/{run_id}',
                  protocol_hash=protocol['protocol_hash'], dataset_revision=protocol['dataset_revision'],
                  seed=protocol['seed'], run_id=run_id, imported_at=time.time())
  worker_dir = f'{state["src"]}/{WORKER_REL}'
  env = dict(GRPO_BASE=BASE, GRPO_RUN_DIR=RUN, HOME='/home/rebecca', PYTHONUNBUFFERED='1', PYTHONPATH=worker_dir,
             WANDB_MODE='offline', WANDB_SILENT='true')
  py = f'{RUNTIME}/venv/bin/python'
  payload = json.dumps(dict(claim=claim_json, imported=imported))
  try:
    bootstrap_jax_cache_manifest()  # normally done by redeploy; without it, the first update only recompiles
  except Exception as e:
    print('jax cache manifest bootstrap skipped:', e)

  def prepare(w):
    # A new run starts from a clean run directory; earlier runs are archived, never deleted.
    script = (f'set -e; mkdir -p {RUN}; cd {RUN}; '
              f'if test -f claim.json; then a={BASE}/archive/$(python3 -c "import json;print(json.load(open(\'claim.json\'))[\'run_id\'])"); '
              f'mkdir -p $a; find . -maxdepth 1 -mindepth 1 ! -name ram-handoff ! -name maxtext-output -exec mv -t $a {{}} +; '
              # Accepted rollout batches stay usable; the coordinator reuses one only when its start
              # cursor and protocol hash match the resumed state.
              f'for b in $a/step-*/accepted-batch.json; do test -f $b && mkdir -p $(basename $(dirname $b)) && cp $b $(basename $(dirname $b))/; done; fi; '
              f'python3 -c "import json,sys;q=json.load(sys.stdin);'
              f'json.dump(q[\'claim\'],open(\'claim.json\',\'w\'));json.dump(q[\'imported\'],open(\'imported.json\',\'w\'))"; '
              # Worker-local snapshots are usable only by the run that wrote them (local_usable checks the
              # run id), so a new run drops earlier runs' ones; they used to fill the 160 GB tmpfs after a few
              # restarts on one slice (No space left on device, 2026-10-11).
              f'rm -rf {BASE}/run/ram-handoff/local-checkpoints/* {BASE}/run/ram-handoff/snapshot-*.pkl; '
              f'{py} {worker_dir}/ensure_handoff_storage.py | tail -1')
    return ssh(script, worker=w, stdin=payload, identity=identity).stdout.strip().splitlines()[-1]
  for w, line in enumerate(per_worker(prepare)):
    print(f'worker {w}: {line}')
  tag = run_id[:8]
  print(ssh(systemd_run(f'qwen35-coordinator-{tag}', [py, '-u', f'{worker_dir}/broker.py'], env,
                        f'{RUN}/coordinator.log', RUN), worker=0, identity=identity).stdout.strip())
  units = per_worker(lambda w: ssh(systemd_run(f'qwen35-agent-{tag}-w{w}', [py, '-u', f'{worker_dir}/agent.py', str(w)],
                                               env, f'{RUN}/agent.log', RUN),
                                   worker=w, identity=identity).stdout.strip().splitlines()[-1])
  state.pop('claim_closed', None)
  state.pop('stopped', None)
  state.update(run_id=run_id, claim=claim, coordinator=coordinator, units=units, running=time.time(),
               tpu_name=identity['tpu_name'], zone=identity['zone'], accelerator=identity['accelerator'], node_id=str(described.get('id')), start_point=start_point)
  save_state(args, state)
  jobman_observe(state, 'RUNNING', dict(phase='STARTING', run=RUN, units=units, from_step=start_point['step'],
                                        tracking=dict(root=RUN, wandb_project='qwen35-deepscaler-grpo')))
  print(json.dumps(dict(run_id=run_id, units=units, from_step=start_point['step']), indent=2))


def remote_status(identity=None):
  probe = (f'cat {RUN}/coordinator-status.json 2>/dev/null; echo; '
           f'cat {RUN}/worker-status.json 2>/dev/null; echo; tail -c 600 {RUN}/worker.log 2>/dev/null')
  return per_worker(lambda w: ssh(probe, worker=w, check=False, identity=identity).stdout.strip())


def cmd_status(args):
  state = load_state(args)
  if not state.get('running'):
    for w, s in enumerate(setup_status(state)):
      print(f'worker {w} setup: {s}')
    return
  for w, out in enumerate(remote_status()):
    print(f'===== worker {w}\n{out[-args.chars:]}')


def claimed_slice_gone(state):
  """Cloud evidence that the claimed slice no longer exists (NOT_FOUND, preempted, or replaced)."""
  zone = state.get('zone', 'us-east5-b')  # runs started before zone was recorded were all in us-east5-b
  p = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', state['tpu_name'], f'--project={PROJECT}',
                      f'--zone={zone}', '--format=json'], capture_output=True, text=True)
  if p.returncode:
    return 'NOT_FOUND' in p.stderr
  n = json.loads(p.stdout)
  return n.get('state') in ('PREEMPTED', 'DELETING', 'TERMINATED', 'SUSPENDED', 'SUSPENDING') or str(n.get('id')) != state.get('node_id')


def cmd_stop(args):
  """Stop coordinator and agents, confirm they are gone, and close the Jobman claim."""
  state = load_state(args)
  tag = state['run_id'][:8]
  if state.get('claim') and not state.get('claim_closed') and claim_state(state) == 'LOST':
    # Already closed (by an earlier stop or by Jobman's own capacity recovery).
    state['claim_closed'] = time.time()
    state.setdefault('stopped', dict(at=time.time(), reason=args.reason))
    state.pop('running', None)
    save_state(args, state)
    print('claim already closed')
    return
  if state.get('claim') and not state.get('claim_closed') and claimed_slice_gone(state):
    for attempt in range(25):
      jobman_observe(state, 'ABSENT', dict(phase='SLICE_GONE', reason=args.reason, tpu_name=state['tpu_name'],
                                           observation=attempt + 1))
      if claim_state(state) == 'LOST':
        break
      time.sleep(35)
    else:
      raise SystemExit('Jobman did not close the claim.')
    state['claim_closed'] = time.time()
    state['stopped'] = dict(at=time.time(), reason=args.reason, slice_gone=True)
    state.pop('running', None)
    save_state(args, state)
    print('slice gone; claim closed')
    return
  identity = node()
  ssh(f'sudo -n systemctl stop qwen35-coordinator-{tag} 2>/dev/null || true', worker=0, check=False, identity=identity)
  # "[w]orker" keeps pkill/pgrep from matching the remote shell that runs them.
  pattern = WORKER_REL.replace('/worker', '/[w]orker') + '/(agent|broker|generate|update).py'
  per_worker(lambda w: ssh(f'sudo -n systemctl stop qwen35-agent-{tag}-w{w} 2>/dev/null || true; '
                           f'pkill -u rebecca -f "{pattern}" || true',
                           worker=w, check=False, identity=identity))

  def all_gone():
    probe = (f'systemctl is-active --quiet qwen35-agent-{tag}-w$W && echo ACTIVE || '
             f'(pgrep -u rebecca -f "{pattern}" >/dev/null && echo ACTIVE || echo GONE)')
    return all(ssh(f'W={w}; ' + probe, worker=w, check=False, identity=identity).stdout.strip().endswith('GONE')
               for w in range(HOSTS))
  if state.get('claim') and not state.get('claim_closed'):
    # Jobman closes a claim after two ABSENT reports >=30 s apart, and never before it is 10 minutes old.
    for attempt in range(25):
      for _ in range(12):  # vLLM and JAX teardown can take a while after the unit stops
        if all_gone():
          break
        time.sleep(5)
      else:
        raise SystemExit('A worker process is still active; claim left open.')
      jobman_observe(state, 'ABSENT', dict(phase='STOPPED', reason=args.reason, observation=attempt + 1))
      if claim_state(state) == 'LOST':
        break
      time.sleep(35)
    else:
      raise SystemExit('Jobman did not close the claim.')
    state['claim_closed'] = time.time()
  state['stopped'] = dict(at=time.time(), reason=args.reason)
  state.pop('running', None)
  save_state(args, state)
  print('stopped; claim closed' if state.get('claim_closed') else 'stopped')


def bootstrap_jax_cache_manifest(log=print):
  """Create the trainer JAX cache's MANIFEST.json once, from the entries already in the bucket.

  Workers read only the manifest and fetch entries by name (worker/jax_cache_sync.py), so without one, hosts 1-7
  would recompile on the first step after deploy. One metadata read when the manifest exists; otherwise one
  delimited listing of the cache folder and a create-once write.
  """
  url = f'gs://{BUCKET}/{JAX_CACHE_PREFIX}/'
  p = subprocess.run(['gcloud', 'storage', 'objects', 'describe', url + 'MANIFEST.json', '--format=value(generation)'],
                     capture_output=True, text=True, timeout=120)
  if p.returncode == 0 and p.stdout.strip():
    log(f'jax cache manifest present (generation {p.stdout.strip()})')
    return None
  if 'not found' not in (p.stdout + p.stderr).lower() and '404' not in p.stderr:
    raise RuntimeError('jax cache manifest check failed: ' + p.stderr.strip()[-300:])
  p = subprocess.run(['gcloud', 'storage', 'ls', '-l', url], capture_output=True, text=True, timeout=300)
  if p.returncode != 0 and 'matched no objects' not in p.stderr.lower():
    raise RuntimeError('jax cache listing failed: ' + p.stderr.strip()[-300:])
  entries = {}
  for line in p.stdout.splitlines():
    parts = line.split()
    if len(parts) >= 3 and parts[0].isdigit() and parts[-1].startswith(url):
      name = parts[-1][len(url):]
      if JAX_CACHE_ENTRY.fullmatch(name):
        entries[name] = dict(size=int(parts[0]))
  manifest = dict(entries=dict(sorted(entries.items())), updated_at=time.time(), bootstrap='launch.py from ' + url)
  with tempfile.NamedTemporaryFile('w', suffix='.json') as f:
    json.dump(manifest, f, sort_keys=True)
    f.flush()
    p = subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0', '--content-type=application/json', f.name,
                        url + 'MANIFEST.json'], capture_output=True, text=True, timeout=120)
  if p.returncode != 0:
    if '412' in p.stderr or 'precondition' in p.stderr.lower():
      log('jax cache manifest was created concurrently; kept')
      return None
    raise RuntimeError('jax cache manifest write failed: ' + p.stderr.strip()[-300:])
  log(f'jax cache manifest created with {len(entries)} entries ({sum(e["size"] for e in entries.values()) / 2**20:.0f} MiB)')
  return manifest


def cmd_redeploy(args):
  """Ask the supervisor to stop at the next bucket commit, restage HEAD on the slice and resume."""
  bundle_key()  # refuses an uncommitted tree
  bootstrap_jax_cache_manifest()
  # A request file, not launch-state.json: the supervisor rewrites that every tick and would drop the edit.
  request = dict(reason=args.reason, requested_at=time.time(), head=git('rev-parse', 'HEAD'))
  path = Path(args.run_dir) / 'redeploy-request.json'
  tmp = path.with_suffix('.tmp')
  tmp.write_text(json.dumps(request, indent=2))
  tmp.replace(path)
  print('redeploy requested:', request)


def cmd_sync_wandb(args):
  """Copy the offline W&B run from worker 0 and sync it with the controller's credentials."""
  local = Path(args.run_dir) / 'wandb-offline'
  local.mkdir(parents=True, exist_ok=True)
  identity = node()
  with (local / 'latest.tar').open('wb') as f:
    subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', identity['tpu_name'], f'--project={PROJECT}',
                    f'--zone={identity["zone"]}', '--worker=0', f'--ssh-key-file={SSH_KEY}', '--quiet',
                    f'--command=cd {RUN} && tar -cf - wandb'], stdout=f, check=True, timeout=600)
  subprocess.run(['tar', '-xf', str(local / 'latest.tar'), '-C', str(local)], check=True)
  runs = sorted((local / 'wandb').glob('offline-run-*'))
  for run in runs:
    p = subprocess.run([WANDB_CLI, 'sync', '--include-synced', str(run)], capture_output=True, cwd=local,
                       text=True)
    print(run.name, p.returncode, (p.stdout + p.stderr).strip().splitlines()[-1:] if (p.stdout + p.stderr) else '')


def load_state(args):
  global RESOURCE_ID
  p = Path(args.run_dir) / 'launch-state.json'
  state = json.loads(p.read_text()) if p.exists() else {}
  RESOURCE_ID = state.get('resource_id') or RESOURCE_ID
  return state


def save_state(args, state):
  p = Path(args.run_dir) / 'launch-state.json'
  t = p.with_suffix('.tmp')
  t.write_text(json.dumps(state, indent=2, default=str))
  t.replace(p)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--run-dir', default='/home/rebecca/qwen35-4b-deepscaler-grpo-20261009')
  parser.add_argument('--tmp', default='/tmp')
  sub = parser.add_subparsers(dest='cmd', required=True)
  for name in ('select', 'stage', 'setup', 'convert', 'parity', 'sync-wandb'):
    sub.add_parser(name)
  p = sub.add_parser('start')
  p.add_argument('--shard', default='production')
  p = sub.add_parser('status')
  p.add_argument('--chars', type=int, default=1500)
  p = sub.add_parser('stop')
  p.add_argument('--reason', required=True)
  p = sub.add_parser('redeploy')
  p.add_argument('--reason', required=True)
  args = parser.parse_args()
  Path(args.run_dir).mkdir(parents=True, exist_ok=True)
  load_state(args)
  globals()['cmd_' + args.cmd.replace('-', '_')](args)


if __name__ == '__main__':
  main()
