"""Stage and run the Qwen3.5-4B GSM8K synthetic-CoT SFT (Gemma cot6144 recipe mirror) on a us-east5-b v6e-64.

Reuses the GSM8K GRPO launcher (../gsm8k-grpo/launch.py) for bundle staging, runtime setup, TPU identity and
SSH (same repository bundle and pinned runtime; 16 hosts here). Adds the training data copy (hash-checked), the
Jobman claim (taken before staging: the spot queue releases idle capacity after 30 minutes), one tracked MaxText
train_sft process per host (tracked_entry.py: local log + atomic status), and output collection.

  launch.py claim | stage | setup | start | status | collect | stop --reason R | sync-wandb
"""
import argparse
import hashlib
import importlib.util
import json
import netrc
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The GRPO launcher is also named launch.py: load it under its own module name.
_spec = importlib.util.spec_from_file_location('qwen35_gsm8k_grpo_launch', HERE.parent / 'gsm8k-grpo' / 'launch.py')
rl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rl)

sys.path.insert(0, str(HERE / 'worker'))
import site_config  # noqa: E402  pylint: disable=wrong-import-position

SITE = os.environ.get('SFT_SITE') or None
EXPERIMENT_ID = 'qwen35-4b-base-gsm8k-cot6144-sft-20261012'
# User 2026-10-12: run on v6e-64. us-east5-b only (the base checkpoint, data and bucket are in us-east5). The queue
# us-east5-b-v6e64-one-20261012 was requested the same day; the machine slot is the other unreserved east5 v6e-64.
CANDIDATES = ['us-east5-b-v6e64-one-20261012:0', 'us-east5-v6e-64-machine:0']
# User 2026-10-12: fall back to the paused Qwen3.5 DeepScaleR run's us-east5-b v6e-32 slots (its board assignment,
# read at each selection) only while that run's Jobman lifecycle is PAUSED. Its reservation is left in place.
FALLBACK_OWNER = 'qwen35-4b-base-deepscaler-grpo-20261009'
RECIPE = site_config.load(HERE / 'recipe.json', SITE or '')
RUN_DIR = str(Path.home() / 'qwen35-4b-gsm8k-cot6144-sft-20261012')
if SITE:
  # User 2026-10-12: separate run per site (env SFT_SITE), e.g. europe-west4 on the v6e-16 taken from the paused Gemma
  # base-start run. Only its own candidates; no DeepScaleR fallback.
  EXPERIMENT_ID, CANDIDATES, FALLBACK_OWNER, RUN_DIR = RECIPE['experiment'], list(RECIPE['candidates']), None, os.path.expanduser(RECIPE['run_dir'])
RESOURCE_ID = CANDIDATES[0]
rl.ACCELERATORS = tuple(RECIPE['layouts'])
# rl.hosts()/per_worker() size by rl's own table, which lacks this recipe's v6e-16 (europe-west4 site): register every
# layout's host count so devices_idle and per-host commands cover the slice (KeyError: 'v6e-16' otherwise).
rl.HOSTS_BY_ACCELERATOR.update({a: layout['processes'] for a, layout in RECIPE['layouts'].items()})
rl.EXPERIMENT_ID = EXPERIMENT_ID
RUN = rl.BASE + '/sft-run'
DATA = rl.BASE + '/data/gsm8k-distilled/train.jsonl'
WORKER_REL = 'experiments/qwen3.5-4b/gsm8k-cot6144-sft/worker'
SHARD = 'production'


def load_state(args):
  global RESOURCE_ID
  p = Path(args.run_dir) / 'launch-state.json'
  state = json.loads(p.read_text()) if p.exists() else {}
  RESOURCE_ID = rl.RESOURCE_ID = state.get('resource_id') or RESOURCE_ID
  return state


def save_state(args, state):
  p = Path(args.run_dir) / 'launch-state.json'
  t = p.with_suffix('.tmp')
  t.write_text(json.dumps(state, indent=2, default=str))
  t.replace(p)


def identity(resource_id=None):
  node = rl.node(resource_id or RESOURCE_ID)
  rl.HOSTS = RECIPE['layouts'][node['accelerator']]['processes']  # 16 hosts on v6e-64, 8 on v6e-32
  return node


def jobman_value(sql, *params):
  code = ('import sys,json;from jobman.database import Database;db=Database()\n'
          'with db.transaction() as c:r=c.execute(sys.argv[1],tuple(sys.argv[2:])).fetchone()\n'
          'print(json.dumps(r[0] if r else None))')
  return json.loads(subprocess.run([rl.JOBMAN_PY, '-c', code, sql, *params], check=True, capture_output=True, text=True).stdout)


def fallback_active():
  return FALLBACK_OWNER is not None and jobman_value('SELECT lifecycle FROM experiment_states WHERE experiment_id=?', FALLBACK_OWNER) == 'PAUSED'


def candidates():
  """v6e-64 slots first, then the paused DeepScaleR run's v6e-32 slots (board order) while it stays paused."""
  if not fallback_active():
    return list(CANDIDATES)
  code = ('import json,sys;from jobman.database import Database;from jobman.board import default_registry_path,load_registry;'
          'reg=load_registry(default_registry_path(Database()));'
          'print(json.dumps(next(e.assigned_resource_ids for e in reg.experiments if e.id==sys.argv[1])))')
  fallback = json.loads(subprocess.run([rl.JOBMAN_PY, '-c', code, FALLBACK_OWNER], check=True, capture_output=True, text=True).stdout)
  return list(CANDIDATES) + [r for r in fallback if r not in CANDIDATES]


def reserved_for_other(resource_id):
  """Board reservation or central capacity reservation naming another experiment (fail closed)."""
  import urllib.request  # pylint: disable=import-outside-toplevel
  with urllib.request.urlopen('http://127.0.0.1:8787/api/snapshot', timeout=25) as r:
    row = next(x for x in json.load(r)['resources'] if x['resource_id'] == resource_id)
  owner = (row.get('reservation') or {}).get('experiment_id')
  central = subprocess.run([rl.JOBMAN_PY, '-c', f'import sys,json;sys.path.insert(0,"{Path.home()}/controller/central-recovery-20260920");'
                            'import staging_reservations;print(json.dumps(staging_reservations.reservations()))'],
                           check=True, capture_output=True, text=True).stdout
  held = json.loads(central).get(row.get('tpu_name'))
  allowed = {EXPERIMENT_ID} | ({FALLBACK_OWNER} if fallback_active() else set())
  return [x for x in (owner, held) if x and x not in allowed]


def cmd_select(args):
  """Bind the first candidate that is READY, healthy, unreserved, unclaimed and has idle chips."""
  global RESOURCE_ID
  claimed = {r['resource_id'] for r in claim_rows()}
  for rid in candidates():
    try:
      node = identity(rid)
      described = rl.describe(node)
      if described.get('state') != 'READY' or described.get('health') not in (None, 'HEALTHY') or rid in claimed:
        continue
      if reserved_for_other(rid) or rl.devices_idle(node) != ['IDLE'] * rl.HOSTS:
        continue
    except (SystemExit, subprocess.CalledProcessError, RuntimeError, subprocess.TimeoutExpired, StopIteration):
      continue
    state = load_state(args)
    if state.get('resource_id') != rid:
      state.update(resource_id=rid, staged_node_id=None, data_staged_node_id=None, setup_unit=None)
    save_state(args, state)
    RESOURCE_ID = rl.RESOURCE_ID = rid
    return node, described
  return None, None


def cmd_claim(args, node=None, described=None):
  state = load_state(args)
  if state.get('claim') and not state.get('claim_closed'):
    return state
  node = node or identity()
  described = described or rl.describe(node)
  if any(r['resource_id'] == RESOURCE_ID for r in claim_rows()):
    raise SystemExit('Another active claim holds the slice.')
  rl.RESOURCE_ID = RESOURCE_ID
  state['shard'] = SHARD
  claim = rl.jobman_claim(state, node, f'Qwen3.5-4B GSM8K CoT SFT{" (" + SITE + ")" if SITE else ""} on {node["tpu_name"]} (claimed before staging)')
  state.update(claim=claim, run_id=claim['run_id'], tpu_name=node['tpu_name'], zone=node['zone'], node_id=str(described.get('id')),
               accelerator=node['accelerator'], claimed_at=time.time())
  state.pop('claim_closed', None)
  save_state(args, state)
  jobman('RUNNING', state, dict(phase='STAGING', tracking=dict(root=RUN, wandb_project=RECIPE['tracking']['wandb_project'])))
  return state


def cmd_stage(args):
  rl.RESOURCE_ID = RESOURCE_ID
  rl.cmd_stage(args)  # writes bundle_key/src/staged_node into this run dir's launch-state.json
  node = identity()
  digest = RECIPE['train_jsonl_sha256']
  src = Path(RECIPE['train_jsonl']).expanduser()
  assert hashlib.sha256(src.read_bytes()).hexdigest() == digest
  remote = f'/tmp/qwen35g-sft-train-{digest[:12]}.jsonl'
  subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', str(src), f'{rl.TPU_USER}@{node["tpu_name"]}:{remote}', f'--project={rl.PROJECT}',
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


def tpu_shell(node, script, worker=0, timeout=900):
  """Run a bash script on one TPU worker and return the CompletedProcess.

  Every Cloud Storage call runs on the TPU: the controller (vis-della, outside Google Cloud) makes none itself and
  receives only short marker lines over SSH (user 2026-10-28)."""
  return rl.ssh('bash -c ' + shlex.quote('set -euo pipefail\n' + script), worker=worker, timeout=timeout, check=False,
                identity=node)


def marker(p, prefix):
  """The value after `prefix` on the last stdout line carrying it; RuntimeError if SSH or the script failed first."""
  for line in reversed(p.stdout.splitlines()):
    if line.startswith(prefix):
      return line[len(prefix):].strip()
  raise RuntimeError(f'TPU command failed ({p.returncode}): {(p.stderr or "")[-600:]}{p.stdout[-600:]}')


def region_check(bucket, region):
  """Shell for the TPU: exit 3 unless gs://bucket is in `region` (never copy across regions)."""
  return (f'loc=$(gcloud storage buckets describe gs://{bucket} --format="value(location)" | tr "[:upper:]" "[:lower:]")\n'
          f'if [ "$loc" != {shlex.quote(region)} ]; then\n'
          f'  echo "REGION_MISMATCH gs://{bucket} is in ${{loc:-unknown}}, the slice is in {region}"; exit 3\n'
          f'fi\n')


def object_exists(uri, node):
  """Whether a bucket object exists, asked from worker 0. A failed lookup counts as missing, as before."""
  p = tpu_shell(node, f'if gcloud storage objects describe {shlex.quote(uri)} --format="value(name)" >/dev/null; '
                      f'then echo OBJECT=yes; else echo OBJECT=no; fi')
  return marker(p, 'OBJECT=') == 'yes'


def bucket_region(bucket, node):
  p = tpu_shell(node, f'loc=$(gcloud storage buckets describe gs://{bucket} --format="value(location)")\necho "REGION=$loc"')
  return marker(p, 'REGION=').lower()


def ensure_base_checkpoint(state, node):
  """None once the region-local base checkpoint exists; otherwise start (once) its conversion on worker 0 and say so.

  A site whose region has no Qwen3.5-4B MaxText checkpoint converts it there from the pinned HF revision that runtime
  setup downloaded, with the converter and arguments that produced the us-east5 one (../gsm8k-grpo/launch.py
  cmd_convert). Nothing is copied across regions. Non-blocking: the supervisor polls it under the held claim."""
  items = RECIPE['base_checkpoint']
  if object_exists(items + '/_METADATA', node):
    return None
  bucket = items.removeprefix('gs://').split('/', 1)[0]
  if bucket_region(bucket, node) != node['zone'].rsplit('-', 1)[0]:
    raise SystemExit(f'{items} is not in the slice region {node["zone"]}')  # never convert into another region
  root = items.removesuffix('/0/items')
  unit = f'qwen35g-sft-convert-{state["bundle_key"][:8]}'
  log = f'{RUN}/convert-base.log'
  probe = rl.ssh(f'systemctl is-active {unit}; tail -2 {log} 2>/dev/null', worker=0, check=False, identity=node).stdout
  if probe.startswith(('active', 'activating')):
    return 'CONVERTING_BASE_CHECKPOINT ' + probe.strip().splitlines()[-1][:160]
  py = f'{rl.RUNTIME}/venv/bin/python'
  command = [py, '-m', 'maxtext.checkpoint_conversion.to_maxtext', 'src/maxtext/configs/base.yml',
             'model_name=qwen3.5-4b', 'scan_layers=false', f'base_output_directory={root}',
             'hardware=cpu', 'skip_jax_distributed_system=true', f'--hf_model_path={rl.BASE}/model',
             '--lazy_load_tensors=true', '--save_dtype=bfloat16']
  env = dict(HOME=rl.TPU_HOME, PYTHONUNBUFFERED='1', JAX_PLATFORMS='cpu', TOKENIZERS_PARALLELISM='false',
             HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
  rl.ssh(f'mkdir -p {RUN}; ' + rl.systemd_run(unit, command, env, log, f'{state["src"]}/third_party/maxtext'), worker=0, identity=node)
  state.setdefault('base_conversions', []).append(dict(at=time.time(), unit=unit, node_id=state.get('node_id'), previous=probe.strip()[-300:]))
  return 'BASE_CONVERSION_STARTED ' + unit


def claim_rows():
  code = ('import json;from jobman.database import Database;from jobman.external import ExternalRuns;'
          'print(json.dumps([dict(experiment_id=r["experiment_id"],resource_id=r["resource_id"],state=r["state"]) for r in ExternalRuns(Database()).rows() '
          'if r["state"] in ("RUNNING","UNKNOWN","LAUNCHING")]))')
  return json.loads(subprocess.run([rl.JOBMAN_PY, '-c', code], check=True, capture_output=True, text=True).stdout)


def jobman(state_name, state, detail, output_uri=None, output_checksum=None):
  """Observe the held claim. Jobman accepts SUCCEEDED only with a durable output URI and its checksum."""
  code = ('import json,sys;from jobman.database import Database;from jobman.external import ExternalRuns;'
          'q=json.loads(sys.stdin.read());S=ExternalRuns(Database());'
          'S.observe(q["token"],q["state"],detail=json.dumps(q["detail"]),'
          '**({"output_uri":q["uri"],"output_checksum":q["checksum"]} if q.get("uri") else {}))')
  p = subprocess.run([rl.JOBMAN_PY, '-c', code], capture_output=True, text=True,
                     input=json.dumps(dict(token=state['claim']['claim_token'], state=state_name, detail=detail, uri=output_uri,
                                           checksum=output_checksum)))
  if p.returncode:
    raise RuntimeError(f'Jobman observe {state_name} failed: {p.stderr[-600:]}')


def checkpoint_checksum(metadata_uri, node):
  """sha256 of the final checkpoint's _CHECKPOINT_METADATA (one small object read), computed on worker 0."""
  p = tpu_shell(node, f'sum=$(gcloud storage cat {shlex.quote(metadata_uri)} | sha256sum | cut -c1-64)\necho "SHA256=$sum"')
  digest = marker(p, 'SHA256=')
  if len(digest) != 64 or set(digest) - set('0123456789abcdef'):
    raise RuntimeError(f'bad checksum from worker 0 for {metadata_uri}: {digest!r}')
  return 'sha256:' + digest


def finalize_recorded_completion(state):
  """Close the Jobman record from a completion already verified and collected by an earlier attempt whose slice
  (and claim) were lost before Jobman accepted it. Bookkeeping only: claims the run's slot record, observes
  SUCCEEDED with the checkpoint URI and checksum at once; nothing runs on a TPU."""
  done = state['completion_ready']
  code = r'''
import json, sys
from jobman.database import Database
from jobman.external import ExternalRuns
q = json.loads(sys.stdin.read())
DB = Database(); STORE = ExternalRuns(DB)
active = {'RUNNING', 'UNKNOWN', 'LAUNCHING'}
for r in STORE.rows():
    if r['resource_id'] == q['rid'] and r['state'] in active:
        raise SystemExit('Active claim on the slot: %s %s' % (r['experiment_id'], r['state']))
DB.register_experiment_shards(q['experiment'], [q['shard']])
c = STORE.claim(q['experiment'], q['shard'], q['rid'])
STORE.observe(c['claim_token'], 'SUCCEEDED', detail=json.dumps(q['detail']), output_uri=q['uri'], output_checksum=q['checksum'])
print(json.dumps(dict(run_id=c['run_id'])))
'''
  q = dict(rid=state['resource_id'], experiment=EXPERIMENT_ID, shard=SHARD, uri=done['uri'], checksum=done['checksum'],
           detail=dict(phase='TRAINING_COMPLETE', optimizer_step=RECIPE['optimizer_updates'], checkpoint=done['uri'],
                       outputs=done['receipt'], verified_by_run_id=done['run_id'],
                       note='completion verified and collected by run ' + done['run_id'] + '; its slice was lost before Jobman accepted it'))
  p = subprocess.run([rl.JOBMAN_PY, '-c', code], input=json.dumps(q), capture_output=True, text=True)
  if p.returncode:
    raise RuntimeError('Jobman completion failed: ' + p.stderr[-1500:])
  return json.loads(p.stdout.strip().splitlines()[-1])






def claim_state(state):
  rl.RESOURCE_ID = RESOURCE_ID
  return rl.claim_state(state)


def maxtext_command(state, worker):
  src = state['src']
  py = f'{rl.RUNTIME}/venv/bin/python'
  out = RECIPE['output']
  layout = RECIPE['layouts'][state['accelerator']]
  placement = [f'ici_fsdp_parallelism={layout["ici_fsdp_parallelism"]}', f'ici_tensor_parallelism={layout["ici_tensor_parallelism"]}',
               f'per_device_batch_size={layout["per_device_batch_size"]}'] + (
                   [f'sharding_tolerance={layout["sharding_tolerance"]}'] if 'sharding_tolerance' in layout else [])
  args = [f'{src}/third_party/maxtext/src/maxtext/configs/post_train/sft.yml'] + RECIPE['maxtext_args'] + placement + [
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
  if not state.get('claim') or state.get('claim_closed'):
    raise SystemExit('Claim the slice first (launch.py claim).')
  node = identity()
  if any(not s.startswith('READY') for s in setup_status(state, node)):
    raise SystemExit('Runtime setup is not READY on every host.')
  described = rl.describe(node)
  idle = rl.devices_idle(node)
  if described.get('state') != 'READY' or described.get('health') not in (None, 'HEALTHY') or idle != ['IDLE'] * rl.HOSTS:
    raise SystemExit(f'Slice not launchable: {described.get("state")} {described.get("health")} {idle}')
  if str(described.get('id')) != state.get('node_id'):
    raise SystemExit('The claimed TPU instance was replaced; close the claim and claim again.')
  claim = state['claim']
  env = dict(HOME=rl.TPU_HOME, PYTHONUNBUFFERED='1', JAX_PLATFORMS='tpu', NEW_MODEL_DESIGN='1', TOKENIZERS_PARALLELISM='false',
             HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=f'{state["src"]}/{WORKER_REL}', WANDB_MODE='offline',
             WANDB_SILENT='true', WANDB_DIR=RUN, SFT_DATA=DATA, SFT_RUN_DIR=RUN, SFT_RUN_ID=claim['run_id'],
             SFT_ACCELERATOR=state['accelerator'], SFT_SITE=SITE or '',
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
  rl.per_worker(lambda w: rl.ssh(f'sudo -n systemctl stop qwen35g-sft-{tag}-w{w} 2>/dev/null || true; pkill -u {rl.TPU_USER} -f "{pattern}" || true',
                                 worker=w, check=False, identity=node))
  if state.get('claim') and not state.get('claim_closed'):
    for attempt in range(25):
      # A claim whose lease already expired is LOST and Jobman refuses further observations: it is closed.
      if claim_state(state) == 'LOST':
        break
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


OUTPUT_FILES = ('sft-worker.log', 'sft-worker-status.json', 'sft-unit.log', 'budget-metrics.jsonl', 'budget-cumulative-worker-*.json',
                'token-counts.jsonl', 'resolved-config-worker-*.json', 'progress-worker-*.json')


def collect_script(bucket, region, dest):
  """Shell for one host: check the bucket region, then upload this host's output files to `dest` (a bucket prefix)."""
  return (region_check(bucket, region) + f'cd {RUN}\n'
          f'set -- $(ls -d {" ".join(OUTPUT_FILES)} 2>/dev/null || true)\n'
          f'if [ "$#" -gt 0 ]; then gcloud storage cp "$@" {dest}/; fi\n'
          'echo "UPLOADED=$#"')


def token_count_script(bucket, region, prefix):
  """Shell for worker 0: count the token-distribution .npz files under `prefix` (one listing of that prefix)."""
  return (region_check(bucket, region) +
          f'n=$(gcloud storage ls {prefix} | grep -c "\\.npz$" || true)\n'
          'echo "NPZ=$n"')


def cmd_collect(args):
  """Each host uploads its logs, status, budget records and token counts straight to the regional bucket.

  Nothing comes down to the controller: every Cloud Storage call runs on the TPU, and each host returns one short
  line over SSH (user 2026-10-28: the vis-della controller makes no GCS calls and downloads no outputs). The
  per-update token-distribution .npz files are uploaded by JAX process 0 during training; worker 0 counts them."""
  state = load_state(args)
  node = identity()
  o = RECIPE['output']
  region = node['zone'].rsplit('-', 1)[0]
  prefix = f'{o["base_output_directory"]}/{o["run_name"]}'
  dest = f'{prefix}/run-outputs/{state["run_id"]}'
  uploaded = []
  for w in range(rl.HOSTS):
    p = tpu_shell(node, collect_script(o['bucket'], region, f'{dest}/worker-{w:02d}'), worker=w, timeout=1800)
    uploaded.append(int(marker(p, 'UPLOADED=')))
  npz = int(marker(tpu_shell(node, token_count_script(o['bucket'], region, f'{prefix}/token-distribution/')), 'NPZ='))
  receipt = dict(at=time.time(), run_id=state['run_id'], bucket=dest, files_per_worker=uploaded,
                 token_distribution_prefix=f'{prefix}/token-distribution/', token_distribution_files=npz,
                 expected_updates=RECIPE['optimizer_updates'])
  local = Path(args.run_dir) / 'outputs' / state['run_id']
  local.mkdir(parents=True, exist_ok=True)
  (local / 'collect-receipt.json').write_text(json.dumps(receipt, indent=1))
  print(json.dumps(receipt))
  return receipt


def wandb_api_key():
  """The controller's W&B key (from `wandb login`). It only ever travels on the ssh stdin, never in a command line, a file or a message."""
  key = os.environ.get('WANDB_API_KEY')
  if not key:
    try:
      auth = netrc.netrc(os.path.expanduser('~/.netrc')).authenticators('api.wandb.ai')
    except Exception:  # pylint: disable=broad-except
      auth = None  # a parse error can quote the file: no details
    key = auth and auth[2]
  if not key:
    raise RuntimeError('no W&B key on the controller: the user runs `wandb login`')
  return key


def wandb_sync_script():
  """Shell for one host: reads the key from stdin into this shell's environment (never written to the TPU), syncs each offline run whose
  file changed since its last sync, and prints one short line per run; wandb's own output stays in wandb-sync.log on the host."""
  py = f'{rl.RUNTIME}/venv/bin/python'
  return f"""IFS= read -r WANDB_API_KEY; export WANDB_API_KEY
cd {RUN} 2>/dev/null && test -d wandb || exit 0
for r in wandb/offline-run-*; do
  test -d "$r" || continue
  size=$(stat -c %s "$r"/*.wandb 2>/dev/null | paste -sd+)
  test "$size" = "$(cat "$r/.synced-size" 2>/dev/null)" && continue
  if timeout 300 {py} -m wandb sync --include-synced "$r" >> wandb-sync.log 2>&1; then
    echo "$size" > "$r/.synced-size"; echo "$(basename "$r") synced"
  else
    rc=$?; echo "$(basename "$r") failed $rc"
  fi
done"""


def cmd_sync_wandb(args):
  """W&B runs offline on JAX process 0 (any host). Each host syncs its own offline runs straight to W&B (user 2026-11-02, "yes do this": the
  vis-della controller stops copying them down); only one short line per run comes back."""
  node = identity()
  key = wandb_api_key()
  errors = []
  for w in range(rl.HOSTS):
    p = rl.ssh(wandb_sync_script(), worker=w, timeout=600, check=False, stdin=key + '\n', identity=node)
    print(f'worker {w}: {p.stdout.strip()[-500:]}')
    if p.returncode or ' failed ' in p.stdout:
      errors.append(f'worker {w} rc={p.returncode}: {p.stdout.strip()[-200:]}')
  if errors:
    raise RuntimeError('W&B sync: ' + '; '.join(errors))


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--run-dir', default=RUN_DIR)
  parser.add_argument('--tmp', default='/tmp')
  sub = parser.add_subparsers(dest='cmd', required=True)
  for name in ('select', 'claim', 'stage', 'setup', 'start', 'status', 'collect', 'sync-wandb'):
    sub.add_parser(name)
  p = sub.add_parser('stop')
  p.add_argument('--reason', required=True)
  args = parser.parse_args()
  Path(args.run_dir).mkdir(parents=True, exist_ok=True)
  globals()['cmd_' + args.cmd.replace('-', '_')](args)


if __name__ == '__main__':
  main()
