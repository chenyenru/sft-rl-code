"""Stage and run the Gemma 4 26B-A4B base OpenR1-Math-220k full-data SFT on idle, unreserved us-east5 capacity.

Run from the us-east5 controller (supervisor.py drives it; every subcommand is idempotent):

  launch.py candidates   read-only: every compatible us-east5 slot and why it is or is not launchable
  launch.py select       bind the first launchable slot (READY, healthy, unreserved, unclaimed, idle chips)
  launch.py claim        Jobman claim on the bound slot (taken before staging)
  launch.py upload-data  once: train.jsonl to its content-addressed same-region bucket path (create-once)
  launch.py stage        bundle (committed repo + submodules + tokenizer), unpacked on every host; each host copies
                         train.jsonl from the regional bucket and checks its sha256 (scp from the controller if not)
  launch.py setup        build the pinned runtime on every host (runtime/host_setup.sh)
  launch.py start        one tracked MaxText train_sft process per host (worker/tracked_entry.py)
  launch.py status | collect | sync-wandb | stop --reason R

Capacity policy (AGENTS.md): only slots that no other experiment holds, and only while the Jobman lifecycle is ACTIVE
(registration leaves it PAUSED until the user confirms the launch; a claim never sets the lifecycle). A slot whose board reservation or central
capacity reservation names another experiment is never used, so the active RL runs keep their capacity. Placement
is us-east5 only: the controller, data, base checkpoint and bucket are there; nothing is staged to other regions.
Workers log W&B offline; the controller syncs it, so no credential reaches the hosts. Nothing goes to Hugging Face.
"""
import argparse
import concurrent.futures
import hashlib
import json
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RECIPE = json.loads((HERE / 'recipe.json').read_text())
TARGET_UPDATES = RECIPE['optimizer_updates']
EXPERIMENT_ID = RECIPE['experiment']
TITLE = RECIPE['title']
PROJECT = 'vision-mix'
REGION = RECIPE['region']
# Preference: the most HBM headroom and speed first. The recipe is identical on every layout (16-row microbatches,
# two per update); a checkpoint written on one layout resumes on another. v6e-32 at 16,384 tokens is unmeasured: an
# out-of-memory attempt records the layout as failed in launch-state.json and it is skipped from then on.
PREFERENCE = ('v5p-64', 'v5p-32', 'v6e-32')
assert set(PREFERENCE) == set(RECIPE['layouts'])
RUN_DIR = RECIPE['run_dir']
HOST_BASE = '/home/rebecca/gemma4-or1-sft'
RUNTIME = HOST_BASE + '/runtime'
RUN = HOST_BASE + '/run'
DATA = HOST_BASE + f'/data/train-{RECIPE["train_jsonl_sha256"][:16]}.jsonl'
EXPERIMENT_REL = 'experiments/gemma4-26b-a4b/openr1-math-sft'
WORKER_REL = EXPERIMENT_REL + '/worker'
TOKENIZER_SRC = Path(RECIPE['tokenizer_source'])
SSH_KEY = '/home/rebecca/.ssh/google_compute_engine'
JOBMAN_PY = '/home/rebecca/.venvs/jobman-v4/bin/python'
WANDB_CLI = '/home/rebecca/gemma4-26b-gsm8k-20260911/wandb-observer-venv/bin/wandb'  # 0.30, reads 0.28 offline runs
BOARD = 'http://127.0.0.1:8787/api/snapshot'
SHARD = 'production'
UNIT_PREFIX = 'g4or1'


def git(*args, cwd=REPO):
  return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def bundle_key():
  if git('status', '--porcelain', '--ignore-submodules=none'):
    raise SystemExit('Commit the repo (and submodules) first: the bundle is built from HEAD.')
  heads = [git('rev-parse', 'HEAD')] + [git('rev-parse', 'HEAD', cwd=REPO / m) for m in ('third_party/maxtext', 'third_party/tunix')]
  return hashlib.sha256(' '.join(heads).encode()).hexdigest()[:16], heads


def jobman_json(code, *args, stdin=None):
  p = subprocess.run([JOBMAN_PY, '-c', code, *args], capture_output=True, text=True, input=stdin)
  if p.returncode:
    raise RuntimeError(f'jobman call failed: {p.stderr[-1500:]}')
  return json.loads(p.stdout.strip().splitlines()[-1])


def node(resource_id):
  """The TPU currently bound to the Jobman resource (follows replacements under the same resource ID)."""
  code = ('import json,sys;from jobman.database import Database;'
          'print(json.dumps(Database().resource_observation_identity(sys.argv[1])))')
  identity = jobman_json(code, resource_id)
  if not identity or identity['accelerator'] not in RECIPE['layouts']:
    raise SystemExit(f'No {"/".join(PREFERENCE)} bound to {resource_id}: {identity}')
  if not identity['zone'].startswith(REGION + '-'):
    raise SystemExit(f'{resource_id} is in {identity["zone"]}, not {REGION}')  # never stage to another region
  return dict(identity, resource_id=resource_id)


def hosts(identity):
  return RECIPE['layouts'][identity['accelerator']]['processes']


def ssh(command, identity, worker='all', timeout=900, check=True, stdin=None):
  cmd = ['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', identity['tpu_name'], f'--project={PROJECT}', f'--zone={identity["zone"]}',
         f'--worker={worker}', f'--ssh-key-file={SSH_KEY}', '--quiet', f'--command={command}']
  p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, input=stdin)
  if check and p.returncode:
    raise RuntimeError(f'ssh worker {worker} failed ({p.returncode}): {p.stderr[-2000:]}{p.stdout[-2000:]}')
  return p


def per_worker(fn, identity):
  n = hosts(identity)
  with concurrent.futures.ThreadPoolExecutor(n) as ex:
    return list(ex.map(fn, range(n)))


def describe(identity):
  p = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', identity['tpu_name'], f'--project={PROJECT}',
                      f'--zone={identity["zone"]}', '--format=json'], capture_output=True, text=True, check=True)
  return json.loads(p.stdout)


def devices_idle(identity):
  """IDLE/BUSY per host from the TPU device files. A failed SSH raises: it never counts as idle."""
  code = ('d=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
          'if sudo -n fuser $d >/dev/null 2>&1; then echo BUSY; else echo IDLE; fi')
  return per_worker(lambda w: ssh(code, identity, worker=w, timeout=120).stdout.strip().splitlines()[-1], identity)


def systemd_run(unit, command, env, log, workdir):
  setenv = ' '.join('--setenv=' + shlex.quote(f'{k}={v}') for k, v in env.items())
  return (f'sudo -n systemctl reset-failed {unit} 2>/dev/null; '
          f'sudo -n systemd-run --uid=rebecca --collect --unit={unit} --property=WorkingDirectory={workdir} '
          f'--property=LimitMEMLOCK=infinity --property=LimitNOFILE=1048576 '
          f'--property=StandardOutput=append:{log} --property=StandardError=append:{log} {setenv} '
          + ' '.join(shlex.quote(c) for c in command) + f' && echo {unit}')


def load_state(args):
  p = Path(args.run_dir) / 'launch-state.json'
  return json.loads(p.read_text()) if p.exists() else {}


def save_state(args, state):
  p = Path(args.run_dir) / 'launch-state.json'
  t = p.with_suffix('.tmp')
  t.write_text(json.dumps(state, indent=2, default=str))
  t.replace(p)


def identity(state):
  return node(state['resource_id'])


# ----------------------------------------------------------------------------------------------- capacity selection
def claim_rows():
  code = ('import json;from jobman.database import Database;from jobman.external import ExternalRuns;'
          'print(json.dumps([dict(experiment_id=r["experiment_id"],resource_id=r["resource_id"],state=r["state"]) for r in ExternalRuns(Database()).rows() '
          'if r["state"] in ("RUNNING","UNKNOWN","LAUNCHING")]))')
  return jobman_json(code)


def central_reservations():
  code = ('import sys,json;sys.path.insert(0,"/home/rebecca/controller/central-recovery-20260920");'
          'import staging_reservations;print(json.dumps(staging_reservations.reservations()))')
  return jobman_json(code)


def board_resources():
  with urllib.request.urlopen(BOARD, timeout=25) as r:
    return json.load(r)['resources']


def failed_layouts():
  p = Path(RUN_DIR) / 'launch-state.json'
  return json.loads(p.read_text()).get('layout_failed', {}) if p.exists() else {}


# ------------------------------------------------------------------------------------- shared us-east5 pool (2026-10-22)
# The user put this run first in the us-east5 pool ("Join pool first (SFT > A > B > C)"). The pool and its protocol
# belong to the PostTraining9.8k RLVR controllers (pool.json there): fcntl pool.lock around every placement decision,
# pool-state/<run>.json intents, and pool_choice() below, copied verbatim (tests/test_preflight.py compares it with
# the RLVR controller's). Pool slots keep their nominal RLVR owner on the board and in the central reservation; the
# Jobman claim names the run that trains. This run takes part only once pool.json lists it (runs["SFT"]); until then it
# uses unreserved slots only, as before.
POOL_DIR = Path('/home/rebecca/grpo-gsm8k-20260912/pt98k-rlvr-20261020')
POOL_FILE = POOL_DIR / 'pool.json'
POOL_RUN = 'SFT'
POOL_FRESH = 1800   # an intent binds others only while it is this recent and its run's controller unit is active
POOL_SKIP = 600     # a slot whose launch failed (busy chips, reserved, claimed, probe error) is passed over this long


def pool():
  return json.loads(POOL_FILE.read_text())


def pool_member():
  """True when pool.json lists this run under POOL_RUN with this experiment and gives it a priority."""
  try:
    p = pool()
  except (OSError, ValueError):
    return False
  r = (p.get('runs') or {}).get(POOL_RUN) or {}
  return r.get('experiment') == EXPERIMENT_ID and POOL_RUN in (p.get('priority') or [])


def pool_experiments():
  return {r['experiment'] for r in pool()['runs'].values()} if pool_member() else set()


class pool_lock:
  """One placement decision at a time across the pool controllers (the RLVR controllers' lock file)."""
  def __enter__(self):
    import fcntl  # pylint: disable=import-outside-toplevel
    self.f = (POOL_DIR / 'pool.lock').open('a')
    fcntl.flock(self.f, fcntl.LOCK_EX)
    return self

  def __exit__(self, *exc):
    import fcntl  # pylint: disable=import-outside-toplevel
    fcntl.flock(self.f, fcntl.LOCK_UN)
    self.f.close()


def write_intent(**kw):
  """This run's pool intent (same fields as the RLVR controllers'); call under pool_lock."""
  d = POOL_DIR / 'pool-state'
  d.mkdir(exist_ok=True)
  rec = dict(run=POOL_RUN, experiment=EXPERIMENT_ID, at=time.time(), waiting=False, placed=False, target=None, usable=[], skip=[])
  rec.update(kw)
  t = d / (POOL_RUN + '.json.tmp')
  t.write_text(json.dumps(rec, indent=1))
  t.replace(d / (POOL_RUN + '.json'))
  return rec


def publish_intent(**kw):
  if pool_member():
    with pool_lock():
      write_intent(**kw)


def read_intents():
  out = {}
  for p in (POOL_DIR / 'pool-state').glob('*.json'):
    try:
      out[p.stem] = json.loads(p.read_text())
    except (OSError, ValueError):
      pass
  return out


def units_alive():
  """Pool runs whose controller unit may still act (only inactive/failed units are dead; unreadable counts as alive)."""
  out = set()
  for r, x in pool()['runs'].items():
    try:
      state = subprocess.run(['systemctl', '--user', 'show', '-p', 'ActiveState', '--value', x['unit']], capture_output=True,
                             text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
      state = ''
    if state not in ('inactive', 'failed'):
      out.add(r)
  return out


# --- verbatim from /home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020/controller.py (compressed style kept)
def pool_choice(run,priority,intents,ready,now,alive,fresh=POOL_FRESH):
 live={r:x for r,x in intents.items() if r!=run and r in alive and now-float(x.get('at',0))<fresh}
 taken={x.get('target') for x in live.values() if x.get('target')}
 avail=[(rid,acc) for rid,acc in ready if rid not in taken]
 for h in priority[:priority.index(run)]:
  x=live.get(h)
  if not x or not x.get('waiting'):continue
  if x.get('target'):return None
  usable,skip=set(x.get('usable') or []),set(x.get('skip') or [])
  if any(acc in usable and rid not in skip for rid,acc in avail):return None
 me=intents.get(run) or {}
 usable,skip=set(me.get('usable') or []),set(me.get('skip') or [])
 return next((rid for rid,acc in avail if acc in usable and rid not in skip),None)
# --- end verbatim


def usable_accelerators():
  failed = failed_layouts()
  return [a for a in PREFERENCE if a not in failed]


def candidates(claimed=None):
  """Rebecca us-east5 slots of a usable accelerator, in preference order then pool order: pool members (any pool-run
  owner) when this run is in the pool, otherwise and besides only slots without another experiment's board reservation."""
  usable = usable_accelerators()
  members = pool()['members'] if pool_member() else []
  rows = []
  for r in board_resources():
    if r.get('region') != REGION or r.get('accelerator') not in usable or 'rebecca' not in (r.get('tpu_name') or ''):
      continue
    if claimed is not None and r['resource_id'] in claimed:
      continue
    rid = r['resource_id']
    rows.append(((PREFERENCE.index(r['accelerator']), members.index(rid) if rid in members else len(members), rid), r))
  return [r for _, r in sorted(rows, key=lambda x: x[0])]


def launchable(row, claimed, central):
  """(identity, described) when the slot may be used now; otherwise the reason it may not."""
  rid = row['resource_id']
  pool_owner_ok = pool_experiments() if rid in (pool()['members'] if pool_member() else []) else set()
  owner = (row.get('reservation') or {}).get('experiment_id')
  if owner and owner != EXPERIMENT_ID and owner not in pool_owner_ok:
    return f'reserved for {owner} ({(row.get("reservation") or {}).get("kind")})'
  if rid in claimed:
    return f'claimed by {claimed[rid]}'
  if row.get('cloud_state') != 'READY':
    return f'cloud {row.get("cloud_state")}'
  try:
    ident = node(rid)
    held = central.get(ident['tpu_name'])
    if held and held != EXPERIMENT_ID and held not in pool_owner_ok:
      return f'central capacity reservation for {held}'
    described = describe(ident)
    if described.get('state') != 'READY' or described.get('health') not in (None, 'HEALTHY'):
      return f'{described.get("state")} {described.get("health")}'
    if len(described.get('networkEndpoints', [])) != hosts(ident):
      return f'{len(described.get("networkEndpoints", []))} hosts, layout needs {hosts(ident)}'
    idle = devices_idle(ident)  # a failed SSH raises: it never counts as idle
    if idle != ['IDLE'] * hosts(ident):
      return f'chips not idle: {idle}'
  except (SystemExit, subprocess.CalledProcessError, RuntimeError, subprocess.TimeoutExpired) as e:
    return f'probe failed: {str(e)[-200:]}'
  return ident, described


def cmd_candidates(args):
  claimed = {r['resource_id']: r['experiment_id'] for r in claim_rows()}
  central = central_reservations()
  print(f'pool member: {pool_member()}  usable: {usable_accelerators()}')
  for row in candidates():
    verdict = launchable(row, claimed, central) if args.probe else (
        (row.get('reservation') or {}).get('experiment_id') or row.get('cloud_state'))
    print(f'{row["resource_id"]:55} {row["accelerator"]:7} {verdict if isinstance(verdict, str) else "LAUNCHABLE"}')


def cmd_select(args):
  """Choose and bind one slot. In the pool: publish this run's intent and take pool_choice()'s slot under pool.lock,
  then probe only that slot; a failed probe skips it for POOL_SKIP. Outside the pool: the first launchable unreserved
  slot. Returns (identity, described) or (None, reasons)."""
  claimed = {r['resource_id']: r['experiment_id'] for r in claim_rows()}
  central = central_reservations()
  state = load_state(args)
  now = time.time()
  skip = {k: v for k, v in (state.get('pool_skip') or {}).items() if v > now}
  ready = [r for r in candidates(claimed) if r.get('cloud_state') == 'READY']
  usable = usable_accelerators()
  if pool_member() and not usable:  # every layout failed: this run cannot place, so it holds nobody back
    publish_intent(waiting=False, usable=[], skip=sorted(skip))
    return None, {'_': f'every layout failed: {sorted(failed_layouts())}'}
  if pool_member():
    members = pool()['members']
    # A non-member slot is a candidate only without another experiment's reservation (checked again by launchable).
    ready = [r for r in ready if r['resource_id'] in members or (r.get('reservation') or {}).get('experiment_id') in (None, EXPERIMENT_ID)]
    with pool_lock():
      write_intent(waiting=True, usable=usable, skip=sorted(skip))
      choice = pool_choice(POOL_RUN, pool()['priority'], read_intents(), [(r['resource_id'], r['accelerator']) for r in ready], now,
                           units_alive())
      write_intent(waiting=True, usable=usable, skip=sorted(skip), target=choice)
    order = [r for r in ready if r['resource_id'] == choice]
  else:
    order = [r for r in ready if r['resource_id'] not in skip]
  reasons = {}
  for row in order:
    verdict = launchable(row, claimed, central)
    if isinstance(verdict, str):
      reasons[row['resource_id']] = verdict
      skip[row['resource_id']] = time.time() + POOL_SKIP
      continue
    ident, described = verdict
    state = load_state(args)
    state['pool_skip'] = skip
    if state.get('resource_id') != row['resource_id']:
      state.update(resource_id=row['resource_id'], staged_node_id=None, setup_unit=None)
    save_state(args, state)
    return ident, described
  state = load_state(args)
  state['pool_skip'] = skip
  save_state(args, state)
  publish_intent(waiting=bool(usable), usable=usable, skip=sorted(skip))
  if not order:
    reasons['_'] = f'pool member={pool_member()}: no READY slot chosen ({len(ready)} READY candidates)'
  return None, reasons


# ------------------------------------------------------------------------------------------------------- Jobman claim
def lifecycle():
  code = ('import json,sys;from jobman.database import Database;r=Database().experiment_states().get(sys.argv[1]);'
          'print(json.dumps(r["lifecycle"] if r is not None else None))')
  return jobman_json(code, EXPERIMENT_ID)


def jobman_claim(state, ident, note):
  code = r'''
import json, sys
from jobman.database import Database
from jobman.external import ExternalRuns
q = json.loads(sys.stdin.read())
DB = Database(); STORE = ExternalRuns(DB)
active = {'RUNNING', 'UNKNOWN', 'LAUNCHING'}
import yaml
from jobman.board import default_registry_path
from jobman.board_assignments import request_lock
with request_lock(DB.root):  # the same lock the pool controllers claim under
    life = DB.experiment_states().get(q['experiment'])
    if life is None or life['lifecycle'] != 'ACTIVE':  # a pause or completion set elsewhere is never overridden
        raise SystemExit('Jobman lifecycle is %s, not ACTIVE: not claiming' % (life['lifecycle'] if life is not None else None))
    for r in STORE.rows():
        if r['resource_id'] == q['rid'] and r['state'] in active:
            raise SystemExit('Active claim on the slice: %s %s' % (r['experiment_id'], r['state']))
        if r['experiment_id'] == q['experiment'] and r['state'] in active:
            raise SystemExit('This run already holds an active claim: %s' % r['resource_id'])
    allowed = set(q['pool_experiments']) | {q['experiment']}
    data = yaml.safe_load(default_registry_path(DB).read_text())
    others = [e['id'] for e in data['experiments'] if e['id'] not in allowed and q['rid'] in e.get('assigned_resource_ids', [])]
    if others:
        raise SystemExit('Resource assigned to %s' % others)
    DB.register_experiment_shards(q['experiment'], [q['shard']])
    c = STORE.claim(q['experiment'], q['shard'], q['rid'], expected_tpu_name=q['node'])
print(json.dumps(dict(run_id=c['run_id'], claim_token=c['claim_token'])))
'''
  members = pool()['members'] if pool_member() else []
  q = dict(rid=state['resource_id'], experiment=EXPERIMENT_ID, shard=SHARD, node=ident['tpu_name'],
           pool_experiments=sorted(pool_experiments()) if state['resource_id'] in members else [])
  del note
  return jobman_json(code, stdin=json.dumps(q))


def jobman(state_name, state, detail, output_uri=None, output_checksum=None):
  """Observe the held claim. Jobman accepts SUCCEEDED only with a durable output URI and its checksum."""
  code = ('import json,sys;from jobman.database import Database;from jobman.external import ExternalRuns;'
          'q=json.loads(sys.stdin.read());S=ExternalRuns(Database());'
          'S.observe(q["token"],q["state"],detail=json.dumps(q["detail"]),'
          '**({"output_uri":q["uri"],"output_checksum":q["checksum"]} if q.get("uri") else {}))')
  p = subprocess.run([JOBMAN_PY, '-c', code], capture_output=True, text=True,
                     input=json.dumps(dict(token=state['claim']['claim_token'], state=state_name, detail=detail, uri=output_uri,
                                           checksum=output_checksum)))
  if p.returncode:
    raise RuntimeError(f'Jobman observe {state_name} failed: {p.stderr[-600:]}')


def claim_state(state):
  code = ('import sys;from jobman.database import Database;from jobman.external import ExternalRuns;'
          'print(next(r["state"] for r in ExternalRuns(Database()).rows() if r["claim_token"]==sys.argv[1]))')
  return subprocess.run([JOBMAN_PY, '-c', code, state['claim']['claim_token']], check=True, capture_output=True,
                        text=True).stdout.strip()


def cmd_claim(args, ident=None, described=None):
  state = load_state(args)
  if state.get('claim') and not state.get('claim_closed'):
    return state
  ident = ident or identity(state)
  described = described or describe(ident)
  try:
    claim = jobman_claim(state, ident, f'{TITLE}: claimed {ident["tpu_name"]} ({ident["accelerator"]}) before staging')
  except (RuntimeError, SystemExit):
    state.setdefault('pool_skip', {})[state['resource_id']] = time.time() + POOL_SKIP  # try other slots meanwhile
    save_state(args, state)
    publish_intent(waiting=True, usable=usable_accelerators(), skip=sorted(state['pool_skip']))
    raise
  state.update(claim=claim, run_id=claim['run_id'], tpu_name=ident['tpu_name'], zone=ident['zone'], node_id=str(described.get('id')),
               accelerator=ident['accelerator'], claimed_at=time.time())
  for k in ('claim_closed', 'stopped', 'running', 'units', 'prestart_errors'):  # a new claim starts its own pre-start count
    state.pop(k, None)
  save_state(args, state)
  publish_intent(placed=True, target=state['resource_id'], run_id=claim['run_id'])
  jobman('RUNNING', state, dict(phase='STAGING', tracking=dict(root=RUN, wandb_project=RECIPE['tracking']['wandb_project'])))
  return state


# ----------------------------------------------------------------------------------------- staging and runtime setup
def data_uri():
  return f'{RECIPE["train_jsonl_bucket"]}'


def sha256_file(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 22), b''):
      h.update(chunk)
  return h.hexdigest()


def cmd_upload_data(args):
  """Create-once upload of train.jsonl and its order/manifest files to the content-addressed regional prefix."""
  del args
  out = RECIPE['output']
  assert bucket_region(out['bucket']) == REGION  # the controller is in us-east5-a; never copy across regions
  local = Path(RECIPE['train_jsonl'])
  assert sha256_file(local) == RECIPE['train_jsonl_sha256'], 'local training data hash'
  prefix = data_uri().rsplit('/', 1)[0]
  for name in ('train.jsonl', 'order.jsonl', 'manifest.json', 'grid-pool-10k.jsonl', 'heldout-openr1-500.jsonl', 'decontamination.json'):
    uri = f'{prefix}/{name}'
    if object_exists(uri):
      print('exists', uri)
      continue
    # if-generation-match=0: create once, never overwrite
    subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0', str(local.parent / name), uri], check=True, capture_output=True,
                   timeout=3600)
    print('uploaded', uri)


def cmd_stage(args):
  state = load_state(args)
  key, heads = bundle_key()
  ident = identity(state)
  src = f'{HOST_BASE}/src/{key}'
  assert hashlib.sha256((TOKENIZER_SRC / 'tokenizer.json').read_bytes()).hexdigest() == RECIPE['tokenizer_json_sha256']
  with tempfile.TemporaryDirectory(dir=args.tmp) as tmp:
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
        part.unlink()
      for f in ('tokenizer.json', 'tokenizer_config.json'):
        tar.add(TOKENIZER_SRC / f, arcname=f'src/{EXPERIMENT_REL}/assets/tokenizer/{f}')
    digest = sha256_file(tar_path)
    print(f'bundle {key}: {tar_path.stat().st_size / 1e6:.0f} MB sha256 {digest[:16]}', flush=True)
    remote_tar = f'/tmp/{UNIT_PREFIX}-bundle-{key}.tar'
    subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', str(tar_path), f'{ident["tpu_name"]}:{remote_tar}', f'--project={PROJECT}',
                    f'--zone={ident["zone"]}', '--worker=all', f'--ssh-key-file={SSH_KEY}', '--quiet'],
                   check=True, capture_output=True, timeout=1800)
  unpack = (f'set -e; test "$(sha256sum {remote_tar} | cut -c1-64)" = {digest}; '
            f'mkdir -p {src} {RUNTIME} {RUN} $(dirname {DATA}); tmp=$(mktemp -d {HOST_BASE}/unpack.XXXX); tar -xf {remote_tar} -C $tmp; '
            f'rm -rf {src}; mv $tmp/src {src}; rm -rf $tmp {remote_tar}; echo "$(hostname) staged {key}"')
  for line in per_worker(lambda w: ssh(unpack, ident, worker=w).stdout.strip().splitlines()[-1], ident):
    print(line)
  # Data: same-region bucket copy on each host (free), sha256-checked; kept across attempts on the same instance.
  want = RECIPE['train_jsonl_sha256']
  fetch = (f'if test -f {DATA} && test "$(sha256sum {DATA} | cut -c1-64)" = {want}; then echo DATA_OK; exit 0; fi; '
           f'rm -f {DATA}.part; (gcloud storage cp {data_uri()} {DATA}.part || gsutil -q cp {data_uri()} {DATA}.part) >/dev/null 2>&1 '
           f'&& test "$(sha256sum {DATA}.part | cut -c1-64)" = {want} && mv {DATA}.part {DATA} && echo DATA_OK || echo DATA_MISSING')
  missing = [w for w, out in enumerate(per_worker(lambda w: ssh(fetch, ident, worker=w, check=False, timeout=1800).stdout.strip(), ident))
             if not out.endswith('DATA_OK')]
  for w in missing:  # fallback: copy from the controller (us-east5; inter-zone transfer at most ~$0.015 per host)
    subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', RECIPE['train_jsonl'], f'{ident["tpu_name"]}:{DATA}.part', f'--project={PROJECT}',
                    f'--zone={ident["zone"]}', f'--worker={w}', f'--ssh-key-file={SSH_KEY}', '--quiet'], check=True, capture_output=True, timeout=3600)
    ssh(f'test "$(sha256sum {DATA}.part | cut -c1-64)" = {want} && mv {DATA}.part {DATA}', ident, worker=w)
  print(f'data on {hosts(ident)} hosts ({len(missing)} by controller copy)')
  state = load_state(args)
  state.update(bundle_key=key, heads=heads, bundle_sha256=digest, src=src, staged_at=time.time(),
               staged_node=ident['tpu_name'], staged_node_id=str(describe(ident).get('id')), data_by_controller_copy=missing)
  state.pop('setup_unit', None)
  save_state(args, state)


def cmd_setup(args):
  state = load_state(args)
  key, src = state['bundle_key'], state['src']
  ident = identity(state)
  unit = f'{UNIT_PREFIX}-setup-{key[:8]}'
  log = f'{RUNTIME}/setup-{key}.log'
  start = (f'test -f {RUNTIME}/setup-{key}.json && echo READY && exit 0; '
           f'systemctl is-active --quiet {unit} && echo RUNNING && exit 0; '
           + systemd_run(unit, ['bash', f'{src}/{EXPERIMENT_REL}/runtime/host_setup.sh'],
                         dict(REPO=src, RUNTIME=RUNTIME, SETUP_KEY=key, SFT_DATA=DATA, HOME='/home/rebecca'), log, src))
  for w, out in enumerate(per_worker(lambda w: ssh(start, ident, worker=w).stdout.strip().splitlines()[-1], ident)):
    print(f'worker {w}: {out}')
  state['setup_unit'] = unit
  state['setup_started_at'] = time.time()
  save_state(args, state)


def setup_status(state, ident):
  key, unit = state['bundle_key'], state.get('setup_unit', '')
  probe = (f'if test -f {RUNTIME}/setup-{key}.json; then echo READY; '
           f'elif systemctl is-active --quiet {unit}; then echo "RUNNING $(grep -o "SETUP_PHASE=[a-z_]*" '
           f'{RUNTIME}/setup-{key}.log | tail -1)"; else echo "STOPPED"; tail -5 {RUNTIME}/setup-{key}.log; fi')
  def one(w):
    # A short cap: a host that is being preempted can hold an SSH session open for the full default (900 s seen
    # 2026-10-23); a timeout reads as not ready, and the tick's own describe() then notices a lost slice.
    try:
      return ssh(probe, ident, worker=w, check=False, timeout=180).stdout.strip()
    except subprocess.TimeoutExpired:
      return 'SSH_TIMEOUT'
  return per_worker(one, ident)


# ---------------------------------------------------------------------------------------------------------- training
def maxtext_command(state, worker):
  src = state['src']
  py = f'{RUNTIME}/venv/bin/python'
  out = RECIPE['output']
  layout = RECIPE['layouts'][state['accelerator']]
  placement = [f'ici_fsdp_parallelism={layout["ici_fsdp_parallelism"]}', f'ici_tensor_parallelism={layout["ici_tensor_parallelism"]}',
               f'per_device_batch_size={layout["per_device_batch_size"]}'] + layout.get('extra_args', [])  # placement only
  args = [f'{src}/third_party/maxtext/src/maxtext/configs/post_train/sft.yml'] + RECIPE['maxtext_args'] + placement + [
      f'tokenizer_path={src}/{EXPERIMENT_REL}/assets/tokenizer', f'chat_template_path={src}/{WORKER_REL}/chat-template.jinja',
      f'hf_train_files={DATA}', f'load_parameters_path={RECIPE["base_checkpoint"]}',
      f'base_output_directory={out["base_output_directory"]}', f'run_name={out["run_name"]}', f'jax_cache_dir={RUN}/jax-cache']
  tracked = [py, f'{src}/{WORKER_REL}/tracked_entry.py', '--log', f'{RUN}/sft-worker.log', '--status', f'{RUN}/sft-worker-status.json',
             '--run-id', state['run_id'], '--job-id', EXPERIMENT_ID, '--worker', str(worker), '--total-steps', str(TARGET_UPDATES),
             '--wandb-project', RECIPE['tracking']['wandb_project'], '--wandb-run-name', RECIPE['tracking']['wandb_run_name'], '--']
  return tracked + [py, '-u', f'{src}/{WORKER_REL}/run_train.py'] + args


def cmd_start(args):
  state = load_state(args)
  if state.get('running'):
    raise SystemExit('Already started; use status/stop.')
  if not state.get('claim') or state.get('claim_closed'):
    raise SystemExit('Claim the slice first.')
  ident = identity(state)
  if any(not s.startswith('READY') for s in setup_status(state, ident)):
    raise SystemExit('Runtime setup is not READY on every host.')
  described = describe(ident)
  idle = devices_idle(ident)
  if described.get('state') != 'READY' or described.get('health') not in (None, 'HEALTHY') or idle != ['IDLE'] * hosts(ident):
    raise SystemExit(f'Slice not launchable: {described.get("state")} {described.get("health")} {idle}')
  if str(described.get('id')) != state.get('node_id'):
    raise SystemExit('The claimed TPU instance was replaced; close the claim and claim again.')
  claim = state['claim']
  env = dict(HOME='/home/rebecca', PYTHONUNBUFFERED='1', JAX_PLATFORMS='tpu', NEW_MODEL_DESIGN='1', TOKENIZERS_PARALLELISM='false',
             HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=f'{state["src"]}/{WORKER_REL}', WANDB_MODE='offline',
             WANDB_SILENT='true', WANDB_DIR=RUN, WANDB_ENTITY=RECIPE['tracking']['wandb_entity'], SFT_DATA=DATA, SFT_RUN_DIR=RUN,
             SFT_RUN_ID=claim['run_id'], SFT_ACCELERATOR=state['accelerator'], MAXTEXT_ROOT=f'{state["src"]}/third_party/maxtext')
  tag = claim['run_id'][:8]

  def start(w):
    # A new attempt keeps the previous attempt's files beside it; MaxText resumes from the bucket checkpoints.
    prep = (f'mkdir -p {RUN}; cd {RUN}; for f in sft-worker.log sft-worker-status.json progress-worker-{w}.json restore-worker-{w}.json; do '
            f'test -f $f && mv $f $f.before-{tag}; done; '
            # A reused host can keep another job's libtpu lockfile; clear it only when the chips are idle.
            f'd=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
            f'if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $d >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi; ')
    unit = f'{UNIT_PREFIX}-sft-{tag}-w{w}'
    run = systemd_run(unit, maxtext_command(state, w), dict(env, SFT_WORKER=str(w)), f'{RUN}/sft-unit.log',
                      f'{state["src"]}/third_party/maxtext')
    return ssh(prep + run, ident, worker=w).stdout.strip().splitlines()[-1]
  units = per_worker(start, ident)
  state.update(units=units, running=time.time(), attempt_started_step=state.get('optimizer_step', 0))
  save_state(args, state)
  jobman('RUNNING', state, dict(phase='STARTING', units=units, accelerator=state['accelerator'],
                                tracking=dict(root=RUN, status=f'{RUN}/sft-worker-status.json', log=f'{RUN}/sft-worker.log',
                                              wandb_project=RECIPE['tracking']['wandb_project'])))
  print(json.dumps(dict(run_id=claim['run_id'], units=units), indent=2))


def read_status(state, ident):
  """Per host: tracked status, restore record and the last log line (None fields when absent)."""
  code = ('import json,pathlib,sys;r=pathlib.Path(%r);w=sys.argv[1];out={}\n'
          'for k,n in (("status","sft-worker-status.json"),("restore","restore-worker-%%s.json"%%w)):\n'
          ' p=r/n\n'
          ' out[k]=json.loads(p.read_text()) if p.exists() else None\n'
          'print(json.dumps(out))') % RUN

  def probe(w):
    p = ssh(f'python3 -c {shlex.quote(code)} {w}', ident, worker=w, check=False, timeout=120)
    try:
      return json.loads(p.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
      return {'ssh_error': (p.stderr or p.stdout)[-300:]}
  return per_worker(probe, ident)


def cmd_status(args):
  state = load_state(args)
  ident = identity(state)
  if not state.get('running'):
    for w, s in enumerate(setup_status(state, ident)):
      print(f'worker {w} setup: {s[:200]}')
    return
  for w, s in enumerate(read_status(state, ident)):
    st = s.get('status') or {}
    print(w, json.dumps({k: st.get(k) for k in ('state', 'phase', 'optimizer_step', 'updated_at', 'last_log_at', 'exit_code')}),
          json.dumps(s.get('restore')), s.get('ssh_error', '')[:200])


def claimed_slice_gone(state):
  p = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'describe', state['tpu_name'], f'--project={PROJECT}',
                      f'--zone={state["zone"]}', '--format=json'], capture_output=True, text=True)
  if p.returncode:
    return 'NOT_FOUND' in p.stderr
  n = json.loads(p.stdout)
  return n.get('state') in ('PREEMPTED', 'DELETING', 'TERMINATED', 'SUSPENDED', 'SUSPENDING') or str(n.get('id')) != state.get('node_id')


def cmd_stop(args):
  """Stop this run's processes (when the slice still exists) and close the Jobman claim."""
  state = load_state(args)
  if state.get('running') and not claimed_slice_gone(state):
    try:
      ident = identity(state)
    except SystemExit:  # resource rebound elsewhere: stop on the TPU this attempt ran on
      ident = dict(tpu_name=state['tpu_name'], zone=state['zone'], accelerator=state['accelerator'])
    tag = state['run_id'][:8]
    pattern = WORKER_REL.replace('/worker', '/[w]orker') + '/(run_train|tracked_entry).py'
    per_worker(lambda w: ssh(f'sudo -n systemctl stop {UNIT_PREFIX}-sft-{tag}-w{w} 2>/dev/null || true; pkill -u rebecca -f "{pattern}" || true',
                             ident, worker=w, check=False), ident)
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


# ---------------------------------------------------------------------------------------------- outputs and tracking
def checkpoint_uri(trainer_step):
  out = RECIPE['output']
  return f'{out["base_output_directory"]}/{out["run_name"]}/checkpoints/{trainer_step}'


def object_exists(uri):
  return subprocess.run(['gcloud', 'storage', 'objects', 'describe', uri, '--format=value(name)'], capture_output=True).returncode == 0


def checkpoint_committed(uri):
  """True once the checkpoint at `uri` is committed. Orbax writes _CHECKPOINT_METADATA when a save starts (commit
  timestamp null) and sets commit_timestamp_nsecs at commit, so the file's existence alone proves nothing."""
  p = subprocess.run(['gcloud', 'storage', 'cat', uri + '/_CHECKPOINT_METADATA'], capture_output=True)
  if p.returncode:
    return False
  try:
    return bool(json.loads(p.stdout).get('commit_timestamp_nsecs'))
  except json.JSONDecodeError:
    return False


def checkpoint_checksum(metadata_uri):
  """sha256 of a checkpoint's _CHECKPOINT_METADATA (one small object read)."""
  data = subprocess.run(['gcloud', 'storage', 'cat', metadata_uri], check=True, capture_output=True).stdout
  return 'sha256:' + hashlib.sha256(data).hexdigest()


def bucket_region(bucket):
  return subprocess.run(['gcloud', 'storage', 'buckets', 'describe', f'gs://{bucket}', '--format=value(location)'],
                        check=True, capture_output=True, text=True).stdout.strip().lower()


OUTPUT_FILES = ('sft-worker.log', 'sft-worker-status.json', 'sft-unit.log', 'resolved-config-worker-*.json', 'progress-worker-*.json',
                'restore-worker-*.json')


def cmd_collect(args):
  """Copy every host's logs, status and resolved config to the controller and the regional bucket (same region)."""
  state = load_state(args)
  ident = identity(state)
  dest = Path(args.run_dir) / 'outputs' / state['run_id']
  for w in range(hosts(ident)):
    tar = dest / f'worker-{w:02d}.tar'
    tar.parent.mkdir(parents=True, exist_ok=True)
    with tar.open('wb') as f:
      subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', ident['tpu_name'], f'--project={PROJECT}', f'--zone={ident["zone"]}',
                      f'--worker={w}', f'--ssh-key-file={SSH_KEY}', '--quiet',
                      '--command=cd ' + RUN + ' && tar -cf - --ignore-failed-read $(ls -d ' + ' '.join(OUTPUT_FILES) + ' 2>/dev/null)'],
                     stdout=f, timeout=900, check=False)
    out = dest / f'worker-{w:02d}'
    out.mkdir(exist_ok=True)
    if tar.stat().st_size:
      subprocess.run(['tar', '-xf', str(tar), '-C', str(out)], check=True)
    tar.unlink()
  o = RECIPE['output']
  prefix = f'{o["base_output_directory"]}/{o["run_name"]}'
  assert bucket_region(o['bucket']) == ident['zone'].rsplit('-', 1)[0] == REGION  # never copy across regions
  subprocess.run(['gcloud', 'storage', 'cp', '-r', str(dest), f'{prefix}/run-outputs/'], check=True, capture_output=True, timeout=1800)
  receipt = dict(at=time.time(), run_id=state['run_id'], local=str(dest), bucket=f'{prefix}/run-outputs/{dest.name}')
  (dest / 'collect-receipt.json').write_text(json.dumps(receipt, indent=1))
  print(json.dumps(receipt))
  return receipt


def cmd_sync_wandb(args):
  """W&B runs offline on JAX process 0 (any host); copy every host's offline runs and sync them. Returns run URLs."""
  state = load_state(args)
  ident = identity(state)
  local = Path(args.run_dir) / 'wandb-offline'
  local.mkdir(parents=True, exist_ok=True)
  for w in range(hosts(ident)):
    tar = local / f'worker-{w}.tar'
    with tar.open('wb') as f:
      subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', ident['tpu_name'], f'--project={PROJECT}', f'--zone={ident["zone"]}',
                      f'--worker={w}', f'--ssh-key-file={SSH_KEY}', '--quiet', f'--command=cd {RUN} && test -d wandb && tar -cf - wandb || true'],
                     stdout=f, timeout=600)
    if tar.stat().st_size:
      subprocess.run(['tar', '-xf', str(tar), '-C', str(local)], check=True)
    tar.unlink()
  urls = []
  for run in sorted((local / 'wandb').glob('offline-run-*')) if (local / 'wandb').exists() else []:
    p = subprocess.run([WANDB_CLI, 'sync', '--include-synced', '--entity', RECIPE['tracking']['wandb_entity'],
                        '--project', RECIPE['tracking']['wandb_project'], str(run)], capture_output=True, cwd=local, text=True)
    text = p.stdout + p.stderr
    urls += [w.rstrip('.,') for w in text.split() if w.startswith('https://wandb.ai/')]
    print(run.name, p.returncode)
  return sorted(set(urls))


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--run-dir', default=RUN_DIR)
  parser.add_argument('--tmp', default='/tmp')
  sub = parser.add_subparsers(dest='cmd', required=True)
  p = sub.add_parser('candidates')
  p.add_argument('--probe', action='store_true', help='also describe/SSH-probe slots that pass the reservation checks')
  for name in ('select', 'claim', 'upload-data', 'stage', 'setup', 'start', 'status', 'collect', 'sync-wandb'):
    sub.add_parser(name)
  p = sub.add_parser('stop')
  p.add_argument('--reason', required=True)
  args = parser.parse_args()
  Path(args.run_dir).mkdir(parents=True, exist_ok=True)
  result = globals()['cmd_' + args.cmd.replace('-', '_')](args)
  if args.cmd == 'select':
    print(json.dumps(result, default=str, indent=1))


if __name__ == '__main__':
  main()
