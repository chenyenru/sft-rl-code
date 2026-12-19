"""Supervisor for the Gemma 4 E4B OpenR1-Math SFT learning-rate sweep (sft/sweep.json), run on the vis-della controller.

One tick a minute:
  - Jobman lifecycle must be ACTIVE; the Jobman claim of every placement is renewed (lease 300 s, local DB, no egress).
  - Capacity: the shared us-east5 pool (pool.json, run E4BSFT at top priority, same pool.lock / pool-state intent protocol
    and pool_choice as the other pool runs). One new slot per tick while a sweep run has no placement.
  - Placement phases: CLONE (repo at the pinned commit on every host, over a forwarded ssh-agent holding only the
    controller's GitHub key) -> SETUP (runtime/host_setup.sh) -> PREPARE (runtime/prepare.sh on worker 0, once overall:
    data built from Hugging Face on the host + base checkpoint conversion, both create-once in the bucket) -> STAGE (each
    host copies sft/train.jsonl from the bucket) -> TRAIN (sft/worker/run_sft.py on every host) -> next pending run on the
    same slice, or RELEASE.
  - A run resumes from its own checkpoints (base_output_directory/run_name) on any later placement. A failure before the
    first measured optimizer step that reports RESOURCE_EXHAUSTED moves that accelerator to its next layout.
Egress (vis-della pays for every byte from GCP): one status SSH per worker per 5 min, each reply a few KB.

  supervisor.py run        the loop (systemd user unit gemma4-e4b-openr1-sftrl.service)
  supervisor.py status     print the state summary
  supervisor.py candidates read-only: pool slots and why each is or is not usable now
"""
import concurrent.futures
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import traceback
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SWEEP = json.loads((HERE / 'sft' / 'sweep.json').read_text())
RECIPE = json.loads((HERE / 'sft' / 'recipe.json').read_text())
EXPERIMENT_ID = SWEEP['experiment']
POOL_RUN = SWEEP['pool_run']
# Layouts come from src/sftrl/hw/layouts/gemma4-e4b-sft.json (src/sftrl/hw/SWITCH_PLAN.md step 1). Until step 4,
# sweep.json's 'layouts' is kept identical to it (src/sftrl/hw/tests checks this), so when src/ is missing or older
# than this file (a checkout without the package), the supervisor falls back to sweep.json instead of failing to start.
# The fallback and the sys.path line go away in step 4 and with a pyproject.toml.
sys.path.insert(0, str(REPO / 'src'))


def _load_layouts():
  """(LAYOUTS, source). Falls back only for a missing or older package, a missing file or an invalid layout file; a
  bug inside the loader still raises."""
  try:
    from sftrl.hw import store
  except ImportError as e:
    return None, f'{type(e).__name__}: {e}'
  if not hasattr(store, 'sweep_table'):
    return None, 'src/sftrl/hw/store.py predates sweep_table'
  try:
    return store.sweep_table('gemma4-e4b-sft'), None
  except (OSError, store.LayoutFileError) as e:
    return None, f'{type(e).__name__}: {e}'


LAYOUTS, _why = _load_layouts()
if LAYOUTS is None:
  print(f'supervisor: layouts from sft/sweep.json, not src/sftrl/hw ({_why})', file=sys.stderr)
  LAYOUTS, LAYOUTS_SOURCE = SWEEP['layouts'], 'sft/sweep.json (fallback)'
else:
  LAYOUTS_SOURCE = 'src/sftrl/hw/layouts/gemma4-e4b-sft.json'
RUN_DIR = HERE / 'runs' / EXPERIMENT_ID
STATE_PATH = RUN_DIR / 'supervisor-state.json'
STATUS_PATH = RUN_DIR / 'supervisor-status.json'
PLACEMENT_KEYS = ('session', 'tpu_name', 'accelerator', 'phase', 'phase_at', 'run', 'eval', 'error', 'closed')
PROJECT, REGION, BUCKET = 'vision-mix', 'us-east5', SWEEP['bucket']
ZONES = ['us-east5-a', 'us-east5-b', 'us-east5-c']
SSH_KEY = '/home/chenyenru/.ssh/google_compute_engine'
GITHUB_KEY = '/home/chenyenru/.ssh/id_ed25519_github'
JOBMAN_PY = '/home/chenyenru/.venvs/jobman-v4/bin/python'
BOARD = 'http://127.0.0.1:8787/api/snapshot'
TPU_USER = 'rebecca'
HOST_BASE = f'/home/{TPU_USER}/e4b-openr1'
JAX_CACHE_DIR = None   # MaxText jax_cache_dir for SFT; None = f'{HOST_BASE}/jax-cache' on each host (a wrapper may set a bucket path)
RUNTIME = f'{HOST_BASE}/runtime'
UNIT = 'e4bsft'
REMOTE = 'git@github.com:chenyenru/sft-rl-code.git'
TICK = 60
POLL_EVERY = 300
SETUP_DEADLINE = 3 * 3600
PREPARE_DEADLINE = 6 * 3600
STALE_PROGRESS = 45 * 60      # no new optimizer step for this long while TRAINING -> inspect the log tail
MAX_FAILURES = 3              # attempts without measured progress per TPU instance
UNHEALTHY_GRACE = 20 * 60     # a slice unhealthy (e.g. UNHEALTHY_MAINTENANCE, SSH timing out) this long is treated as gone
MAX_PREPARE_FAILURES = 3      # prepare.sh failures (not lost slices) before preparation stops and waits for a fix
POOL_DIR = Path('/home/chenyenru/grpo-gsm8k-20260912/pt98k-rlvr-20261020')
POOL_FILE = POOL_DIR / 'pool.json'
POOL_FRESH = 1800
POOL_SKIP = 600
PREFERENCE = SWEEP['preference']   # fastest first; every us-east5 type the user has (sft/sweep.json)


def run_name(stage, lr):
  return f'{stage}-lr{lr:.0e}'.replace('e-0', 'e-')


def run_specs():
  """Every training run: the 1-epoch LR sweep, then (sweep.json "full") one 3-epoch run per LR with epoch checkpoints kept."""
  specs = {run_name('sweep', lr): dict(lr=lr, epochs=SWEEP['epochs'], checkpoint_every=SWEEP['checkpoint_every_updates'],
                                       keep=SWEEP['keep_checkpoints'], output='sft-sweep', epoch_checkpoints=False)
           for lr in SWEEP['learning_rates']}
  full = SWEEP.get('full')
  for lr in (full or {}).get('learning_rates', []):
    specs[run_name('full', lr)] = dict(lr=lr, epochs=full['epochs'], checkpoint_every=full['checkpoint_every_updates'],
                                       keep=full['keep_checkpoints'], output=full['output'], epoch_checkpoints=full['epoch_checkpoints'])
  # sweep.json "fp32_weights": the 1-epoch sweep again with MaxText overrides (weight_dtype=float32); evaluated like the sweep
  fp32 = SWEEP.get('fp32_weights')
  for lr in (fp32 or {}).get('learning_rates', []):
    specs[run_name('sweep-fp32w', lr)] = dict(lr=lr, epochs=SWEEP['epochs'], checkpoint_every=SWEEP['checkpoint_every_updates'],
                                              keep=SWEEP['keep_checkpoints'], output='sft-sweep', epoch_checkpoints=False,
                                              maxtext_overrides=fp32['maxtext_overrides'])
  # ... and (fp32_weights "full_learning_rates") the 3-epoch run with the same overrides, evaluated at each epoch like "full"
  for lr in (fp32 or {}).get('full_learning_rates', []):
    specs[run_name('full-fp32w', lr)] = dict(lr=lr, epochs=full['epochs'], checkpoint_every=full['checkpoint_every_updates'],
                                             keep=full['keep_checkpoints'], output=full['output'], epoch_checkpoints=full['epoch_checkpoints'],
                                             maxtext_overrides=fp32['maxtext_overrides'])
  # sweep.json "constant_lr": the "full" recipe for more epochs at a constant LR after warmup (learning_rate_final_fraction=1.0),
  # so its epoch checkpoints are comparable; evaluated at each epoch like "full"
  const = SWEEP.get('constant_lr')
  for lr in (const or {}).get('learning_rates', []):
    specs[run_name(const['name'], lr)] = dict(lr=lr, epochs=const['epochs'], checkpoint_every=full['checkpoint_every_updates'],
                                              keep=full['keep_checkpoints'], output=full['output'], epoch_checkpoints=True,
                                              maxtext_overrides=const['maxtext_overrides'])
  return specs


RUNS = run_specs()
EVAL_PROTOCOL_PATH = HERE / 'eval' / 'protocol.json'
EVAL_PROTOCOL = json.loads(EVAL_PROTOCOL_PATH.read_text())
EVAL_SHA = hashlib.sha256(EVAL_PROTOCOL_PATH.read_bytes()).hexdigest()
EVAL_KEY = hashlib.sha256(json.dumps(EVAL_PROTOCOL['runtime'], sort_keys=True).encode()).hexdigest()[:16]
# Types an eval alone may claim (None = every type). Only main() sets it, from sweep.json "eval_accelerators": controllers that
# import this module (eval_codeforces.py on v6e-8, supervise_60k.py, ...) keep every type.
EVAL_ACCELERATORS = None


def use_protocol_at(commit):
  """Take the eval protocol from `commit`, the clone the hosts run, instead of the working tree (sweep.json decided
  "eval_protocol"): run_eval.sh and aggregate.py read that clone's protocol.json, and the output prefix is named by its SHA-256."""
  global EVAL_PROTOCOL, EVAL_SHA, EVAL_KEY
  raw = subprocess.run(['git', 'show', f'{commit}:{EVAL_PROTOCOL_PATH.relative_to(REPO).as_posix()}'], cwd=REPO, check=True,
                       capture_output=True, timeout=60).stdout
  EVAL_PROTOCOL = json.loads(raw)
  EVAL_SHA = hashlib.sha256(raw).hexdigest()
  EVAL_KEY = hashlib.sha256(json.dumps(EVAL_PROTOCOL['runtime'], sort_keys=True).encode()).hexdigest()[:16]


EVAL_DEADLINE = 5 * 3600    # one attempt: setup, conversion, 1,739 problems (3,689 samples), grading for one label
MAX_EVAL_FAILURES = 4
PRIORITY_EVALS = SWEEP.get('priority_evals', [])   # label substrings: first in the eval queue, and ahead of training on a ready slice


def priority_eval(label):
  return any(s in label for s in PRIORITY_EVALS)


def eval_labels():
  """Benchmark eval targets (eval/protocol.json: AIME 2026, MATH-500, GSM8K-Platinum): the base model, each 1-epoch sweep
  checkpoint, each epoch of each multi-epoch run."""
  out = ['base'] + [n for n in RUNS if n.startswith('sweep-')]
  return out + [f'{n}-ep{k}' for n, r in RUNS.items() if n.startswith('full-') and r.get('epoch_checkpoints') for k in range(1, r['epochs'] + 1)]


# ------------------------------------------------------------------------------------------------------- shared pool
def pool():
  return json.loads(POOL_FILE.read_text())


def pool_member():
  try:
    p = pool()
  except (OSError, ValueError):
    return False
  r = (p.get('runs') or {}).get(POOL_RUN) or {}
  return r.get('experiment') == EXPERIMENT_ID and POOL_RUN in (p.get('priority') or [])


class pool_lock:

  def __enter__(self):
    self.f = (POOL_DIR / 'pool.lock').open('a')
    fcntl.flock(self.f, fcntl.LOCK_EX)
    return self

  def __exit__(self, *exc):
    fcntl.flock(self.f, fcntl.LOCK_UN)
    self.f.close()


def write_intent(**kw):
  d = POOL_DIR / 'pool-state'
  d.mkdir(exist_ok=True)
  rec = dict(run=POOL_RUN, experiment=EXPERIMENT_ID, at=time.time(), waiting=False, placed=False, target=None, usable=[], skip=[])
  rec.update(kw)
  t = d / (POOL_RUN + '.json.tmp')
  t.write_text(json.dumps(rec, indent=1))
  t.replace(d / (POOL_RUN + '.json'))
  return rec


def read_intents():
  out = {}
  for p in (POOL_DIR / 'pool-state').glob('*.json'):
    try:
      out[p.stem] = json.loads(p.read_text())
    except (OSError, ValueError):
      pass
  return out


def units_alive():
  out = set()
  for r, x in pool()['runs'].items():
    try:
      state = subprocess.run(['systemctl', '--user', 'show', '-p', 'ActiveState', '--value', x['unit']], capture_output=True, text=True,
                             timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
      state = ''
    if state not in ('inactive', 'failed'):
      out.add(r)
  return out


# --- verbatim from /home/chenyenru/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020/controller.py (as in VEROSFT)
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


# --------------------------------------------------------------------------------------------------------- utilities
def atomic(path, value):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(f'.{path.name}.tmp')
  tmp.write_text(json.dumps(value, indent=1, default=str))
  tmp.replace(path)


def log(msg):
  print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + ' ' + msg, flush=True)


def jobman(op, **q):
  p = subprocess.run([JOBMAN_PY, str(HERE / 'controller' / 'jobman_ops.py')], input=json.dumps(dict(q, op=op)), capture_output=True,
                     text=True, timeout=180)
  if p.returncode:
    raise RuntimeError(f'jobman {op} failed: {p.stderr[-1200:]}')
  return json.loads(p.stdout.strip().splitlines()[-1])


def gcloud_json(args, timeout=90):
  p = subprocess.run(['gcloud', *args, f'--project={PROJECT}', '--format=json'], capture_output=True, text=True, timeout=timeout)
  return p.returncode, (json.loads(p.stdout) if p.returncode == 0 and p.stdout.strip() else p.stderr)


def describe(tpu_name, zone):
  rc, out = gcloud_json(['compute', 'tpus', 'tpu-vm', 'describe', tpu_name, f'--zone={zone}'])
  if rc == 0:
    return out
  if 'NOT_FOUND' in out:
    return None
  raise RuntimeError(f'describe {tpu_name}: {out[-400:]}')


def ssh(p, command, worker, timeout=300, check=True, agent=False):
  cmd = ['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', f'{TPU_USER}@{p["tpu_name"]}', f'--project={PROJECT}', f'--zone={p["zone"]}',
         f'--worker={worker}', f'--ssh-key-file={SSH_KEY}', '--quiet', f'--command={command}'] + (['--ssh-flag=-A'] if agent else [])
  r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
  if check and r.returncode:
    raise RuntimeError(f'ssh {p["tpu_name"]} worker {worker} rc={r.returncode}: {r.stderr[-800:]}')
  return r


def per_host(p, fn):
  with concurrent.futures.ThreadPoolExecutor(p['hosts']) as ex:
    return list(ex.map(fn, range(p['hosts'])))


def last_line(r):
  lines = (r.stdout or '').strip().splitlines()
  return lines[-1] if lines else ''


IDLE_CODE = ('d=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
             'if sudo -n fuser $d >/dev/null 2>&1; then echo BUSY; else echo IDLE; fi')


def devices_idle(p):
  return per_host(p, lambda w: last_line(ssh(p, IDLE_CODE, w, timeout=120)))


def systemd_run(unit, command, env, log_path, workdir):
  setenv = ' '.join('--setenv=' + shlex.quote(f'{k}={v}') for k, v in env.items())
  return (f'sudo -n systemctl reset-failed {unit} 2>/dev/null; '
          f'sudo -n systemd-run --uid={TPU_USER} --collect --unit={unit} --property=WorkingDirectory={workdir} '
          f'--property=LimitMEMLOCK=infinity --property=LimitNOFILE=1048576 '
          f'--property=StandardOutput=append:{log_path} --property=StandardError=append:{log_path} {setenv} '
          + ' '.join(shlex.quote(c) for c in command) + f' && echo {unit}')


class Agent:
  """A private ssh-agent holding only the GitHub key, for agent-forwarded clones; killed when the supervisor exits."""

  def __init__(self):
    out = subprocess.run(['ssh-agent', '-s'], capture_output=True, text=True, check=True).stdout
    env = dict(line.split(';')[0].split('=', 1) for line in out.splitlines() if '=' in line.split(';')[0])
    self.sock, self.pid = env['SSH_AUTH_SOCK'], env['SSH_AGENT_PID']
    os.environ['SSH_AUTH_SOCK'] = self.sock
    subprocess.run(['ssh-add', '-q', GITHUB_KEY], check=True, capture_output=True)

  def close(self):
    subprocess.run(['kill', self.pid], capture_output=True)
    os.environ.pop('SSH_AUTH_SOCK', None)


# ------------------------------------------------------------------------------------------------------- supervisor
class Supervisor:

  def __init__(self):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    self.state = json.loads(STATE_PATH.read_text()) if STATE_PATH.exists() else {}
    runs = self.state.setdefault('runs', {})
    for n, spec in RUNS.items():   # new stages join as PENDING; finished runs keep their status
      runs.setdefault(n, dict(status='PENDING', session=None, step=0, updates=None)).update(spec)
    evals = self.state.setdefault('evals', {})
    for label in eval_labels():
      evals.setdefault(label, dict(status='PENDING', session=None, failures=0))
    self.state.setdefault('placements', {})
    self.state.setdefault('node_failures', {})
    self.state.setdefault('layout_index', {})
    self.state.setdefault('pool_skip', {})
    self.state.setdefault('prepare', dict(status='PENDING'))
    self.verdicts, self.pool_note, self.board_cache, self.agent = {}, '', (0, []), None

  def save(self):
    atomic(STATE_PATH, self.state)

  # ---------------------------------------------------------------- commit, data and checkpoint identities
  def commit(self):
    """The launch commit, pinned at the first claim (like the DAPO supervisor): origin/main of this checkout."""
    if not self.state.get('commit'):
      subprocess.run(['git', 'fetch', '-q', 'origin'], cwd=REPO, check=True, timeout=120)
      self.state['commit'] = subprocess.run(['git', 'rev-parse', 'origin/main'], cwd=REPO, check=True, capture_output=True,
                                            text=True).stdout.strip()
      log(f'pinned commit {self.state["commit"][:12]}')
    return self.state['commit']

  def data_prefix(self):
    """Named by the commit that built it (data_commit, pinned at the first preparation), so a later code commit reuses it."""
    d = SWEEP['data']
    self.state.setdefault('data_commit', self.commit())
    return f'{SWEEP["prefix"]}/data/{self.state["data_commit"][:12]}-t{d["traces_per_problem"]}-h{d["heldout"]}-rl{d["rl_fraction"]}-s{d["split_seed"]}'

  def train_rows(self):
    stats = self.state['prepare'].get('stats') or {}
    return (stats.get('sft') or {}).get('rows')

  # ---------------------------------------------------------------- capacity
  def board(self):
    if time.time() - self.board_cache[0] > 100:
      with urllib.request.urlopen(BOARD, timeout=25) as r:
        self.board_cache = (time.time(), json.load(r)['resources'])
    return self.board_cache[1]

  def requeue_run(self, name):
    """A run whose attempt ended goes back to PENDING, or to HELD (held_reason) when check_train found that its
    checkpoint's layout runs nowhere here (layout_hold)."""
    hold = self.state['runs'][name].get('layout_hold')
    self.state['runs'][name].update(status='HELD' if hold else 'PENDING', session=None, **(dict(held_reason=hold) if hold else {}))

  def pending_runs(self):
    """PENDING runs, except one held because its checkpoint's layout runs nowhere here (layout_hold, set by check_train
    before the attempt fails, so a restart in between cannot place it)."""
    return [n for n, r in self.state['runs'].items() if r['status'] == 'PENDING' and not r.get('layout_hold')]

  def unplaced(self, acc=None):
    """Pending runs without a placement; with acc, only those that may run there: a run that has trained (and so may have a
    checkpoint) is pinned to its first accelerator and layout (the resume data skip assumes the same host count and microbatch)."""
    out = [n for n in self.pending_runs() if not any(p.get('run') == n for p in self.live())]
    return [n for n in out if acc is None or not self.state['runs'][n].get('pin') or self.state['runs'][n]['pin']['accelerator'] == acc]

  def usable(self):
    pins = [self.state['runs'][n].get('pin') for n in self.unplaced()]
    everything, evals = [a for a in PREFERENCE if a in LAYOUTS], self.eval_todo()
    if any(x is None for x in pins) or not (pins or evals):
      return everything
    wanted = {x['accelerator'] for x in pins} | (set(LAYOUTS if EVAL_ACCELERATORS is None else EVAL_ACCELERATORS) if evals else set())
    return [a for a in everything if a in wanted]

  def live(self):
    return [p for p in self.state['placements'].values() if not p.get('closed')]

  def wants_slot(self):
    idle_placements = [p for p in self.live() if not p.get('run') and not p.get('eval')]
    return len(self.unplaced()) + len(self.eval_todo()) > len(idle_placements)

  # ---------------------------------------------------------------- benchmark eval targets
  def eval_checkpoint(self, label):
    """(checkpoint item URI, compare) once the label's checkpoint is saved, else None. Checkpoint steps count microbatches."""
    if label == 'base':
      return f'{SWEEP["base_checkpoint"]}/0/items', True
    name, _, ep = label.partition('-ep')
    run, rows = self.state['runs'].get(name), self.train_rows()
    if not run or not run.get('mpu') or not rows:
      return None
    per_epoch = rows // RECIPE['global_batch_size']
    update = per_epoch * int(ep) if ep else run['updates']
    saved = run['status'] == 'DONE' if not ep or update >= (run['updates'] or math.inf) else run['step'] >= update + 2
    if not saved:
      return None
    return f'{SWEEP["prefix"]}/{run["output"]}/{name}/checkpoints/{update * run["mpu"]}/model_params', False

  def eval_out(self, label):
    return f'{SWEEP["prefix"]}/eval/{EVAL_SHA[:12]}/{label}'

  def eval_todo(self):
    placed = {p.get('eval') for p in self.live()}
    todo = [k for k, e in self.state.get('evals', {}).items() if e['status'] == 'PENDING' and k not in placed and self.eval_checkpoint(k)]
    return sorted(todo, key=lambda k: not priority_eval(k))   # stable: priority labels first, each group in state order

  def probe_slot(self, rid, acc, central, allowed):
    try:
      ident = jobman('identity', resource_id=rid)
      if not ident or not ident.get('zone', '').startswith(REGION) or ident.get('accelerator') != acc:
        return f'identity {ident}'
      held = central.get(ident['tpu_name'])
      if held and held not in allowed:
        return f'central reservation for {held}'
      d = describe(ident['tpu_name'], ident['zone'])
      hosts = LAYOUTS[acc][0]['processes']
      if not d or d.get('state') != 'READY' or d.get('health') not in (None, 'HEALTHY') or len(d.get('networkEndpoints', [])) != hosts:
        return f'{(d or {}).get("state")} {(d or {}).get("health")} hosts={len((d or {}).get("networkEndpoints", []))}'
      node_id = str(d['id'])
      if self.state['node_failures'].get(node_id, {}).get('count', 0) >= MAX_FAILURES:
        return f'{MAX_FAILURES} failures without progress on instance {node_id}'
      idle = devices_idle(dict(tpu_name=ident['tpu_name'], zone=ident['zone'], hosts=hosts))
      if idle != ['IDLE'] * hosts:
        return f'chips not idle: {idle}'
    except Exception as e:  # pylint: disable=broad-except
      return f'probe failed: {str(e)[-200:]}'
    return ident, node_id

  def capacity(self, dry=False):
    """Pool slots first (shared pool protocol, E4BSFT at top priority), then unowned non-pool slots: never one that is
    reserved for or assigned to another ACTIVE experiment (user 2026-11-12: all TPU types; 2026-11-28: completed, abandoned
    and paused experiments own nothing). One claim per tick."""
    member = pool_member()
    members = set(pool()['members']) if member else set()
    pool_exps = sorted({r['experiment'] for r in pool()['runs'].values()} | {EXPERIMENT_ID}) if member else [EXPERIMENT_ID]
    held = [p['resource_id'] for p in self.live()]
    now = time.time()
    self.state['pool_skip'] = {k: v for k, v in self.state['pool_skip'].items() if v > now}
    usable = self.usable()
    if not self.wants_slot():
      if member and not dry:
        with pool_lock():
          write_intent(waiting=False, placed=bool(held), held=held, usable=usable, skip=sorted(self.state['pool_skip']))
      self.pool_note = f'holding {len(held)} slot(s); not asking for more'
      return
    claims = {r['resource_id']: r['experiment_id'] for r in jobman('active_claims')}
    central = jobman('central_reservations')

    # Only ACTIVE experiments own slots (user 2026-11-28): a reservation or assignment left by a COMPLETED, ABANDONED or
    # PAUSED experiment is stale and the slot is free. An owner with no lifecycle row reads as ACTIVE, as on the board.
    # Live work on a stale-owned slot is still caught by the claims check and the per-host idle probe.
    board = self.board()
    owners = sorted({x for r in board for x in ((r.get('reservation') or {}).get('experiment_id'), r.get('assigned_experiment_id'))
                     if x and x != EXPERIMENT_ID})
    lifecycles = jobman('lifecycles', experiments=owners) if owners else {}

    def owns(x):
      return x not in (None, EXPERIMENT_ID) and lifecycles.get(x) in (None, 'ACTIVE')

    def unowned(r):
      return not owns((r.get('reservation') or {}).get('experiment_id')) and not owns(r.get('assigned_experiment_id'))
    rows = [r for r in board if r.get('region') == REGION and r.get('accelerator') in usable
            and (r['resource_id'] in members or unowned(r))]
    idents = jobman('identities', resource_ids=[r['resource_id'] for r in rows]) if rows else {}
    names = {}
    for z in ZONES:   # one listing per zone per tick serves both the pool and the non-pool choice
      rc, nodes = gcloud_json(['compute', 'tpus', 'tpu-vm', 'list', f'--zone={z}'], timeout=120)
      if rc == 0:
        names.update({n['name'].split('/')[-1]: n for n in nodes})
    ready = []
    for r in rows:
      rid, acc = r['resource_id'], r['accelerator']
      n = names.get((idents.get(rid) or {}).get('tpu_name') or '')
      ok = (n and n.get('state') == 'READY' and n.get('health') in (None, 'HEALTHY') and n.get('acceleratorType') == acc
            and len(n.get('networkEndpoints', [])) == LAYOUTS[acc][0]['processes'])
      if rid in claims:
        self.verdicts[rid] = 'claimed by ' + claims[rid]
      elif rid in held:
        self.verdicts[rid] = 'held by this sweep'
      elif not ok:
        self.verdicts[rid] = 'no READY healthy node'
      else:
        self.verdicts[rid] = 'READY, unclaimed'
        ready.append((rid, acc))
    ready.sort(key=lambda x: (PREFERENCE.index(x[1]), x[0]))
    pool_ready = [x for x in ready if x[0] in members]
    other_ready = [x for x in ready if x[0] not in members and x[0] not in self.state['pool_skip']]
    choice = None
    if member:
      with pool_lock():
        if not dry:
          write_intent(waiting=True, placed=bool(held), held=held, usable=usable, skip=sorted(self.state['pool_skip']))
        intents = read_intents()
        if dry:  # what the choice would be with this run waiting
          intents[POOL_RUN] = dict(run=POOL_RUN, at=now, waiting=True, usable=usable, skip=sorted(self.state['pool_skip']))
        choice = pool_choice(POOL_RUN, pool()['priority'], intents, pool_ready, now, units_alive())
        if choice and not dry:
          write_intent(waiting=True, placed=bool(held), held=held, usable=usable, skip=sorted(self.state['pool_skip']), target=choice)
    candidates = ([(choice, dict(pool_ready)[choice], True)] if choice else []) + [(rid, acc, False) for rid, acc in other_ready]
    for rid, acc, in_pool in candidates:
      got = self.probe_slot(rid, acc, central, set(pool_exps) if in_pool else {EXPERIMENT_ID})
      if isinstance(got, str) or dry:
        self.verdicts[rid] = f'{"pool" if in_pool else "non-pool"} candidate; probe: {got if isinstance(got, str) else "launchable"}'
        if isinstance(got, str) and not dry:
          self.state['pool_skip'][rid] = time.time() + POOL_SKIP
        if dry and not isinstance(got, str):
          self.pool_note = f'would claim {rid} ({acc}, {"pool" if in_pool else "non-pool"})'
          return
        continue
      try:
        self.claim(rid, *got, acc, pool_exps if in_pool else [])
      except RuntimeError as e:
        if not str(e).startswith('jobman claim failed'):
          raise
        # Jobman refused a slot the board showed free (2026-11-16: "Resource assigned to
        # ['qwen38-27b-vero-sft-traces-20261024']" on the pool's choice, every tick for 4 hours, so no tick reached save()).
        # claim() changes no state before Jobman answers. Skip the slot like a failed probe (pool_choice honors the skip
        # list in this run's intent) and try the next candidate.
        self.state['pool_skip'][rid] = time.time() + POOL_SKIP
        self.verdicts[rid] = f'{"pool" if in_pool else "non-pool"} candidate; claim refused'
        log(f'claim of {rid} refused; skipped for {POOL_SKIP}s: {str(e).strip().splitlines()[-1][-300:]}')
        if in_pool:
          with pool_lock():
            write_intent(waiting=True, placed=bool(held), held=held, usable=usable, skip=sorted(self.state['pool_skip']))
        continue
      self.pool_note = f'claimed {rid} ({acc}, {"pool" if in_pool else "non-pool"})'
      return
    self.pool_note = f'waiting: {len(pool_ready)} pool + {len(other_ready)} non-pool READY unclaimed slot(s), none launchable'

  def claim(self, rid, ident, node_id, acc, pool_exps):
    session = uuid.uuid4().hex[:12]
    c = jobman('claim', experiment=EXPERIMENT_ID, shard=f'placement-{session}', resource_id=rid, tpu_name=ident['tpu_name'],
               pool_experiments=pool_exps)
    p = dict(session=session, resource_id=rid, tpu_name=ident['tpu_name'], zone=ident['zone'], node_id=node_id, accelerator=acc,
             hosts=LAYOUTS[acc][0]['processes'], claim=c, claimed_at=time.time(), phase='CLONE', phase_at=time.time(), run=None,
             polled_at=0, attempt=None)
    self.state['placements'][session] = p
    self.state['node_failures'].setdefault(node_id, dict(count=0, history=[]))
    self.save()
    held = [x['resource_id'] for x in self.live()]
    if pool_member():
      with pool_lock():
        write_intent(waiting=self.wants_slot(), placed=True, held=held, usable=self.usable(),
                     skip=sorted(self.state['pool_skip']))
    log(f'claimed {ident["tpu_name"]} ({acc}, node {node_id}) session {session}')
    self.observe(p, 'RUNNING', phase='CLONE')

  def observe(self, p, state_name, **detail):
    try:
      r = jobman('observe', token=p['claim']['claim_token'], state=state_name,
                 detail=dict(detail, session=p['session'], run=p.get('run'), eval=p.get('eval')))
      if r.get('state') in ('CLOSED', 'LOST') and not p.get('closed'):
        p['closed'] = time.time()
        if p.get('run'):   # Jobman ended the claim (e.g. preemption) without release(): the run goes back to the queue
          log(f'{p["session"]} claim {r["state"]} while on {p["run"]}; run back to PENDING')
          self.requeue_run(p['run'])
          p['run'] = None
        if p.get('eval'):
          log(f'{p["session"]} claim {r["state"]} while on eval {p["eval"]}; back to PENDING')
          self.state['evals'][p['eval']].update(status='PENDING', session=None)
          p['eval'] = None
      return r
    except Exception as e:  # pylint: disable=broad-except
      log(f'{p["session"]} observe {state_name} failed: {e}')
      return {}

  # ---------------------------------------------------------------- placement steps
  def set_phase(self, p, phase, **kw):
    p.update(phase=phase, phase_at=time.time(), **kw)
    log(f'{p["session"]} {p["tpu_name"][-24:]}: {phase}' + (f' {kw}' if kw else ''))
    self.save()

  def src(self):
    return f'{HOST_BASE}/src/{self.commit()[:12]}'

  def clone_hosts(self, p):
    """Make src (the pinned commit) present on every host; idempotent, a no-op where it is already cloned."""
    src, commit = self.src(), self.commit()
    if self.agent is None:
      self.agent = Agent()
    code = (f'set -e; export GIT_SSH_COMMAND="ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes"; '
            f'if test -f {src}/.cloned && test "$(git -C {src} rev-parse HEAD)" = {commit}; then echo CLONED; exit 0; fi; '
            f'rm -rf {src}.tmp; git clone -q --no-checkout {REMOTE} {src}.tmp; git -C {src}.tmp checkout -q {commit}; '
            f'git -C {src}.tmp submodule update -q --init third_party/maxtext third_party/tunix; '
            f'test "$(git -C {src}.tmp rev-parse HEAD)" = {commit}; rm -rf {src}; mv {src}.tmp {src}; touch {src}/.cloned; '
            f'echo "CLONED $(git -C {src} submodule status | cut -c2-13 | tr "\\n" " ")"')
    return per_host(p, lambda w: last_line(ssh(p, code, w, timeout=900, agent=True)))

  def ensure_src(self, p):
    """A placement cloned before the pinned commit moved has no src for the new commit: clone it before starting work."""
    outs = self.clone_hosts(p)
    if not all(o.startswith('CLONED') for o in outs):
      raise RuntimeError(f'clone {self.commit()[:12]}: {outs}')

  def clone(self, p):
    outs = self.clone_hosts(p)
    if all(o.startswith('CLONED') for o in outs):
      p['submodules'] = outs[0]
      self.set_phase(p, 'SETUP')
      self.start_setup(p)
    else:
      raise RuntimeError(f'clone: {outs}')

  def start_setup(self, p):
    key = self.commit()[:16]
    unit = f'{UNIT}-setup-{key[:8]}'
    env = dict(REPO=self.src(), RUNTIME=RUNTIME, SETUP_KEY=key, MODEL_REVISION=SWEEP['model_revision'], HOME=f'/home/{TPU_USER}')
    cmd = (f'mkdir -p {RUNTIME}; test -f {RUNTIME}/setup-{key}.json && echo READY && exit 0; '
           f'systemctl is-active --quiet {unit} && echo RUNNING && exit 0; '
           + systemd_run(unit, ['bash', f'{self.src()}/experiments/gemma4-e4b/openr1-sftrl/runtime/host_setup.sh'], env,
                         f'{RUNTIME}/setup-{key}.log', self.src()))
    per_host(p, lambda w: ssh(p, cmd, w, timeout=180))
    p['setup_unit'] = unit

  def setup_status(self, p):
    key = self.commit()[:16]
    probe = (f'if test -f {RUNTIME}/setup-{key}.json; then echo READY; elif systemctl is-active --quiet {p["setup_unit"]}; then '
             f'echo "RUNNING $(grep -o "SETUP_PHASE=[a-z_]*" {RUNTIME}/setup-{key}.log | tail -1)"; else echo "STOPPED $(tail -c 600 {RUNTIME}/setup-{key}.log | tr "\\n" " ")"; fi')
    return per_host(p, lambda w: last_line(ssh(p, probe, w, timeout=120, check=False)))

  def start_prepare(self, p):
    d = SWEEP['data']
    env = dict(REPO=self.src(), RUNTIME=RUNTIME, DATA_PREFIX=self.data_prefix(), CKPT_PREFIX=SWEEP['base_checkpoint'],
               MODEL_REVISION=SWEEP['model_revision'], TRACES_PER_PROBLEM=d['traces_per_problem'], HELDOUT=d['heldout'], RL_FRACTION=d['rl_fraction'],
               SPLIT_SEED=d['split_seed'], HOME=f'/home/{TPU_USER}')
    unit = f'{UNIT}-prepare'
    cmd = (f'systemctl is-active --quiet {unit} && echo RUNNING && exit 0; '
           + systemd_run(unit, ['bash', f'{self.src()}/experiments/gemma4-e4b/openr1-sftrl/runtime/prepare.sh'], env,
                         f'{HOST_BASE}/prepare.log', self.src()))
    ssh(p, f'mkdir -p {HOST_BASE}; ' + cmd, 0, timeout=180)
    self.state['prepare'] = dict(status='RUNNING', session=p['session'], started_at=time.time(),
                                 failures=self.state['prepare'].get('failures', 0))
    self.save()

  def prepare_status(self, p):
    probe = (f'if systemctl is-active --quiet {UNIT}-prepare; then echo "RUNNING $(grep -o "PREPARE_PHASE=[a-z_]*" {HOST_BASE}/prepare.log | tail -1)"; '
             f'elif grep -q PREPARE_READY {HOST_BASE}/prepare.log; then echo READY; else echo "STOPPED $(tail -c 800 {HOST_BASE}/prepare.log | tr "\\n" " ")"; fi')
    return last_line(ssh(p, probe, 0, timeout=120, check=False))

  def fetch_stats(self, p):
    """Read stats.json from worker 0 of placement p: vis-della's egress meter refuses every Cloud Storage call, so the
    controller never reads the bucket itself (a few KB over ssh)."""
    r = ssh(p, f'gcloud storage cat {self.data_prefix()}/stats.json', 0, timeout=120, check=False)
    if r.returncode:
      return None
    return json.loads(r.stdout)

  def data_path(self):
    return f'{HOST_BASE}/data/{self.data_prefix().rsplit("/", 1)[1]}/sft/train.jsonl'

  def stage(self, p):
    sha = self.state['prepare']['stats']['sha256']['sft_train_jsonl']
    path = self.data_path()
    code = (f'set -e; mkdir -p $(dirname {path}); if ! test -f {path} || test "$(sha256sum {path} | cut -c1-64)" != {sha}; then '
            f'gcloud storage cp -q {self.data_prefix()}/sft/train.jsonl {path}.tmp; mv {path}.tmp {path}; fi; '
            f'test "$(sha256sum {path} | cut -c1-64)" = {sha} && echo STAGED')
    outs = per_host(p, lambda w: last_line(ssh(p, code, w, timeout=900)))
    if outs != ['STAGED'] * p['hosts']:
      raise RuntimeError(f'stage: {outs}')

  def updates_per_epoch(self, rows):
    """Optimizer updates per epoch; a packed-data launcher overrides this with its measured packed-row count."""
    return rows // RECIPE['global_batch_size']

  def extra_env(self):
    """Extra worker environment for launchers that need it (e.g. SFT_PACKED_ROWS); none by default."""
    return {}

  def total_updates(self, per_epoch, epochs):
    """Optimizer updates a launch trains to (MaxText steps / MPU); a branch that stops inside an epoch overrides this."""
    return per_epoch * epochs

  def layout(self, acc):
    return LAYOUTS[acc][min(self.state['layout_index'].get(acc, 0), len(LAYOUTS[acc]) - 1)]

  def checkpoint_pin(self, rec):
    """The pin for a checkpoint written under rec (run_sft.py LAYOUT_RECORD): the accelerator it was written on, when that
    still has a layout here of the same name, rows trained and loaded per microbatch, microbatches per update and host
    count (the recipe's global batch unchanged). It is the accelerator this launcher launched it on, so the launcher's
    own placement rules allow it. None otherwise (no record, no accelerator in it: a worker started by a supervisor
    without SFT_ACCELERATOR, or nothing fits): check_train then holds the run for a person, as a guess could pick an
    accelerator a subclass cannot place (Codex c20261213-061919)."""
    acc = rec.get('accelerator') if isinstance(rec, dict) else None
    if not isinstance(acc, str) or rec.get('global_batch') != RECIPE['global_batch_size']:
      return None

    def fits(x):
      rows = int(x['per_device_batch_size'] * x['devices'])
      return (x['name'] == rec.get('layout') and rows == rec.get('rows_per_microbatch')
              and int(x['devices'] * max(1, x['per_device_batch_size'])) == rec.get('rows_loaded_per_microbatch')
              and rows and RECIPE['global_batch_size'] // rows == rec.get('microbatches_per_update')
              and x['processes'] == rec.get('hosts'))
    if not any(fits(x) for x in LAYOUTS.get(acc, [])):
      return None
    return dict(accelerator=acc, layout=rec['layout'], hosts=rec['hosts'], at=time.time(), source='checkpoint')

  def start_train(self, p, name):
    self.ensure_src(p)
    run, rows = self.state['runs'][name], self.train_rows()
    lr, epochs = run['lr'], run['epochs']
    lay = next(x for x in LAYOUTS[p['accelerator']] if x['name'] == run['pin']['layout']) if run.get('pin') else self.layout(p['accelerator'])
    per_epoch = self.updates_per_epoch(rows)
    updates = self.total_updates(per_epoch, epochs)
    save_steps = ','.join(str(per_epoch * k) for k in range(1, epochs + 1)) if run.get('epoch_checkpoints') else ''
    mpu = RECIPE['global_batch_size'] // int(lay['per_device_batch_size'] * lay['devices'])
    src, rundir = self.src(), f'{HOST_BASE}/run/{name}'
    worker = f'{src}/experiments/gemma4-e4b/openr1-sftrl/sft/worker'
    override = dict(learning_rate=lr, num_epoch=epochs, steps=updates * mpu, learning_rate_schedule_steps=updates,
                    checkpoint_period=run['checkpoint_every'] * mpu, gradient_clipping_threshold=0.0,
                    gradient_accumulation_steps=1, ici_fsdp_parallelism=lay['ici_fsdp_parallelism'],
                    ici_tensor_parallelism=lay['ici_tensor_parallelism'], per_device_batch_size=lay['per_device_batch_size'],
                    tokenizer_path=f'{RUNTIME}/tokenizer-{SWEEP["model_revision"]}', tokenizer_type='huggingface',
                    chat_template_path=f'{src}/data/prompts/chat_template.jinja', hf_train_files=self.data_path(),
                    load_parameters_path=f'{SWEEP["base_checkpoint"]}/0/items', base_output_directory=f'{SWEEP["prefix"]}/{run["output"]}',
                    run_name=name, async_checkpointing='false', grain_worker_count=0, jax_cache_dir=JAX_CACHE_DIR or f'{HOST_BASE}/jax-cache',
                    enable_checkpointing='true')
    extra = run.get('maxtext_overrides') or {}   # e.g. weight_dtype, learning_rate_final_fraction (sweep.json); run_sft.py checks them
    override.update(extra)
    base = [a for a in RECIPE['maxtext_args'] if a.split('=', 1)[0] not in override]
    args = [f'{src}/third_party/maxtext/src/maxtext/configs/post_train/sft.yml'] + base + [f'{k}={v}' for k, v in override.items()] + lay['extra_args']
    py = f'{RUNTIME}/venv/bin/python'
    attempt = uuid.uuid4().hex[:8]
    env = dict(HOME=f'/home/{TPU_USER}', PYTHONUNBUFFERED='1', JAX_PLATFORMS='tpu', NEW_MODEL_DESIGN='1', TOKENIZERS_PARALLELISM='false',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=worker, WANDB_MODE='offline', WANDB_SILENT='true',
               WANDB_DIR=rundir, WANDB_ENTITY=SWEEP['wandb']['entity'], SFT_WANDB_PROJECT=SWEEP['wandb']['project'], SFT_RUN_NAME=name,
               SFT_DATA=self.data_path(), SFT_RUN_DIR=rundir, SFT_LR=lr, SFT_EPOCHS=epochs, SFT_TRAIN_ROWS=rows,
               SFT_LAYOUT=json.dumps(lay), SFT_CHECKPOINT_EVERY=run['checkpoint_every'], SFT_KEEP=run['keep'], SFT_SAVE_STEPS=save_steps,
               SFT_MAXTEXT_OVERRIDES=json.dumps(extra, sort_keys=True, separators=(',', ':')),
               SFT_ACCELERATOR=p['accelerator'])   # recorded with each checkpoint's layout (checkpoint_pin)
    env.update(self.extra_env())

    def start(w):
      unit = f'{UNIT}-{name.replace(".", "")}-{attempt}-w{w}'
      cmd = [py, f'{worker}/tracked.py', '--log', f'{rundir}/worker-{w}.log', '--status', f'{rundir}/tracked-{w}.json', '--progress',
             f'{rundir}/progress-worker-{w}.json', '--run-id', p['claim']['run_id'], '--experiment', EXPERIMENT_ID, '--worker', str(w),
             '--', py, '-u', f'{worker}/run_sft.py'] + args
      prep = (f'mkdir -p {rundir}; cd {rundir}; for f in worker-{w}.log tracked-{w}.json progress-worker-{w}.json restore-worker-{w}.json; do '
              f'test -f $f && mv $f $f.before-{attempt}; done; '
              f'd=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
              f'if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $d >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi; ')
      return last_line(ssh(p, prep + systemd_run(unit, cmd, dict(env, SFT_WORKER=w), f'{rundir}/unit-{w}.log', rundir), w, timeout=180))

    units = per_host(p, start)
    run.update(status='PLACED', session=p['session'], updates=updates, save_steps=save_steps, mpu=mpu)
    p.update(run=name, attempt=dict(id=attempt, units=units, layout=lay['name'], started_at=time.time(),
                                    start_step=self.state['runs'][name]['step'], progress_at=time.time()))
    self.set_phase(p, 'TRAIN', run=name)
    self.observe(p, 'RUNNING', phase='TRAIN', layout=lay['name'], lr=lr)

  def poll_train(self, p):
    name, rundir, a = p['run'], f'{HOST_BASE}/run/{p["run"]}', p['attempt']
    code = ('import json,pathlib,subprocess,sys;r=pathlib.Path(sys.argv[1]);w=sys.argv[2];u=sys.argv[3];o={}\n'
            'for k,n in (("progress","progress-worker-%s.json"),("tracked","tracked-%s.json"),("restore","restore-worker-%s.json")):\n'
            ' f=r/(n%w)\n'
            ' try:o[k]=json.loads(f.read_text()) if f.exists() else None\n'
            ' except ValueError:o[k]=None\n'
            'if isinstance(o["tracked"],dict):o["tracked"]={k:o["tracked"].get(k) for k in ("phase","exit_code","heartbeat")}\n'
            'f=r/("loss-worker-%s.jsonl"%w)\n'
            'if w=="0" and f.exists():o["loss_tail"]=f.read_text().splitlines()[-60:]\n'
            'o["active"]=subprocess.run(["systemctl","is-active","--quiet",u]).returncode==0\n'
            'if not o["active"]:\n'
            ' f=r/("worker-%s.log"%w)\n'
            ' if f.exists():\n'
            '  b=f.read_bytes()[-200000:].decode("utf-8","replace");o["oom"]="RESOURCE_EXHAUSTED" in b;o["tail"]=b[-1500:]\n'
            'print(json.dumps(o))')
    def probe(w):
      r = ssh(p, f'python3 -c {shlex.quote(code)} {rundir} {w} {a["units"][w]}', w, timeout=120, check=False)
      try:
        return json.loads(last_line(r))
      except ValueError:
        return dict(ssh_error=(r.stderr or r.stdout)[-300:])
    return per_host(p, probe)

  def fail_attempt(self, p, why, oom=False):
    name, a = p['run'], p['attempt']
    progressed = self.state['runs'][name]['step'] > a['start_step']
    nf = self.state['node_failures'][p['node_id']]
    if progressed:
      nf['count'] = 0
    else:
      nf['count'] += 1
    nf['history'].append(dict(at=time.time(), run=name, attempt=a['id'], why=why[:500], oom=oom, progressed=progressed))
    if oom and not progressed:
      i = self.state['layout_index'].get(p['accelerator'], 0)
      if i + 1 < len(LAYOUTS[p['accelerator']]):
        self.state['layout_index'][p['accelerator']] = i + 1
        log(f'{p["accelerator"]}: layout {LAYOUTS[p["accelerator"]][i]["name"]} ran out of memory; next {LAYOUTS[p["accelerator"]][i + 1]["name"]}')
    for w, unit in enumerate(a['units']):
      ssh(p, f'sudo -n systemctl stop {unit} 2>/dev/null; true', w, timeout=120, check=False)
    log(f'{p["session"]} {name} attempt {a["id"]} failed ({"progressed" if progressed else "no progress"}): {why[:300]}')
    self.requeue_run(name)
    p.update(run=None, attempt=None)
    if nf['count'] >= MAX_FAILURES:
      self.release(p, f'{MAX_FAILURES} failures without progress on instance {p["node_id"]}')
    else:
      self.set_phase(p, 'READY')

  def merge_loss(self, name, lines, fill_only=False):
    """Keep results/{name}-loss.jsonl (one row per optimizer update, later attempts win) on the controller as the run goes,
    so a lost slice loses no curve. fill_only: add only steps not yet kept (an incomplete final read must not replace a
    newer polled value with an older attempt's row)."""
    path = RUN_DIR / 'results' / f'{name}-loss.jsonl'
    rows = {}
    if path.exists():
      for line in path.read_text().splitlines():
        try:
          r = json.loads(line); rows[r['step']] = r
        except (ValueError, KeyError):
          pass
    n = len(rows)
    fetched = {}
    for line in lines:   # file order: a later row for the same step wins among the fetched rows
      try:
        r = json.loads(line); fetched[r['step']] = r
      except (ValueError, KeyError, TypeError):
        pass
    for k, r in fetched.items():
      if not fill_only or k not in rows:
        rows[k] = r
    if lines:
      path.parent.mkdir(exist_ok=True)
      tmp = path.with_name(path.name + '.tmp')   # atomic: a failed write never truncates the kept curve
      tmp.write_text(''.join(json.dumps(rows[k]) + '\n' for k in sorted(rows)))
      os.replace(tmp, path)
    return len(rows) - n

  # One SSH read returns at most this many bytes (harness/POLICIES.md: 64 KB per read): the final loss file is read in
  # pages of whole lines, by line offset, so every row is still read in file order and later attempts still win. The
  # snippet counts UTF-8 bytes after replacing undecodable ones, keeps 200 bytes for its trailer, and skips (and counts)
  # a single row that cannot fit a page.
  LOSS_PAGE_BYTES = 60000
  LOSS_PAGE_DEADLINE_S = 300
  LOSS_PAGE_CODE = ('import sys\nf,start,cap=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])-200;n=0;skip=0;out=[]\n'
                    'def done(tag):\n'
                    ' sys.stdout.buffer.write(b"".join(out)+tag.encode()+b"\\n");sys.exit(0)\n'
                    'try:\n'
                    ' h=open(f,"rb")\n'
                    'except OSError:\n'
                    ' done("LOSS_PAGE_MISSING")\n'
                    'for i,raw in enumerate(h):\n'
                    ' if i<start:continue\n'
                    ' b=raw.decode("utf-8","replace").rstrip("\\r\\n").encode()+b"\\n"\n'
                    ' if len(b)>cap:skip+=1;continue\n'
                    ' if n+len(b)>cap:done(f"LOSS_PAGE_NEXT {i} {skip}")\n'
                    ' out.append(b);n+=len(b)\n'
                    'done(f"LOSS_PAGE_END {skip}")\n')

  def read_loss_pages(self, p, name, max_pages=40):
    """(lines, complete): the run's loss-worker-0.jsonl on worker 0, at most LOSS_PAGE_BYTES per SSH read and
    LOSS_PAGE_DEADLINE_S in all. Best effort: any SSH error, timeout, bad reply or the deadline ends the read with
    complete=False and the lines read so far; it never raises."""
    path = f'{HOST_BASE}/run/{name}/loss-worker-0.jsonl'
    lines, start, skipped = [], 0, 0
    deadline = time.monotonic() + self.LOSS_PAGE_DEADLINE_S
    for _ in range(max_pages):
      left = deadline - time.monotonic()
      if left < 10:
        break
      try:
        r = ssh(p, f'python3 -c {shlex.quote(self.LOSS_PAGE_CODE)} {shlex.quote(path)} {start} {self.LOSS_PAGE_BYTES}',
                0, timeout=min(120, left), check=False)
        out = (r.stdout or '').splitlines()
      except (subprocess.TimeoutExpired, OSError, UnicodeDecodeError, ValueError) as e:
        self.loss_read_note = f'{type(e).__name__} at line {start}: {str(e)[-150:]}'
        log(f'{name} final loss read stopped at line {start}: {type(e).__name__}; the polled curve is kept')
        return lines, False
      m = re.fullmatch(r'LOSS_PAGE_(END) (\d{1,9})|LOSS_PAGE_(NEXT) (\d{1,9}) (\d{1,9})', out[-1]) if out else None
      if r.returncode or not m:
        self.loss_read_note = f'rc={r.returncode} at line {start}: {(out[-1] if out else "no reply")[:150]}'
        log(f'{name} final loss read stopped at line {start} (rc={r.returncode}); the polled curve is kept')
        return lines, False
      lines += out[:-1]
      if m.group(1):
        skipped += int(m.group(2))
        if skipped:   # a skipped row may be the newest value for its step: treat the read as incomplete
          self.loss_read_note = f'skipped {skipped} oversized line(s)'
          log(f'{name} final loss read skipped {skipped} oversized line(s); the polled curve is kept')
        return lines, not skipped
      nxt = int(m.group(4))
      skipped += int(m.group(5))
      if nxt <= start:
        break
      start = nxt
    self.loss_read_note = f'incomplete at line {start} (page limit or deadline)'
    log(f'{name} final loss read incomplete at line {start}; the polled curve is kept')
    return lines, False

  def finish_run(self, p):
    name = p['run']
    note = None
    try:   # best effort: the run is DONE whatever happens to the final curve read or the local loss file
      self.loss_read_note = None
      lines, complete = self.read_loss_pages(p, name)
      self.merge_loss(name, lines, fill_only=not complete)
      if not complete:
        note = f'final fetch failed: {self.loss_read_note}'
    except Exception as e:  # pylint: disable=broad-except
      note = f'final fetch failed: {type(e).__name__}: {str(e)[-150:]}'
      log(f'{name} final loss merge failed ({type(e).__name__}: {e}); the polled curve is kept')
    if note:   # the curve was merged as the run went; record that its last fetch was incomplete
      self.state['runs'][name]['loss_log_note'] = note
    self.state['runs'][name].update(status='DONE', finished_at=time.time())
    log(f'{name} DONE at step {self.state["runs"][name]["step"]}')
    p.update(run=None, attempt=None)
    self.set_phase(p, 'READY')

  def start_eval(self, p, label):
    self.ensure_src(p)
    ckpt, compare = self.eval_checkpoint(label)
    src, attempt = self.src(), uuid.uuid4().hex[:8]
    work = f'{HOST_BASE}/eval/{label}'
    env = dict(REPO=src, RUNTIME=RUNTIME, HOST_BASE=HOST_BASE, LABEL=label, CKPT=ckpt, COMPARE='1' if compare else '', HOSTS=p['hosts'],
               DATA_PREFIX=self.data_prefix(), OUT_PREFIX=self.eval_out(label), EVAL_KEY=EVAL_KEY, MODEL_REVISION=SWEEP['model_revision'],
               HOME=f'/home/{TPU_USER}', PYTHONUNBUFFERED='1')

    def start(w):
      unit = f'{UNIT}-eval-{label.replace(".", "")}-{attempt}-w{w}'
      prep = (f'mkdir -p {work}; d=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
              f'if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $d >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi; ')
      return last_line(ssh(p, prep + systemd_run(unit, ['bash', f'{src}/experiments/gemma4-e4b/openr1-sftrl/eval/run_eval.sh'],
                                                 dict(env, WORKER=w), f'{work}/run-{attempt}-{w}.log', work), w, timeout=180))

    units = per_host(p, start)
    self.state['evals'][label].update(status='PLACED', session=p['session'], checkpoint=ckpt, started_at=time.time())
    p.update(eval=label, attempt=dict(id=attempt, units=units, kind='eval', started_at=time.time(), log=f'{work}/run-{attempt}'))
    self.set_phase(p, 'EVAL', eval=label)
    self.observe(p, 'RUNNING', phase='EVAL', eval=label)

  def check_eval(self, p):
    label, a = p['eval'], p['attempt']
    code = ('import json,subprocess,sys;f,u=sys.argv[1],sys.argv[2];o={}\n'
            'try:t=open(f,errors="replace").read()\n'
            'except OSError:t=""\n'
            'L=t.splitlines();o["done"]="EVAL_HOST_DONE" in L\n'
            'o["phase"]=([x for x in L if x.startswith("EVAL_PHASE=")] or [""])[-1][11:]\n'
            'o["chunks"]=[x for x in L if x.startswith(("CHUNK_GRADED","CHUNK_GENERATED","CHUNK_LOSS","ENGINE_READY","CONVERTED"))][-6:]\n'
            'o["chunks"]=[x[:300] for x in o["chunks"]]\n'
            'o["active"]=subprocess.run(["systemctl","is-active","--quiet",u]).returncode==0\n'
            'if not o["active"] and not o["done"]:o["tail"]=t[-1500:]\n'
            'print(json.dumps(o))')

    def probe(w):
      r = ssh(p, f'python3 -c {shlex.quote(code)} {a["log"]}-{w}.log {a["units"][w]}', w, timeout=120, check=False)
      try:
        return json.loads(last_line(r))
      except ValueError:
        return dict(ssh_error=(r.stderr or r.stdout)[-300:])
    outs = per_host(p, probe)
    p['last_poll'] = [{k: v for k, v in o.items() if k != 'tail'} for o in outs]
    if all(o.get('done') for o in outs):
      r = ssh(p, f'python3 {self.src()}/experiments/gemma4-e4b/openr1-sftrl/eval/aggregate.py {self.eval_out(label)} {label} '
                 f'{EVAL_PROTOCOL["chunks"]}', 0, timeout=900, check=False)
      line = last_line(r)
      if line.startswith('SUMMARY '):
        summary = json.loads(line[8:])
        (RUN_DIR / 'results').mkdir(exist_ok=True)
        atomic(RUN_DIR / 'results' / f'eval-{label}.json', summary)
        self.state['evals'][label].update(status='DONE', session=None, finished_at=time.time(),
                                          summary={k: summary.get(k) for k in ('benchmarks', 'format_valid', 'truncated',
                                                                               'mean_completion_tokens')})
        log(f'eval {label} DONE: ' + '; '.join(f'{b} acc {v["accuracy"]:.4f} pass@{v["samples_per_problem"]} {v["pass_at_n"]:.4f} '
                                               f'trunc {v["truncated"]:.3f}' for b, v in summary['benchmarks'].items()))
        p.update(eval=None, attempt=None)
        self.set_phase(p, 'READY')
      else:
        self.fail_eval(p, f'aggregate: {line[:300] or (r.stderr or "")[-300:]}')
      return
    dead = [w for w, o in enumerate(outs) if o.get('active') is False and not o.get('done')]
    if dead:
      self.fail_eval(p, f'host {dead[0]} stopped in {outs[dead[0]].get("phase")}: {outs[dead[0]].get("tail", "")[-700:]}')
    elif time.time() - a['started_at'] > EVAL_DEADLINE:
      self.fail_eval(p, f'eval attempt over {EVAL_DEADLINE // 3600} h')

  def fail_eval(self, p, why):
    label, a = p['eval'], p['attempt']
    for w, unit in enumerate(a['units']):
      ssh(p, f'sudo -n systemctl stop {unit} 2>/dev/null; true', w, timeout=120, check=False)
    e = self.state['evals'][label]
    e['failures'] = e.get('failures', 0) + 1
    e.setdefault('history', []).append(dict(at=time.time(), session=p['session'], attempt=a['id'], why=why[:600]))
    e.update(status='FAILED' if e['failures'] >= MAX_EVAL_FAILURES else 'PENDING', session=None)
    log(f'{p["session"]} eval {label} attempt {a["id"]} failed ({e["failures"]}/{MAX_EVAL_FAILURES}): {why[:400]}')
    p.update(eval=None, attempt=None)
    self.set_phase(p, 'READY')

  def release(self, p, why):
    for w, unit in enumerate((p.get('attempt') or {}).get('units') or []):
      try:
        ssh(p, f'sudo -n systemctl stop {unit} 2>/dev/null; true', w, timeout=120, check=False)
      except Exception:  # pylint: disable=broad-except  (a gone slice has nothing left to stop)
        pass
    if p.get('run'):
      self.requeue_run(p['run'])
      p['run'] = None
    if p.get('eval'):
      self.state['evals'][p['eval']].update(status='PENDING', session=None)
      p['eval'] = None
    self.set_phase(p, 'RELEASING', release_reason=why)

  def can_prepare(self, prep):
    """Whether a set-up placement in WAIT_PREPARE should (re)start preparation: nobody has, the preparer's slice was lost
    or is being released, or prepare.sh failed fewer than MAX_PREPARE_FAILURES times. prepare.sh is create-once per output,
    so a restart reuses whatever already reached the bucket."""
    if prep['status'] == 'PENDING':
      return True
    if prep['status'] == 'FAILED':
      return prep.get('failures', 1) < MAX_PREPARE_FAILURES
    if prep['status'] == 'RUNNING':
      owner = self.state['placements'].get(prep.get('session'))
      return owner is None or bool(owner.get('closed')) or owner.get('phase') != 'PREPARE'
    return False

  def slice_ok(self, p):
    """False when the slice is gone, replaced, not READY, or unhealthy for UNHEALTHY_GRACE (spot hosts under maintenance
    usually end terminated; polling them only times out)."""
    d = describe(p['tpu_name'], p['zone'])
    if not (bool(d) and str(d.get('id')) == p['node_id'] and d.get('state') == 'READY'):
      return False
    if d.get('health') in (None, 'HEALTHY'):
      p.pop('unhealthy_since', None)
      return True
    p.setdefault('unhealthy_since', time.time())
    if time.time() - p['unhealthy_since'] > UNHEALTHY_GRACE:
      p['gone_reason'] = f'{d.get("health")} for {int((time.time() - p["unhealthy_since"]) / 60)} min'
      return False
    log(f'{p["session"]} slice {d.get("health")} for {int((time.time() - p["unhealthy_since"]) / 60)} min; waiting')
    return None   # unhealthy, within the grace period: skip this poll

  def drive(self, p):
    now = time.time()
    if p['phase'] == 'RELEASING':
      r = self.observe(p, 'ABSENT', phase='RELEASED', reason=p.get('release_reason'))
      if r.get('state') == 'LOST' or p.get('closed'):
        p['closed'] = p.get('closed') or now
        log(f'{p["session"]} released: {p.get("release_reason")}')
      return
    if now - p.get('polled_at', 0) < (POLL_EVERY if p['phase'] in ('SETUP', 'PREPARE', 'WAIT_PREPARE', 'TRAIN', 'EVAL') else 0):
      self.observe(p, 'RUNNING', phase=p['phase'])
      return
    p['polled_at'] = now
    ok = self.slice_ok(p)
    if ok is None:
      self.observe(p, 'RUNNING', phase=p['phase'], unhealthy_since=p.get('unhealthy_since'))
      return
    if not ok:
      self.release(p, p.pop('gone_reason', None) or 'slice gone or replaced')
      return
    self.observe(p, 'RUNNING', phase=p['phase'])
    if p['phase'] == 'CLONE':
      self.clone(p)
    elif p['phase'] == 'SETUP':
      st = self.setup_status(p)
      if all(s.startswith('READY') for s in st):
        self.set_phase(p, 'WAIT_PREPARE')
      elif any(s.startswith('STOPPED') for s in st) or now - p['phase_at'] > SETUP_DEADLINE:
        self.release(p, f'setup failed: {[s[:200] for s in st if not s.startswith("READY")][:2]}')
    elif p['phase'] == 'WAIT_PREPARE':
      prep = self.state['prepare']
      if prep['status'] == 'READY':
        self.stage(p)
        self.set_phase(p, 'READY')
      elif self.can_prepare(prep):
        self.start_prepare(p)
        self.set_phase(p, 'PREPARE')
    elif p['phase'] == 'PREPARE':
      st = self.prepare_status(p)
      if st.startswith('READY'):
        stats = self.fetch_stats(p)
        if not stats:
          raise RuntimeError('prepare reported READY but stats.json is missing')
        self.state['prepare'] = dict(status='READY', session=p['session'], stats=stats, at=time.time())
        log(f'prepared: {stats["heldout"]["problems"]} held-out, {stats["sft"]["problems"]} SFT problems / {stats["sft"]["rows"]} rows, '
            f'{stats["rl"]["problems"]} RL problems')
        self.stage(p)
        self.set_phase(p, 'READY')
      elif st.startswith('STOPPED') or now - p['phase_at'] > PREPARE_DEADLINE:
        failures = self.state['prepare'].get('failures', 0) + 1
        self.state['prepare'] = dict(status='FAILED', session=p['session'], error=st[-800:], at=time.time(), failures=failures)
        log(f'prepare failed ({failures}/{MAX_PREPARE_FAILURES}): {st[-400:]}')
        self.release(p, f'prepare failed: {st[:300]}')
    elif p['phase'] == 'READY':
      todo = self.unplaced(p['accelerator'])
      evals = self.eval_todo()
      if evals and priority_eval(evals[0]):   # sweep.json "priority_evals" go before training
        self.start_eval(p, evals[0])
      elif todo:
        self.start_train(p, todo[0])
      elif evals:
        self.start_eval(p, evals[0])
      else:
        self.release(p, 'no pending run for this accelerator and no eval ready')
    elif p['phase'] == 'TRAIN':
      self.check_train(p)
    elif p['phase'] == 'EVAL':
      self.check_eval(p)

  def check_train(self, p):
    name, a = p['run'], p['attempt']
    outs = self.poll_train(p)
    p['last_poll'] = [{k: v for k, v in o.items() if k not in ('tail', 'loss_tail')} for o in outs]
    try:   # a local loss-file failure must not stop the exit checks below
      self.merge_loss(name, (outs[0] if outs else {}).get('loss_tail') or [])
    except Exception as e:  # pylint: disable=broad-except
      log(f'{name} loss merge failed ({type(e).__name__}: {e})')
    steps = [((o.get('progress') or {}).get('optimizer_step') or (o.get('restore') or {}).get('restored_optimizer_step') or 0) for o in outs]
    step = min(steps) if steps else 0
    run = self.state['runs'][name]
    if step > run['step']:
      run.update(step=step, loss=(outs[0].get('progress') or {}).get('loss'), progress_at=time.time())
      a['progress_at'] = time.time()
    # a save can still land and the slice be lost before any poll sees a step; the retry's run_sft.py then refuses the
    # checkpoint (SFT_LAYOUT_MISMATCH) and names the layout it was written under: pin the run there, or, when checkpoint_pin
    # finds no accelerator for it, hold the run (layout_hold, kept out of pending_runs) for a person
    refused = next((o['restore'] for o in outs if isinstance(o.get('restore'), dict) and o['restore'].get('refused') == 'layout'),
                   None)
    if refused:
      rec = refused.get('checkpoint_layout')
      pin, old = self.checkpoint_pin(rec), run.get('pin')
      # the refused launch set run['mpu'] to its own; eval_checkpoint maps updates to checkpoint steps with it: the
      # checkpoints' value when checkpoint_pin vouched for the record, else none (no eval resolves until a person looks)
      run['mpu'] = int(rec['microbatches_per_update']) if pin else None
      if pin is None:
        if not run.get('layout_hold'):
          run['layout_hold'] = (f'its worker refused the checkpoint, written under {refused.get("checkpoint_layout")}, and '
                                f'no accelerator here takes that layout; to release the run, clear layout_hold and held_reason and set status PENDING')
          log(f'ALERT {name} held: {run["layout_hold"]}')
      elif not old or any(old.get(k) != pin[k] for k in ('accelerator', 'layout', 'hosts')):
        log(f'{name}: worker refused its checkpoint written under {refused.get("checkpoint_layout")}; pinned to '
            f'{pin["accelerator"]} {pin["layout"]} (was {old})')
        run['pin'] = pin
    # pin on the first optimizer step, not the first observed checkpoint: a save can land between polls (one did at update 20,
    # just before a preemption, with the poll still at 19), and a resume on another host count would skip the wrong rows
    if not run.get('pin') and run['step'] > 0:
      run['pin'] = dict(accelerator=p['accelerator'], layout=a['layout'], hosts=p['hosts'], at=time.time())
      log(f'{name} pinned to {p["accelerator"]} {a["layout"]} (resume data order)')
    exits = [(o.get('tracked') or {}).get('exit_code') for o in outs]
    if all(e == 0 for e in exits) and run['step'] >= (run['updates'] or math.inf):
      self.finish_run(p)
      return
    dead = [w for w, o in enumerate(outs) if o.get('active') is False]
    if dead:
      o = outs[dead[0]]
      self.fail_attempt(p, f'worker {dead[0]} exited {exits[dead[0]]}: {o.get("tail", "")[-600:]}', oom=any(x.get('oom') for x in outs))
      return
    if time.time() - a['progress_at'] > STALE_PROGRESS + (3600 if run['step'] == a['start_step'] else 0):
      self.fail_attempt(p, f'no optimizer step for {int((time.time() - a["progress_at"]) / 60)} min')

  # ---------------------------------------------------------------- loop
  def lifecycle(self):
    return jobman('lifecycles', experiments=[EXPERIMENT_ID]).get(EXPERIMENT_ID)

  def tick(self):
    life = self.lifecycle()
    for r in self.state['runs'].values():   # a held run some path put back as PENDING (requeue_run is bypassed by a subclass)
      if r.get('layout_hold') and r['status'] == 'PENDING':
        r.update(status='HELD', held_reason=r['layout_hold'])
    for p in list(self.live()):
      try:
        if life != 'ACTIVE' and p['phase'] != 'RELEASING':
          self.release(p, f'lifecycle {life}')
        self.drive(p)
      except Exception as e:  # pylint: disable=broad-except
        log(f'{p["session"]} {p["phase"]}: {type(e).__name__}: {str(e)[-600:]}')
        p['error'] = dict(at=time.time(), phase=p['phase'], error=str(e)[-800:])
    if life == 'ACTIVE' and (self.pending_runs() or self.eval_todo()):
      self.capacity()
    elif pool_member():
      with pool_lock():
        write_intent(waiting=False, placed=bool(self.live()), held=[x['resource_id'] for x in self.live()], usable=[], skip=[])
    self.save()
    self.write_status(life)

  def all_done(self):
    return (all(r['status'] == 'DONE' for r in self.state['runs'].values())
            and all(e['status'] in ('DONE', 'FAILED') for e in self.state.get('evals', {}).values()))

  def write_status(self, life):
    runs = self.state['runs'].values()
    live = self.live()
    if self.all_done():
      phase = 'DONE'
    else:
      phase = ','.join(sorted({p['phase'] for p in live})) or 'PENDING_CAPACITY'
    rows = self.train_rows()
    # exp-status reads phase, progress (summed optimizer steps over the sweep) and len(placements) (live slices only)
    progress = dict(completed=sum(r['step'] for r in runs),
                    total=sum((rows // RECIPE['global_batch_size']) * r['epochs'] for r in runs) if rows else None)
    atomic(STATUS_PATH, dict(
        at=time.time(), experiment=EXPERIMENT_ID, lifecycle=life, commit=self.state.get('commit'), phase=phase, progress=progress,
        live_placements=len(live),
        prepare={k: v for k, v in self.state['prepare'].items() if k != 'stats'},
        data=(self.state['prepare'].get('stats') or {}).get('sft'), pool=self.pool_note,
        runs=self.state['runs'], layout_index=self.state['layout_index'],
        evals={k: {x: e.get(x) for x in ('status', 'failures', 'summary', 'session')} for k, e in self.state.get('evals', {}).items()},
        placements=[{k: p.get(k) for k in PLACEMENT_KEYS} for p in live],
        recent_closed=[{k: p.get(k) for k in PLACEMENT_KEYS} for p in self.state['placements'].values()
                       if p.get('closed') and time.time() - p['closed'] < 6 * 3600]))

  def run(self):
    log(f'supervisor start: {EXPERIMENT_ID}, runs {list(RUNS)}')
    try:
      while True:
        try:
          self.tick()
        except Exception:  # pylint: disable=broad-except
          log('tick failed: ' + traceback.format_exc()[-1500:])
        if self.all_done() and not self.live():
          log('all runs and evals finished; exiting')
          with pool_lock():
            write_intent(waiting=False, placed=False, held=[], usable=[], skip=[])
          return
        time.sleep(TICK)
    finally:
      if self.agent:
        self.agent.close()


def main():
  cmd = sys.argv[1] if len(sys.argv) > 1 else 'status'
  global EVAL_ACCELERATORS
  s = Supervisor()
  if cmd in ('run', 'candidates'):
    EVAL_ACCELERATORS = SWEEP.get('eval_accelerators')
    use_protocol_at(s.commit())
  if cmd == 'run':
    log(f'eval protocol {EVAL_SHA[:12]} from commit {s.commit()[:12]}, eval accelerators {EVAL_ACCELERATORS or "all"}')
    s.run()
  elif cmd == 'candidates':
    s.capacity(dry=True)
    print(json.dumps(dict(pool=s.pool_note, verdicts=s.verdicts), indent=1))
  else:
    print(STATUS_PATH.read_text() if STATUS_PATH.exists() else 'no status yet')


if __name__ == '__main__':
  main()
