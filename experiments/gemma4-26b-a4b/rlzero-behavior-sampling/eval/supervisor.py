"""Controller supervisor of the RL-Zero step-233 behavior sampling on the repo fork (user unit gemma4-rlzero-behavior-sampling.service).

Protocol: eval/manifest-v1.json = the behavior sampling v6 of gemma4-behavior-sampling-east5-20261009 (8 samples per question,
seeds 0-7, T=1 over the full softmax, key fold_in(fold_in(PRNGKey(seed), uid), t), the fixed 200 + 200 GSM8K/MATH-500 subset,
keys gsm8k_rl, math500_rl, gsm8k, math500, 6,144 new tokens, 2,048 prefill, stops [1, 106], per-token chosen log-prob,
entropy and stop probability) on this repo's MaxText fork (inference/behavior_sampling.py). User 2026-10-23: "Fork, re-run
KL-on too": two checkpoints, KL-off RL-Zero r1 actor/233 first, then the KL-on RL-Zero s233 us-east5 copy, so both come from
the same code. "Greedy first, then sampling, then KL": in the shared us-east5 pool this run (SAMP) sits right after the
greedy eval (EVAL).

Work: checkpoint x key streams; units of 2 questions (16 sequences); a job is adjacent units sized to twice the slice's
decode batch in sequences. Each placement's first job starts with the v6 patch verification on the TPU (greedy patch
on/off A/B + exact per-step check); a failed verification disables that accelerator. Each stream's first unit runs alone
and must pass the automatic inspection checks. Capacity, pool protocol, failure handling and status are those of the
greedy eval supervisor (rlzero-beta0-gsm8k-eval/eval/supervisor.py), with POOL_RUN 'SAMP'.

Per job the controller collects <seq>.jsonl (rows) and <seq>.npz (per-token arrays) from host 0 after every host reports
the same jsonl sha256 and arrays hash, checks the npz sha256, scores the samples (score.py) and uploads the npz create-once
to the us-east5 bucket. Status: <run-dir>/supervisor-status.json (atomic).
"""
import argparse
import concurrent.futures
import fcntl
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
import traceback
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol  # noqa: E402  pylint: disable=wrong-import-position
import score  # noqa: E402  pylint: disable=wrong-import-position

EXPERIMENT_DIR = HERE.parent
REPO = HERE.parents[3]
EXPERIMENT_REL = 'experiments/gemma4-26b-a4b/rlzero-behavior-sampling'
MANIFEST_PATH = HERE / 'manifest-v1.json'
MANIFEST_BYTES = MANIFEST_PATH.read_bytes()
MANIFEST = json.loads(MANIFEST_BYTES)
MANIFEST_SHA = hashlib.sha256(MANIFEST_BYTES).hexdigest()
EXPERIMENT_ID = MANIFEST['jobman_experiment']
RUN_DIR = Path(MANIFEST['outputs']['run_dir'])
HOST_BASE = '/home/rebecca/gemma4-rlzero-behavior-sampling'
RUNTIME = HOST_BASE + '/runtime'
PROJECT = 'vision-mix'
REGION = 'us-east5'
BUCKET = 'rebecca_east5'
OUT_PREFIX = f'{MANIFEST["outputs"]["bucket_prefix"]}/{MANIFEST_SHA[:12]}'
SSH_KEY = '/home/rebecca/.ssh/google_compute_engine'
JOBMAN_PY = '/home/rebecca/.venvs/jobman-v4/bin/python'
BOARD = 'http://127.0.0.1:8787/api/snapshot'
UNIT = 'g4rlz-sampling'
TICK = 60
ENGINE = MANIFEST['engine']
LAYOUTS = ENGINE['layouts']                     # accelerator -> hosts, local devices, ep/tp/fsdp, pdbs list per class
PREFERENCE = ENGINE['accelerator_preference']   # larger slices first
CLASSES = tuple(protocol.CLASS_DATASETS)        # rlprompt, standard
UNIT_SIZE = 2                                   # questions per unit (x 8 seeds = 16 sequences)
SAMPLES = protocol.SAMPLES
CODE_SHA = hashlib.sha256(b''.join((HERE / n).read_bytes() for n in ('supervisor.py', 'jobman_ops.py', 'protocol.py', 'score.py'))
                          + MANIFEST_BYTES).hexdigest()[:16]
STALE_HEARTBEAT = 15 * 60
STALE_TOKENS = 30 * 60
LOAD_DEADLINE = 75 * 60
UNREACHABLE = 30 * 60
POOL = concurrent.futures.ThreadPoolExecutor(max_workers=12)
# Per-host split (user 2026-10-23: "have each tpu instance take up a shard"; chose "Per-host, canary first"). A multi-host
# slice as one mesh decodes no faster than one v6e-8 (PostTraining9.8k eval: v6e-32 batch 32 at 17-62 tok/s vs v6e-8 batch 4
# at 55-68 tok/s): per-step cross-host synchronisation dominates. Each host then runs an independent single-host engine on its
# own shard (4 chips, ep2 x tp2, the KL scoring run's single-host layout and libtpu settings, probed on a v6e-64 2026-10-15).
# The slice keeps one Jobman claim shared by its parts. The first part of an accelerator type is a canary: until it collects a
# job only it runs; if it fails before its first job (not because the slice went away), per-host mode is disabled for that type
# and later placements use the whole-slice mesh. Per-host batch: weights ~11.8 GB/chip + ~105 KB per KV position per chip (tp2)
# on v6e; a RESOURCE_EXHAUSTED steps down the listed batch as for whole-slice layouts.
PER_HOST = {'v6e-32': dict(parts=8, pdbs=[4, 2, 1]), 'v5p-64': dict(parts=8, pdbs=[8, 4, 2]), 'v5p-32': dict(parts=4, pdbs=[8, 4, 2]),
            'v5p-16': dict(parts=2, pdbs=[8, 4, 2])}
HOST_LAYOUT = dict(hosts=1, local_devices=4, ep=2, tp=2, fsdp=1)
SPLIT_ENV = dict(TPU_PROCESS_BOUNDS='1,1,1', TPU_CHIPS_PER_PROCESS_BOUNDS='2,2,1', TPU_PROCESS_PORT='8476', TPU_VISIBLE_CHIPS='0,1,2,3',
                 TPU_PROCESS_ADDRESSES='127.0.0.1:8476', CLOUD_TPU_TASK_ID='0')
FUTURES = {}

# ------------------------------------------------------------------------------------- shared us-east5 pool (2026-10-23)
# The pool and its protocol belong to the PostTraining9.8k RLVR controllers (pool.json there). This eval takes part once
# pool.json lists it (runs["EVAL"] with this experiment, and EVAL in priority); until then it uses non-pool slots only.
POOL_DIR = Path('/home/rebecca/grpo-gsm8k-20260912/pt98k-rlvr-20261020')
POOL_FILE = POOL_DIR / 'pool.json'
POOL_RUN = 'SAMP'
POOL_FRESH = 1800   # an intent binds others only while it is this recent and its run's controller unit is active
POOL_SKIP = 600     # a slot whose launch failed (busy chips, reserved, claimed, probe error) is passed over this long
POOL_MIN_REMAINING = MANIFEST['capacity']['pool_min_remaining_questions']


def pool():
  return json.loads(POOL_FILE.read_text())


def pool_member():
  """True when pool.json lists this eval under POOL_RUN with this experiment and gives it a priority."""
  try:
    p = pool()
  except (OSError, ValueError):
    return False
  r = (p.get('runs') or {}).get(POOL_RUN) or {}
  return r.get('experiment') == EXPERIMENT_ID and POOL_RUN in (p.get('priority') or [])


def pool_members():
  return pool()['members'] if pool_member() else []


def pool_experiments():
  return {r['experiment'] for r in pool()['runs'].values()} if pool_member() else set()


class pool_lock:
  """One placement decision at a time across the pool controllers (the RLVR controllers' lock file)."""

  def __enter__(self):
    self.f = (POOL_DIR / 'pool.lock').open('a')
    fcntl.flock(self.f, fcntl.LOCK_EX)
    return self

  def __exit__(self, *exc):
    fcntl.flock(self.f, fcntl.LOCK_UN)
    self.f.close()


def write_intent(**kw):
  """This eval's pool intent (same fields as the RLVR controllers'); call under pool_lock."""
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


# ------------------------------------------------------------------------------------------------------ utilities
def atomic(path, value):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(f'.{path.name}.tmp')
  tmp.write_text(json.dumps(value, indent=1, default=str, ensure_ascii=False))
  tmp.replace(path)


def log(msg):
  print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + ' ' + msg, flush=True)


def jobman(op, **q):
  p = subprocess.run([JOBMAN_PY, str(HERE / 'jobman_ops.py')], input=json.dumps(dict(q, op=op)), capture_output=True, text=True,
                     timeout=180)
  if p.returncode:
    raise RuntimeError(f'jobman {op} failed: {p.stderr[-1200:]}')
  return json.loads(p.stdout.strip().splitlines()[-1])


def gcloud_json(args, timeout=90):
  p = subprocess.run(['gcloud', *args, f'--project={PROJECT}', '--format=json'], capture_output=True, text=True, timeout=timeout)
  return p.returncode, (json.loads(p.stdout) if p.returncode == 0 and p.stdout.strip() else p.stderr)


def describe(tpu_name, zone):
  """(described dict | None when NOT_FOUND). Other errors raise: they never prove absence."""
  rc, out = gcloud_json(['compute', 'tpus', 'tpu-vm', 'describe', tpu_name, f'--zone={zone}'])
  if rc == 0:
    return out
  if 'NOT_FOUND' in out:
    return None
  raise RuntimeError(f'describe {tpu_name}: {out[-400:]}')


def ssh(p, command, worker, timeout=300, stdin=None, check=True):
  cmd = ['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', p['tpu_name'], f'--project={PROJECT}', f'--zone={p["zone"]}',
         f'--worker={p.get("host_offset", 0) + worker}', f'--ssh-key-file={SSH_KEY}', '--quiet', f'--command={command}']
  r = subprocess.run(cmd, capture_output=True, text=stdin is None or isinstance(stdin, str), timeout=timeout, input=stdin)
  if check and r.returncode:
    raise RuntimeError(f'ssh {p["tpu_name"]} worker {worker} rc={r.returncode}: {str(r.stderr)[-800:]}')
  return r


def per_host(p, fn):
  with concurrent.futures.ThreadPoolExecutor(p['hosts']) as ex:
    return list(ex.map(fn, range(p['hosts'])))


def put(p, path, data, worker='all'):
  """Atomically write one small file on every host (or one)."""
  command = f'mkdir -p {shlex.quote(str(Path(path).parent))} && cat > {shlex.quote(path)}.tmp && mv {shlex.quote(path)}.tmp {shlex.quote(path)}'
  workers = range(p['hosts']) if worker == 'all' else [worker]
  with concurrent.futures.ThreadPoolExecutor(len(workers)) as ex:
    list(ex.map(lambda w: ssh(p, command, w, timeout=120, stdin=data), workers))


def devices_idle(p):
  """IDLE/BUSY per host from the TPU device files; a failed SSH raises and never counts as idle."""
  code = ('d=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
          'if sudo -n fuser $d >/dev/null 2>&1; then echo BUSY; else echo IDLE; fi')
  return per_host(p, lambda w: ssh(p, code, w, timeout=120).stdout.strip().splitlines()[-1])


def systemd_run(unit, command, env, log_path, workdir):
  setenv = ' '.join('--setenv=' + shlex.quote(f'{k}={v}') for k, v in env.items())
  return (f'sudo -n systemctl reset-failed {unit} 2>/dev/null; '
          f'sudo -n systemd-run --uid=rebecca --collect --unit={unit} --property=WorkingDirectory={workdir} '
          f'--property=LimitMEMLOCK=infinity --property=LimitNOFILE=1048576 '
          f'--property=StandardOutput=append:{log_path} --property=StandardError=append:{log_path} {setenv} '
          + ' '.join(shlex.quote(c) for c in command) + f' && echo {unit}')


def gcs_exists(uri):
  return subprocess.run(['gcloud', 'storage', 'objects', 'describe', uri, '--format=value(name)'], capture_output=True,
                        timeout=60).returncode == 0


def gcs_cat(uri):
  return subprocess.run(['gcloud', 'storage', 'cat', uri], capture_output=True, check=True, timeout=120).stdout


def upload_once(local, uri):
  """Create-once upload to the us-east5 bucket from this us-east5 VM (same region). Returns (uri, sha256)."""
  digest = hashlib.sha256(Path(local).read_bytes()).hexdigest()
  if not gcs_exists(uri):
    subprocess.run(['gcloud', 'storage', 'cp', '--if-generation-match=0', str(local), uri], check=True, capture_output=True, timeout=600)
  return uri, digest


# -------------------------------------------------------------------------------------------------- verification
def git(*args, cwd=REPO):
  return subprocess.run(['git', *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def verify_manifest():
  """The working tree, inputs and prompts are exactly what the manifest pins. Returns the prompts document and bytes."""
  ev = MANIFEST['evaluator']
  for rel, want in ev['files'].items():
    got = hashlib.sha256((REPO / rel).read_bytes()).hexdigest()
    assert got == want, f'{rel} differs from the manifest ({got[:12]} != {want[:12]}): a new manifest version is needed'
  assert git('rev-parse', 'HEAD', cwd=REPO / 'third_party/maxtext') == ev['maxtext_commit'], 'maxtext submodule commit'
  assert git('rev-parse', 'HEAD', cwd=REPO / 'third_party/tunix') == ev['tunix_commit'], 'tunix submodule commit'
  for rel, want in ev['maxtext_file_sha256'].items():
    assert hashlib.sha256((REPO / 'third_party/maxtext/src/maxtext' / rel).read_bytes()).hexdigest() == want, rel
  for path, want in MANIFEST['inputs_sha256'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == want, path
  doc, body = protocol.build_prompts()
  assert hashlib.sha256(body).hexdigest() == MANIFEST['prompts']['sha256'], 'rendered prompts differ from the manifest'
  return doc, body


def bundle(prompts_body):
  """The staged tree: this commit and its submodules (git archive), the tokenizer and the prompts. Cached by key."""
  if git('status', '--porcelain', '--ignore-submodules=none'):
    raise SystemExit('Commit the eval worktree first: the bundle is built from HEAD.')
  heads = [git('rev-parse', 'HEAD')] + [git('rev-parse', 'HEAD', cwd=REPO / m) for m in ('third_party/maxtext', 'third_party/tunix')]
  # Keyed by what the hosts use -- submodule commits, the manifest's pinned evaluator files and the prompts -- not the repo
  # commit or the manifest as a whole (verify_manifest checked the clean tree).
  pinned = json.dumps(dict(evaluator=MANIFEST['evaluator'], prompts=MANIFEST['prompts']['sha256']), sort_keys=True)
  key = hashlib.sha256((' '.join(heads[1:]) + pinned).encode()).hexdigest()[:16]
  tar_path = RUN_DIR / 'tmp' / f'bundle-{key}.tar'
  for old in tar_path.parent.glob('bundle-*.tar'):
    if old != tar_path:
      old.unlink()
  if not tar_path.exists():
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUN_DIR / 'tmp') as tmp:
      out = Path(tmp) / 'bundle.tar'
      with tarfile.open(out, 'w') as tar:
        for (rel, cwd), head in zip((('', REPO), ('third_party/maxtext/', REPO / 'third_party/maxtext'),
                                     ('third_party/tunix/', REPO / 'third_party/tunix')), heads):
          part = Path(tmp) / 'part.tar'
          part.write_bytes(subprocess.run(['git', 'archive', '--format=tar', f'--prefix=src/{rel}', head], cwd=cwd, check=True,
                                          capture_output=True).stdout)
          with tarfile.open(part) as pt:
            for m in pt.getmembers():
              tar.addfile(m, pt.extractfile(m) if m.isfile() else None)
          part.unlink()
        for f in ('tokenizer.json', 'tokenizer_config.json'):
          tar.add(protocol.TOKENIZER_DIR / f, arcname=f'src/{EXPERIMENT_REL}/assets/tokenizer/{f}')
        pp = Path(tmp) / 'prompts.json'
        pp.write_bytes(prompts_body)
        tar.add(pp, arcname='prompts.json')
      out.replace(tar_path)
  return dict(key=key, heads=heads, tar=str(tar_path), sha256=hashlib.sha256(tar_path.read_bytes()).hexdigest())


# ---------------------------------------------------------------------------------------------------- work model
def checkpoints():
  return MANIFEST['checkpoints']


_SUBSET = protocol.subset()


def units(budget_class):
  """Units of UNIT_SIZE subset questions in subset order; start = subset position, indexes = dataset indices."""
  out = []
  for ds in protocol.CLASS_DATASETS[budget_class]:
    idx = _SUBSET[protocol.BASE[ds]]['indices']
    out += [dict(dataset=ds, start=s, indexes=idx[s:s + UNIT_SIZE], unit=f'{ds}-p{s:03d}') for s in range(0, len(idx), UNIT_SIZE)]
  return out


def inspection_unit(budget_class):
  return units(budget_class)[0]['unit']


def max_new(budget_class):
  return MANIFEST['decoding']['max_new_tokens'][protocol.CLASS_DATASETS[budget_class][0]]


def pdbs_list(acc, bc):
  # Every stream has the same token budget, so a stream the layout table does not list (manifest v2 added math500rl to the
  # streams but not to the layouts' pdbs) uses the first listed stream's batches.
  table = LAYOUTS[acc]['pdbs']
  v = table.get(bc, next(iter(table.values())))
  return v if isinstance(v, list) else [v]


class Supervisor:

  def __init__(self, args):
    self.args = args
    self.state_path = RUN_DIR / 'supervisor-state.json'
    self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
    self.state.setdefault('placements', {})
    self.state.setdefault('node_failures', {})
    self.state.setdefault('labels', {})
    self.state.setdefault('disabled_layouts', {})
    self.state.setdefault('wandb', {})
    self.state.setdefault('pool_skip', {})
    self.prompts, self.prompts_body = verify_manifest()
    self.datasets = protocol.load_datasets()
    self.bundle = bundle(self.prompts_body)
    self.status = {}
    self.board_cache = (0, None)
    self.lifecycle = None
    self.pool_note = None
    location = subprocess.run(['gcloud', 'storage', 'buckets', 'describe', f'gs://{BUCKET}', '--format=value(location)'], check=True,
                              capture_output=True, text=True, timeout=60).stdout.strip().lower()
    zone = urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',
                                                         headers={'Metadata-Flavor': 'Google'}), timeout=10).read().decode().split('/')[-1]
    # Uploads go from this VM's disk to the bucket: both must be in us-east5 (no cross-region copies).
    assert location == REGION and zone.rsplit('-', 1)[0] == REGION, (location, zone)

  def save(self):
    atomic(self.state_path, self.state)

  # ------------------------------------------------------------------------------------------- checkpoint gates
  def label_state(self, label):
    return self.state['labels'].setdefault(label, dict(done_units={}, available=False, inspection={}))

  def committed(self, c):
    """(identity, None) when the checkpoint is committed per the manifest rule, else (None, reason). Direct reads only."""
    meta_uri = c['checkpoint_metadata']
    if not gcs_exists(meta_uri):
      return None, f'{meta_uri} not written yet'
    raw = gcs_cat(meta_uri)
    meta = json.loads(raw)
    if c.get('commit_rule') != 'item_metadata_sha256' and meta.get('commit_timestamp_nsecs') is None:
      return None, 'save in progress: commit_timestamp_nsecs is null'
    digest = hashlib.sha256(raw).hexdigest()
    if c.get('expected_metadata_sha256') and digest != c['expected_metadata_sha256']:
      return None, f'BLOCKER: _CHECKPOINT_METADATA sha256 {digest[:12]} differs from the manifest'
    if not gcs_exists(c['uri'] + '/' + c['item'] + '/_METADATA'):
      return None, f'BLOCKER: committed, but {c["uri"]}/{c["item"]}/_METADATA is missing: the model-params item name differs'
    return dict(checkpoint_metadata=meta_uri, sha256=digest, item=c['item'], commit_timestamp_nsecs=meta.get('commit_timestamp_nsecs')), None

  def refresh_checkpoints(self):
    """Mark checkpoints available once committed (manifest checkpoint_commit_rule); every 10 minutes per pending one."""
    for c in checkpoints():
      ls = self.label_state(c['label'])
      if ls.get('available') or time.time() - ls.get('checked_at', 0) < 600:
        continue
      ls['checked_at'] = time.time()
      identity, why = self.committed(c)
      if identity is None:
        ls.update(waiting=why, blocker=why if why.startswith('BLOCKER') else None)
        continue
      ls.update(available=True, load_parameters_path=c['load_parameters_path'], identity=identity, waiting=None, blocker=None)
      log(f'checkpoint {c["label"]} available: {c["load_parameters_path"]} metadata {identity["sha256"][:12]}')

  def inspection_open(self, label, bc):
    return bool(((self.label_state(label).get('inspection') or {}).get(bc) or {}).get('passed'))

  # --------------------------------------------------------------------------------------------- job selection
  def held_units(self):
    held = set()
    for p in self.active_placements():
      if p.get('job'):
        held.update(p['job']['units'])
    return held

  def pending_units(self, label, budget_class):
    ls = self.label_state(label)
    if not ls.get('available'):
      return []
    held = self.held_units()
    todo = [u for u in units(budget_class) if u['unit'] not in ls['done_units'] and u['unit'] not in held]
    if not self.inspection_open(label, budget_class):
      # Only the inspection unit may run until its outputs pass the checks.
      return [u for u in todo if u['unit'] == inspection_unit(budget_class)]
    return todo

  def next_job(self, p):
    if self.lifecycle != 'ACTIVE':
      return None  # paused or closed in Jobman: finish the open job, then drain
    todo = self.pending_units(p['label'], p['budget_class'])
    if not todo:
      return None
    first = todo[0]
    if first['unit'] == inspection_unit(p['budget_class']):
      group = [first]
    else:
      want = max(1, (2 * p['decode_batch']) // (UNIT_SIZE * SAMPLES))
      group = [first]
      for u in todo[1:]:
        if len(group) >= want or u['dataset'] != first['dataset'] or u['start'] != group[-1]['start'] + UNIT_SIZE:
          break
        group.append(u)
    idx = [i for u in group for i in u['indexes']]
    return dict(job_id=f'{first["dataset"]}-p{first["start"]:03d}-p{group[-1]["start"] + len(group[-1]["indexes"]) - 1:03d}', dataset=first['dataset'], indexes=idx,
                units=[u['unit'] for u in group], lease=uuid.uuid4().hex[:12])

  def queue_order(self):
    """<run-dir>/queue-order.json {"order": [[label, class], ...]} first, then the manifest's queue order. Ordering only."""
    f = RUN_DIR / 'queue-order.json'
    try:
      order = [tuple(x) for x in json.loads(f.read_text())['order']] if f.exists() else []
    except (ValueError, KeyError, TypeError) as e:
      self.state['queue_order_error'] = str(e)[:200]
      order = []
    return order + [tuple(x) for x in MANIFEST['queue_order'] if tuple(x) not in order]

  def wanted(self):
    """(label, class) pairs with assignable units beyond what active placements without a job will take, in queue order."""
    order = self.queue_order()
    return sorted(self._wanted(), key=lambda pair: order.index(pair) if pair in order else len(order))

  def _wanted(self):
    out = []
    for c in checkpoints():
      for bc in CLASSES:
        n = len(self.pending_units(c['label'], bc))
        idle = sum(1 for p in self.live_placements() if p['label'] == c['label'] and p['budget_class'] == bc and not p.get('job'))
        if n - idle > 0:
          out.append((c['label'], bc))
    return out

  def remaining_questions(self, label, bc):
    """Questions of a stream not yet collected and not on a live placement (an inspection-gated stream counts in full)."""
    ls = self.label_state(label)
    held = self.held_units()
    return sum(len(u['indexes']) for u in units(bc) if u['unit'] not in ls['done_units'] and u['unit'] not in held)

  # ------------------------------------------------------------------------------------------------- layouts
  def per_host_on(self, acc):
    return acc in PER_HOST and (self.state.setdefault('per_host', {}).get(acc) or {}).get('status') != 'disabled'

  def per_host_validated(self, acc):
    return (self.state.setdefault('per_host', {}).get(acc) or {}).get('status') == 'validated'

  def job_questions(self, x):
    """Questions in one job of placement x (see next_job)."""
    return max(1, 2 * x['decode_batch'] // SAMPLES)

  def layout_of(self, p):
    return dict(HOST_LAYOUT) if p.get('part') is not None else LAYOUTS[p['accelerator']]

  def usable_pdbs(self, acc, bc, per_host=None):
    """The first listed per_device_batch_size of this accelerator/variant (per-host or whole-slice layout) that has not failed
    with RESOURCE_EXHAUSTED."""
    per_host = self.per_host_on(acc) if per_host is None else per_host
    key = f'{acc}:host/{bc}' if per_host else f'{acc}/{bc}'
    failed = {d.get('pdbs') for k, d in self.state['disabled_layouts'].items() if k == key or k.startswith(key + '@')}
    listed = PER_HOST[acc]['pdbs'] if per_host else pdbs_list(acc, bc)
    return next((x for x in listed if x not in failed), None)

  def part_choice(self, acc, wanted):
    """(label, bc, pdbs) for another per-host part of a claimed slice: any wanted stream with work beyond what the live
    placements without a job will take (several parts may serve one stream: each takes its own jobs)."""
    for label, bc in wanted:
      pdbs = self.usable_pdbs(acc, bc, per_host=True)
      if pdbs is None:
        continue
      if not self.inspection_open(label, bc):
        if any(x['label'] == label and x['budget_class'] == bc for x in self.live_placements()):
          continue
        if not self.pending_units(label, bc):
          continue
        return label, bc, pdbs
      idle = sum(self.job_questions(x) for x in self.live_placements()
                 if x['label'] == label and x['budget_class'] == bc and not x.get('job'))
      if self.remaining_questions(label, bc) - idle > 0:
        return label, bc, pdbs
    return None

  def choose(self, acc, wanted):
    """((label, budget_class, pdbs), None) for a new placement on this accelerator, or (None, reason)."""
    live = [x for x in self.live_placements() if x['accelerator'] == acc]
    taken = {(x['label'], x['budget_class']) for x in live}
    for label, bc in wanted:
      if (label, bc) in taken:
        continue
      pdbs = self.usable_pdbs(acc, bc)
      if pdbs is not None:
        return (label, bc, pdbs), None  # pdbs of the per-host layout when per-host mode is on for this accelerator
    return None, f'no assignable work for this accelerator{" beyond its live placements" if live else ""}'

  # ------------------------------------------------------------------------------------------------- capacity
  def live_nodes(self, rows):
    """{resource_id: node} for board rows whose Jobman observation identity (which follows replacements) names a rebecca TPU
    that the TPU API lists READY and healthy with the layout's host count. The board's cloud_state is not used: it reports
    the queued resource, which can be gone while its node runs."""
    nodes = {}
    for z in MANIFEST['capacity']['zones']:
      rc, out = gcloud_json(['compute', 'tpus', 'tpu-vm', 'list', f'--zone={z}'], timeout=120)
      if rc:
        self.state['list_error'] = dict(at=time.time(), zone=z, error=str(out)[-300:])
        continue
      for n in out:
        nodes[n['name'].split('/')[-1]] = n
    idents = jobman('identities', resource_ids=[r['resource_id'] for r in rows])
    live = {}
    for r in rows:
      n = nodes.get((idents.get(r['resource_id']) or {}).get('tpu_name') or '')
      if (n and 'rebecca' in n['name'].split('/')[-1] and n.get('state') == 'READY' and n.get('health') in (None, 'HEALTHY')
          and n.get('acceleratorType') == r['accelerator'] and len(n.get('networkEndpoints', [])) == LAYOUTS[r['accelerator']]['hosts']):
        live[r['resource_id']] = n
    return live

  def board(self):
    if time.time() - self.board_cache[0] > 100:
      with urllib.request.urlopen(BOARD, timeout=25) as r:
        self.board_cache = (time.time(), json.load(r)['resources'])
    return self.board_cache[1]

  def active_placements(self):
    return [p for p in self.state['placements'].values() if p['phase'] not in ('CLOSED',)]

  def live_placements(self):
    """Placements that can still take work (a CLOSING one only waits for Jobman to close its claim)."""
    return [p for p in self.active_placements() if p['phase'] != 'CLOSING']

  def pool_placement(self):
    return next((p for p in self.active_placements() if p.get('pool')), None)

  def pool_usable(self, wanted):
    """Pool accelerators this eval could place on now for its wanted streams."""
    out = []
    for acc in PREFERENCE:
      if acc in MANIFEST['capacity']['pool_accelerators'] and any(self.choose(acc, [w])[0] for w in wanted):
        out.append(acc)
    return out

  def probe_slot(self, r, acc, central, pool_ok):
    """(ident, node_id) when the slot may be used now; otherwise the reason it may not."""
    rid = r['resource_id']
    try:
      ident = jobman('identity', resource_id=rid)
      if not ident or not ident.get('zone', '').startswith(REGION + '-') or ident.get('accelerator') != acc:
        return f'identity {ident}'
      held = central.get(ident['tpu_name'])
      if held and held != EXPERIMENT_ID and held not in pool_ok:
        return f'central reservation for {held}'
      d = describe(ident['tpu_name'], ident['zone'])
      hosts = LAYOUTS[acc]['hosts']
      if not d or d.get('state') != 'READY' or d.get('health') not in (None, 'HEALTHY') or len(d.get('networkEndpoints', [])) != hosts:
        return f'{(d or {}).get("state")} {(d or {}).get("health")} hosts={len((d or {}).get("networkEndpoints", []))}'
      node_id = str(d['id'])
      limit = os.environ.get('JOBMAN_RETRY_LIMIT')
      if limit and self.state['node_failures'].get(node_id, {}).get('count', 0) >= int(limit):
        return f'JOBMAN_RETRY_LIMIT reached on instance {node_id}'
      idle = devices_idle(dict(tpu_name=ident['tpu_name'], zone=ident['zone'], hosts=hosts))
      if idle != ['IDLE'] * hosts:
        return f'chips not idle: {idle}'
    except Exception as e:  # pylint: disable=broad-except
      return f'probe failed: {str(e)[-200:]}'
    return ident, node_id

  def capacity(self, wanted):
    """Claim at most one new slot per tick: a free pool slot first (top pool priority), else a non-pool slot. Returns
    verdicts."""
    verdicts = {}
    claims = {r['resource_id']: r['experiment_id'] for r in jobman('active_claims')}
    central = jobman('central_reservations')
    members = pool_members()
    pool_exps = pool_experiments()
    rows = [r for r in self.board() if r.get('region') == REGION and r.get('accelerator') in LAYOUTS and 'rebecca' in (r.get('tpu_name') or '')]
    rows.sort(key=lambda r: (PREFERENCE.index(r['accelerator']), members.index(r['resource_id']) if r['resource_id'] in members else len(members),
                             r['resource_id']))
    live = self.live_nodes(rows)
    if self.pool_step(wanted, rows, live, claims, central, members, pool_exps, verdicts):
      return verdicts
    for r in rows:
      rid, acc = r['resource_id'], r['accelerator']
      if rid in members:
        continue  # pool slots only through pool_step
      owner = (r.get('reservation') or {}).get('experiment_id')
      if owner and owner != EXPERIMENT_ID:
        verdicts[rid] = f'reserved for {owner} ({(r.get("reservation") or {}).get("kind")})'
        continue
      if rid not in live:
        verdicts[rid] = 'no READY healthy node for its Jobman identity'
        continue
      if rid in claims:
        verdicts[rid] = f'claimed by {claims[rid]}'
        continue
      choice, why = self.choose(acc, wanted)
      if choice is None:
        verdicts[rid] = why
        continue
      got = self.probe_slot(r, acc, central, set())
      if isinstance(got, str):
        verdicts[rid] = got
        continue
      self.claim(rid, *got, acc, *choice, pool_exps=[])
      verdicts[rid] = f'CLAIMED for {choice[0]}/{choice[1]} (pdbs {choice[2]})'
      break
    return verdicts

  def pool_step(self, wanted, rows, live, claims, central, members, pool_exps, verdicts):
    """Publish this eval's pool intent and, when pool_choice() gives it a slot, probe and claim that slot. True when a slot
    was claimed. One pool placement at a time; a stream short of pool_min_remaining_questions does not ask for one."""
    if not pool_member():
      self.pool_note = 'not listed in pool.json: non-pool slots only'
      return False
    now = time.time()
    skip = {k: v for k, v in self.state['pool_skip'].items() if v > now}
    self.state['pool_skip'] = skip
    held = self.pool_placement()
    if held:
      with pool_lock():
        write_intent(placed=True, target=held['resource_id'], run_id=held['claim']['run_id'], skip=sorted(skip))
      self.pool_note = f'placed on {held["resource_id"]}'
      return False
    big = [w for w in wanted if self.remaining_questions(*w) >= POOL_MIN_REMAINING]
    usable = self.pool_usable(big) if big and self.lifecycle == 'ACTIVE' else []
    ready = [(r['resource_id'], r['accelerator']) for r in rows if r['resource_id'] in members and r['resource_id'] in live
             and r['resource_id'] not in claims]
    with pool_lock():
      write_intent(waiting=bool(usable), usable=usable, skip=sorted(skip))
      choice = pool_choice(POOL_RUN, pool()['priority'], read_intents(), ready, now, units_alive()) if usable else None
      if choice:
        write_intent(waiting=True, usable=usable, skip=sorted(skip), target=choice)
    if not usable:
      self.pool_note = 'not waiting: ' + ('no stream with enough remaining questions' if not big else 'no usable pool layout')
      return False
    if not choice:
      self.pool_note = f'waiting for a free pool slot ({len(ready)} READY unclaimed); usable {usable}'
      return False
    r = next(x for x in rows if x['resource_id'] == choice)
    acc = r['accelerator']
    pick, why = self.choose(acc, big)
    got = self.probe_slot(r, acc, central, pool_exps) if pick else why
    if isinstance(got, str):
      verdicts[choice] = f'pool slot not launchable: {got}'
      self.state['pool_skip'][choice] = time.time() + POOL_SKIP
      with pool_lock():
        write_intent(waiting=True, usable=usable, skip=sorted(self.state['pool_skip']))
      self.pool_note = f'pool slot {choice} skipped: {got[:160]}'
      return False
    try:
      self.claim(choice, *got, acc, *pick, pool_exps=sorted(pool_exps))
    except Exception as e:  # pylint: disable=broad-except
      verdicts[choice] = f'pool claim failed: {str(e)[-200:]}'
      self.state['pool_skip'][choice] = time.time() + POOL_SKIP
      with pool_lock():
        write_intent(waiting=True, usable=usable, skip=sorted(self.state['pool_skip']))
      return False
    p = self.pool_placement()
    with pool_lock():
      write_intent(placed=True, target=choice, run_id=p['claim']['run_id'], skip=sorted(self.state['pool_skip']))
    verdicts[choice] = f'CLAIMED (pool) for {pick[0]}/{pick[1]} (pdbs {pick[2]})'
    self.pool_note = f'claimed pool slot {choice}'
    return True

  def claim(self, rid, ident, node_id, acc, label, budget_class, pdbs, pool_exps):
    session = uuid.uuid4().hex[:12]
    c = jobman('claim', experiment=EXPERIMENT_ID, shard=f'placement-{session}', resource_id=rid, tpu_name=ident['tpu_name'],
               pool_experiments=pool_exps)
    if self.per_host_on(acc):
      base = dict(resource_id=rid, tpu_name=ident['tpu_name'], zone=ident['zone'], node_id=node_id, accelerator=acc, claim=c,
                  slice=session, pool=bool(pool_exps) or rid in pool_members())
      self.add_part(base, 0, label, budget_class, pdbs)
      log(f'claimed {ident["tpu_name"]} ({acc}, node {node_id}{", pool" if base["pool"] else ""}) per-host: slice {session} run {c["run_id"][:12]}; '
          f'part 0 {"canary " if not self.per_host_validated(acc) else ""}for {label}/{budget_class} pdbs {pdbs}')
      if self.per_host_validated(acc):
        self.spawn_parts()
      return
    lay = LAYOUTS[acc]
    devices = lay['hosts'] * lay['local_devices']
    batch = int(pdbs * devices)
    assert batch == pdbs * devices and batch % (lay['fsdp'] * lay['ep']) == 0 and lay['fsdp'] * lay['ep'] * lay['tp'] == devices, (acc, lay)
    p = dict(session=session, resource_id=rid, tpu_name=ident['tpu_name'], zone=ident['zone'], node_id=node_id, accelerator=acc,
             hosts=lay['hosts'], label=label, budget_class=budget_class, decode_batch=batch, pdbs=pdbs, claim=c, claimed_at=time.time(),
             phase='STAGING', seq=0, job=None, collected=[], run=f'{HOST_BASE}/run/{session}', pool=bool(pool_exps) or rid in pool_members())
    self.state['placements'][session] = p
    fail = self.state['node_failures'].setdefault(node_id, dict(count=0, history=[]))
    fail.setdefault('tpu_name', ident['tpu_name'])
    self.save()
    log(f'claimed {ident["tpu_name"]} ({acc}, node {node_id}{", pool" if p["pool"] else ""}) for {label}/{budget_class} pdbs {pdbs}: '
        f'session {session} run {c["run_id"][:12]}')
    self.observe(p, 'RUNNING', phase='STAGING')

  def add_part(self, base, k, label, budget_class, pdbs):
    session = uuid.uuid4().hex[:12]
    batch = int(pdbs * HOST_LAYOUT['local_devices'])
    assert batch == pdbs * HOST_LAYOUT['local_devices'] and batch % (HOST_LAYOUT['fsdp'] * HOST_LAYOUT['ep']) == 0
    p = dict(base, session=session, part=k, host_offset=k, hosts=1, label=label, budget_class=budget_class, decode_batch=batch, pdbs=pdbs,
             claimed_at=time.time(), phase='STAGING', seq=0, job=None, collected=[], run=f'{HOST_BASE}/run/{session}')
    self.state['placements'][session] = p
    self.state['node_failures'].setdefault(p['node_id'], dict(count=0, history=[])).setdefault('tpu_name', p['tpu_name'])
    self.save()
    self.observe(p, 'RUNNING', phase='STAGING', part=k)
    return p

  def spawn_parts(self):
    """Start the missing per-host parts of every claimed slice whose accelerator's per-host layout is validated, while a
    stream has work for them. A host whose part closed is reused once it is idle (the next part checks idle chips)."""
    if self.lifecycle != 'ACTIVE':
      return
    slices = {}
    for x in self.live_placements():
      if x.get('slice'):
        slices.setdefault(x['slice'], []).append(x)
    for sid, parts in slices.items():
      acc = parts[0]['accelerator']
      if not self.per_host_validated(acc) or sid in self.state.setdefault('dead_slices', {}):
        continue  # never add parts to a slice that went away (its remaining parts close, the last one releases the claim)
      have = {x['part'] for x in parts}
      for k in range(PER_HOST[acc]['parts']):
        if k in have:
          continue
        pick = self.part_choice(acc, self.wanted())
        if pick is None:
          return
        base = {key: parts[0][key] for key in ('resource_id', 'tpu_name', 'zone', 'node_id', 'accelerator', 'claim', 'slice', 'pool')}
        self.add_part(base, k, *pick)
        log(f'slice {sid}: part {k} for {pick[0]}/{pick[1]} pdbs {pick[2]}')

  # ------------------------------------------------------------------------------------------ placement steps
  def observe(self, p, state_name, uri=None, checksum=None, **detail):
    d = dict(detail, session=p['session'], label=p['label'], budget_class=p['budget_class'], accelerator=p['accelerator'],
             tpu=p['tpu_name'], node_id=p['node_id'], manifest_sha256=MANIFEST_SHA,
             tracking=dict(host_log=f'{p["run"]}/eval.log', host_status=f'{p["run"]}/tracked-status.json',
                           host_progress=f'{p["run"]}/progress-<worker>.json', supervisor_status=str(RUN_DIR / 'supervisor-status.json'),
                           results=str(RUN_DIR / 'results' / p['label']), wandb=self.state['wandb'].get(p['label'], {}).get('url')))
    return jobman('observe', token=p['claim']['claim_token'], state=state_name, detail=d, uri=uri, checksum=checksum)

  def stage(self, p):
    """Unpack the bundle on every host unless this instance already holds it, then start the runtime build."""
    b = self.bundle
    src = f'{HOST_BASE}/src/{b["key"]}'
    have = per_host(p, lambda w: ssh(p, f'test -f {src}/.staged && test -f {RUNTIME}/setup-{b["key"]}.json && echo READY || '
                                        f'(test -f {src}/.staged && echo STAGED || echo NONE)', w, timeout=120).stdout.strip().splitlines()[-1])
    if any(h == 'NONE' for h in have):
      remote_tar = f'/tmp/{UNIT}-bundle-{b["key"]}.tar'
      subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', b['tar'], f'{p["tpu_name"]}:{remote_tar}', f'--project={PROJECT}',
                      f'--zone={p["zone"]}', f'--worker={p["host_offset"]}' if p.get('part') is not None else '--worker=all',
                      f'--ssh-key-file={SSH_KEY}', '--quiet'], check=True, capture_output=True,
                     timeout=1800)
      unpack = (f'set -e; test "$(sha256sum {remote_tar} | cut -c1-64)" = {b["sha256"]}; mkdir -p {HOST_BASE}/src {RUNTIME} {HOST_BASE}/run; '
                f'tmp=$(mktemp -d {HOST_BASE}/unpack.XXXX); tar -xf {remote_tar} -C $tmp; rm -rf {src}; mv $tmp/src {src}; '
                f'mv $tmp/prompts.json {src}/prompts.json; rm -rf $tmp {remote_tar}; '
                f'test "$(sha256sum {src}/prompts.json | cut -c1-64)" = {MANIFEST["prompts"]["sha256"]}; touch {src}/.staged; echo STAGED')
      per_host(p, lambda w: ssh(p, unpack, w, timeout=600))
    unit = f'{UNIT}-setup-{b["key"][:8]}'
    log_path = f'{RUNTIME}/setup-{b["key"]}.log'
    start = (f'test -f {RUNTIME}/setup-{b["key"]}.json && echo READY && exit 0; systemctl is-active --quiet {unit} && echo RUNNING && exit 0; '
             + systemd_run(unit, ['bash', f'{src}/{EXPERIMENT_REL}/eval/runtime/host_setup.sh'],
                           dict(REPO=src, RUNTIME=RUNTIME, SETUP_KEY=b['key'], EVAL_MANIFEST=MANIFEST_PATH.name, HOME='/home/rebecca'),
                           log_path, src))
    per_host(p, lambda w: ssh(p, start, w, timeout=180))
    return dict(src=src, setup_unit=unit, bundle_key=b['key'])

  def setup_status(self, p):
    key = p.get('bundle_key') or Path(p['src']).name
    probe = (f'if test -f {RUNTIME}/setup-{key}.json; then echo READY; elif systemctl is-active --quiet {p["setup_unit"]}; then '
             f'echo "RUNNING $(grep -o "SETUP_PHASE=[a-z_]*" {RUNTIME}/setup-{key}.log | tail -1)"; else echo STOPPED; '
             f'tail -n 12 {RUNTIME}/setup-{key}.log; fi')
    return per_host(p, lambda w: ssh(p, probe, w, timeout=120, check=False).stdout.strip())

  def task(self, p, worker):
    c = next(x for x in checkpoints() if x['label'] == p['label'])
    ls = self.label_state(p['label'])
    lay = self.layout_of(p)
    new = max_new(p['budget_class'])
    prefill = ENGINE['max_prefill_predict_length']
    overrides = [o.format(tokenizer_dir=f'{p["src"]}/{EXPERIMENT_REL}/assets/tokenizer', load_parameters_path=ls['load_parameters_path'],
                          fsdp=lay['fsdp'], ep=lay['ep'], tp=lay['tp'], pdbs=p['pdbs'], prefill=prefill, target=prefill + new)
                 for o in ENGINE['maxtext_overrides']] + list(lay.get('extra_overrides', [])) + list(c.get('restore_overrides', []))
    return dict(part=p.get('part'), host_offset=p.get('host_offset'), session=p['session'], label=p['label'], budget_class=p['budget_class'], root=p['run'], src=p['src'],
                accelerator=p['accelerator'], process_count=lay['hosts'], device_count=lay['hosts'] * lay['local_devices'],
                local_device_count=lay['local_devices'], decode_batch=p['decode_batch'], max_new_tokens=new,
                max_prefill_predict_length=prefill, stop_token_ids=MANIFEST['decoding']['stop_token_ids'],
                # every stream's dataset: a loaded placement may switch streams (switch_stream), and the runner refuses jobs of a
                # dataset it was not started with
                datasets=list(protocol.DATASETS), prompts_path=f'{p["src"]}/prompts.json',
                prompts_sha256=MANIFEST['prompts']['sha256'], tokenizer_dir=f'{p["src"]}/{EXPERIMENT_REL}/assets/tokenizer',
                maxtext_file_sha256=MANIFEST['evaluator']['maxtext_file_sha256'], maxtext_overrides=overrides,
                load_parameters_path=ls['load_parameters_path'], manifest_sha256=MANIFEST_SHA, worker=worker,
                seeds=list(MANIFEST['decoding']['sample_seeds']), temperature=MANIFEST['decoding']['temperature'])

  def start(self, p):
    if devices_idle(p) != ['IDLE'] * p['hosts']:
      raise RuntimeError('chips not idle at start')
    py = f'{RUNTIME}/venv/bin/python'
    total = sum(MANIFEST['datasets'][ds]['rows'] for ds in protocol.CLASS_DATASETS[p['budget_class']])  # questions
    wandb_name = f'{MANIFEST["wandb"]["run_prefix"]}-{p["label"]}-{p["budget_class"]}-{p["session"]}'

    def one(w):
      put(p, f'{p["run"]}/task.json', json.dumps(self.task(p, w)), worker=w)
      prep = (f'd=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
              f'if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $d >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi; '
              f'mkdir -p {p["run"]}/jobs {p["run"]}/out; ')
      cmd = [py, f'{p["src"]}/{EXPERIMENT_REL}/worker/tracked_entry.py', '--log', f'{p["run"]}/eval.log', '--status',
             f'{p["run"]}/tracked-status.json', '--run-id', p['claim']['run_id'], '--job-id', EXPERIMENT_ID, '--worker', str(w),
             '--total-steps', str(total), '--wandb-project', MANIFEST['wandb']['project'], '--wandb-run-name', wandb_name, '--',
             py, '-u', f'{p["src"]}/{EXPERIMENT_REL}/eval/runner.py']
      env = dict(HOME='/home/rebecca', PYTHONUNBUFFERED='1', JAX_PLATFORMS='tpu', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
                 TRANSFORMERS_OFFLINE='1', EVAL_TASK=f'{p["run"]}/task.json', EVAL_WORKER=str(w),
                 **(SPLIT_ENV if p.get('part') is not None else {}))
      unit = f'{UNIT}-{p["session"]}-w{w}'
      return ssh(p, prep + systemd_run(unit, cmd, env, f'{p["run"]}/unit.log', p['run']), w, timeout=180).stdout.strip().splitlines()[-1]
    p['units'] = per_host(p, one)
    p['started_at'] = time.time()
    p['phase'] = 'RUNNING'

  def poll(self, p):
    code = ('import json,pathlib,subprocess,sys;r=pathlib.Path(sys.argv[1]);w=sys.argv[2];u=sys.argv[3];out={}\n'
            'for k,n in (("tracked","tracked-status.json"),("progress","progress-%s.json"%w)):\n'
            ' f=r/n\n'
            ' try:out[k]=json.loads(f.read_text()) if f.exists() else None\n'
            ' except ValueError:out[k]=None\n'
            'q=sorted((r/"out").glob("*.json")) if (r/"out").exists() else []\n'
            'out["summaries"]={x.stem:json.loads(x.read_text()) for x in q[-3:]}\n'
            'out["active"]=subprocess.run(["systemctl","is-active","--quiet",u]).returncode==0\n'
            'print(json.dumps(out))')

    def one(w):
      r = ssh(p, f'python3 -c {shlex.quote(code)} {p["run"]} {w} {UNIT}-{p["session"]}-w{w}', w, timeout=120, check=False)
      try:
        return json.loads(r.stdout.strip().splitlines()[-1])
      except (IndexError, json.JSONDecodeError):
        return dict(ssh_error=(str(r.stderr) or str(r.stdout))[-300:])
    return per_host(p, one)

  def stop_units(self, p):
    setup = f'sudo -n systemctl stop {p["setup_unit"]} 2>/dev/null; ' if p.get('setup_unit') else ''

    def one(w):
      ssh(p, f'{setup}sudo -n systemctl stop {UNIT}-{p["session"]}-w{w} 2>/dev/null; pkill -u rebecca -f "{EXPERIMENT_REL}/eval/[r]unner.py" || true',
          w, timeout=120, check=False)
    try:
      per_host(p, one)
    except Exception:  # pylint: disable=broad-except
      pass

  def collect_logs(self, p, reason):
    dest = RUN_DIR / 'failures' / f'{p["session"]}-{int(time.time())}'
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'reason.txt').write_text(reason)
    tails = []
    for w in range(p['hosts']):
      try:
        r = ssh(p, f'tail -c 200000 {p["run"]}/eval.log; echo; tail -c 20000 {p["run"]}/unit.log', w, timeout=120, check=False)
        (dest / f'worker-{w}.log').write_text(str(r.stdout))
        tails.append(str(r.stdout)[-3000:])
      except Exception as e:  # pylint: disable=broad-except
        (dest / f'worker-{w}.log').write_text(f'log collection failed: {e}')
    return dest, '\n'.join(tails)

  def fail(self, p, reason, collect=True):
    """Stop, record per TPU instance, close the claim; the open job returns to the queue."""
    dest, tails = (self.collect_logs(p, reason) if collect else (None, ''))
    self.stop_units(p)
    if 'PATCH VERIFICATION FAILED' in tails:
      for bc in CLASSES:
        self.state['disabled_layouts'][f'{p["accelerator"]}/{bc}@{p["pdbs"]}'] = dict(
            at=time.time(), session=p['session'], pdbs=p['pdbs'], reason='patch verification failed on this accelerator/batch (see failures/)')
    acc = p['accelerator']
    if (p.get('part') is not None and not self.per_host_validated(acc) and not p['collected'] and p.get('started_at')
        and not reason.startswith('slice gone') and 'RESOURCE_EXHAUSTED' not in tails):
      self.state.setdefault('per_host', {})[acc] = dict(status='disabled', at=time.time(), session=p['session'],
                                                       reason=f'canary failed before its first job: {reason[:300]} {tails[-600:]}')
      log(f'per-host mode disabled for {acc}: canary {p["session"]} failed before its first job; whole-slice layout from now on')
    if 'RESOURCE_EXHAUSTED' in tails:
      self.state['disabled_layouts'][f'{p["accelerator"]}{":host" if p.get("part") is not None else ""}/{p["budget_class"]}@{p["pdbs"]}'] = dict(
          at=time.time(), session=p['session'], pdbs=p['pdbs'], decode_batch=p['decode_batch'],
          reason='RESOURCE_EXHAUSTED; not retried unchanged (the next listed batch is used)')
    if p.get('pool'):
      self.state['pool_skip'][p['resource_id']] = time.time() + POOL_SKIP
    f = self.state['node_failures'].setdefault(p['node_id'], dict(count=0, history=[]))
    sibling_failed = any(x is not p and x.get('slice') and x.get('slice') == p.get('slice') and time.time() - (x.get('failure') or {}).get('at', 0) < 600
                         for x in self.state['placements'].values())
    if not sibling_failed:  # one count per slice event, not per part (AGENTS.md counts per TPU instance)
      f['count'] += 1
    f['history'] = (f['history'] + [dict(at=time.time(), session=p['session'], reason=reason[:500], logs=str(dest))])[-30:]
    if p.get('slice') and reason.startswith('slice gone'):
      self.state.setdefault('dead_slices', {})[p['slice']] = time.time()
    p.update(failure=dict(at=time.time(), reason=reason, logs=str(dest)), job=None)
    self.close(p, 'FAILED: ' + reason[:300])
    log(f'placement {p["session"]} failed on {p["tpu_name"]} (node {p["node_id"]}, {f["count"]} without progress): {reason[:300]}')

  def pause_stop(self, p):
    """Jobman lifecycle PAUSED (a deliberate pause): stop at once, release the claim, return the open job to the queue."""
    FUTURES.pop(p['session'], None)
    self.stop_units(p)
    p.update(job=None, paused_stop=time.time())
    self.close(p, f'stopped: experiment {self.lifecycle} in Jobman (deliberate pause)')
    log(f'placement {p["session"]} on {p["tpu_name"]} stopped for the pause; claim closing')

  def close(self, p, reason, uri=None, checksum=None):
    p['phase'] = 'CLOSING'
    p['close_reason'] = reason
    p.setdefault('closing_since', time.time())
    if uri:
      p.update(close_uri=uri, close_checksum=checksum)
    self.save()
    self.close_step(p)

  def close_step(self, p):
    uri, checksum = p.get('close_uri'), p.get('close_checksum')
    if p.get('slice') and any(x is not p and x.get('slice') == p['slice'] and x['phase'] != 'CLOSED' for x in self.state['placements'].values()):
      p['phase'] = 'CLOSED'  # sibling parts still hold the slice: the shared claim stays open
      p['closed_at'] = time.time()
      log(f'part {p.get("part")} ({p["session"]}) of slice {p["slice"]} closed locally: {p.get("close_reason")}')
      return
    try:
      if uri:
        r = self.observe(p, 'SUCCEEDED', uri=uri, checksum=checksum, phase='DRAINED', collected=p['collected'])
      else:
        r = self.observe(p, 'ABSENT', phase='CLOSING', reason=p.get('close_reason'))
    except Exception as e:  # pylint: disable=broad-except
      p['close_error'] = str(e)[-300:]
      return
    if r.get('state') in ('LOST', 'SUCCEEDED', 'CLOSED'):
      p['phase'] = 'CLOSED'
      p['closed_at'] = time.time()
      log(f'placement {p["session"]} closed ({r.get("state")}): {p.get("close_reason")}')
      if p.get('pool') and pool_member():
        with pool_lock():  # the pool slot is free again: no stale target holds the other runs back
          write_intent(waiting=False, skip=sorted(self.state['pool_skip']))

  # ---------------------------------------------------------------------------------------------- collection
  def collect(self, p, hosts):
    job = p['job']
    seq = f'{p["seq"]:04d}'
    sums = [(h.get('summaries') or {}).get(seq) for h in hosts]
    if not sums[0]:
      return False
    if any(s is None for s in sums):
      return False  # another host is still writing; all hosts finish the same program
    if any(s['lease'] != job['lease'] for s in sums):
      raise RuntimeError(f'lease mismatch on job {job["job_id"]}')
    shas = {(s['sha256'], s['arrays_sha256']) for s in sums}
    if len(shas) != 1:
      raise RuntimeError(f'hosts disagree on the outputs of {job["job_id"]}: {shas}')
    r = ssh(p, f'cat {p["run"]}/out/{seq}.jsonl', 0, timeout=300, stdin=b'', check=False)
    rz = ssh(p, f'cat {p["run"]}/out/{seq}.npz', 0, timeout=300, stdin=b'', check=False)
    if r.returncode or rz.returncode:
      p['collect_error'] = (str(r.stderr) + str(rz.stderr))[-300:]
      return False  # SSH failure: retry next tick (never evidence about the job)
    body = r.stdout
    if hashlib.sha256(body).hexdigest() != sums[0]['sha256']:
      raise RuntimeError(f'collected bytes of {job["job_id"]} differ from the host summary')
    if hashlib.sha256(rz.stdout).hexdigest() != sums[0]['npz_sha256']:
      raise RuntimeError(f'collected npz of {job["job_id"]} differs from host 0\'s summary')
    if not p.get('verify'):
      rv = ssh(p, f'cat {p["run"]}/out/verify.json', 0, timeout=120, check=False)
      if rv.returncode == 0:
        p['verify'] = json.loads(rv.stdout)
        atomic(RUN_DIR / 'results' / 'patch-verification' / f'{p["accelerator"]}-{p["session"]}.json', p['verify'])
    rows = [json.loads(x) for x in body.decode().splitlines()]
    assert [(r['index'], r['sample']) for r in rows] == [(q, s) for q in job['indexes'] for s in MANIFEST['decoding']['sample_seeds']]
    assert all(r['dataset'] == job['dataset'] for r in rows)
    label, bc = p['label'], p['budget_class']
    jobs_dir = RUN_DIR / 'results' / label / 'jobs'
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / f'{job["job_id"]}.raw.jsonl').write_bytes(body)
    (jobs_dir / f'{job["job_id"]}.npz').write_bytes(rz.stdout)
    npz_uri, npz_sha = upload_once(jobs_dir / f'{job["job_id"]}.npz',
                                   f'{OUT_PREFIX}/arrays/{label}/{job["dataset"]}/{job["job_id"]}-{sums[0]["npz_sha256"][:16]}.npz')
    assert npz_sha == sums[0]['npz_sha256']
    scored = self.score_rows(rows, job['dataset'], p)
    atomic(jobs_dir / f'{job["job_id"]}.meta.json', dict(job=job, summary=sums[0], session=p['session'], accelerator=p['accelerator'],
                                                          decode_batch=p['decode_batch'], pdbs=p['pdbs'], node_id=p['node_id'],
                                                          part=p.get('part'), layout=self.layout_of(p),
                                                          npz=dict(uri=npz_uri, sha256=npz_sha), patch_verification=p.get('verify'),
                                                          collected_at=time.time()))
    with open(jobs_dir / f'.{job["job_id"]}.scored.tmp', 'w') as f:
      f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in scored)
    (jobs_dir / f'.{job["job_id"]}.scored.tmp').replace(jobs_dir / f'{job["job_id"]}.scored.jsonl')
    ls = self.label_state(label)
    for u in job['units']:
      ls['done_units'][u] = job['job_id']
    p['collected'].append(dict(job_id=job['job_id'], sha256=sums[0]['sha256']))
    if p.get('part') is not None and not self.per_host_validated(p['accelerator']):
      self.state.setdefault('per_host', {})[p['accelerator']] = dict(status='validated', at=time.time(), session=p['session'], job=job['job_id'])
      log(f'per-host mode validated for {p["accelerator"]} by canary {p["session"]} ({job["job_id"]})')
    p['last_progress_at'] = time.time()
    p['job'] = None
    p['seq'] += 1
    self.state['node_failures'].setdefault(p['node_id'], dict(count=0, history=[]))['count'] = 0  # measured progress
    self.save()
    s = score.summarize(scored)[job['dataset']]
    san = sums[0]['sampling_sanity']
    log(f'{label} {job["job_id"]}: {s["correct"]}/{s["total"]} samples correct, truncated {s["truncated"]}, extraction failures '
        f'{s["extraction_failures"]}, sanity diff {san["diff"]:.4f}+-{san["diff_se"]:.4f}, {sums[0]["seconds"]:.0f}s on {p["accelerator"]} '
        f'(batch {p["decode_batch"]})')
    if inspection_unit(bc) in job['units']:
      self.inspect(label, bc, scored)
    done_rows = [r for r in self.label_rows(label) if r['dataset'] == job['dataset']]
    run_s = score.summarize(done_rows)[job['dataset']]
    self.wandb_log(label, {f'{job["dataset"]}/job_correct': s['correct'], f'{job["dataset"]}/job_total': s['total'],
                           f'{job["dataset"]}/sanity_diff': san['diff'], f'{job["dataset"]}/mean_entropy': san['mean_entropy'],
                           f'{job["dataset"]}/job_truncated': s['truncated'], f'{job["dataset"]}/job_seconds': sums[0]['seconds'],
                           f'{job["dataset"]}/questions_done': run_s['total'], f'{job["dataset"]}/correct_so_far': run_s['correct'],
                           f'{job["dataset"]}/truncated_so_far': run_s['truncated']})
    return True

  def score_rows(self, rows, dataset, p):
    golds = {r['index']: r for r in self.datasets[dataset]}
    mv = score.MathVerify() if dataset.startswith('math500') else None
    try:
      out = []
      for r in rows:
        g = golds[r['index']]
        out.append(score.score_row(dict(r, question=g['question'], budget=MANIFEST['decoding']['max_new_tokens'][dataset],
                                        accelerator=p['accelerator'], decode_batch=p['decode_batch']), g['gold'], mv))
      return out
    finally:
      if mv:
        mv.close()

  def inspect(self, label, bc, scored):
    ds = protocol.CLASS_DATASETS[bc][0]
    prompts = self.prompts['datasets'][ds]
    problems, notes = score.inspection_checks(scored, prompts, max_new(bc))
    rep = dict(label=label, budget_class=bc, dataset=ds, at=time.time(), manifest_sha256=MANIFEST_SHA, passed=not problems,
               problems=problems, notes=notes, summary=score.summarize(scored))
    atomic(RUN_DIR / 'results' / label / f'inspection-{ds}.json', rep)
    lines = [f'# Inspection: {label} {ds} (first {len(scored)} outputs)', '', f'manifest sha256 {MANIFEST_SHA}', '',
             f'Automatic checks: {"PASS" if not problems else "FAIL"}', *[f'- {x}' for x in problems + notes], '',
             '## Prompt 0', '', '```text', prompts[0]['prompt'], '```', '']
    for r in scored:
      d = r['diagnostics']
      lines += [f'## {r["index"]} · gold `{r["gold"]}`', '',
                f'- finish {r["finish_reason"]} (stop id {r["stop_token_id"]}), {r["generated_tokens"]} tokens, prompt {r["prompt_tokens"]} tokens',
                f'- numeric: {r["primary"]["correct"]} via {r["primary"]["method"]} → `{r["primary"]["predicted"]}`',
                f'- diagnostics: { {k: v for k, v in d.items() if v} }', '',
                '```text', r['text'][:1500] + ('\n[...]\n' + r['text'][-1200:] if len(r['text']) > 2700 else r['text'][1500:]), '```', '']
    (RUN_DIR / 'results' / label / f'inspection-{ds}.md').write_text('\n'.join(lines))
    ls = self.label_state(label)
    ls.setdefault('inspection', {})[bc] = dict(passed=not problems, at=time.time(), problems=problems)
    self.save()
    log(f'inspection {label}/{bc}: {"PASS" if not problems else "FAIL"} {problems[:3]}')

  # --------------------------------------------------------------------------------------------------- W&B
  def wandb_run(self, label):
    import wandb  # pylint: disable=import-outside-toplevel
    c = next(x for x in checkpoints() if x['label'] == label)
    ls = self.label_state(label)
    w = self.state['wandb'].get(label) or {}
    if w.get('manifest') != MANIFEST_SHA:
      w = self.state['wandb'][label] = dict(id=f'{MANIFEST["wandb"]["run_prefix"]}-{label}-{MANIFEST_SHA[:8]}', manifest=MANIFEST_SHA)
    run = wandb.init(entity=MANIFEST['wandb']['entity'], project=MANIFEST['wandb']['project'], id=w['id'], name=w['id'], resume='allow',
                     job_type='eval', dir=str(RUN_DIR), settings=wandb.Settings(init_timeout=120, silent=True), reinit='create_new')
    run.config.update(dict(manifest_sha256=MANIFEST_SHA, manifest_version=MANIFEST['version'], manifest=str(MANIFEST_PATH), label=label,
                           checkpoint=c, checkpoint_identity=ls.get('identity'), load_parameters_path=ls.get('load_parameters_path'),
                           protocol=MANIFEST['protocol_summary']), allow_val_change=True)
    w['url'] = run.url
    return run

  def wandb_log(self, label, metrics, summary=None):
    pend = self.state.setdefault('wandb_pending', [])
    pend.append(dict(label=label, metrics=metrics, summary=summary))
    keep = []
    for item in pend:
      try:
        run = self.wandb_run(item['label'])
        if item['metrics']:
          run.log(item['metrics'])
        if item['summary']:
          run.summary.update(item['summary'])
        run.finish()
      except Exception as e:  # pylint: disable=broad-except
        self.state['wandb_error'] = dict(at=time.time(), error=str(e)[-400:])
        keep.append(item)
    self.state['wandb_pending'] = keep[-200:]
    self.save()

  # --------------------------------------------------------------------------------------------- aggregation
  def label_rows(self, label):
    d = RUN_DIR / 'results' / label / 'jobs'
    rows = []
    for f in sorted(d.glob('*.scored.jsonl')) if d.exists() else []:
      rows += [json.loads(x) for x in f.read_text().splitlines()]
    return rows

  def finalize_labels(self):
    """Per prompt variant: once all its units are collected, write generations + summary, upload (create-once) and log."""
    for c in checkpoints():
      label = c['label']
      ls = self.label_state(label)
      if not ls.get('available'):
        continue
      fin = ls.setdefault('final', {})
      for bc in CLASSES:
        ds = protocol.CLASS_DATASETS[bc][0]
        if fin.get(ds) or any(u['unit'] not in ls['done_units'] for u in units(bc)):
          continue
        rows = [r for r in self.label_rows(label) if r['dataset'] == ds]
        keys = [(r['index'], r['sample']) for r in rows]
        assert len(keys) == len(set(keys)) == MANIFEST['datasets'][ds]['rows'] * SAMPLES, (label, ds)
        rows.sort(key=lambda r: (r['index'], r['sample']))
        assert {r.get('manifest_sha256') for r in rows} == {MANIFEST_SHA}, (label, ds)
        dest = RUN_DIR / 'results' / label / ds
        dest.mkdir(parents=True, exist_ok=True)
        gen = dest / 'generations.jsonl'
        gen.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
        accs = sorted({json.loads(m.read_text())['accelerator'] for m in (RUN_DIR / 'results' / label / 'jobs').glob(f'{ds}-p*.meta.json')})
        summ = dict(label=label, dataset=ds, checkpoint=c, identity=ls.get('identity'), load_parameters_path=ls.get('load_parameters_path'),
                    manifest=str(MANIFEST_PATH), manifest_sha256=MANIFEST_SHA, metric=MANIFEST['scoring']['metric'], shots=0,
                    max_new_tokens=MANIFEST['decoding']['max_new_tokens'][ds], prompt_variant=MANIFEST['datasets'][ds]['prompt_variant'],
                    accelerators=accs, result=score.summarize(rows)[ds], sampling=score.sampling_summary(rows), generations=str(gen),
                    arrays=[json.loads(m.read_text())['npz'] for m in sorted((RUN_DIR / 'results' / label / 'jobs').glob(f'{ds}-p*.meta.json'))],
                    generations_sha256=hashlib.sha256(gen.read_bytes()).hexdigest(),
                    reference_v6=MANIFEST['comparison'].get(label, {}).get(ds),
                    wandb_url=self.state['wandb'].get(label, {}).get('url'), completed_at=time.time())
        atomic(dest / 'summary.json', summ)
        uploads = {}
        for f, src in (('generations.jsonl', gen), ('summary.json', dest / 'summary.json'),
                       ('inspection.json', RUN_DIR / 'results' / label / f'inspection-{ds}.json')):
          if src.exists():
            uploads[f] = upload_once(src, f'{OUT_PREFIX}/{label}/{ds}/{f}')
        summ['bucket'] = {k: dict(uri=v[0], sha256=v[1]) for k, v in uploads.items()}
        atomic(dest / 'summary.json', summ)
        fin[ds] = dict(at=time.time(), summary=str(dest / 'summary.json'))
        self.save()
        res = summ['result']
        smp = summ['sampling']
        self.wandb_log(label, None, summary={f'{ds}/pass_at_1': smp['pass_at_1'], f'{ds}/pass_at_8': smp['pass_at_8'],
                                              f'{ds}/correct': res['correct'], f'{ds}/total': res['total'], f'{ds}/accuracy': res['accuracy'],
                                              f'{ds}/truncated': res['truncated'], f'{ds}/extraction_failures': res['extraction_failures'],
                                              f'{ds}/format_ok': res['format_ok'], f'{ds}/generations_sha256': summ['generations_sha256'],
                                              'manifest_sha256': MANIFEST_SHA})
        log(f'{label} {ds} complete: {res["correct"]}/{res["total"]} samples correct, pass@1 {smp["pass_at_1"]:.4f}, pass@8 '
            f'{smp["pass_at_8"]}/{smp["questions"]}, truncated {res["truncated"]}, extraction failures {res["extraction_failures"]}')

  def all_final(self):
    return all(all((self.label_state(c['label']).get('final') or {}).get(protocol.CLASS_DATASETS[bc][0]) for bc in CLASSES)
               for c in checkpoints())

  # ------------------------------------------------------------------------------------------- per placement
  def drive(self, p):
    """Advance one placement by one step; returns a short phase string for the status."""
    if p['phase'] == 'CLOSING':
      self.close_step(p)
      return 'CLOSING'
    if p.get('part') is None and self.per_host_on(p['accelerator']) and not p['collected'] and not p.get('job'):
      # A whole-slice placement made before per-host mode existed, with no collected work: release it, so the slice is
      # claimed again per host (nothing is lost; the eval keeps its pool priority).
      FUTURES.pop(p['session'], None)
      self.stop_units(p)
      self.close(p, 'converted to the per-host layout (no work collected yet)')
      return 'CLOSING'
    try:
      d = describe(p['tpu_name'], p['zone'])
    except Exception as e:  # pylint: disable=broad-except
      p['describe_error'] = str(e)[-300:]
      return p['phase']
    if d is None or str(d.get('id')) != p['node_id'] or d.get('state') != 'READY':
      self.fail(p, f'slice gone or replaced ({(d or {}).get("state", "NOT_FOUND")}, id {(d or {}).get("id")})', collect=d is not None)
      return 'LOST'
    if p['phase'] == 'STAGING':
      fut = FUTURES.get(p['session'])
      if fut is None:
        FUTURES[p['session']] = POOL.submit(self.stage, p)
        return 'STAGING'
      if not fut.done():
        return 'STAGING'
      FUTURES.pop(p['session'])
      try:
        p.update(fut.result())
      except Exception as e:  # pylint: disable=broad-except
        self.fail(p, f'staging failed: {e}', collect=False)
        return 'FAILED'
      p['phase'] = 'SETUP'
      self.observe(p, 'RUNNING', phase='SETTING_UP')
      return 'SETUP'
    if p['phase'] == 'SETUP':
      st = self.setup_status(p)
      if all(s.startswith('READY') for s in st):
        ls = self.label_state(p['label'])
        identity, why = self.committed(next(c for c in checkpoints() if c['label'] == p['label']))
        if not ls.get('available') or identity is None or identity['sha256'] != ls['identity']['sha256']:
          ls.update(available=False, checked_at=time.time(), waiting=why or 'checkpoint metadata changed since detection',
                    blocker=f'checkpoint changed or missing before start: {why or "metadata sha256 changed"}')
          self.close(p, 'checkpoint changed or missing before start')
          return 'CLOSING'
        try:
          self.start(p)
        except Exception as e:  # pylint: disable=broad-except
          self.fail(p, f'start failed: {e}')
          return 'FAILED'
        self.observe(p, 'RUNNING', phase='STARTING', units=p['units'])
        self.save()
        return 'RUNNING'
      if any(s.startswith('STOPPED') for s in st):
        self.fail(p, 'runtime setup stopped: ' + ' | '.join(s[-400:] for s in st if s.startswith('STOPPED')), collect=False)
        return 'FAILED'
      if time.time() - p['claimed_at'] > 3 * 3600:
        self.fail(p, 'runtime setup exceeded 3 hours', collect=False)
        return 'FAILED'
      return 'SETUP ' + ','.join(s[:28] for s in st)
    # RUNNING / DRAINING
    hosts = self.poll(p)
    now = time.time()
    if any('ssh_error' in h for h in hosts):
      p.setdefault('unreachable_since', now)
      if now - p['unreachable_since'] > UNREACHABLE:
        self.fail(p, 'hosts unreachable over SSH for 30 minutes while the slice is READY')
        return 'FAILED'
      return 'UNREACHABLE'
    p.pop('unreachable_since', None)
    prog = [h.get('progress') or {} for h in hosts]
    phases = [x.get('phase') for x in prog]
    p['host_phases'] = phases
    p['live_tokens'] = [x.get('live_tokens') for x in prog]
    p['hbm'] = {k: prog[0].get(k) for k in ('hbm_after_init', 'hbm_after_job') if prog[0].get(k)}
    if p.get('job'):
      try:
        self.collect(p, hosts)
      except Exception as e:  # pylint: disable=broad-except
        self.fail(p, f'collection failed: {e}')
        return 'FAILED'
    if p.get('job') and now - p.get('job_assigned_at', 0) > 120 and any(
        x.get('phase') == 'WAITING_FOR_JOB' and x.get('next_seq') == p['seq'] for x in prog):
      put(p, f'{p["run"]}/jobs/{p["seq"]:04d}.json', json.dumps(p['job']))  # a host missed the job file; same content again
      p['job_assigned_at'] = now
    exited = [not h.get('active') for h in hosts]
    if any(exited):
      if p['phase'] == 'DRAINING' and all(x == 'DRAINED' for x in phases):
        receipt = RUN_DIR / 'placements' / f'{p["session"]}.json'
        atomic(receipt, dict(session=p['session'], tpu=p['tpu_name'], node_id=p['node_id'], accelerator=p['accelerator'], label=p['label'],
                             budget_class=p['budget_class'], collected=p['collected'], manifest_sha256=MANIFEST_SHA))
        if p['collected']:
          uri, digest = upload_once(receipt, f'{OUT_PREFIX}/placements/{p["session"]}.json')
          self.close(p, 'drained: no assignable work left for this prompt variant', uri=uri, checksum=digest)
        else:
          self.close(p, 'drained without collected jobs')
        return 'DRAINED'
      tracked = [(h.get('tracked') or {}) for h in hosts]
      self.fail(p, 'runner exited: ' + '; '.join(f'w{w} {t.get("state")} exit {t.get("exit_code")} phase {prog[w].get("phase")}'
                                                 for w, t in enumerate(tracked)))
      return 'FAILED'
    beats = [x.get('heartbeat_at') or x.get('updated_at') or 0 for x in prog]
    if beats and now - min(beats) > STALE_HEARTBEAT and now - p['started_at'] > STALE_HEARTBEAT:
      self.fail(p, f'heartbeat stale for {int(now - min(beats))} s')
      return 'FAILED'
    if any(x in ('STARTING', 'VERIFYING', 'LOADING_CHECKPOINT', None) for x in phases) and now - p['started_at'] > LOAD_DEADLINE:
      self.fail(p, f'not ready {int(now - p["started_at"])} s after start (phases {phases})')
      return 'FAILED'
    if p.get('job') and all(x == 'GENERATING' for x in phases):
      tokens = sum(t or 0 for t in p['live_tokens'][:1])
      if tokens != p.get('token_mark'):
        p.update(token_mark=tokens, token_mark_at=now)
      elif now - p.get('token_mark_at', now) > STALE_TOKENS:
        self.fail(p, f'no new tokens for {int(now - p["token_mark_at"])} s on job {p["job"]["job_id"]}')
        return 'FAILED'
    ready = all(x.get('phase') == 'WAITING_FOR_JOB' and x.get('next_seq') == p['seq'] for x in prog)
    if ready and not p.get('job') and p['phase'] == 'RUNNING':
      job = self.next_job(p)
      if job is None and self.lifecycle == 'ACTIVE':
        job = self.switch_stream(p)
      if job:
        job.update(seq=p['seq'], session=p['session'])
        p['job'] = job
        self.save()
        put(p, f'{p["run"]}/jobs/{p["seq"]:04d}.json', json.dumps(job))
        p['job_assigned_at'] = now
        p.pop('gate_hold_since', None)
        log(f'{p["session"]} ({p["accelerator"]}) <- {p["label"]} {job["job_id"]} seq {p["seq"]}')
      elif self.waiting_on_inspection(p) and now - p.setdefault('gate_hold_since', now) < 1500:
        pass  # this variant's inspection job is out on another placement: keep the model loaded briefly
      else:
        put(p, f'{p["run"]}/jobs/{p["seq"]:04d}.json', json.dumps(dict(seq=p['seq'], session=p['session'], drain=True)))
        p['phase'] = 'DRAINING'
        log(f'{p["session"]} draining: nothing left for {p["label"]}/{p["budget_class"]}')
    self.observe(p, 'RUNNING', phase=f'{p["phase"]}:{phases[0]}', job=(p.get('job') or {}).get('job_id'), collected=len(p['collected']),
                 live_tokens=p['live_tokens'][0], last_progress_at=p.get('last_progress_at'))
    return p['phase'] + ':' + str(phases[0])

  def switch_stream(self, p):
    """A loaded placement whose variant has no assignable work takes the other variant (same checkpoint, same budget and
    engine: max_target_length is identical), so a slice never reloads the model to change prompts."""
    for label, bc in self.wanted():
      if label != p['label'] or bc == p['budget_class'] or max_new(bc) != max_new(p['budget_class']):
        continue
      if any(x is not p and x['accelerator'] == p['accelerator'] and x['label'] == label and x['budget_class'] == bc
             for x in self.live_placements()):
        continue
      part = p.get('part') is not None
      listed = PER_HOST[p['accelerator']]['pdbs'] if part else pdbs_list(p['accelerator'], bc)
      key = f'{p["accelerator"]}{":host" if part else ""}/{bc}@{p["pdbs"]}'
      if p['pdbs'] not in listed or key in self.state['disabled_layouts']:
        continue  # this engine's batch is not a (working) batch of the other stream
      old = p['budget_class']
      p['budget_class'] = bc
      job = self.next_job(p)
      if job:
        log(f'{p["session"]} switches {label}/{old} -> {bc} (same engine)')
        return job
      p['budget_class'] = old
    return None

  def waiting_on_inspection(self, p):
    """Keep a loaded placement while some stream it could switch to is gated on an inspection job running elsewhere (its
    work opens once that passes), instead of draining and reloading the model later."""
    held = self.held_units()
    return any(not self.inspection_open(p['label'], bc) and inspection_unit(bc) in held for bc in CLASSES)

  # ---------------------------------------------------------------------------------------------------- tick
  def tick(self):
    self.lifecycle = jobman('lifecycles', experiments=[EXPERIMENT_ID]).get(EXPERIMENT_ID)
    self.refresh_checkpoints()
    if self.lifecycle == 'PAUSED':
      for p in self.live_placements():
        self.pause_stop(p)
    for c in checkpoints():  # open the checkpoint's W&B run once, so its URL is verified before generation
      if self.label_state(c['label']).get('available') and not self.state['wandb'].get(c['label'], {}).get('url'):
        self.wandb_log(c['label'], None, summary=dict(manifest_sha256=MANIFEST_SHA, status='checkpoint available; generation pending'))
    phases = {}
    for p in list(self.state['placements'].values()):
      if p['phase'] == 'CLOSED':
        continue
      try:
        phases[p['session']] = self.drive(p)
      except Exception as e:  # pylint: disable=broad-except
        p['drive_error'] = dict(at=time.time(), error=str(e)[-600:], tb=traceback.format_exc()[-1500:])
        phases[p['session']] = 'ERROR ' + str(e)[-120:]
      self.save()
    self.finalize_labels()
    try:
      self.spawn_parts()
    except Exception as e:  # pylint: disable=broad-except
      self.state['spawn_error'] = dict(at=time.time(), error=str(e)[-400:], tb=traceback.format_exc()[-1200:])
    wanted = self.wanted()
    verdicts = {}
    lifecycle = self.lifecycle
    if lifecycle == 'ACTIVE' and (wanted or self.pool_placement()):
      verdicts = self.capacity(wanted)
    elif pool_member():
      with pool_lock():
        write_intent(waiting=False, skip=sorted(self.state['pool_skip']))
      self.pool_note = f'not waiting (lifecycle {lifecycle}, wanted {len(wanted)})'
    if self.all_final() and not self.active_placements() and lifecycle == 'ACTIVE':
      jobman('lifecycle', experiment=EXPERIMENT_ID, state='COMPLETED',
             note=f'Both RL-Zero s233 checkpoints sampled (4 keys x 200 x 8) under manifest v{MANIFEST["version"]} {MANIFEST_SHA[:12]}; results {RUN_DIR / "results"}')
    self.write_status(phases, wanted, verdicts, lifecycle)
    self.save()

  def write_status(self, phases, wanted, verdicts, lifecycle):
    labels = {}
    progress = dict(completed=0, total=0, unit='scored samples (2 checkpoints x 4 keys x 200 questions x 8 seeds)', by_dataset={})
    for c in checkpoints():
      ls = self.label_state(c['label'])
      rows = self.label_rows(c['label']) if ls.get('done_units') else []
      for ds in protocol.DATASETS:
        done = [r for r in rows if r['dataset'] == ds]
        n = MANIFEST['datasets'][ds]['rows'] * SAMPLES
        progress['by_dataset'][f'{c["label"]}/{ds}'] = dict(completed=len(done), total=n, correct=sum(r['primary']['correct'] for r in done),
                                          truncated=sum(r['diagnostics']['truncated'] for r in done))
        progress['completed'] += len(done)
        progress['total'] += n
      labels[c['label']] = dict(available=ls.get('available'), waiting=ls.get('waiting'), blocker=ls.get('blocker'),
                                inspection=ls.get('inspection'), done_units=len(ls['done_units']),
                                total_units=sum(len(units(bc)) for bc in CLASSES),
                                counts=score.summarize(rows) if rows else None, final=ls.get('final'),
                                reference_v6=MANIFEST['comparison'].get(c['label']),
                                wandb_url=self.state['wandb'].get(c['label'], {}).get('url'))
    active = [dict(session=p['session'], part=p.get('part'), slice=p.get('slice'), tpu=p['tpu_name'], accelerator=p['accelerator'], node_id=p['node_id'], label=p['label'],
                   budget_class=p['budget_class'], pool=p.get('pool'), phase=phases.get(p['session'], p['phase']),
                   job=(p.get('job') or {}).get('job_id'), collected=len(p['collected']), live_tokens=p.get('live_tokens'),
                   decode_batch=p['decode_batch'], hbm=p.get('hbm'))
              for p in self.active_placements()]
    if lifecycle == 'PAUSED':
      phase = 'PAUSED' if not active else 'PAUSING'
    elif active:
      phase = 'RUNNING'
    elif wanted:
      phase = 'WAITING_FOR_CAPACITY'
    elif any(not v.get('passed') for c in checkpoints() for v in (self.label_state(c['label']).get('inspection') or {}).values()):
      phase = 'BLOCKED_INSPECTION_FAILED'
    elif self.all_final():
      phase = 'COMPLETED'
    else:
      phase = 'WAITING_FOR_CHECKPOINTS'
    self.status = dict(controller=dict(code_sha=CODE_SHA, pid=os.getpid(), started_at=self.started_at), at=time.time(),
                       experiment=EXPERIMENT_ID, lifecycle=lifecycle, manifest=str(MANIFEST_PATH), manifest_sha256=MANIFEST_SHA,
                       bundle_key=self.bundle['key'], phase=phase, progress=progress, wanted=[f'{a}/{b}' for a, b in wanted], placements=active,
                       pool=dict(member=pool_member(), note=self.pool_note, skip=self.state['pool_skip']),
                       capacity=verdicts, labels=labels, disabled_layouts=self.state['disabled_layouts'], per_host=self.state.get('per_host'),
                       failures_without_progress={k: v['count'] for k, v in self.state['node_failures'].items() if v['count']},
                       wandb_error=self.state.get('wandb_error'), wandb_pending=len(self.state.get('wandb_pending', [])))
    atomic(RUN_DIR / 'supervisor-status.json', self.status)

  def run(self):
    self.started_at = time.time()
    log(f'supervisor start code {CODE_SHA} manifest {MANIFEST_SHA[:12]} bundle {self.bundle["key"]}')
    while True:
      t0 = time.time()
      try:
        self.tick()
      except Exception as e:  # pylint: disable=broad-except
        atomic(RUN_DIR / 'supervisor-error.json', dict(at=time.time(), error=str(e), traceback=traceback.format_exc()))
        log(f'tick error: {e}')
      if self.args.once:
        return
      time.sleep(max(5, TICK - (time.time() - t0)))


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--once', action='store_true', help='one tick, then exit')
  args = parser.parse_args()
  RUN_DIR.mkdir(parents=True, exist_ok=True)
  lock = (RUN_DIR / 'supervisor.lock').open('a')
  fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  Supervisor(args).run()


if __name__ == '__main__':
  main()
