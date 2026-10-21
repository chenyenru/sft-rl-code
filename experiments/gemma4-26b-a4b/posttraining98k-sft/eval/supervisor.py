"""Controller supervisor of the PostTraining9.8k SFT eval (user unit gemma4-pt98k-eval-supervisor.service).

Protocol: eval/manifest-v5.json (the v1 protocol plus evaluator code, file hashes and engine settings, as v2; v3 moved
the SFT update-103/309 checkpoints to the regenerated run; v4 sized decode batches to the validated KV loads; v5 adds
the guarded v6e-32 layout with the KV cache sharded on batch, see layout_change_v5; v6 adds the disclosed post-hoc
turn-cut sensitivity score, see sensitivity_analysis; v7 fixes the MaxText init memory that failed the v6e-32 probe and
re-arms its guard, see layout_change_v7; v8 adds the same-hardware control for the v6e-32 probe, see
layout_probe.control). The
supervisor refuses to start when an evaluator file, input, submodule commit or the rendered prompts differ from it.
Rows written under a compatible earlier manifest (compatible_manifests: identical protocol and evaluator) stay valid.

Work: checkpoints in manifest order (base step 0, then SFT updates 103, 309, 618 once each is committed in the
bucket: _CHECKPOINT_METADATA with a non-null commit_timestamp_nsecs and the model_params item present) x budget classes (heldout: heldout445 at 8192 new tokens; aime: aime2024 + aime2025 at 16384). Questions
are cut into units (16 held-out, 8 AIME); a job is one or more adjacent units sized to the slice's decode batch.
For every checkpoint the first job is held-out questions 0-15 alone; nothing else of that checkpoint runs until
those outputs pass the inspection checks and, for base step 0, a reviewer writes
results/base-step0/inspection-approved.json.

Capacity (each 60 s tick): us-east5 rebecca slots of v6e-8, v6e-16 (held-out only), v5p-16, v5p-32 or v5p-64 that
are READY and healthy, have no board or central reservation for another experiment, no active Jobman claim, idle
chips on every host, and are not v5p-32/v5p-64 while the SFT run waits for exactly that capacity. v6e-32 (manifest
v4) shards the KV cache on batch and is guarded: its first placement re-runs base step 0's held-out 0-15 as a probe
against the outputs of a validated layout; until the probe passes its jobs do not count, and a failure before it
produces outputs (or a failed probe) disables the layout. At most one placement per accelerator type for each
checkpoint and budget class (the logical job stream), so several slices of one type can serve different streams. Work is claimed in
Jobman before staging; a placement with no assignable work drains and closes its claim, so idle capacity returns.

Per placement: stage the bundle (git archive of this commit and its MaxText/tunix submodules, tokenizer, prompts),
build the runtime (eval/runtime/host_setup.sh), start runner.py on every host under worker/tracked_entry.py, then
lease jobs by writing <run>/jobs/<seq>.json to every host and collect <run>/out/<seq>.jsonl from host 0 after all
hosts report the same sha256. Collected jobs are scored on the controller (score.py) under the pre-registered rules and,
as a disclosed sensitivity analysis, with each completion cut before its first <|turn> (score.turn_cut); both go to the
summaries, W&B and the McNemar comparison. Jobs are kept under results/<label>/jobs/. Failed, stale or lost placements are stopped, their claim closed and their open job
returned to the queue; failures without progress are counted per TPU instance and never stop the eval unless
JOBMAN_RETRY_LIMIT is set. A RESOURCE_EXHAUSTED failure disables that accelerator/budget layout (not retried
unchanged).

Status: <run-dir>/supervisor-status.json (atomic).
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
EXPERIMENT_REL = 'experiments/gemma4-26b-a4b/posttraining98k-sft'
MANIFEST_PATH = HERE / 'manifest-v8.json'
MANIFEST_BYTES = MANIFEST_PATH.read_bytes()
MANIFEST = json.loads(MANIFEST_BYTES)
MANIFEST_SHA = hashlib.sha256(MANIFEST_BYTES).hexdigest()
EXPERIMENT_ID = MANIFEST['jobman_experiment']
SFT_EXPERIMENT = MANIFEST['experiment']
RUN_DIR = Path('/home/rebecca/gemma4-posttraining98k-sft-20261020/eval')
HOST_BASE = '/home/rebecca/gemma4-pt98k-eval'
RUNTIME = HOST_BASE + '/runtime'
PROJECT = 'vision-mix'
REGION = 'us-east5'
BUCKET = 'rebecca_east5'
OUT_PREFIX = f'gs://{BUCKET}/gemma4-posttraining98k-sft/eval/{MANIFEST_SHA[:12]}'
SSH_KEY = '/home/rebecca/.ssh/google_compute_engine'
JOBMAN_PY = '/home/rebecca/.venvs/jobman-v4/bin/python'
BOARD = 'http://127.0.0.1:8787/api/snapshot'
UNIT = 'g4pt98k-eval'
TICK = 60
ENGINE = MANIFEST['engine']
LAYOUTS = ENGINE['layouts']                     # accelerator -> hosts, local devices, ep/tp/fsdp, pdbs per budget class
PREFERENCE = ENGINE['accelerator_preference']   # larger slices first
SFT_ACCELERATORS = set(ENGINE['sft_priority_accelerators'])
UNIT_SIZE = {'heldout': 16, 'aime': 8}
COMPATIBLE = {MANIFEST_SHA, *MANIFEST.get('compatible_manifests', [])}
PROBE = MANIFEST['engine']['layout_probe']
CONTROL = PROBE.get('control')  # same-hardware control for a guarded layout whose cross-hardware probe failed
CODE_SHA = hashlib.sha256(b''.join((HERE / n).read_bytes() for n in ('supervisor.py', 'jobman_ops.py', 'protocol.py', 'score.py'))
                          + MANIFEST_BYTES).hexdigest()[:16]
STALE_HEARTBEAT = 15 * 60
STALE_TOKENS = 30 * 60
LOAD_DEADLINE = 75 * 60
GATE_HOLD = 2 * 3600
UNREACHABLE = 30 * 60
POOL = concurrent.futures.ThreadPoolExecutor(max_workers=6)
FUTURES = {}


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
         f'--worker={worker}', f'--ssh-key-file={SSH_KEY}', '--quiet', f'--command={command}']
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
  """The working tree, inputs and prompts are exactly what manifest v2 pins. Returns the prompts document and bytes."""
  ev = MANIFEST['evaluator']
  for rel, want in ev['files'].items():
    got = hashlib.sha256((REPO / rel).read_bytes()).hexdigest()
    assert got == want, f'{rel} differs from manifest v2 ({got[:12]} != {want[:12]}): a new manifest version is needed'
  assert git('rev-parse', 'HEAD', cwd=REPO / 'third_party/maxtext') == ev['maxtext_commit'], 'maxtext submodule commit'
  assert git('rev-parse', 'HEAD', cwd=REPO / 'third_party/tunix') == ev['tunix_commit'], 'tunix submodule commit'
  for rel, want in ev['maxtext_file_sha256'].items():
    assert hashlib.sha256((REPO / 'third_party/maxtext/src/maxtext' / rel).read_bytes()).hexdigest() == want, rel
  for path, want in MANIFEST['inputs_sha256'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == want, path
  doc, body = protocol.build_prompts()
  assert hashlib.sha256(body).hexdigest() == MANIFEST['prompts']['sha256'], 'rendered prompts differ from manifest v2'
  return doc, body


def bundle(prompts_body):
  """The staged tree: this commit and its submodules (git archive), the tokenizer and the prompts. Cached by key."""
  if git('status', '--porcelain', '--ignore-submodules=none'):
    raise SystemExit('Commit the eval worktree first: the bundle is built from HEAD.')
  heads = [git('rev-parse', 'HEAD')] + [git('rev-parse', 'HEAD', cwd=REPO / m) for m in ('third_party/maxtext', 'third_party/tunix')]
  # Keyed by what the hosts use -- submodule commits, the manifest's pinned evaluator files and the prompts -- not the repo
  # commit or the manifest as a whole (verify_manifest checked the clean tree): operational commits and layout-only
  # manifest versions reuse the staged bundle and the built runtime.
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


def units(budget_class):
  out = []
  for ds in protocol.CLASS_DATASETS[budget_class]:
    n = MANIFEST['datasets'][ds]['rows']
    size = UNIT_SIZE[budget_class]
    out += [dict(dataset=ds, start=s, indexes=list(range(s, min(s + size, n))), unit=f'{ds}-{s:03d}') for s in range(0, n, size)]
  return out


INSPECTION_UNIT = 'heldout445-000'


def probe_report(probe_rows, ref_rows, spec, prompts, budget):
  """Pass when the probe ran the automatic inspection checks clean, its first spec['prefix_tokens'] generated tokens equal
  the reference's for at least spec['min_prefix_equal'] questions, and its primary-correct count is within
  spec['max_correct_delta'] of the reference."""
  problems, notes = score.inspection_checks(probe_rows, prompts, budget)
  ref = {r['index']: r for r in ref_rows}
  rows = []
  for r in sorted(probe_rows, key=lambda x: x['index']):
    q = ref[r['index']]
    n = spec['prefix_tokens']
    rows.append(dict(index=r['index'], prefix_equal=r['completion_token_ids'][:n] == q['completion_token_ids'][:n],
                     identical=r['completion_token_ids'] == q['completion_token_ids'], ref_tokens=q['generated_tokens'],
                     probe_tokens=r['generated_tokens'], ref_correct=q['primary']['correct'], probe_correct=r['primary']['correct']))
  metrics = dict(questions=len(rows), prefix_equal=sum(x['prefix_equal'] for x in rows), identical=sum(x['identical'] for x in rows),
                 ref_correct=sum(x['ref_correct'] for x in rows), probe_correct=sum(x['probe_correct'] for x in rows),
                 probe_truncated=sum(r['finish_reason'] == 'length' for r in probe_rows))
  if metrics['prefix_equal'] < spec['min_prefix_equal']:
    problems.append(f'first {spec["prefix_tokens"]} tokens match the reference for {metrics["prefix_equal"]}/{len(rows)} questions '
                    f'(need {spec["min_prefix_equal"]})')
  if abs(metrics['probe_correct'] - metrics['ref_correct']) > spec['max_correct_delta']:
    problems.append(f'primary correct {metrics["probe_correct"]} vs reference {metrics["ref_correct"]}')
  return dict(passed=not problems, problems=problems, notes=notes, metrics=metrics, rows=rows)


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
    self.prompts, self.prompts_body = verify_manifest()
    self.datasets = protocol.load_datasets()
    self.bundle = bundle(self.prompts_body)
    self.status = {}
    self.board_cache = (0, None)
    self.lifecycle = None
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
    return self.state['labels'].setdefault(label, dict(done_units={}, available=False))

  def committed(self, c):
    """(identity, None) when the checkpoint is committed per the manifest rule, else (None, reason). Direct reads only."""
    if c['optimizer_step'] == 0:
      raw = gcs_cat(c['metadata_object'])
      return dict(metadata_object=c['metadata_object'], sha256=hashlib.sha256(raw).hexdigest()), None
    meta_uri = c['checkpoint_metadata']
    if not gcs_exists(meta_uri):
      return None, f'{meta_uri} not written yet'
    raw = gcs_cat(meta_uri)
    meta = json.loads(raw)
    if meta.get('commit_timestamp_nsecs') is None:
      return None, 'save in progress: commit_timestamp_nsecs is null'
    digest = hashlib.sha256(raw).hexdigest()
    if c.get('expected_metadata_sha256') and digest != c['expected_metadata_sha256']:
      return None, f'BLOCKER: _CHECKPOINT_METADATA sha256 {digest[:12]} differs from the manifest'
    if not gcs_exists(c['uri'] + '/' + c['item'] + '/_METADATA'):
      return None, f'BLOCKER: committed, but {c["uri"]}/{c["item"]}/_METADATA is missing: the model-params item name differs'
    return dict(checkpoint_metadata=meta_uri, sha256=digest, item=c['item'], commit_timestamp_nsecs=meta['commit_timestamp_nsecs']), None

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

  def inspection_open(self, label):
    ls = self.label_state(label)
    insp = ls.get('inspection') or {}
    if not insp.get('passed'):
      return False
    if label in MANIFEST['inspection']['manual_approval_labels']:
      approved = RUN_DIR / 'results' / label / 'inspection-approved.json'
      if not approved.exists():
        return False
      insp.setdefault('approved', json.loads(approved.read_text()))
    return True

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
    manual = MANIFEST['inspection']['manual_approval_labels']
    if label not in manual and not all(self.inspection_open(m) for m in manual):
      return []  # base step 0 first: no SFT work until its reviewed inspection has validated the pipeline
    held = self.held_units()
    todo = [u for u in units(budget_class) if u['unit'] not in ls['done_units'] and u['unit'] not in held]
    if not self.inspection_open(label):
      # Only the inspection unit may run until its outputs pass the checks (and, for base step 0, are approved).
      return [u for u in todo if u['unit'] == INSPECTION_UNIT and budget_class == 'heldout']
    return todo

  def next_job(self, p):
    if self.lifecycle != 'ACTIVE':
      return None  # paused or closed in Jobman: finish the open job, then drain
    if p.get('probe') and not p.get('probe_done'):
      return dict(job_id=f'probe-{p["accelerator"]}-heldout445-000-{len(PROBE["indexes"]) - 1:03d}', dataset='heldout445',
                  indexes=list(PROBE['indexes']), units=[], lease=uuid.uuid4().hex[:12], probe=True)
    if p.get('control') and not p.get('probe_done'):
      return dict(job_id=f'control-{p["accelerator"]}-heldout445-000-{len(PROBE["indexes"]) - 1:03d}', dataset='heldout445',
                  indexes=list(PROBE['indexes']), units=[], lease=uuid.uuid4().hex[:12], control=True)
    if p.get('probe') or p.get('control'):
      return None  # a probe slice drains after its probe; the slot is then claimed again in queue order (another stream may lead)
    if self.layout_status(p['accelerator']) != 'validated':
      return None
    todo = self.pending_units(p['label'], p['budget_class'])
    if not todo:
      return None
    first = todo[0]
    if first['unit'] == INSPECTION_UNIT:
      group = [first]
    else:
      want = max(1, (2 * p['decode_batch']) // UNIT_SIZE[p['budget_class']])
      group = [first]
      for u in todo[1:]:
        if len(group) >= want or u['dataset'] != first['dataset'] or u['start'] != group[-1]['start'] + UNIT_SIZE[p['budget_class']]:
          break
        group.append(u)
    idx = [i for u in group for i in u['indexes']]
    return dict(job_id=f'{first["dataset"]}-{idx[0]:03d}-{idx[-1]:03d}', dataset=first['dataset'], indexes=idx,
                units=[u['unit'] for u in group], lease=uuid.uuid4().hex[:12])

  def queue_order(self):
    """Optional <run-dir>/queue-order.json {"order": [[label, class], ...], ...}: listed streams come first, in that order; the
    rest keep manifest order. Ordering only: which questions run, and how, is unchanged."""
    f = RUN_DIR / 'queue-order.json'
    try:
      return [tuple(x) for x in json.loads(f.read_text())['order']] if f.exists() else []
    except (ValueError, KeyError, TypeError) as e:
      self.state['queue_order_error'] = str(e)[:200]
      return []

  def wanted(self):
    """(label, class) pairs with assignable units beyond what active placements without a job will take, in queue order."""
    order = self.queue_order()
    return sorted(self._wanted(), key=lambda pair: order.index(pair) if pair in order else len(order))

  def _wanted(self):
    out = []
    for c in checkpoints():
      for bc in ('heldout', 'aime'):
        n = len(self.pending_units(c['label'], bc))
        idle = sum(1 for p in self.live_placements() if p['label'] == c['label'] and p['budget_class'] == bc and not p.get('job'))
        if n - idle > 0:
          out.append((c['label'], bc))
    return out

  # ------------------------------------------------------------------------------------------- guarded layouts
  def layout_signature(self, acc):
    """A guarded layout's identity: its manifest entry and the MaxText commit it runs. A changed signature is a new layout."""
    return hashlib.sha256((json.dumps(LAYOUTS[acc], sort_keys=True) + MANIFEST['evaluator']['maxtext_commit']).encode()).hexdigest()[:12]

  def layout_status(self, acc):
    """validated | unvalidated | disabled. Unguarded layouts are validated by earlier evals; a guarded layout's verdict holds
    only for the signature it was reached with."""
    if not LAYOUTS[acc].get('guarded'):
      return 'validated'
    entry = self.state.setdefault('layouts', {}).get(acc) or {}
    return entry.get('status', 'unvalidated') if entry.get('signature') == self.layout_signature(acc) else 'unvalidated'

  def layout_disabled(self, acc, bc):
    """An OOM disable names the per_device_batch_size that failed (a smaller batch later is a new layout); a guarded layout's
    disable holds only for its signature."""
    d = self.state['disabled_layouts'].get(f'{acc}/{bc}')
    if not d:
      return False
    if LAYOUTS[acc].get('guarded'):
      return d.get('signature') == self.layout_signature(acc)
    return d.get('pdbs') in (None, LAYOUTS[acc]['pdbs'].get(bc))

  def disable_layout(self, acc, reason, **extra):
    sig = self.layout_signature(acc)
    self.state.setdefault('layouts', {})[acc] = dict(status='disabled', at=time.time(), reason=reason, signature=sig, **extra)
    for bc in LAYOUTS[acc]['pdbs']:
      self.state['disabled_layouts'][f'{acc}/{bc}'] = dict(at=time.time(), reason=reason[:500], signature=sig)
    log(f'layout {acc} disabled: {reason[:300]}')

  def probe_reference(self):
    """The probe label's collected held-out rows (probe indexes) from a validated layout, or None."""
    d = RUN_DIR / 'results' / PROBE['label'] / 'jobs'
    for meta in sorted(d.glob('*.meta.json')) if d.exists() else []:
      m = json.loads(meta.read_text())
      if m['job']['dataset'] == 'heldout445' and set(PROBE['indexes']) <= set(m['job']['indexes']) and self.layout_status(m['accelerator']) == 'validated':
        rows = [json.loads(x) for x in (d / f'{m["job"]["job_id"]}.scored.jsonl').read_text().splitlines()]
        return [r for r in rows if r['index'] in PROBE['indexes']], m
    return None

  def control_pending(self, acc):
    """A same-hardware control is due: the manifest defines one for this accelerator, the layout (this signature) failed its
    cross-hardware probe, the control has not run for this signature, and its reference probe outputs exist."""
    if not CONTROL or CONTROL['accelerator'] != acc or not (RUN_DIR / CONTROL['reference_probe']).exists():
      return False
    done = self.state.setdefault('controls', {}).get(acc) or {}
    return done.get('for_signature') != self.layout_signature(acc) and self.inspection_open(PROBE['label'])

  def choose(self, acc, wanted):
    """((label, budget_class, probe), None) for a new placement on this accelerator, or (None, reason)."""
    live = [x for x in self.live_placements() if x['accelerator'] == acc]
    status = self.layout_status(acc)
    if status == 'disabled':
      if self.control_pending(acc):
        if live:
          return None, f'{acc} same-hardware control already placed'
        return (PROBE['label'], 'heldout', 'control'), None
      return None, f'{acc} layout disabled: {self.state["layouts"][acc].get("reason", "")[:160]}'
    if status == 'unvalidated':
      if live:
        return None, f'{acc} layout probe already placed'
      if not self.inspection_open(PROBE['label']) or self.probe_reference() is None:
        return None, (f'{acc} layout unvalidated: its probe needs the reviewed {PROBE["label"]} held-out 0-15 outputs from a '
                      'validated layout')
      return (PROBE['label'], 'heldout', True), None
    taken = {(x['label'], x['budget_class']) for x in live}
    choice = next(((label, bc) for label, bc in wanted if bc in LAYOUTS[acc]['pdbs'] and not self.layout_disabled(acc, bc)
                   and (label, bc) not in taken), None)
    if choice is None:
      return None, f'no assignable work for this accelerator{" beyond its live placements" if live else ""}'
    return (*choice, False), None

  # ------------------------------------------------------------------------------------------------- capacity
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

  def capacity(self, wanted):
    """Claim at most one new slot per tick for the first wanted (label, class) it can serve. Returns verdicts."""
    verdicts = {}
    claims = {r['resource_id']: r['experiment_id'] for r in jobman('active_claims')}
    lifecycles = jobman('lifecycles', experiments=[SFT_EXPERIMENT, EXPERIMENT_ID])
    sft_waiting = lifecycles.get(SFT_EXPERIMENT) == 'ACTIVE' and SFT_EXPERIMENT not in claims.values()
    central = jobman('central_reservations')
    rows = [r for r in self.board() if r.get('region') == REGION and r.get('accelerator') in LAYOUTS and 'rebecca' in (r.get('tpu_name') or '')]
    rows.sort(key=lambda r: (PREFERENCE.index(r['accelerator']), r['resource_id']))
    for r in rows:
      rid, acc = r['resource_id'], r['accelerator']
      owner = (r.get('reservation') or {}).get('experiment_id')
      if owner and owner != EXPERIMENT_ID:
        verdicts[rid] = f'reserved for {owner} ({(r.get("reservation") or {}).get("kind")})'
        continue
      if r.get('cloud_state') != 'READY':
        verdicts[rid] = f'cloud {r.get("cloud_state")}'
        continue
      if rid in claims:
        verdicts[rid] = f'claimed by {claims[rid]}'
        continue
      if acc in SFT_ACCELERATORS and sft_waiting:
        verdicts[rid] = f'{acc} left for the SFT run, which is waiting for capacity'
        continue
      choice, why = self.choose(acc, wanted)
      if choice is None:
        verdicts[rid] = why
        continue
      try:
        ident = jobman('identity', resource_id=rid)
        if not ident or not ident.get('zone', '').startswith(REGION + '-') or ident.get('accelerator') != acc:
          verdicts[rid] = f'identity {ident}'
          continue
        if central.get(ident['tpu_name']) and central[ident['tpu_name']] != EXPERIMENT_ID:
          verdicts[rid] = f'central reservation for {central[ident["tpu_name"]]}'
          continue
        d = describe(ident['tpu_name'], ident['zone'])
        hosts = LAYOUTS[acc]['hosts']
        if not d or d.get('state') != 'READY' or d.get('health') not in (None, 'HEALTHY') or len(d.get('networkEndpoints', [])) != hosts:
          verdicts[rid] = f'{(d or {}).get("state")} {(d or {}).get("health")} hosts={len((d or {}).get("networkEndpoints", []))}'
          continue
        node_id = str(d['id'])
        limit = os.environ.get('JOBMAN_RETRY_LIMIT')
        if limit and self.state['node_failures'].get(node_id, {}).get('count', 0) >= int(limit):
          verdicts[rid] = f'JOBMAN_RETRY_LIMIT reached on instance {node_id}'
          continue
        probe = dict(tpu_name=ident['tpu_name'], zone=ident['zone'], hosts=hosts)
        idle = devices_idle(probe)
        if idle != ['IDLE'] * hosts:
          verdicts[rid] = f'chips not idle: {idle}'
          continue
      except Exception as e:  # pylint: disable=broad-except
        verdicts[rid] = f'probe failed: {str(e)[-200:]}'
        continue
      self.claim(rid, ident, node_id, acc, *choice)
      verdicts[rid] = f'CLAIMED for {choice[0]}/{choice[1]}' + {True: ' (layout probe)', 'control': ' (same-hardware control)'}.get(choice[2], '')
      break
    return verdicts

  def claim(self, rid, ident, node_id, acc, label, budget_class, probe=False):
    session = uuid.uuid4().hex[:12]
    c = jobman('claim', experiment=EXPERIMENT_ID, shard=f'placement-{session}', resource_id=rid, tpu_name=ident['tpu_name'])
    control = probe == 'control'
    lay = CONTROL['layout'] if control else LAYOUTS[acc]
    devices = lay['hosts'] * lay['local_devices']
    pdbs = lay['pdbs'][budget_class]
    batch = int(pdbs * devices)
    assert batch == pdbs * devices and batch % (lay['fsdp'] * lay['ep']) == 0 and lay['fsdp'] * lay['ep'] * lay['tp'] == devices, (acc, lay)
    p = dict(session=session, resource_id=rid, tpu_name=ident['tpu_name'], zone=ident['zone'], node_id=node_id, accelerator=acc,
             hosts=lay['hosts'], label=label, budget_class=budget_class, decode_batch=batch, pdbs=pdbs, claim=c, claimed_at=time.time(),
             phase='STAGING', seq=0, job=None, collected=[], run=f'{HOST_BASE}/run/{session}', probe=probe is True, control=control,
             layout=lay if control else None)
    self.state['placements'][session] = p
    fail = self.state['node_failures'].setdefault(node_id, dict(count=0, history=[]))
    fail.setdefault('tpu_name', ident['tpu_name'])
    self.save()
    log(f'claimed {ident["tpu_name"]} ({acc}, node {node_id}) for {label}/{budget_class}: session {session} run {c["run_id"][:12]}')
    self.observe(p, 'RUNNING', phase='STAGING')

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
                      f'--zone={p["zone"]}', '--worker=all', f'--ssh-key-file={SSH_KEY}', '--quiet'], check=True, capture_output=True,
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
    lay = p.get('layout') or LAYOUTS[p['accelerator']]
    new = MANIFEST['decoding']['max_new_tokens'][protocol.CLASS_DATASETS[p['budget_class']][0]]
    prefill = ENGINE['max_prefill_predict_length']
    overrides = [o.format(tokenizer_dir=f'{p["src"]}/{EXPERIMENT_REL}/assets/tokenizer', load_parameters_path=ls['load_parameters_path'],
                          fsdp=lay['fsdp'], ep=lay['ep'], tp=lay['tp'], pdbs=p['pdbs'], prefill=prefill, target=prefill + new)
                 for o in ENGINE['maxtext_overrides']] + list(lay.get('extra_overrides', [])) + list(c.get('restore_overrides', []))
    return dict(session=p['session'], label=p['label'], budget_class=p['budget_class'], root=p['run'], src=p['src'],
                accelerator=p['accelerator'], process_count=lay['hosts'], device_count=lay['hosts'] * lay['local_devices'],
                local_device_count=lay['local_devices'], decode_batch=p['decode_batch'], max_new_tokens=new,
                max_prefill_predict_length=prefill, stop_token_ids=MANIFEST['decoding']['stop_token_ids'],
                datasets=list(protocol.CLASS_DATASETS[p['budget_class']]), prompts_path=f'{p["src"]}/prompts.json',
                prompts_sha256=MANIFEST['prompts']['sha256'], tokenizer_dir=f'{p["src"]}/{EXPERIMENT_REL}/assets/tokenizer',
                maxtext_file_sha256=MANIFEST['evaluator']['maxtext_file_sha256'], maxtext_overrides=overrides,
                load_parameters_path=ls['load_parameters_path'], manifest_sha256=MANIFEST_SHA, worker=worker)

  def start(self, p):
    if devices_idle(p) != ['IDLE'] * p['hosts']:
      raise RuntimeError('chips not idle at start')
    py = f'{RUNTIME}/venv/bin/python'
    total = sum(MANIFEST['datasets'][ds]['rows'] for ds in protocol.CLASS_DATASETS[p['budget_class']])
    wandb_name = f'{MANIFEST["wandb"]["run_prefix"]}-{p["label"]}'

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
                 TRANSFORMERS_OFFLINE='1', EVAL_TASK=f'{p["run"]}/task.json', EVAL_WORKER=str(w))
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
      ssh(p, f'{setup}sudo -n systemctl stop {UNIT}-{p["session"]}-w{w} 2>/dev/null; pkill -u rebecca -f "eval/[r]unner.py" || true', w,
          timeout=120, check=False)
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
    acc = p['accelerator']
    if p.get('control') and not p.get('probe_done') and p.get('started_at') and not reason.startswith('slice gone'):
      self.state.setdefault('controls', {})[acc] = dict(at=time.time(), for_signature=self.layout_signature(acc), passed=False,
                                                        failed=f'{reason[:300]} {tails[-400:]}')
    if p.get('control'):
      tails = ''  # the control's own layout is not a manifest layout: nothing else is disabled
    elif (self.layout_status(acc) == 'unvalidated' and not p.get('probe_done') and p.get('started_at')
        and not reason.startswith('slice gone')):
      # The runner started on an unvalidated layout and failed before producing outputs (memory, compile, load, sharding).
      self.disable_layout(acc, f'failed before producing outputs: {reason[:300]} {tails[-400:]}', session=p['session'], logs=str(dest))
    if 'RESOURCE_EXHAUSTED' in tails:
      self.state['disabled_layouts'][f'{p["accelerator"]}/{p["budget_class"]}'] = dict(
          at=time.time(), session=p['session'], pdbs=p['pdbs'], decode_batch=p['decode_batch'], reason='RESOURCE_EXHAUSTED; not retried unchanged',
          signature=self.layout_signature(p['accelerator']))
    f = self.state['node_failures'].setdefault(p['node_id'], dict(count=0, history=[]))
    f['count'] += 1
    f['history'] = (f['history'] + [dict(at=time.time(), session=p['session'], reason=reason[:500], logs=str(dest))])[-30:]
    p.update(failure=dict(at=time.time(), reason=reason, logs=str(dest)), job=None)
    self.close(p, 'FAILED: ' + reason[:300])
    log(f'placement {p["session"]} failed on {p["tpu_name"]} (node {p["node_id"]}, {f["count"]} without progress): {reason[:300]}')

  def pause_stop(self, p):
    """Jobman lifecycle PAUSED (a deliberate pause, e.g. to hand the slot to another run): stop at once, release the claim,
    return the open job to the queue. Not a failure; collected jobs are kept."""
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
    shas = {s['sha256'] for s in sums}
    if len(shas) != 1:
      raise RuntimeError(f'hosts disagree on the outputs of {job["job_id"]}: {shas}')
    r = ssh(p, f'cat {p["run"]}/out/{seq}.jsonl', 0, timeout=300, stdin=b'', check=False)
    if r.returncode:
      p['collect_error'] = str(r.stderr)[-300:]
      return False  # SSH failure: retry next tick (never evidence about the job)
    body = r.stdout
    if hashlib.sha256(body).hexdigest() != sums[0]['sha256']:
      raise RuntimeError(f'collected bytes of {job["job_id"]} differ from the host summary')
    rows = [json.loads(x) for x in body.decode().splitlines()]
    assert [r['index'] for r in rows] == job['indexes'] and all(r['dataset'] == job['dataset'] for r in rows)
    if job.get('probe'):
      self.collect_probe(p, job, body, rows, sums[0])
      return True
    if job.get('control'):
      self.collect_control(p, job, body, rows, sums[0])
      return True
    label = p['label']
    jobs_dir = RUN_DIR / 'results' / label / 'jobs'
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (jobs_dir / f'{job["job_id"]}.raw.jsonl').write_bytes(body)
    scored = self.score_rows(rows, job['dataset'], p)
    atomic(jobs_dir / f'{job["job_id"]}.meta.json', dict(job=job, summary=sums[0], session=p['session'], accelerator=p['accelerator'],
                                                          decode_batch=p['decode_batch'], node_id=p['node_id'], collected_at=time.time()))
    with open(jobs_dir / f'.{job["job_id"]}.scored.tmp', 'w') as f:
      f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in scored)
    (jobs_dir / f'.{job["job_id"]}.scored.tmp').replace(jobs_dir / f'{job["job_id"]}.scored.jsonl')
    ls = self.label_state(label)
    for u in job['units']:
      ls['done_units'][u] = job['job_id']
    p['collected'].append(dict(job_id=job['job_id'], sha256=sums[0]['sha256']))
    p['last_progress_at'] = time.time()
    p['job'] = None
    p['seq'] += 1
    self.state['node_failures'].setdefault(p['node_id'], dict(count=0, history=[]))['count'] = 0  # measured progress
    self.save()
    s = score.summarize(scored)[job['dataset']]
    log(f'{label} {job["job_id"]}: primary {s["correct_primary"]}/{s["total"]}, strict {s["correct_secondary"]}, truncated {s["truncated"]}, '
        f'{sums[0]["seconds"]:.0f}s on {p["accelerator"]}')
    if INSPECTION_UNIT in job['units']:
      self.inspect(label, scored)
    self.wandb_log(label, dict(job=job['job_id'], dataset=job['dataset'], **{f'job/{k}': v for k, v in s.items() if isinstance(v, (int, float))},
                               **{f'job/turn_cut/{k}': v for k, v in (s.get('turn_cut') or {}).items() if isinstance(v, (int, float))},
                               questions_done=sum(len(json.loads((jobs_dir / f'{j}.meta.json').read_text())['job']['indexes'])
                                                  for j in set(ls['done_units'].values()))))
    return True

  def collect_probe(self, p, job, body, rows, summary):
    """Compare a guarded layout's probe outputs with the validated reference; validate or disable the layout."""
    acc = p['accelerator']
    d = RUN_DIR / 'results' / 'layout-probes'
    d.mkdir(parents=True, exist_ok=True)
    stem = f'{acc}-{p["session"]}'
    (d / f'{stem}.raw.jsonl').write_bytes(body)
    scored = self.score_rows(rows, job['dataset'], p)
    with open(d / f'{stem}.scored.jsonl', 'w') as f:
      f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in scored)
    ref, ref_meta = self.probe_reference()
    report = probe_report(scored, ref, PROBE, self.prompts['datasets']['heldout445'], MANIFEST['decoding']['max_new_tokens']['heldout445'])
    report.update(accelerator=acc, session=p['session'], node_id=p['node_id'], decode_batch=p['decode_batch'], manifest_sha256=MANIFEST_SHA,
                  reference=dict(job=ref_meta['job']['job_id'], accelerator=ref_meta['accelerator'], decode_batch=ref_meta.get('decode_batch')),
                  summary=summary)
    atomic(d / f'{stem}.json', report)
    lines = [f'# Layout probe {acc} ({p["session"]}): {"PASS" if report["passed"] else "FAIL"}', '', json.dumps(report['metrics'], indent=1), '',
             *[f'- {x}' for x in report['problems']], '']
    for r in report['rows']:
      lines.append(f'- q{r["index"]}: first {PROBE["prefix_tokens"]} tokens equal {r["prefix_equal"]}, identical {r["identical"]}, '
                   f'tokens {r["ref_tokens"]} -> {r["probe_tokens"]}, primary {r["ref_correct"]} -> {r["probe_correct"]}')
    (d / f'{stem}.md').write_text('\n'.join(lines) + '\n')
    p['collected'].append(dict(job_id=job['job_id'], sha256=summary['sha256'], probe=True))
    p.update(probe_done=True, job=None, last_progress_at=time.time())
    p['seq'] += 1
    self.state['node_failures'].setdefault(p['node_id'], dict(count=0, history=[]))['count'] = 0  # measured progress
    if report['passed']:
      self.state.setdefault('layouts', {})[acc] = dict(status='validated', at=time.time(), session=p['session'], report=str(d / f'{stem}.json'),
                                                       metrics=report['metrics'], signature=self.layout_signature(acc))
      log(f'layout {acc} validated by probe {p["session"]}: {report["metrics"]}')
    else:
      self.disable_layout(acc, f'probe failed: {report["problems"]} {report["metrics"]}', session=p['session'], report=str(d / f'{stem}.json'))
    self.save()

  def collect_control(self, p, job, body, rows, summary):
    """Same-hardware control: decides the guarded layout by comparing it with the earlier probe outputs (same hardware, cache
    split vs unsplit) under the probe rule; the comparison with the validated-layout reference (hardware only) is disclosure."""
    acc = p['accelerator']
    d = RUN_DIR / 'results' / 'layout-probes'
    stem = f'{acc}-control-{p["session"]}'
    (d / f'{stem}.raw.jsonl').write_bytes(body)
    scored = self.score_rows(rows, job['dataset'], p)
    with open(d / f'{stem}.scored.jsonl', 'w') as f:
      f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in scored)
    split = [json.loads(x) for x in (RUN_DIR / CONTROL['reference_probe']).read_text().splitlines()]
    ref, ref_meta = self.probe_reference()
    prompts, budget = self.prompts['datasets']['heldout445'], MANIFEST['decoding']['max_new_tokens']['heldout445']
    decide = probe_report(scored, split, PROBE, prompts, budget)
    hardware = probe_report(scored, ref, PROBE, prompts, budget)
    report = dict(passed=decide['passed'], accelerator=acc, session=p['session'], node_id=p['node_id'], decode_batch=p['decode_batch'],
                  layout=p['layout'], manifest_sha256=MANIFEST_SHA, summary=summary,
                  decision=dict(compared_with=CONTROL['reference_probe'], rule=CONTROL['rule'], **decide),
                  disclosure_hardware_only=dict(compared_with=dict(job=ref_meta['job']['job_id'], accelerator=ref_meta['accelerator'],
                                                                   decode_batch=ref_meta.get('decode_batch')), **hardware))
    atomic(d / f'{stem}.json', report)
    (d / f'{stem}.md').write_text('\n'.join([
        f'# Same-hardware control {acc} ({p["session"]}): {"PASS" if decide["passed"] else "FAIL"}', '',
        f'decides: control (unsplit cache, batch {p["decode_batch"]}) vs the split-cache probe on {acc}: {decide["metrics"]} {decide["problems"]}',
        f'discloses: control vs {ref_meta["accelerator"]} reference (hardware only): {hardware["metrics"]}', '']) + '\n')
    sig = self.layout_signature(acc)
    self.state.setdefault('controls', {})[acc] = dict(at=time.time(), for_signature=sig, passed=decide['passed'], report=str(d / f'{stem}.json'),
                                                      decision=decide['metrics'], hardware_only=hardware['metrics'])
    if decide['passed']:
      self.state.setdefault('layouts', {})[acc] = dict(status='validated', at=time.time(), session=p['session'], signature=sig,
                                                       report=str(d / f'{stem}.json'), via='same-hardware control', metrics=decide['metrics'])
      for bc in LAYOUTS[acc]['pdbs']:
        if (self.state['disabled_layouts'].get(f'{acc}/{bc}') or {}).get('signature') == sig:
          self.state['disabled_layouts'].pop(f'{acc}/{bc}')
      log(f'layout {acc} validated by same-hardware control {p["session"]}: {decide["metrics"]}; hardware-only {hardware["metrics"]}')
    else:
      log(f'layout {acc} stays disabled: same-hardware control failed {decide["problems"]} {decide["metrics"]}')
    p['collected'].append(dict(job_id=job['job_id'], sha256=summary['sha256'], control=True))
    p.update(probe_done=True, job=None, last_progress_at=time.time())
    p['seq'] += 1
    self.state['node_failures'].setdefault(p['node_id'], dict(count=0, history=[]))['count'] = 0
    self.save()

  def score_rows(self, rows, dataset, p):
    golds = {r['index']: r for r in self.datasets[dataset]}
    answers = score.answers_module()
    mv = score.MathVerify()
    try:
      out = []
      for r in rows:
        g = golds[r['index']]
        scored = score.score_row(dict(r, question=g['question'], budget=MANIFEST['decoding']['max_new_tokens'][dataset],
                                      accelerator=p['accelerator'], decode_batch=p['decode_batch']),
                                 g['question'], g['gold'], dataset, mv, answers)
        scored['turn_cut'] = score.turn_cut(scored, g['question'], g['gold'], dataset, mv, answers, self.tokenizer())
        out.append(scored)
      return out
    finally:
      mv.close()

  def tokenizer(self):
    if getattr(self, '_tok', None) is None:
      self._tok = protocol.tokenizer()
    return self._tok

  def backfill_turn_cut(self):
    """Add the sensitivity score to rows scored before manifest v6 (same rows, primary scores untouched)."""
    answers = None
    for f in sorted((RUN_DIR / 'results').glob('*/jobs/*.scored.jsonl')) if (RUN_DIR / 'results').exists() else []:
      rows = [json.loads(x) for x in f.read_text().splitlines()]
      if all('turn_cut' in r for r in rows):
        continue
      answers = answers or score.answers_module()
      mv = score.MathVerify()
      try:
        for r in rows:
          if 'turn_cut' not in r:
            r['turn_cut'] = score.turn_cut(r, r['question'], r['gold'], r['dataset'], mv, answers, self.tokenizer())
      finally:
        mv.close()
      tmp = f.with_name('.' + f.name + '.tmp')
      tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
      tmp.replace(f)
      log(f'turn-cut sensitivity backfilled: {f.relative_to(RUN_DIR)} ({len(rows)} rows)')

  def inspect(self, label, scored):
    prompts = self.prompts['datasets']['heldout445']
    problems, notes = score.inspection_checks(scored, prompts, MANIFEST['decoding']['max_new_tokens']['heldout445'])
    rep = dict(label=label, at=time.time(), manifest_sha256=MANIFEST_SHA, passed=not problems, problems=problems, notes=notes,
               summary=score.summarize(scored),
               manual_approval_required=label in MANIFEST['inspection']['manual_approval_labels'],
               approve_with=f'write {RUN_DIR}/results/{label}/inspection-approved.json with reviewer/at/notes')
    atomic(RUN_DIR / 'results' / label / 'inspection.json', rep)
    lines = [f'# Inspection: {label} (first 16 held-out outputs)', '', f'manifest sha256 {MANIFEST_SHA}', '',
             f'Automatic checks: {"PASS" if not problems else "FAIL"}', *[f'- {x}' for x in problems + notes], '']
    for r in scored:
      d = r['diagnostics']
      lines += [f'## {r["index"]} · {r["id"]} · gold `{r["gold"]}`', '',
                f'- finish {r["finish_reason"]} (stop id {r["stop_token_id"]}), {r["generated_tokens"]} tokens, prompt {r["prompt_tokens"]} tokens',
                f'- primary: {r["primary"]["correct"]} via {r["primary"]["method"]} → `{r["primary"]["normalized"]}`; '
                f'strict: {r["secondary"]["correct"]} → `{r["secondary"]["parsed"]}`',
                f'- diagnostics: { {k: v for k, v in d.items() if v and k not in ("scripts",)} }', '',
                '```text', r['text'][:1500] + ('\n[...]\n' + r['text'][-1200:] if len(r['text']) > 2700 else r['text'][1500:]), '```', '']
    (RUN_DIR / 'results' / label / 'inspection.md').write_text('\n'.join(lines))
    ls = self.label_state(label)
    ls['inspection'] = dict(passed=not problems, at=time.time(), problems=problems)
    self.save()
    log(f'inspection {label}: {"PASS" if not problems else "FAIL"} {problems[:3]}')

  # --------------------------------------------------------------------------------------------------- W&B
  def wandb_run(self, label):
    import wandb  # pylint: disable=import-outside-toplevel
    c = next(x for x in checkpoints() if x['label'] == label)
    ls = self.label_state(label)
    w = self.state['wandb'].get(label) or {}
    if w.get('manifest') not in COMPATIBLE:  # a compatible manifest (same protocol) keeps the checkpoint's run
      w = self.state['wandb'][label] = dict(id=f'{MANIFEST["wandb"]["run_prefix"]}-{label}-{MANIFEST_SHA[:8]}', manifest=MANIFEST_SHA)
    run = wandb.init(entity=MANIFEST['wandb']['entity'], project=MANIFEST['wandb']['project'], id=w['id'], name=w['id'], resume='allow',
                     job_type='eval', dir=str(RUN_DIR), settings=wandb.Settings(init_timeout=120, silent=True), reinit='create_new')
    run.config.update(dict(manifest_sha256=MANIFEST_SHA, manifest_version=MANIFEST['version'], manifest=str(MANIFEST_PATH), label=label,
                           checkpoint=c, checkpoint_identity=ls.get('identity'), load_parameters_path=ls.get('load_parameters_path'),
                           protocol=MANIFEST['protocol_summary'], compatible_manifests=sorted(COMPATIBLE - {MANIFEST_SHA})),
                      allow_val_change=True)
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
    for c in checkpoints():
      label = c['label']
      ls = self.label_state(label)
      if ls.get('final') or not ls.get('available'):
        continue
      need = [u['unit'] for bc in ('heldout', 'aime') for u in units(bc)]
      if any(u not in ls['done_units'] for u in need):
        continue
      rows = self.label_rows(label)
      keys = [(r['dataset'], r['index']) for r in rows]
      assert len(keys) == len(set(keys)) == sum(MANIFEST['datasets'][ds]['rows'] for ds in protocol.DATASETS), label
      rows.sort(key=lambda r: (protocol.DATASETS.index(r['dataset']), r['index']))
      row_manifests = sorted({r.get('manifest_sha256') for r in rows})
      assert set(row_manifests) <= COMPATIBLE, (label, row_manifests)
      dest = RUN_DIR / 'results' / label
      gen = dest / 'generations.jsonl'
      gen.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
      summ = dict(label=label, checkpoint=c, identity=ls.get('identity'), sensitivity_analysis=MANIFEST['sensitivity_analysis'], load_parameters_path=ls.get('load_parameters_path'),
                  manifest=str(MANIFEST_PATH), manifest_sha256=MANIFEST_SHA, row_manifest_sha256s=row_manifests, metric=MANIFEST['scoring']['metric_names'], shots=0,
                  max_new_tokens=MANIFEST['decoding']['max_new_tokens'], datasets=score.summarize(rows),
                  generations=str(gen), generations_sha256=hashlib.sha256(gen.read_bytes()).hexdigest(),
                  wandb_url=self.state['wandb'].get(label, {}).get('url'), completed_at=time.time())
      atomic(dest / 'summary.json', summ)
      uploads = {}
      for f in ('generations.jsonl', 'summary.json', 'inspection.json'):
        if (dest / f).exists():
          uploads[f] = upload_once(dest / f, f'{OUT_PREFIX}/{label}/{f}')
      summ['bucket'] = {k: dict(uri=v[0], sha256=v[1]) for k, v in uploads.items()}
      atomic(dest / 'summary.json', summ)
      ls['final'] = dict(at=time.time(), summary=str(dest / 'summary.json'))
      self.save()
      flat = {f'{ds}/{k}': v for ds, s in summ['datasets'].items() for k, v in s.items() if isinstance(v, (int, float))}
      flat.update({f'{ds}/turn_cut/{k}': v for ds, s in summ['datasets'].items() for k, v in (s.get('turn_cut') or {}).items()
                   if isinstance(v, (int, float))})
      self.wandb_log(label, None, summary=dict(flat, manifest_sha256=MANIFEST_SHA, generations_sha256=summ['generations_sha256']))
      log(f'{label} complete: ' + ', '.join(f'{ds} {s["correct_primary"]}/{s["total"]}' for ds, s in summ['datasets'].items()))
    self.compare()

  def compare(self):
    base_label = checkpoints()[0]['label']
    if not self.label_state(base_label).get('final'):
      return
    base = [r for r in self.label_rows(base_label)]
    out = {}
    for c in checkpoints()[1:]:
      if not self.label_state(c['label']).get('final'):
        continue
      other = self.label_rows(c['label'])
      hb = [r for r in base if r['dataset'] == 'heldout445']
      ho = [r for r in other if r['dataset'] == 'heldout445']
      out[c['label']] = dict(
          heldout445_primary=score.mcnemar(hb, ho, 'primary'), heldout445_strict=score.mcnemar(hb, ho, 'secondary'),
          sensitivity_turn_cut=dict(heldout445_primary=score.mcnemar(hb, ho, 'primary', scoring='turn_cut'),
                                    heldout445_strict=score.mcnemar(hb, ho, 'secondary', scoring='turn_cut')),
          aime_counts={ds: dict(base=sum(r['primary']['correct'] for r in base if r['dataset'] == ds),
                                other=sum(r['primary']['correct'] for r in other if r['dataset'] == ds),
                                base_strict=sum(r['secondary']['correct'] for r in base if r['dataset'] == ds),
                                other_strict=sum(r['secondary']['correct'] for r in other if r['dataset'] == ds),
                                turn_cut=dict(base=sum(r['turn_cut']['primary']['correct'] for r in base if r['dataset'] == ds),
                                              other=sum(r['turn_cut']['primary']['correct'] for r in other if r['dataset'] == ds),
                                              base_strict=sum(r['turn_cut']['secondary']['correct'] for r in base if r['dataset'] == ds),
                                              other_strict=sum(r['turn_cut']['secondary']['correct'] for r in other if r['dataset'] == ds)),
                                total=30) for ds in ('aime2024', 'aime2025')})
    path = RUN_DIR / 'results' / 'comparison.json'
    old = json.loads(path.read_text()) if path.exists() else {}
    if out and out != old.get('comparisons'):
      atomic(path, dict(at=time.time(), base=base_label, manifest_sha256=MANIFEST_SHA, test='exact two-sided McNemar on heldout445',
                        primary='pre-registered scoring (heldout445_primary / heldout445_strict)',
                        sensitivity=MANIFEST['sensitivity_analysis']['label'] + ': ' + MANIFEST['sensitivity_analysis']['rule'],
                        comparisons=out))
      for label, v in out.items():
        self.wandb_log(label, None, summary={'mcnemar_vs_base/primary_b': v['heldout445_primary']['b_base_only'],
                                             'mcnemar_vs_base/primary_c': v['heldout445_primary']['c_other_only'],
                                             'mcnemar_vs_base/primary_p': v['heldout445_primary']['p_two_sided'],
                                             'mcnemar_vs_base/strict_p': v['heldout445_strict']['p_two_sided'],
                                             'mcnemar_vs_base/turn_cut/primary_b': v['sensitivity_turn_cut']['heldout445_primary']['b_base_only'],
                                             'mcnemar_vs_base/turn_cut/primary_c': v['sensitivity_turn_cut']['heldout445_primary']['c_other_only'],
                                             'mcnemar_vs_base/turn_cut/primary_p': v['sensitivity_turn_cut']['heldout445_primary']['p_two_sided'],
                                             'mcnemar_vs_base/turn_cut/strict_p': v['sensitivity_turn_cut']['heldout445_strict']['p_two_sided']})

  # ------------------------------------------------------------------------------------------- per placement
  def drive(self, p):
    """Advance one placement by one step; returns a short phase string for the status."""
    if p['phase'] == 'CLOSING':
      self.close_step(p)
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
          self.close(p, 'drained: no assignable work left for this checkpoint/budget', uri=uri, checksum=digest)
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
      if job:
        job.update(seq=p['seq'], session=p['session'])
        p['job'] = job
        self.save()
        put(p, f'{p["run"]}/jobs/{p["seq"]:04d}.json', json.dumps(job))
        p['job_assigned_at'] = now
        p.pop('gate_hold_since', None)
        log(f'{p["session"]} ({p["accelerator"]}) <- {p["label"]} {job["job_id"]} seq {p["seq"]}')
      elif self.waiting_on_gate(p) and now - p.setdefault('gate_hold_since', now) < GATE_HOLD:
        pass  # keep the model loaded while the inspection gate of this checkpoint is open for review
      else:
        put(p, f'{p["run"]}/jobs/{p["seq"]:04d}.json', json.dumps(dict(seq=p['seq'], session=p['session'], drain=True)))
        p['phase'] = 'DRAINING'
        log(f'{p["session"]} draining: nothing left for {p["label"]}/{p["budget_class"]}')
    self.observe(p, 'RUNNING', phase=f'{p["phase"]}:{phases[0]}', job=(p.get('job') or {}).get('job_id'), collected=len(p['collected']),
                 live_tokens=p['live_tokens'][0], last_progress_at=p.get('last_progress_at'))
    return p['phase'] + ':' + str(phases[0])

  def waiting_on_gate(self, p):
    ls = self.label_state(p['label'])
    return INSPECTION_UNIT in ls['done_units'] and (ls.get('inspection') or {}).get('passed') and not self.inspection_open(p['label'])

  # ---------------------------------------------------------------------------------------------------- tick
  def tick(self):
    self.lifecycle = jobman('lifecycles', experiments=[EXPERIMENT_ID]).get(EXPERIMENT_ID)
    self.refresh_checkpoints()
    if self.lifecycle == 'PAUSED':
      for p in self.live_placements():
        self.pause_stop(p)
    for c in checkpoints():  # open each available checkpoint's W&B run once, so its URL is verified before generation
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
    wanted = self.wanted()
    verdicts = {}
    lifecycle = self.lifecycle
    if wanted and lifecycle == 'ACTIVE':
      verdicts = self.capacity(wanted)
    all_final = all(self.label_state(c['label']).get('final') for c in checkpoints())
    if all_final and not self.active_placements() and lifecycle == 'ACTIVE':
      jobman('lifecycle', experiment=EXPERIMENT_ID, state='COMPLETED',
             note=f'All checkpoints evaluated under manifest v2 {MANIFEST_SHA[:12]}; results {RUN_DIR / "results"}')
    self.write_status(phases, wanted, verdicts, lifecycle)
    self.save()

  def write_status(self, phases, wanted, verdicts, lifecycle):
    labels = {}
    for c in checkpoints():
      ls = self.label_state(c['label'])
      rows = self.label_rows(c['label']) if ls.get('done_units') else []
      labels[c['label']] = dict(available=ls.get('available'), waiting=ls.get('waiting'), blocker=ls.get('blocker'),
                                inspection=ls.get('inspection'), inspection_open=self.inspection_open(c['label']),
                                done_units=len(ls['done_units']), total_units=len(units('heldout')) + len(units('aime')),
                                counts=score.summarize(rows) if rows else None, final=ls.get('final'),
                                wandb_url=self.state['wandb'].get(c['label'], {}).get('url'))
    active = [dict(session=p['session'], tpu=p['tpu_name'], accelerator=p['accelerator'], node_id=p['node_id'], label=p['label'],
                   budget_class=p['budget_class'], phase=phases.get(p['session'], p['phase']), job=(p.get('job') or {}).get('job_id'),
                   collected=len(p['collected']), live_tokens=p.get('live_tokens'), decode_batch=p['decode_batch'], hbm=p.get('hbm'))
              for p in self.active_placements()]
    if lifecycle == 'PAUSED':
      phase = 'PAUSED' if not active else 'PAUSING'
    elif active:
      phase = 'RUNNING'
    elif wanted:
      phase = 'WAITING_FOR_CAPACITY'
    elif any((self.label_state(c['label']).get('inspection') or {}).get('passed') is False for c in checkpoints()):
      phase = 'BLOCKED_INSPECTION_FAILED'
    elif any(self.waiting_on_gate(dict(label=c['label'])) for c in checkpoints()):
      phase = 'WAITING_FOR_INSPECTION_APPROVAL'
    elif all(self.label_state(c['label']).get('final') for c in checkpoints()):
      phase = 'COMPLETED'
    else:
      phase = 'WAITING_FOR_CHECKPOINTS'
    self.status = dict(controller=dict(code_sha=CODE_SHA, pid=os.getpid(), started_at=self.started_at), at=time.time(),
                       experiment=EXPERIMENT_ID, lifecycle=lifecycle, manifest=str(MANIFEST_PATH), manifest_sha256=MANIFEST_SHA,
                       bundle_key=self.bundle['key'], phase=phase, wanted=[f'{a}/{b}' for a, b in wanted], placements=active,
                       capacity=verdicts, labels=labels, disabled_layouts=self.state['disabled_layouts'],
                       layouts={acc: self.layout_status(acc) for acc in LAYOUTS}, controls=self.state.get('controls'),
                       failures_without_progress={k: v['count'] for k, v in self.state['node_failures'].items() if v['count']},
                       wandb_error=self.state.get('wandb_error'), wandb_pending=len(self.state.get('wandb_pending', [])))
    atomic(RUN_DIR / 'supervisor-status.json', self.status)

  def run(self):
    self.started_at = time.time()
    log(f'supervisor start code {CODE_SHA} manifest {MANIFEST_SHA[:12]} bundle {self.bundle["key"]}')
    self.backfill_turn_cut()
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
