"""Held-out Codeforces eval (eval/protocol.json, provisional) of the Gemma 4 E4B Codeforces SFT checkpoints on one us-east5 v6e-8.

A controller on the E4B math supervisor's placement machinery, like full_sft.py, that trains nothing. It claims one unowned
us-east5 v6e-8 through Jobman (never a slot an ACTIVE experiment owns; no named-slice path), clones the pinned commit on the
host, builds the MaxText runtime (runtime/host_setup.sh), copies the holdout fixtures DB from this machine (into GCP, no
bucket), then evaluates each label in turn with one vLLM engine per chip (eval/run_eval.sh, WORKER=CHIP=0..7 on host 0).
Labels: base, then ep1..ep3 of full-fp32w-openr1-codeforces-lowdata-sft and b64-ep1..3 of its batch-64 arm (ARMS). Outputs:
gs://rebecca_east5/gemma4-e4b-openr1-codeforces-lowdata/eval/<protocol sha12>/<label>; results:
runs/gemma4-e4b-openr1-codeforces-eval/results/eval-<label>.json. Hosts run the code of --commit (a full SHA already pushed);
`run` refuses without one, and refuses when that commit's protocol.json or problems.jsonl differs from this tree's.

  ~/.venvs/jobman-v4/bin/python eval_codeforces.py register    # Jobman experiment (needs the jobman package)
  python3 eval_codeforces.py labels                             # read-only, local: label -> checkpoint, output prefix
  python3 eval_codeforces.py candidates                         # read-only: which slots could be claimed now
  python3 eval_codeforces.py run --commit <40-hex SHA>          # the loop (gemma4-e4b-openr1-codeforces-eval.service)
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import uuid

CODE = Path(__file__).resolve().parent
EVAL = CODE / 'eval'
MATH = CODE.parent / 'gemma4-e4b/openr1-sftrl'
REPO = CODE.parents[1]
sys.path.insert(0, str(MATH))
import supervisor as sweep  # noqa: E402  pylint: disable=wrong-import-position

EXP = 'gemma4-e4b-openr1-codeforces-eval'
RUN = MATH / 'runs' / EXP
REGION, BUCKET, ACC = 'us-east5', 'rebecca_east5', 'v6e-8'
CHIPS = 8                    # one engine per chip, all on host 0 of the v6e-8
MAX_SLICES = 1               # labels run one after another on a single slice
EVAL_DEADLINE = 4 * 3600     # one attempt: eval venv (first time), conversion, 8 engines, 400 samples, grading
POLL_EVERY = 120
MAX_PROBE_FAILURES = 5       # eval probes in a row host 0 does not answer (10 min) before the slice is released
MAX_STOP_FAILURES = 3        # unconfirmed stops of a failed attempt's engines before the slice is released
SLOT_COOLDOWN = 6 * 3600     # a slot given back because a phase never finished is not claimed again this long
ORPHAN_DEADLINE = 2 * EVAL_DEADLINE   # unconfirmed engines are chased this long: run_eval.sh ends on its own well before
DRAIN_DEADLINE = 3600        # a released slice whose engines are not confirmed stopped keeps its claim this long at most
PROTOCOL_PATH = EVAL / 'protocol.json'
PROTOCOL_BYTES = PROTOCOL_PATH.read_bytes()
PROTOCOL = json.loads(PROTOCOL_BYTES)
PROTOCOL_SHA = hashlib.sha256(PROTOCOL_BYTES).hexdigest()
EVAL_KEY = hashlib.sha256(json.dumps(PROTOCOL['runtime'], sort_keys=True).encode()).hexdigest()[:16]   # as supervisor.EVAL_KEY
FIXTURES_LOCAL = RUN / 'holdout-fixtures.sqlite'
FIXTURES_HOST = f'{sweep.HOST_BASE}/data/codeforces-eval/holdout-fixtures-{PROTOCOL["fixtures_sha256"][:12]}.sqlite'
REL = 'experiments/open-r1-codeforces-sftrl'
RUN_EVAL = f'{REL}/eval/run_eval.sh'
# files the hosts run or read, all of which must be in the commit; the first two must also equal this tree's (the output
# prefix is named by the tree's protocol sha, and run_eval.sh checks the clone's against it)
SAME_AS_TREE = (f'{REL}/eval/protocol.json', f'{REL}/eval/problems.jsonl')
MATH_PROTOCOL = 'experiments/gemma4-e4b/openr1-sftrl/eval/protocol.json'   # its "runtime" is what the eval venv installs
HOST_FILES = SAME_AS_TREE + (
    RUN_EVAL, f'{REL}/eval/grade_code.py', f'{REL}/eval/aggregate_code.py', f'{REL}/eval/bwrap_status.sh', f'{REL}/reward.py',
    'experiments/openthoughts3-test-coverage/verify_code_targets.py', 'experiments/openthoughts3-test-coverage/count_code_tests.py',
    MATH_PROTOCOL, 'experiments/gemma4-e4b/openr1-sftrl/eval/host_setup.sh', 'experiments/gemma4-e4b/openr1-sftrl/eval/convert.py',
    'experiments/gemma4-e4b/openr1-sftrl/eval/generate.py', 'experiments/gemma4-e4b/openr1-sftrl/runtime/host_setup.sh',
    'data/prompts/shared_format.py', 'data/prompts/shared_system_prompt.txt', 'data/prompts/chat_template.jinja')

# Label prefix -> SFT run directory (its recipe.json and supervisor-state.json). Labels are base plus <prefix>ep<k> for each
# epoch checkpoint; a label waits until its checkpoint is saved. Adding an arm: add its line and restart the unit (re-ACTIVATE
# the Jobman experiment first if it was COMPLETED). Its labels join the queue; the protocol is unchanged, so the results already
# in are kept.
ARMS = {
    '': MATH / 'runs' / 'gemma4-e4b-openr1-codeforces-lowdata-sft',
    # the batch-64 arm (user 2026-11-29: "add the b64 epochs to the eval"); trained in us-east5, checkpoints in rebecca_east5
    'b64-': MATH / 'runs' / 'gemma4-e4b-openr1-codeforces-lowdata-sft-b64',
}


def recipe(prefix):
  return json.loads((ARMS[prefix] / 'recipe.json').read_text())


def base_checkpoint():
  uris = {recipe(prefix)['base_checkpoint'] for prefix in ARMS}
  assert len(uris) == 1, f'the arms start from different base checkpoints: {uris}'
  return uris.pop()


def out_root():
  """gs://rebecca_east5/gemma4-e4b-openr1-codeforces-lowdata: the parent of every arm's output_prefix (.../sft)."""
  roots = {recipe(prefix)['output_prefix'].rsplit('/', 1)[0] for prefix in ARMS}
  assert len(roots) == 1, f'the arms write under different prefixes: {roots}'
  return roots.pop()


def eval_labels():
  return ['base'] + [f'{prefix}ep{k}' for prefix in ARMS for k in range(1, recipe(prefix)['epochs'] + 1)]


def checkpoint(label):
  """(MaxText checkpoint item URI, compare) once the label's checkpoint is saved, else None. Steps count microbatches."""
  if label == 'base':
    return base_checkpoint(), True   # compare: the converted base vs the HF snapshot (a round-trip check)
  m = re.fullmatch(r'(.*)ep([1-9][0-9]*)', label)
  if not m or m.group(1) not in ARMS:
    raise KeyError(f'unknown label {label}')
  r, k = recipe(m.group(1)), int(m.group(2))
  if k > r['epochs']:
    raise KeyError(f'unknown label {label}: {r["experiment"]} has {r["epochs"]} epochs')
  path = ARMS[m.group(1)] / 'supervisor-state.json'
  state = json.loads(path.read_text()) if path.exists() else {}
  run = (state.get('runs') or {}).get(r['experiment']) or {}
  update = r['updates_per_epoch'] * k
  assert update in r['epoch_checkpoint_updates'], (label, update, r['epoch_checkpoint_updates'])
  # the math supervisor's rule: an epoch checkpoint is saved once training is 2 updates past it; the last one at DONE
  saved = run.get('status') == 'DONE' if k == r['epochs'] else run.get('status') == 'DONE' or (run.get('step') or 0) >= update + 2
  if not saved or not run.get('mpu') or str(update) not in str(run.get('save_steps') or '').split(','):
    return None
  return f'{r["output_prefix"]}/{r["experiment"]}/checkpoints/{update * run["mpu"]}/model_params', False


def eval_out(label):
  return f'{out_root()}/eval/{PROTOCOL_SHA[:12]}/{label}'


def sha256_file(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args, check=True):
  return subprocess.run(['git', *args], cwd=REPO, capture_output=True, timeout=120, check=check)


FETCH_FAILED = 'git fetch origin failed: cannot check that the commit is on GitHub'


def verify_commit(commit, online=True):
  """Problems that make `run` refuse this commit (an empty list: go). online: fetch, then require the commit to be reachable
  from a branch head GitHub has now (git ls-remote), since the hosts clone it from there."""
  if not re.fullmatch(r'[0-9a-f]{40}', commit or ''):
    return [f'--commit must be a full 40-hex commit SHA, got {commit!r}']
  try:
    if online and git('fetch', '-q', 'origin', check=False).returncode:
      return [FETCH_FAILED]
    if git('cat-file', '-e', f'{commit}^{{commit}}', check=False).returncode:
      return [f'{commit} is not a commit in {REPO} (pushed? fetched?)']
    heads = [line.split()[0] for line in git('ls-remote', '--heads', 'origin').stdout.decode().splitlines() if line.strip()] if online else []
  except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
    return [FETCH_FAILED]
  problems = []
  if online and not any(git('merge-base', '--is-ancestor', commit, h, check=False).returncode == 0 for h in heads):
    problems.append(f'{commit[:12]} is on no branch of origin: push it first (hosts clone it from GitHub)')
  for rel in HOST_FILES:
    got = git('show', f'{commit}:{rel}', check=False)
    if got.returncode:
      problems.append(f'{rel} is not in {commit[:12]}')
    elif rel in SAME_AS_TREE and got.stdout != (REPO / rel).read_bytes():
      problems.append(f'{rel} differs between {commit[:12]} and this tree')
    elif rel == MATH_PROTOCOL and json.loads(got.stdout)['runtime'] != PROTOCOL['runtime']:
      problems.append(f'the math protocol "runtime" in {commit[:12]} differs from this protocol\'s (its host_setup.sh builds the eval venv)')
  return problems


def verify_local():
  """Inputs and invariants this controller needs, whatever the commit."""
  problems = []
  if not FIXTURES_LOCAL.exists() or sha256_file(FIXTURES_LOCAL) != PROTOCOL['fixtures_sha256']:
    problems.append(f'{FIXTURES_LOCAL} is missing or does not match fixtures_sha256 (run eval/build_problems.py)')
  if sha256_file(EVAL / 'problems.jsonl') != PROTOCOL['benchmarks_sha256']:
    problems.append('eval/problems.jsonl does not match benchmarks_sha256')
  # run_eval.sh sets up the eval venv with the math eval's host_setup.sh, which installs the math protocol's runtime
  if PROTOCOL['runtime'] != sweep.EVAL_PROTOCOL['runtime'] or EVAL_KEY != sweep.EVAL_KEY:
    problems.append('protocol "runtime" differs from the math eval protocol, whose host_setup.sh builds the eval venv')
  revs = {recipe(prefix)['model_revision'] for prefix in ARMS} | {sweep.SWEEP['model_revision']}
  if len(revs) != 1:
    problems.append(f'model revisions differ: {revs}')
  for uri in [base_checkpoint(), out_root()] + [recipe(prefix)['output_prefix'] for prefix in ARMS]:
    if not uri.startswith(f'gs://{BUCKET}/'):
      problems.append(f'{uri} is outside {BUCKET} ({REGION})')
  if sweep.LAYOUTS[ACC][0]['processes'] != 1:
    problems.append(f'{ACC} is expected to be one host')
  return problems


def configure():
  sweep.EXPERIMENT_ID = EXP
  sweep.POOL_RUN = 'CODEFORCES-EVAL'   # not in the shared pool: pool_member() is False, so no pool intent is written
  sweep.UNIT = 'e4bcfeval'
  sweep.POLL_EVERY = POLL_EVERY
  sweep.RUN_DIR = RUN
  sweep.STATE_PATH = RUN / 'supervisor-state.json'
  sweep.STATUS_PATH = RUN / 'supervisor-status.json'
  sweep.RUNS = {}
  sweep.eval_labels = eval_labels
  sweep.PRIORITY_EVALS = []
  # Its own MaxText runtime on the host: runtime/host_setup.sh installs the clone (editable) into $RUNTIME/venv and the training
  # supervisors trust their own ready markers in the shared runtime, so installing this eval's clone there could change what a
  # later training placement on the same VM imports. (The vLLM eval venv and the base snapshot stay shared: same pins.)
  sweep.RUNTIME = f'{sweep.HOST_BASE}/runtime-cfeval'
  assert sweep.REGION == REGION and sweep.BUCKET == BUCKET and all(z.startswith(f'{REGION}-') for z in sweep.ZONES)


def venv_check(key, src, unit):
  """Shell code for the host, before a setup launch: stop this eval's setup units of other commits (two installers must not
  write one venv), and drop this commit's ready marker unless the venv's maxtext is the clone at src (after setups of A, B,
  then A again, A's marker would lie). Prints VENV_CHECKED last."""
  code = 'import importlib.util as u; print(list(u.find_spec("maxtext").submodule_search_locations)[0])'
  pattern, mine, marker = shlex.quote(sweep.UNIT + '-setup-*'), shlex.quote(unit + '.service'), f'{sweep.RUNTIME}/setup-{key}.json'
  live = (f'l=$(systemctl list-units --state=active,activating,deactivating,reloading --plain --no-legend {pattern}) '
          f'|| {{ echo LIST_FAILED; exit 0; }}')   # a failed listing is not an empty one
  return (f'{live}; for u in $(echo "$l" | cut -d" " -f1); do test "$u" = {mine} || sudo -n systemctl stop "$u"; done; '
          f'{live}; for u in $(echo "$l" | cut -d" " -f1); do test "$u" = {mine} || {{ echo "OTHER_SETUP_ACTIVE $u"; exit 0; }}; done; '
          f'm=$({shlex.quote(f"{sweep.RUNTIME}/venv/bin/python")} -c {shlex.quote(code)} 2>/dev/null) || m=none; '
          f'case "$m" in {src}/*) ;; *) rm -f {marker}; test ! -e {marker} || {{ echo MARKER_STUCK; exit 0; }};; esac; echo VENV_CHECKED')


PROBE = ('import json,subprocess,sys\n'
         'pre,units=sys.argv[1],sys.argv[2:];res=[]\n'
         'for c,u in enumerate(units):\n'
         ' try:t=open("%s-%d.log"%(pre,c),errors="replace").read()\n'
         ' except OSError:t=""\n'
         ' L=t.splitlines();o={"done":"EVAL_HOST_DONE" in L}\n'
         ' o["phase"]=([x for x in L if x.startswith("EVAL_PHASE=")] or [""])[-1][11:]\n'
         ' o["last"]=[x[:200] for x in L if x.startswith(("CHUNK_GRADED","CHUNK_GENERATED","ENGINE_READY","CONVERTED",'
         '"EVAL_TODO","JUDGE_SELFTEST","EVAL_FAILED","GRADE_FAILED"))][-3:]\n'
         ' o["active"]=subprocess.run(["systemctl","is-active","--quiet",u]).returncode==0\n'
         ' if not o["active"] and not o["done"]:o["tail"]=t[-1200:]\n'
         ' res.append(o)\n'
         'print(json.dumps(res))')


class Controller(sweep.Supervisor):

  def __init__(self, commit=None):
    super().__init__()
    self.pinned = commit
    if commit and self.state.get('commit') != commit:
      if self.state.get('commit'):
        sweep.log(f'pinned commit {self.state["commit"][:12]} -> {commit[:12]}')
      self.state['commit'] = commit
    # nothing to prepare: problems.jsonl is in the clone and stage() copies the fixtures DB
    self.state['prepare'] = dict(status='READY', note='no preparation; stage() copies the holdout fixtures DB')
    labels = set(eval_labels())
    for k in [k for k, e in self.state['evals'].items() if k not in labels and e['status'] in ('PENDING', 'FAILED')]:
      sweep.log(f'label {k} is no longer in ARMS: dropped from the queue')   # checkpoint() would raise on it every tick
      self.state['evals'].pop(k)

  def adopt_protocol(self):
    """Before the loop (never in a dry run): a state written under another protocol.json is archived first."""
    old = self.state.get('protocol_sha256')
    if old and old != PROTOCOL_SHA:
      self.archive_protocol(old)
    self.state['protocol_sha256'] = PROTOCOL_SHA

  def archive_protocol(self, old):
    """protocol.json changed: results of the old protocol are kept aside (state and results/<old sha12>/), every label starts
    over under the new one, and engines of an in-flight attempt are stopped before the next launch."""
    self.state.setdefault('previous_protocols', {})[old] = dict(evals=self.state['evals'], archived_at=time.time())
    self.state['evals'] = {k: dict(status='PENDING', session=None, failures=0) for k in eval_labels()}
    results = RUN / 'results'
    for f in sorted(results.glob('eval-*.json')):
      (results / old[:12]).mkdir(parents=True, exist_ok=True)
      f.rename(results / old[:12] / f.name)
    for p in self.live():
      a = p.get('attempt') or {}
      p['leftover_units'] = list(p.get('leftover_units') or []) + list(a.get('units') or [])
      if p.get('eval') or a:
        p.update(eval=None, attempt=None, phase='READY' if p['phase'] == 'EVAL' else p['phase'])
    sweep.log(f'protocol {old[:12]} -> {PROTOCOL_SHA[:12]}: earlier results archived, all labels pending again')

  # ---------------------------------------------------------------- identity
  def commit(self):
    if not self.pinned:
      raise RuntimeError('no --commit given: refusing to clone')
    return self.pinned

  def src(self):
    return f'{sweep.HOST_BASE}/src/{self.commit()[:12]}-cfeval'

  def eval_checkpoint(self, label):
    return checkpoint(label)

  def eval_out(self, label):
    return eval_out(label)

  def observe(self, p, state_name, **detail):
    """The base observe re-queues the label when Jobman has closed the claim, but drive() would go on dispatching on the
    placement (e.g. start the next label): stop its engines and park it in phase CLOSED, which drive() does not handle."""
    was_closed = bool(p.get('closed'))
    units = self.tracked_units(p)
    r = super().observe(p, state_name, **detail)
    if p.get('closed') and not was_closed and p.get('phase') != 'RELEASING':
      try:
        ok = self.stop_units(p, units)
      except Exception as e:  # pylint: disable=broad-except
        sweep.log(f'{p["session"]} claim closed; stopping engines failed: {e}')
        ok = False
      if not ok:   # chased by chase_orphans() on later ticks
        sweep.log(f'{p["session"]} claim closed; {len(units)} engine unit(s) not confirmed stopped: chasing them')
        self.state.setdefault('orphans', []).append(dict(tpu_name=p['tpu_name'], zone=p['zone'], node_id=p['node_id'], units=units,
                                                         since=time.time(), polled_at=time.time()))
      p.update(attempt=None, eval=None)
      for k in ('launching', 'leftover_units', 'drain_units'):
        p.pop(k, None)
      self.set_phase(p, 'CLOSED', closed_by=r.get('state'))
    return r

  def start_setup(self, p):
    """runtime/host_setup.sh installs every commit into the same runtime/venv and keeps each commit's ready marker, so after
    another commit's setup on this host (A, B, then A again) A's marker would lie: drop it unless the venv's maxtext is this
    clone's, then launch (idempotent)."""
    key, src = self.commit()[:16], self.src()
    unit = f'{sweep.UNIT}-setup-{key[:8]}'   # the base launch's unit name, saved first so a release can stop it
    p['setup_units'] = sorted(set(p.get('setup_units') or []) | {unit} | ({p['setup_unit']} if p.get('setup_unit') else set()))
    p['setup_unit'] = unit
    p.pop('setup_key', None)   # set only after a checked launch: until then every poll checks and launches again
    self.save()
    try:
      line = sweep.last_line(sweep.ssh(p, venv_check(key, src, unit), 0, timeout=180, check=False))
    except subprocess.TimeoutExpired:
      line = 'timed out'
    if line != 'VENV_CHECKED':
      raise RuntimeError(f'runtime check before setup did not pass ({line[:120]}); not launching setup')
    super().start_setup(p)
    p['setup_key'] = key

  def slice_ok(self, p):
    """The base drive asks the TPU API first; when that call fails, go on with the phase (its SSH checks and deadlines still
    apply, and an unreachable host is released by them) instead of stalling every poll."""
    try:
      return super().slice_ok(p)
    except Exception as e:  # pylint: disable=broad-except
      sweep.log(f'{p["session"]} TPU describe failed ({type(e).__name__}: {str(e)[-200:]}); polling the host anyway')
      return True

  def setup_status(self, p):
    """The base saves phase SETUP before launching setup and records setup_unit after: a restart or a timeout in between
    would raise KeyError on every poll; after a pin change the unit watched would be the old commit's. Launch it again
    (start_setup is idempotent) and report it running."""
    try:
      if 'setup_unit' not in p or p.get('setup_key') != self.commit()[:16]:
        self.ensure_src(p)   # a pin moved during SETUP: the new commit may not be cloned yet
        self.start_setup(p)
        return ['RUNNING relaunched'] * p['hosts']
      return super().setup_status(p)
    except Exception as e:  # pylint: disable=broad-except
      if time.time() - p['phase_at'] > sweep.SETUP_DEADLINE:   # the base releases a STOPPED setup
        return [f'STOPPED setup unreachable past the deadline: {type(e).__name__}: {e}'[:300]] * p['hosts']
      raise

  # ---------------------------------------------------------------- capacity: one unowned us-east5 v6e-8
  def usable(self):
    return [a for a in super().usable() if a == ACC]

  def wants_slot(self):
    return len(self.live()) < MAX_SLICES and super().wants_slot()

  def claim(self, rid, ident, node_id, acc, pool_exps):
    if acc != ACC or not ident.get('zone', '').startswith(f'{REGION}-'):
      raise ValueError(f'refusing {acc} in {ident.get("zone")}: this eval runs only {ACC} in {REGION}')
    return sweep.Supervisor.claim(self, rid, ident, node_id, acc, [])

  # ---------------------------------------------------------------- staging: the fixtures DB, from this machine
  def stage(self, p):
    want = PROTOCOL['fixtures_sha256']
    if sha256_file(FIXTURES_LOCAL) != want:
      raise RuntimeError(f'{FIXTURES_LOCAL} does not match fixtures_sha256')
    tmp = FIXTURES_HOST + '.staging'
    check = f'echo {shlex.quote(want + "  " + FIXTURES_HOST)} | sha256sum --check --status'
    if sweep.ssh(p, f'mkdir -p {shlex.quote(str(Path(FIXTURES_HOST).parent))} && {check}', 0, timeout=120, check=False).returncode:
      r = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', str(FIXTURES_LOCAL), f'{sweep.TPU_USER}@{p["tpu_name"]}:{tmp}',
                          f'--project={sweep.PROJECT}', f'--zone={p["zone"]}', '--worker=0', f'--ssh-key-file={sweep.SSH_KEY}', '--quiet'],
                         capture_output=True, text=True, timeout=1200)
      if r.returncode:
        raise RuntimeError(f'fixtures scp failed: {r.stderr[-600:]}')
      sweep.ssh(p, f'set -e; echo {shlex.quote(want + "  " + tmp)} | sha256sum --check --status; mv {shlex.quote(tmp)} '
                f'{shlex.quote(FIXTURES_HOST)}; {check}', 0, timeout=120)
    return True

  # ---------------------------------------------------------------- eval: eight engines on host 0
  def stop_units(self, p, units):
    """Stop these units on host 0 and confirm none is still active (True), else False."""
    if not units:
      return True
    q = ' '.join(shlex.quote(u) for u in units)
    code = (f'for u in {q}; do sudo -n systemctl stop "$u" 2>/dev/null; done; '
            f'for u in {q}; do s=$(systemctl show -p ActiveState --value "$u" 2>/dev/null) || s=unknown; '
            f'case "$s" in inactive|failed) ;; *) echo "STILL_ACTIVE $u $s";; esac; done; echo STOP_DONE')
    try:
      r = sweep.ssh(p, code, 0, timeout=300, check=False)
    except subprocess.TimeoutExpired:
      return False
    return sweep.last_line(r) == 'STOP_DONE' and 'STILL_ACTIVE' not in (r.stdout or '')

  def stop_leftovers(self, p):
    """Engines a timed-out launch or a protocol change may have left running: stopped before anything else starts."""
    left = list((p.get('launching') or {}).get('units') or []) + list(p.get('leftover_units') or [])
    if left:
      if not self.stop_units(p, left):
        p['stop_failures'] = p.get('stop_failures', 0) + 1
        if p['stop_failures'] >= MAX_STOP_FAILURES:
          self.release(p, f'{len(left)} leftover engine unit(s) not confirmed stopped {MAX_STOP_FAILURES} times')
        raise RuntimeError(f'could not confirm {len(left)} leftover engine unit(s) stopped; not launching')
      p['stop_failures'] = 0
      p.pop('launching', None)
      p.pop('leftover_units', None)
      self.save()

  def start_eval(self, p, label):
    if p['hosts'] != 1:
      raise RuntimeError(f'expected a one-host {ACC}, got {p["hosts"]} hosts')
    self.stop_leftovers(p)
    if p.get('setup_key') != self.commit()[:16]:   # the pin moved since this host's runtime was built: build it again first
      self.ensure_src(p)
      self.set_phase(p, 'SETUP')
      self.start_setup(p)
      return
    self.ensure_src(p)
    self.stage(p)   # one check: the fixtures DB is still on the host
    ckpt, compare = self.eval_checkpoint(label)
    src, attempt = self.src(), uuid.uuid4().hex[:8]
    work = f'{sweep.HOST_BASE}/eval/{label}'
    env = dict(REPO=src, RUNTIME=sweep.RUNTIME, HOST_BASE=sweep.HOST_BASE, LABEL=label, CKPT=ckpt, COMPARE='1' if compare else '',
               HOSTS=CHIPS, OUT_PREFIX=self.eval_out(label), EVAL_KEY=EVAL_KEY, MODEL_REVISION=sweep.SWEEP['model_revision'],
               FIXTURES=FIXTURES_HOST, PROTOCOL_SHA256=PROTOCOL_SHA, COMMIT=self.commit(), ATTEMPT=attempt, GRADE_WORKERS=8,
               HOME=f'/home/{sweep.TPU_USER}', PYTHONUNBUFFERED='1')
    units = [f'{sweep.UNIT}-eval-{label}-{attempt}-c{c}' for c in range(CHIPS)]
    log = f'{work}/run-{attempt}'
    prep = (f'mkdir -p {work}; d=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
            f'if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $d >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi; ')
    cmd = prep + '; '.join(sweep.systemd_run(u, ['bash', f'{src}/{RUN_EVAL}'], dict(env, WORKER=c, CHIP=c), f'{log}-{c}.log', work)
                           for c, u in enumerate(units))
    p['launching'] = dict(label=label, units=units, at=time.time())   # saved first: a timeout or restart can still stop them
    self.save()
    try:
      r = sweep.ssh(p, cmd, 0, timeout=300, check=False)
      out, err = r.stdout or '', r.stderr or ''
    except subprocess.TimeoutExpired:
      out, err = '', 'launch ssh timed out'
    started = {line.strip() for line in out.splitlines()} & set(units)
    if started != set(units):
      if self.stop_units(p, units):
        p.pop('launching', None)
      why = f'started {len(started)}/{CHIPS} engines for {label}: {(err or out)[-400:]}'
      self.note_failure(label, p, attempt, why)
      raise RuntimeError(why)
    p.pop('launching', None)
    p['probe_failures'] = 0
    self.state['evals'][label].update(status='PLACED', session=p['session'], checkpoint=ckpt, started_at=time.time())
    p.update(eval=label, attempt=dict(id=attempt, units=units, kind='eval', started_at=time.time(), log=log, src=src,
                                      commit=self.commit()))
    self.set_phase(p, 'EVAL', eval=label)
    self.observe(p, 'RUNNING', phase='EVAL', eval=label)

  def check_eval(self, p):
    label, a = p['eval'], p['attempt']
    try:
      r = sweep.ssh(p, f'python3 -c {shlex.quote(PROBE)} {shlex.quote(a["log"])} ' + ' '.join(a['units']), 0, timeout=120, check=False)
      outs = json.loads(sweep.last_line(r))
      assert isinstance(outs, list) and len(outs) == CHIPS
    except (subprocess.TimeoutExpired, ValueError, AssertionError) as e:
      p['last_poll'] = dict(probe_error=f'{type(e).__name__}: {e}'[-300:])
      p['probe_failures'] = p.get('probe_failures', 0) + 1
      outs = []
    else:
      p['last_poll'] = [{k: v for k, v in o.items() if k != 'tail'} for o in outs]
      p['probe_failures'] = 0
    if outs and all(o.get('done') for o in outs):
      try:
        self.finish_eval(p, label, a)
      except Exception as e:  # pylint: disable=broad-except
        if time.time() - a['started_at'] <= EVAL_DEADLINE:
          raise
        self.fail_eval(p, f'finishing failed past the deadline: {type(e).__name__}: {e}'[:400])
      return
    if p.get('probe_failures', 0) >= MAX_PROBE_FAILURES:
      why = f'host 0 did not answer the eval probe {MAX_PROBE_FAILURES} times in a row'
      e = self.state['evals'][label]
      e['failures'] = e.get('failures', 0) + 1
      e.setdefault('history', []).append(dict(at=time.time(), session=p['session'], attempt=a['id'], why=why))
      self.release(p, why)
      return
    dead = [c for c, o in enumerate(outs) if o.get('active') is False and not o.get('done')]
    if dead:
      o = outs[dead[0]]
      self.fail_eval(p, f'engine {dead[0]} stopped in {o.get("phase")}: {o.get("tail", "")[-700:]}')
    elif time.time() - a['started_at'] > EVAL_DEADLINE:
      self.fail_eval(p, f'eval attempt over {EVAL_DEADLINE // 3600} h')

  def finish_eval(self, p, label, a):
    here = f'{a.get("src") or self.src()}/{REL}/eval'   # the clone the engines ran (a restart may have moved the pin)
    try:
      r = sweep.ssh(p, f'python3 {here}/aggregate_code.py {self.eval_out(label)} {label} {here}/protocol.json {here}/problems.jsonl '
                       f'{shlex.quote(self.state["evals"][label]["checkpoint"])}', 0, timeout=900, check=False)
      line, err = sweep.last_line(r), (r.stderr or '')[-300:]
    except subprocess.TimeoutExpired:
      line, err = '', 'aggregate ssh timed out'
    if not line.startswith('SUMMARY '):
      self.fail_eval(p, f'aggregate: {line[:300] or err}')   # the next attempt finds every chunk done and aggregates again
      return
    summary = json.loads(line[8:])
    e = self.state['evals'][label]
    if summary.get('conversion_checkpoints') != [e.get('checkpoint')]:
      self.fail_eval(p, f'aggregate: conversions {summary.get("conversion_checkpoints")} are not of {e.get("checkpoint")}')
      return
    commits = summary.get('commits') or []
    summary.update(checkpoint=e.get('checkpoint'), commit=commits[0] if len(commits) == 1 else None, mixed_commits=len(commits) > 1,
                   aggregated_by_commit=a.get('commit') or self.commit(), out_prefix=self.eval_out(label), attempt=a['id'],
                   where=f'{p["tpu_name"]} ({p["zone"]}, {p["accelerator"]}), {CHIPS} engines')
    sweep.atomic(RUN / 'results' / f'eval-{label}.json', summary)
    e.update(status='DONE', session=None, finished_at=time.time(),
             summary={k: summary.get(k) for k in ('pass_at_1', 'pass_at_1_se', 'pass_at', 'format_valid', 'truncated', 'statuses',
                                                  'mean_completion_tokens')})
    sweep.log(f'eval {label} DONE: pass@1 {summary["pass_at_1"]:.4f} (se {summary["pass_at_1_se"]:.4f}), '
              f'pass@{summary["samples_per_problem"]} {summary["pass_at"][str(summary["samples_per_problem"])]["mean"]:.4f}, '
              f'valid {summary["format_valid"]:.3f}, trunc {summary["truncated"]:.3f}, {summary["statuses"]}')
    p.update(eval=None, attempt=None)
    self.set_phase(p, 'READY')
    # the converted model (~16 GB) stayed on the host for all eight engines; free it unless an engine still holds the label
    d = f'{sweep.HOST_BASE}/eval/{label}/{PROTOCOL_SHA[:12]}'
    try:
      sweep.ssh(p, f'( flock -n -x 9 && rm -rf {d}/model-* ) 9>{d}/.inuse; true', 0, timeout=300, check=False)
    except subprocess.TimeoutExpired:
      sweep.log(f'{p["session"]} could not remove the converted model of {label} (ssh timed out); run_eval.sh frees it when disk is short')

  def note_failure(self, label, p, attempt, why):
    """A failed launch counts like a failed attempt (the label turns FAILED after MAX_EVAL_FAILURES)."""
    e = self.state['evals'][label]
    e['failures'] = e.get('failures', 0) + 1
    e.setdefault('history', []).append(dict(at=time.time(), session=p['session'], attempt=attempt, why=why[:600]))
    if e['failures'] >= sweep.MAX_EVAL_FAILURES:
      e['status'] = 'FAILED'
    self.save()

  def fail_eval(self, p, why):
    if not self.stop_units(p, p['attempt']['units']):
      p['stop_failures'] = p.get('stop_failures', 0) + 1
      if p['stop_failures'] >= MAX_STOP_FAILURES:   # e.g. sudo refused: give the slice back (release drains first)
        e = self.state['evals'][p['eval']]
        e['failures'] = e.get('failures', 0) + 1
        e.setdefault('history', []).append(dict(at=time.time(), session=p['session'], attempt=p['attempt']['id'], why=why[:600]))
        self.release(p, f'engines of {p["eval"]} not confirmed stopped {MAX_STOP_FAILURES} times: {why[:200]}')
        return
      raise RuntimeError(f'could not confirm the engines of {p["eval"]} stopped; failing it later ({why[:200]})')
    p['stop_failures'] = 0
    p['attempt'] = dict(p['attempt'], units=[])   # the base method stops units per host index; all eight run on host 0
    super().fail_eval(p, why)

  def requeue(self, label):
    """A label whose placement ended goes back to the queue, unless it has used up its attempts."""
    if label:
      e = self.state['evals'][label]
      e.update(status='FAILED' if e.get('failures', 0) >= sweep.MAX_EVAL_FAILURES else 'PENDING', session=None)

  @staticmethod
  def tracked_units(p):
    return (list((p.get('attempt') or {}).get('units') or []) + list((p.get('launching') or {}).get('units') or [])
            + list(p.get('leftover_units') or []) + list(p.get('drain_units') or [])
            + (sorted(set(p.get('setup_units') or []) | {p['setup_unit']}) if p.get('phase') == 'SETUP' and p.get('setup_unit') else []))

  def release(self, p, why):
    """Stop the engines, then give the slice back. Engines not confirmed stopped keep the claim (phase DRAINING, retried each
    poll) until they are, the slice is gone, or DRAIN_DEADLINE passes, so no other placement starts while they may run.
    The label is requeued (or FAILED at its limit) before anything is saved."""
    units, label = self.tracked_units(p), p.get('eval')   # in SETUP, the installer too
    if why.startswith('setup failed'):   # the base SETUP failure or deadline: do not reclaim this slot at once
      self.state['pool_skip'][p['resource_id']] = time.time() + SLOT_COOLDOWN
    try:
      ok = self.stop_units(p, units)
    except Exception:  # pylint: disable=broad-except  (a gone slice has nothing left to stop)
      ok = False
    self.requeue(label)
    p['eval'] = None
    if p.get('attempt'):
      p['attempt'] = dict(p['attempt'], units=[])
    for k in ('launching', 'leftover_units'):
      p.pop(k, None)
    if not ok:
      if p['phase'] != 'DRAINING':
        sweep.log(f'{p["session"]} release: {len(units)} engine unit(s) not confirmed stopped; draining first ({why[:200]})')
        p.update(drain_units=units, drain_since=time.time())
        self.set_phase(p, 'DRAINING', release_reason=why)
      return
    p.pop('drain_units', None)
    super().release(p, why)

  def drive(self, p):
    now = time.time()
    if p['phase'] in ('CLONE', 'WAIT_PREPARE', 'READY') and now - p['phase_at'] > sweep.SETUP_DEADLINE:   # e.g. clone or scp failing
      self.state['pool_skip'][p['resource_id']] = now + SLOT_COOLDOWN   # capacity() skips this slot meanwhile
      self.release(p, f'{p["phase"]} not done after {sweep.SETUP_DEADLINE // 3600} h: {(p.get("error") or {}).get("error", "")[-200:]}')
      return
    if p['phase'] != 'DRAINING':
      return super().drive(p)
    if now - p.get('polled_at', 0) < POLL_EVERY:
      self.observe(p, 'RUNNING', phase='DRAINING')
      return
    p['polled_at'] = now
    try:
      gone = self.slice_ok(p) is False
    except Exception as e:  # pylint: disable=broad-except  (an API error is not evidence either way; the deadline still applies)
      sweep.log(f'{p["session"]} draining: slice check failed: {e}')
      gone = False
    late = now - p['drain_since'] > DRAIN_DEADLINE
    stopped = not gone and not late and self.stop_units(p, p['drain_units'])
    if gone or late or stopped:
      if not stopped:   # the claim goes, the unit names stay: chase_orphans tries until the VM is gone or replaced
        self.state.setdefault('orphans', []).append(dict(tpu_name=p['tpu_name'], zone=p['zone'], node_id=p['node_id'],
                                                         units=p['drain_units'], since=now, polled_at=now))
      p.pop('drain_units', None)
      sweep.Supervisor.release(self, p, f'{p.get("release_reason")} ({"slice gone" if gone else "drain deadline" if late else "engines stopped"})')
    else:
      self.observe(p, 'RUNNING', phase='DRAINING')

  def tick(self):
    self.chase_orphans()   # first, so the base tick's save keeps what it changed
    super().tick()

  def chase_orphans(self):
    """Engines of a placement whose claim Jobman closed while they were not confirmed stopped: stop them until confirmed, the
    slice is gone, or DRAIN_DEADLINE passes (no claim to keep any more)."""
    keep, now = [], time.time()
    for o in self.state.get('orphans', []):
      if now - o.get('polled_at', 0) < POLL_EVERY:
        keep.append(o)
        continue
      o['polled_at'] = now
      try:
        alive = sweep.describe(o['tpu_name'], o['zone'])
        done = not alive or str(alive.get('id')) != o['node_id'] or self.stop_units(o, o['units'])
      except Exception as e:  # pylint: disable=broad-except
        sweep.log(f'orphan engines on {o["tpu_name"]}: {e}')
        done = False
      if done or now - o['since'] > ORPHAN_DEADLINE:
        sweep.log(f'orphan engines on {o["tpu_name"]}: {"stopped or gone" if done else "given up (no eval unit runs this long)"}')
      else:
        keep.append(o)
    if keep or self.state.get('orphans'):
      self.state['orphans'] = keep

  # ---------------------------------------------------------------- status and loop
  def write_status(self, life):
    live, evals = self.live(), self.state.get('evals', {})
    if self.all_done():
      phase = 'DONE'
    else:
      phase = ','.join(sorted({p['phase'] for p in live})) or ('PENDING_CAPACITY' if self.eval_todo() else 'WAITING_FOR_CHECKPOINTS')
    keys = sweep.PLACEMENT_KEYS
    sweep.atomic(sweep.STATUS_PATH, dict(
        at=time.time(), experiment=EXP, lifecycle=life, commit=self.state.get('commit'), protocol_sha256=PROTOCOL_SHA,
        schema=PROTOCOL['schema'], phase=phase,
        progress=dict(completed=sum(e['status'] == 'DONE' for e in evals.values()), total=len(evals), unit='labels'),
        live_placements=len(live), prepare={k: v for k, v in self.state['prepare'].items()}, pool=self.pool_note, runs={},
        evals={k: {x: e.get(x) for x in ('status', 'failures', 'summary', 'session', 'checkpoint')} for k, e in evals.items()},
        placements=[{k: p.get(k) for k in keys} for p in live],
        recent_closed=[{k: p.get(k) for k in keys} for p in self.state['placements'].values()
                       if p.get('closed') and time.time() - p['closed'] < 6 * 3600]))

  def require_active(self):
    """Exit 2 (no restart: RestartPreventExitStatus) when Jobman is not ACTIVE and nothing is placed; with placements, the loop
    runs on and the base tick releases them (no new claims), then exits here."""
    life = self.lifecycle()
    if life != 'ACTIVE' and not self.live() and not self.state.get('orphans'):
      sweep.log(f'Jobman lifecycle of {EXP} is {life}, not ACTIVE, and nothing is placed: register it or set it ACTIVE, then start the unit')
      raise SystemExit(2)
    return life

  def run(self):
    sweep.log(f'Starting {EXP}: protocol {PROTOCOL_SHA[:12]} ({PROTOCOL["schema"]}), commit {self.commit()[:12]}, labels {eval_labels()}')
    self.require_active()
    try:
      while True:
        try:
          life = self.require_active()   # a PAUSE (or COMPLETED) mid-run: the base tick releases the slice, then the loop ends
          self.tick()
          if self.all_done() and not self.live() and not self.state.get('orphans'):
            evals = self.state['evals']
            life = self.lifecycle()   # fresh: a pause during this tick must not be overwritten with COMPLETED
            if life != 'ACTIVE':
              sweep.log(f'Jobman lifecycle is {life}: nothing placed, stopping')
              raise SystemExit(2)
            if all(e['status'] == 'DONE' for e in evals.values()):
              sweep.jobman('lifecycle', experiment=EXP, state='COMPLETED',
                           note=f'All {len(evals)} labels evaluated (protocol {PROTOCOL_SHA[:12]}): results in {RUN / "results"}')
              self.write_status('COMPLETED')
            else:   # a FAILED label needs a person: stay ACTIVE, stop the loop (the harness sees the unit stopped)
              sweep.log(f'stopping with FAILED labels: {[k for k, e in evals.items() if e["status"] == "FAILED"]}')
            return
        except Exception as exc:  # pylint: disable=broad-except
          sweep.log(f'Controller tick failed: {type(exc).__name__}: {exc}')
        time.sleep(sweep.TICK)
    finally:
      if self.agent:
        self.agent.close()


def register():
  import yaml  # pylint: disable=import-outside-toplevel
  from jobman.board import BoardRegistry, default_registry_path  # pylint: disable=import-outside-toplevel
  from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
  from jobman.database import Database  # pylint: disable=import-outside-toplevel
  db = Database()
  entry = dict(id=EXP, title='Gemma 4 E4B · Open-R1 Codeforces SFT · held-out Codeforces eval (provisional protocol)',
               task_kind='inference', portable_task=str(Path(__file__).resolve()), compatible_accelerators=[ACC],
               allowed_regions=[REGION], artifact_buckets={REGION: [BUCKET]}, assigned_resource_ids=[],
               checkpoint_id=f'google/gemma-4-E4B@{sweep.SWEEP["model_revision"]}')
  with request_lock(db.root):
    registry = default_registry_path(db)
    original = registry.read_text()
    data = yaml.safe_load(original)
    if not any(row['id'] == EXP for row in data['experiments']):
      data['experiments'].append(entry)
      BoardRegistry.model_validate(data)
      RUN.mkdir(parents=True, exist_ok=True)
      (RUN / 'control-board.before-register.yaml').write_text(original)
      staging = registry.with_suffix('.yaml.cfeval-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  # read before register_experiment_shards, which creates an ACTIVE lifecycle row when none exists; a rerun never undoes a
  # later PAUSED or COMPLETED
  before = db.experiment_states().get(EXP)
  db.register_experiment_shards(EXP, ['eval'])
  if before is None:
    db.set_experiment_lifecycle(EXP, 'ACTIVE', note=(
        f'Held-out Codeforces eval (protocol {PROTOCOL["schema"]} {PROTOCOL_SHA[:12]}, provisional) of the Codeforces SFT '
        f'checkpoints {eval_labels()} on one {ACC} in {REGION}; outputs in {BUCKET}. Local status: {sweep.STATUS_PATH}'))
  row = db.experiment_states().get(EXP)   # a sqlite3.Row (index by key; it has no .get)
  print(f'Jobman: {EXP} registered; lifecycle {row["lifecycle"] if row is not None else None}')


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('action', choices=('register', 'labels', 'candidates', 'run'))
  ap.add_argument('--commit', help='full SHA of the pushed commit the hosts clone (required for run)')
  args = ap.parse_args()
  configure()
  local = verify_local()
  if local:
    ap.error('; '.join(local))
  if args.action == 'register':
    register()
  elif args.action == 'labels':
    print(json.dumps({label: dict(checkpoint=(checkpoint(label) or [None])[0], out=eval_out(label)) for label in eval_labels()},
                     indent=1))
  elif args.action == 'candidates':
    controller = Controller()
    controller.capacity(dry=True)
    print(json.dumps(dict(pool=controller.pool_note, verdicts=controller.verdicts), indent=1))
  else:
    if not args.commit:
      ap.error('run needs --commit <full SHA of the pushed commit>: hosts clone exactly that commit')
    problems = verify_commit(args.commit)
    if problems == [FETCH_FAILED]:   # GitHub unreachable: fine for a commit an earlier start verified, else retry later (exit 1)
      state = json.loads(sweep.STATE_PATH.read_text()) if sweep.STATE_PATH.exists() else {}
      if state.get('verified_commit') != args.commit:
        print(f'eval_codeforces.py: {FETCH_FAILED}; exiting 1 so systemd retries', file=sys.stderr)
        raise SystemExit(1)
      offline = verify_commit(args.commit, online=False)   # the local checks still apply (e.g. protocol.json edited since)
      if offline:
        ap.error('; '.join(offline))
      sweep.log(f'{FETCH_FAILED}; {args.commit[:12]} was verified at an earlier start and passes the local checks')
    elif problems:
      ap.error('; '.join(problems))
    controller = Controller(args.commit)
    controller.state['verified_commit'] = args.commit
    if controller.require_active() == 'ACTIVE':   # a refused start changes nothing; a winding-down one archives nothing
      controller.adopt_protocol()
    controller.save()
    controller.run()


if __name__ == '__main__':
  main()
