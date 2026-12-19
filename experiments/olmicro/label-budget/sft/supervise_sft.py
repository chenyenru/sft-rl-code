#!/usr/bin/env python3
"""OLMicro-2.7B SFT launcher (plan item olmicro-27b-sft-b20k; design doc "OLMicro SFT-then-RLVR under a label budget").

The openr1-sftrl SFT supervisor (experiments/gemma4-e4b/openr1-sftrl/supervisor.py, through the unpacked 60K launcher's
pattern) with the OLMicro pieces swapped in:
  - hosts clone sft-rl-code at PIN and check out third_party/maxtext at FORK (sft-rl/olmicro-proto, with the
    olmicro-2.7b preset); the worker files and runtime scripts are staged over the clone from this working tree;
  - runtime: label-budget/runtime/host_setup.sh (transformers 5.15.1, the 2.7B tokenizer, no BOS / eos 100257 checks);
  - base checkpoint: label-budget/runtime/prepare_base.sh + convert_base.py on worker 0 (CPU), create-once in this
    region's bucket, unscanned fp32;
  - data: the olmicro-pool SFT file (recipe train_jsonl_name / train_jsonl_sha256) from this region's bucket;
  - worker: run_sft.py / batch_checks.py with SFT_MODEL_NAME=olmicro-2.7b, SFT_EOS_ID=100257, SFT_BOS_ID=none;
  - one run per learning rate in the recipe; packing off; evals off (a separate eval launcher reads the checkpoints).
Training reads and writes only the bucket of the region it runs in (OLMICRO_SFT_REGION).

  supervise_sft.py candidates | run | register
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import time

HERE = Path(__file__).resolve().parent
LB = HERE.parent
REPO = LB.parents[2]
E4B = REPO / 'experiments/gemma4-e4b/openr1-sftrl'
sys.path.insert(0, str(E4B))
import supervisor as sweep  # noqa: E402

# OLMICRO_SFT_RECIPE: a recipe file name in this folder (default the B=20K label-budget recipe); e.g.
# recipe-olmicro27b-sft-science.json (user 2026-12-06 'do the science run with olmicro'). Its "experiment" names the runs,
# the run folder and the bucket prefixes; set OLMICRO_SFT_EXPERIMENT too, so the Jobman experiment differs per recipe.
_RECIPE_NAME = os.getenv('OLMICRO_SFT_RECIPE', '').strip() or 'recipe-olmicro27b-sft-b20k.json'
if '/' in _RECIPE_NAME or not _RECIPE_NAME.startswith('recipe-') or not _RECIPE_NAME.endswith('.json'):
  raise SystemExit(f'OLMICRO_SFT_RECIPE={_RECIPE_NAME!r}: expected a recipe-*.json file name in {HERE}')
RECIPE_PATH = HERE / _RECIPE_NAME
RECIPE = json.loads(RECIPE_PATH.read_text())
NAME = RECIPE['experiment']
PIN = 'c2eeacf2933f4a12d3d87f94bf9d833f4e4d4774'      # sft-rl-code commit cloned on hosts (tracked.py, chat template)
FORK = '543a9ca844ace2492bd652cb9ddec29a04f4e0b5'     # chenyenru/maxtext sft-rl/olmicro-proto: olmicro-2.7b preset
REVISION = RECIPE['model_revision']
REGIONS = {'us-east5': ('rebecca_east5', ['us-east5-a', 'us-east5-b', 'us-east5-c']),
           'europe-west4': ('rebecca_europe_west4', ['europe-west4-a', 'europe-west4-b']),
           'us-central1': ('rebecca_central1', ['us-central1-a', 'us-central1-b', 'us-central1-c'])}   # user 2026-12-06: run on the five central1-b v6e-32
REGION = os.getenv('OLMICRO_SFT_REGION', 'europe-west4')
BUCKET, ZONES = REGIONS[REGION]
EXPERIMENT = os.getenv('OLMICRO_SFT_EXPERIMENT', f'olmicro27b-label-budget-sft-{REGION}')   # one Jobman experiment per region
PREFIX = f'gs://{BUCKET}/olmicro-label-budget'
CKPT = f'gs://{BUCKET}/afterpretraining/olmicro-2.7b/base-maxtext-{REVISION[:8]}-unscanned'
DATA_URI = f'{PREFIX}/data/{RECIPE["train_jsonl_name"]}'
HOST_BASE = f'/home/{sweep.TPU_USER}/olmicro-sft'
RUNTIME = f'{HOST_BASE}/runtime'
SETUP_KEY = f'{PIN[:8]}-{FORK[:8]}-{REVISION[:8]}'
CONVERT_UNIT = 'olmsft-convert'
ACCELERATORS = ['v6e-32', 'v5p-64', 'v5p-32', 'v6e-8', 'v5p-8'] if REGION == 'us-east5' else ['v6e-32', 'v6e-8']
# OLMICRO_SFT_ACCS: comma-separated subset of ACCELERATORS to claim (e.g. 'v6e-32' keeps an LR sweep on one type)
if os.getenv('OLMICRO_SFT_ACCS', '').strip():
  _accs = [x.strip() for x in os.environ['OLMICRO_SFT_ACCS'].split(',')]
  if not set(_accs) <= set(ACCELERATORS):
    raise SystemExit(f'OLMICRO_SFT_ACCS {_accs} not a subset of {ACCELERATORS}')
  ACCELERATORS = [a for a in ACCELERATORS if a in _accs]
RUN_DIR = LB / 'runs' / f'{NAME}-{REGION}'   # state per region: placements and base_ready never cross regions
# v6e-8 (one host, FSDP 8, one 17,408-token sequence per chip): XLA's windowed einsum for the FSDP all-gather and
# reduce-scatter sinks each layer's weight-gradient loop late, so every layer's activations stay live. An ahead-of-time
# compile of this SFT step on a v6e-8 topology (2026-12-10, user goal 'work until OLMicro 2.7b v6e-8 work for SFT and RL
# Zero') needed 33.58 GB of temporaries (over the 31.24 GB chip) with it on and 11.61 GiB with it off. Same math, different
# schedule; the multi-host layouts keep their environment unchanged. The RL launcher sets the same flags
# (label-budget/rl/rl_host.sh).
V6E8_NO_WINDOWED_EINSUM = {'v6e-8'}
NO_WINDOWED_EINSUM = ('--xla_tpu_enable_windowed_einsum_for_reduce_scatter=false '
                      '--xla_tpu_enable_windowed_einsum_for_all_gather=false')
E4B_WORKER = 'experiments/gemma4-e4b/openr1-sftrl/sft'
# OLMICRO_SFT_CLAIM_ALLOW: one approved resource id (or several, comma-separated) that this supervisor may claim although
# Jobman assigns it to the stopped e4b-sweep experiment (no reservation of any kind, no other owner). Jobman refuses a claim on such a
# slot from any other experiment, so that one claim is filed under e4b-sweep, as claim_slot.py does for the RL driver
# (OLMICRO_CLAIM_ALLOW). Only ids in SWEEP_SLOTS_APPROVED are honoured; set the variable on the approved process only.
# User 2026-12-10 'Go ahead. Work until ... v6e-8 work for SFT and RL Zero', answering whether the v6e-8 smoke may use
# us-east5-b-v6e8-two-20261203:1 (asked for the Qwen smoke, which the user then switched to OLMicro-2.7B; the RL fit smoke
# used the slot on the same reading).
E4B_SWEEP_EXPERIMENT = sweep.EXPERIMENT_ID    # read before configure() points sweep.EXPERIMENT_ID at this launcher's own
SWEEP_SLOTS_APPROVED = {'us-east5-b-v6e8-two-20261203:1'}
_allow = os.getenv('OLMICRO_SFT_CLAIM_ALLOW', '').strip()
SWEEP_SLOTS = {x.strip() for x in _allow.split(',')} if _allow else set()
if '' in SWEEP_SLOTS or not SWEEP_SLOTS <= SWEEP_SLOTS_APPROVED:
  raise SystemExit(f'OLMICRO_SFT_CLAIM_ALLOW={_allow!r}: only {sorted(SWEEP_SLOTS_APPROVED)} are approved')


CANON_LAYOUTS = {}   # supervisor.LAYOUTS before configure() filters it (a pin's source layout may be disabled)


def run_name(lr):
  return f'{NAME}-lr{lr:g}'


# OLMICRO_SFT_LRS: comma-separated learning rates allowed to train (default: all in the recipe), e.g. "4e-5"
_LRS = os.getenv('OLMICRO_SFT_LRS', '').strip()
ALLOWED_RUNS = {run_name(float(x)) for x in _LRS.split(',')} if _LRS else {run_name(lr) for lr in RECIPE['learning_rates']}
if not ALLOWED_RUNS <= {run_name(lr) for lr in RECIPE['learning_rates']}:
  raise SystemExit(f'OLMICRO_SFT_LRS {_LRS!r} names a learning rate not in the recipe')
# OLMICRO_SFT_MAX_SLICES: training slices held at once (default 1; user 2026-12-03 'Parallel, cap 370': 4)
MAX_SLICES = int(os.getenv('OLMICRO_SFT_MAX_SLICES', '1'))
if MAX_SLICES < 1:
  raise SystemExit('OLMICRO_SFT_MAX_SLICES must be >= 1')

# OLMICRO_SFT_YIELD_TO: one or more rl_driver.py out dirs, comma-separated (user 2026-12-04 'let lr 4e-5 finish first.
# and then prioritize rl-zero'; 2026-12-07 'we want to finish rl-zero for olmicro 2.7b first', with four RL-Zero drivers).
# While a live `python rl_driver.py STAGE OUT ...` process has one of those OUTs and holds no claim (its state.json has
# "open": null, or does not exist yet: a fresh driver writes it on its first claim), no new claim or run start on
# OLMICRO_SFT_YIELD_ACCS (default v6e-32): a run already training finishes, then its slice is released. An unreadable
# state.json, one without "open", or a failure to read /proc does not count as waiting. Not covered (Codex
# c20261204-014005, c20261204-014222): a claim already chosen when the driver starts waiting during capacity()'s
# lookups, and a launch already past the start_train recheck (ensure_src's ssh work) when it does.
YIELD_TO = [os.path.realpath(x.strip()) for x in os.getenv('OLMICRO_SFT_YIELD_TO', '').split(',') if x.strip()]
YIELD_ACCS = {x for x in os.getenv('OLMICRO_SFT_YIELD_ACCS', 'v6e-32').split(',') if x}


def rl_driver_out(pid):
  """The OUT argument of a `python [opts] .../rl_driver.py STAGE OUT ...` process, resolved against its cwd, or None."""
  try:
    argv = Path('/proc', pid, 'cmdline').read_bytes().decode(errors='replace').rstrip('\0').split('\0')
    cwd = os.readlink(f'/proc/{pid}/cwd')
  except OSError:
    return None
  if not argv or not os.path.basename(argv[0]).startswith('python'):
    return None
  for k in range(1, min(len(argv), 4)):   # the script, after up to two interpreter options (e.g. -u, -I)
    if os.path.basename(argv[k]) == 'rl_driver.py':
      try:
        return os.path.realpath(os.path.join(cwd, argv[k + 2])) if len(argv) > k + 2 else None
      except (OSError, ValueError):
        return None
    if not argv[k].startswith('-'):
      return None
  return None


def rl_waiting():
  """True when any OLMICRO_SFT_YIELD_TO driver is live and holds no claim."""
  return any(one_waiting(out) for out in YIELD_TO)


def one_waiting(out):
  try:
    d = json.loads(Path(out, 'state.json').read_text())
    if not isinstance(d, dict) or 'open' not in d or d['open'] is not None:
      return False
  except FileNotFoundError:
    pass   # a fresh driver: waiting if its process is live
  except Exception:  # pylint: disable=broad-except
    return False
  try:
    pids = [d.name for d in Path('/proc').iterdir() if d.name.isdigit()]
  except OSError:
    return False
  return any(rl_driver_out(pid) == out for pid in pids)

class Supervisor(sweep.Supervisor):
  def __init__(self):
    super().__init__()
    self.state['commit'] = PIN
    self.state.setdefault('base_ready', None)    # the checkpoint prefix verified, so a revision change re-checks
    if RECIPE.get('train_jsonl_sha256'):
      self.state['prepare'] = dict(status='READY', stats={
          'sft': {'rows': RECIPE['training_rows'], 'problems': RECIPE['training_rows']},
          'sha256': {'sft_train_jsonl': RECIPE['train_jsonl_sha256']}})
    else:
      self.state['prepare'] = dict(status='WAITING_DATA')

  # ---- approved e4b-sweep slots (OLMICRO_SFT_CLAIM_ALLOW) ------------------------------------------------------------
  @staticmethod
  def _e4b_assigned(r):
    """True for an approved slot whose one owner is a plain e4b-sweep assignment: the board shows an assignment as
    reservation kind ASSIGNMENT naming the assigned experiment, with no job or run. Any other kind (a central reservation,
    a workload job) or experiment is False."""
    res = r.get('reservation') or {}
    return (r.get('resource_id') in SWEEP_SLOTS and r.get('assigned_experiment_id') == E4B_SWEEP_EXPERIMENT
            and res.get('kind') == 'ASSIGNMENT' and res.get('experiment_id') == E4B_SWEEP_EXPERIMENT
            and not res.get('job_id') and not res.get('run_id'))

  def board(self):
    """The Jobman board, with each approved slot that _e4b_assigned() shown unassigned, so capacity() considers it; any
    other row is returned as it is (never claimable through this path). The ids borrowed on the latest read are kept in
    self._borrowed for probe_slot() and claim()."""
    rows = super().board()
    self._borrowed = set()
    if not SWEEP_SLOTS:
      return rows
    out = []
    for r in rows:
      if self._e4b_assigned(r):
        r = dict(r, assigned_experiment_id=None, reservation=dict(r['reservation'], experiment_id=None))
        self._borrowed.add(r['resource_id'])
      out.append(r)
    return out

  def probe_slot(self, rid, acc, central, allowed):
    # a borrowed slot is refused by a central reservation of anyone (this launcher's own experiment included): the claim
    # goes under e4b-sweep, so no reservation can make it ours
    return super().probe_slot(rid, acc, central, set() if rid in getattr(self, '_borrowed', set()) else allowed)

  def claim(self, rid, ident, node_id, acc, pool_exps):
    if rid not in getattr(self, '_borrowed', set()):   # an approved slot free by the ordinary rules: ordinary claim
      return super().claim(rid, ident, node_id, acc, pool_exps)
    # board() reads a copy cached up to ~100 s: re-read the board now, and borrow only if the row is still a plain
    # e4b-sweep assignment. Unassigned meanwhile: the ordinary claim under this launcher's experiment. Anything else:
    # refused before any claim (capacity() skips the slot on this prefix).
    try:
      with sweep.urllib.request.urlopen(sweep.BOARD, timeout=25) as f:
        fresh = {r['resource_id']: r for r in json.load(f)['resources']}.get(rid) or {}
      held = sweep.jobman('central_reservations').get(ident['tpu_name'])   # re-read: one made since the probe refuses too
    except Exception as e:  # pylint: disable=broad-except  (refuse this slot, keep the tick going: capacity() skips it)
      raise RuntimeError(f'jobman claim failed: fresh board/reservation read for {rid}: {type(e).__name__} {str(e)[-160:]}') from e
    if held:
      raise RuntimeError(f'jobman claim failed: approved slot {rid} has a central reservation for {held}')
    if not self._e4b_assigned(fresh):
      res = fresh.get('reservation') or {}
      if fresh and fresh.get('assigned_experiment_id') is None and res.get('kind') == 'NONE' and not res.get('experiment_id'):
        return super().claim(rid, ident, node_id, acc, pool_exps)
      raise RuntimeError(f'jobman claim failed: approved slot {rid} is no longer a plain {E4B_SWEEP_EXPERIMENT} assignment')
    # sweep.Supervisor.claim with the Jobman claim filed under e4b-sweep (Jobman's 'Resource assigned to' check); the
    # placement, its observe/release (by claim token) and everything after are unchanged. Not a pool member: no intents.
    session = sweep.uuid.uuid4().hex[:12]
    c = sweep.jobman('claim', experiment=E4B_SWEEP_EXPERIMENT, shard=f'placement-{session}', resource_id=rid,
                     tpu_name=ident['tpu_name'], pool_experiments=[])
    p = dict(session=session, resource_id=rid, tpu_name=ident['tpu_name'], zone=ident['zone'], node_id=node_id,
             accelerator=acc, hosts=sweep.LAYOUTS[acc][0]['processes'], claim=c, claimed_at=time.time(), phase='CLONE',
             phase_at=time.time(), run=None, polled_at=0, attempt=None, claim_experiment=E4B_SWEEP_EXPERIMENT)
    self.state['placements'][session] = p
    self.state['node_failures'].setdefault(node_id, dict(count=0, history=[]))
    self.save()
    sweep.log(f'claimed {ident["tpu_name"]} ({acc}, node {node_id}) session {session} '
              f'(approved slot {rid}, claim filed under {E4B_SWEEP_EXPERIMENT})')
    self.observe(p, 'RUNNING', phase='CLONE')

  # ---- code on hosts ------------------------------------------------------------------------------------------------
  def src(self):
    return f'{HOST_BASE}/src/{PIN[:12]}-mt{FORK[:8]}'

  def clone_hosts(self, p):
    """sft-rl-code at PIN with third_party/maxtext at FORK, on every host; idempotent."""
    src = self.src()
    if self.agent is None:
      self.agent = sweep.Agent()
    mt = f'{src}.tmp/third_party/maxtext'
    code = (f'set -e; export GIT_SSH_COMMAND="ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes"; '
            f'if test -f {src}/.cloned && test "$(git -C {src} rev-parse HEAD)" = {PIN} '
            f'&& test "$(git -C {src}/third_party/maxtext rev-parse HEAD)" = {FORK}; then echo CLONED; exit 0; fi; '
            f'rm -rf {src}.tmp; git clone -q --no-checkout {sweep.REMOTE} {src}.tmp; git -C {src}.tmp checkout -q {PIN}; '
            f'git -C {src}.tmp submodule update -q --init third_party/maxtext third_party/tunix; '
            f'git -C {mt} fetch -q origin {FORK}; git -C {mt} checkout -q {FORK}; '
            f'test "$(git -C {src}.tmp rev-parse HEAD)" = {PIN}; test "$(git -C {mt} rev-parse HEAD)" = {FORK}; '
            f'rm -rf {src}; mv {src}.tmp {src}; touch {src}/.cloned; '
            f'echo "CLONED $(git -C {src} submodule status | cut -c2-13 | tr "\\n" " ")"')
    return sweep.per_host(p, lambda w: sweep.last_line(sweep.ssh(p, code, w, timeout=900, agent=True)))

  def put(self, p, worker, source, destination, limit=65_536):
    """Copy one small file from this working tree to a host (base64 over ssh, sha256-checked, atomic)."""
    contents = Path(source).read_bytes()
    if len(contents) > limit:
      raise ValueError(f'unexpectedly large staged file: {source}')
    digest = hashlib.sha256(contents).hexdigest()
    payload = base64.b64encode(contents).decode()
    path, tmp = shlex.quote(destination), shlex.quote(destination + '.staging')
    sweep.ssh(p, f'set -e; mkdir -p {shlex.quote(str(Path(destination).parent))}; '
              f'if ! echo {shlex.quote(digest + "  " + destination)} | sha256sum --check --status 2>/dev/null; then '
              f'echo {payload} | base64 -d > {tmp}; echo {shlex.quote(digest + "  " + destination + ".staging")} '
              f'| sha256sum --check --status; mv {tmp} {path}; fi', worker)

  def start_setup(self, p):
    unit = f'{sweep.UNIT}-setup-{SETUP_KEY[:8]}'
    script = f'{RUNTIME}/host_setup-{SETUP_KEY}.sh'
    env = dict(REPO=self.src(), RUNTIME=RUNTIME, SETUP_KEY=SETUP_KEY, MODEL_REVISION=REVISION, HOME=f'/home/{sweep.TPU_USER}')
    cmd = (f'mkdir -p {RUNTIME}; test -f {RUNTIME}/setup-{SETUP_KEY}.json && echo READY && exit 0; '
           f'systemctl is-active --quiet {unit} && echo RUNNING && exit 0; '
           + sweep.systemd_run(unit, ['bash', script], env, f'{RUNTIME}/setup-{SETUP_KEY}.log', self.src()))

    p['setup_unit'] = unit                      # recorded before launching, so a failed launch is retried by the poll

    def start(w):
      self.put(p, w, LB / 'runtime/host_setup.sh', script)
      return sweep.ssh(p, cmd, w, timeout=180)
    sweep.per_host(p, start)

  def wants_slot(self):
    # at most MAX_SLICES slices: no claim while that many placements are held, whatever their phase (CLONE/SETUP/
    # WAIT_PREPARE have no run yet; Codex 2026-12-03)
    if sum(p.get('phase') != 'RELEASING' for p in self.live()) >= MAX_SLICES:
      return False
    return not self.state.get('blocked') and super().wants_slot()

  def compatible(self, pin, acc):
    """A pinned run may resume on acc when acc has a layout identical to the pinned one (same name, devices, processes,
    per-device batch, mesh and args): then the microbatch, the updates' microbatch count and the per-host data split are
    the same, so the resume data skip lands on the same rows (user 2026-12-04 'Allow v5p-64 fallback': v6e-32 and
    v5p-64 both run fsdp32-pdbs1 on 8 hosts of 4 chips)."""
    if acc == pin['accelerator']:
      return True
    mine = next((x for x in CANON_LAYOUTS.get(pin['accelerator'], []) if x['name'] == pin['layout']), None)
    theirs = next((x for x in sweep.LAYOUTS.get(acc, []) if x['name'] == pin['layout']), None)
    return mine is not None and mine == theirs and pin.get('hosts') == mine['processes']

  def usable(self):
    """The base list, widened to the accelerators compatible with the pins of the waiting runs."""
    out = super().usable()
    pins = [self.state['runs'][n].get('pin') for n in self.unplaced()]
    if pins and all(pins):
      out = [a for a in sweep.PREFERENCE if a in sweep.LAYOUTS and (a in out or any(self.compatible(x, a) for x in pins))]
    if rl_waiting():
      out = [a for a in out if a not in YIELD_ACCS]
    return out

  def unplaced(self, acc=None):
    """At most MAX_SLICES training runs at once, and only the runs in OLMICRO_SFT_LRS (~83 chip-h per LR on a
    v6e-32; user 2026-12-03 cap 370 for 4 LRs in parallel). Nothing unplaced once MAX_SLICES runs are placed, so an
    extra READY slice is released; a run that is not allowed is never placed."""
    if sum(bool(p.get('run')) for p in self.live()) >= MAX_SLICES:
      return []
    if acc in YIELD_ACCS and rl_waiting():   # an RL-Zero driver is waiting for this accelerator: the slice goes to it
      return []
    launching = {p['launching'] for p in self.live() if p.get('launching')}
    runs = self.state['runs']
    return [n for n in super().unplaced(None) if n in ALLOWED_RUNS and n not in launching
            and (acc is None or not runs[n].get('pin') or self.compatible(runs[n]['pin'], acc))]

  def start_train(self, p, name):
    """Marks the run on the placement before launching (Codex 2026-12-03): if a launch raises after a worker started
    (an ssh timeout), 'launching' stays set, so no other slice starts the same run, and drive() holds this slice with an
    ALERT for a person to resolve."""
    if p['accelerator'] in YIELD_ACCS and rl_waiting():   # recheck at launch: the driver may have started waiting
      sweep.log(f'{p["session"]} not starting {name}: the RL-Zero driver is waiting for a {p["accelerator"]}')
      return
    p['launching'] = name
    self.save()
    self._train_accelerator = p['accelerator']   # read by extra_env() while this launch builds its worker environment
    try:
      super().start_train(p, name)
    finally:
      self._train_accelerator = None
    p.pop('launching', None)

  def setup_status(self, p):
    unit = p.get('setup_unit', f'{sweep.UNIT}-setup-{SETUP_KEY[:8]}')
    probe = (f'if test -f {RUNTIME}/setup-{SETUP_KEY}.json; then echo READY; elif systemctl is-active --quiet {unit}; then '
             f'echo "RUNNING $(grep -o "SETUP_PHASE=[a-z_]*" {RUNTIME}/setup-{SETUP_KEY}.log | tail -1)"; else echo "STOPPED '
             f'$(tail -c 600 {RUNTIME}/setup-{SETUP_KEY}.log | tr "\\n" " ")"; fi')
    return sweep.per_host(p, lambda w: sweep.last_line(sweep.ssh(p, probe, w, timeout=120, check=False)))

  # ---- base checkpoint and data -------------------------------------------------------------------------------------
  def base_step(self, p):
    """True once the converted base checkpoint exists in this region's bucket; otherwise starts or polls the conversion
    on worker 0 (create-once; a generation-match lock keeps a second slice out)."""
    if self.state['base_ready'] == CKPT:
      return True
    if self.state.get('blocked'):
      p['gone_reason'] = self.state['blocked']
      return None
    # prepare_base.sh writes CONVERTED.json only after a finished save (orbax metadata alone is not proof)
    if sweep.ssh(p, f'gcloud storage ls {shlex.quote(CKPT + "/CONVERTED.json")}', 0, timeout=120, check=False).returncode == 0:
      self.state['base_ready'] = CKPT
      self.save()
      sweep.log(f'base checkpoint ready: {CKPT}/0/items')
      return True
    logf = f'{HOST_BASE}/convert.log'
    r = sweep.ssh(p, f'if systemctl is-active --quiet {CONVERT_UNIT}; then echo RUNNING; '
                     f'else echo "ENDED $(tail -n 3 {logf} 2>/dev/null | tr "\\n" " ")"; fi', 0, timeout=120, check=False)
    st = sweep.last_line(r)
    if r.returncode or not (st.startswith('RUNNING') or st.startswith('ENDED')):
      return False                              # the probe itself failed: decide nothing this poll
    if st.startswith('RUNNING'):
      return False
    started = p.get('convert_started')
    if 'CONVERT_LOCKED' in st:
      sweep.log(f'base conversion locked by another slice; trying again: {st[-200:]}')   # restart below re-tries the lock
    elif started and not p.get('convert_counted') and 'CONVERT_READY' not in st:
      p['convert_counted'] = True               # one count per start of this placement, whatever the failure looked like
      fails = self.state.get('convert_failures', 0) + 1
      self.state['convert_failures'] = fails
      if fails >= sweep.MAX_PREPARE_FAILURES:
        self.state['blocked'] = f'base conversion failed {fails} times: {st[-200:]}'
      self.save()                               # count and block in one save
      sweep.log(f'base conversion failed ({fails}/{sweep.MAX_PREPARE_FAILURES}): {st[-300:]}')
      if self.state.get('blocked'):
        p['gone_reason'] = 'base conversion failed repeatedly; waiting for a fix'
        return None
    rt = f'{RUNTIME}/convert'
    self.put(p, 0, LB / 'runtime/prepare_base.sh', f'{rt}/prepare_base.sh')
    self.put(p, 0, LB / 'runtime/convert_base.py', f'{rt}/convert_base.py')
    env = dict(RUNTIME=RUNTIME, CKPT_PREFIX=CKPT, MODEL_REVISION=REVISION, MAXTEXT=f'{self.src()}/third_party/maxtext',
               CONVERTER=f'{rt}/convert_base.py', HOME=f'/home/{sweep.TPU_USER}')
    p.update(convert_started=time.time(), convert_counted=False)   # recorded first: a launch that times out is still stopped
    self.save()
    sweep.ssh(p, f'mv -f {logf} {logf}.before-{int(time.time())} 2>/dev/null; '
              + sweep.systemd_run(CONVERT_UNIT, ['bash', f'{rt}/prepare_base.sh'], env, logf, HOST_BASE), 0, timeout=180)
    sweep.log('base conversion started on worker 0')
    return False

  def data_path(self):
    return f'{HOST_BASE}/data/{RECIPE["train_jsonl_name"]}'

  def stage(self, p):
    """Worker files over the clone on every host, then the training file (sha256 from the recipe) from the bucket."""
    remote = f'{self.src()}/{E4B_WORKER}'
    inputs = ((RECIPE_PATH, f'{remote}/recipe.json'), (E4B / 'sft/worker/run_sft.py', f'{remote}/worker/run_sft.py'),
              (E4B / 'sft/worker/batch_checks.py', f'{remote}/worker/batch_checks.py'))
    digest = RECIPE['train_jsonl_sha256']

    def stage_worker(worker):
      for source, destination in inputs:
        self.put(p, worker, source, destination)
      dest = self.data_path()
      sweep.ssh(p, f'set -e; mkdir -p {shlex.quote(str(Path(dest).parent))}; '
                f'if ! echo {shlex.quote(digest + "  " + dest)} | sha256sum --check --status 2>/dev/null; then '
                f'gcloud storage cp {shlex.quote(DATA_URI)} {shlex.quote(dest + ".bucket-staging")}; '
                f'echo {shlex.quote(digest + "  " + dest + ".bucket-staging")} | sha256sum --check --status; '
                f'mv {shlex.quote(dest + ".bucket-staging")} {shlex.quote(dest)}; fi', worker, timeout=900)
    sweep.per_host(p, stage_worker)
    return True

  def extra_env(self):
    env = dict(SFT_MODEL_NAME=RECIPE['maxtext_model_name'], SFT_EOS_ID=str(RECIPE['tokens']['eos_id']), SFT_BOS_ID='none')
    if getattr(self, '_train_accelerator', None) in V6E8_NO_WINDOWED_EINSUM:
      env['LIBTPU_INIT_ARGS'] = NO_WINDOWED_EINSUM
    return env

  def drive(self, p):
    if p.get('launching') and p.get('run') == p['launching']:
      p.pop('launching', None)                  # launched; the marker was saved with the TRAIN transition
    if p['phase'] == 'READY' and p.get('launching'):
      # outcome unknown (a launch raised, maybe after a worker started): never retry or release on our own, since either
      # could leave two trainers writing one run; hold the slice and alert (the run stays out of unplaced())
      if now_polled(p):
        return
      p['polled_at'] = time.time()
      d = sweep.describe(p['tpu_name'], p['zone'])
      if d is None or str(d.get('id')) != p['node_id']:   # VM deleted (NOT_FOUND) or replaced: no trainer survives it
        p.pop('launching', None)
        self.release(p, 'slice gone or replaced (after a launch with unknown outcome)')
        return
      if not p.get('launch_alerted'):
        p['launch_alerted'] = True
        sweep.log(f'ALERT {p["session"]} launch of {p["launching"]} raised; outcome unknown. Holding the slice; check its '
                  f'hosts for run_sft.py run_name={p["launching"]}, then release it or clear "launching" with the unit stopped')
        self.save()
      return
    if p['phase'] == 'WAIT_PREPARE':
      live = self.slice_ok(p)
      if live is False:
        self.release(p, p.pop('gone_reason', None) or 'slice gone or replaced')
        return
      self.observe(p, 'RUNNING', phase=p['phase'])
      if p.get('closed') or not live or now_polled(p):
        return
      p['polled_at'] = time.time()
      if self.state['prepare'].get('status') != 'READY':
        return                                  # no training data yet (olmicro-pool not built)
      if time.time() - p['phase_at'] > sweep.PREPARE_DEADLINE:
        self.release(p, 'base conversion or staging past the prepare deadline')
        return
      base = self.base_step(p)
      if base is None:
        self.release(p, p.pop('gone_reason'))
      elif base and self.stage(p):
        self.set_phase(p, 'READY')
      return
    return super().drive(p)


  def release(self, p, why):
    if p.get('convert_started'):   # the conversion unit is not part of a training attempt; the base release leaves it
      try:
        r = sweep.ssh(p, f'sudo -n systemctl stop {CONVERT_UNIT} 2>/dev/null; systemctl --user stop {CONVERT_UNIT} 2>/dev/null; '
                         f'pkill -f "[p]repare_base.sh|[c]onvert_base.py"; sleep 2; pgrep -f "[p]repare_base.sh|[c]onvert_base.py" '
                         f'>/dev/null; rc=$?; if [ $rc -eq 1 ] && ! systemctl is-active --quiet {CONVERT_UNIT}; then echo STOPPED; '
                         f'else echo "STILL_RUNNING pgrep=$rc"; fi', 0, timeout=90, check=False)
        if 'STOPPED' not in (r.stdout or ''):
          sweep.log(f'ALERT {CONVERT_UNIT} not confirmed stopped before release: {(r.stdout or "")[-120:]}')
      except Exception as e:  # pylint: disable=broad-except
        sweep.log(f'ALERT stop {CONVERT_UNIT}: {e!r}')
    return super().release(p, why)


def now_polled(p):
  return time.time() - p.get('polled_at', 0) < sweep.POLL_EVERY


def register():
  """Register the Jobman experiment (board row in REGION, shards, lifecycle ACTIVE). Only on the user's go-ahead."""
  import yaml  # pylint: disable=import-outside-toplevel
  from jobman.board import BoardRegistry, default_registry_path  # pylint: disable=import-outside-toplevel
  from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
  from jobman.database import Database  # pylint: disable=import-outside-toplevel
  db = Database()
  entry = dict(id=EXPERIMENT, title=f'OLMicro-2.7B label-budget SFT ({NAME}, {REGION})', task_kind='training',
               portable_task=str(Path(__file__).resolve()), compatible_accelerators=ACCELERATORS, allowed_regions=[REGION],
               artifact_buckets={REGION: [BUCKET]}, assigned_resource_ids=[], checkpoint_id=f'allenai/olmicro-2.7b-base@{REVISION}')
  RUN_DIR.mkdir(parents=True, exist_ok=True)
  with request_lock(db.root):
    registry = default_registry_path(db)
    original = registry.read_text()
    data = yaml.safe_load(original)
    row = next((r for r in data['experiments'] if r['id'] == EXPERIMENT), None)
    changed = False
    if row is None:
      data['experiments'].append(entry)
      changed = True
    elif row.get('compatible_accelerators') != ACCELERATORS:   # keep the board in step with OLMICRO_SFT_ACCS
      row['compatible_accelerators'] = ACCELERATORS
      changed = True
    if changed:
      BoardRegistry.model_validate(data)
      (RUN_DIR / f'control-board.before-register-{int(time.time())}.yaml').write_text(original)
      staging = registry.with_suffix('.yaml.olmsft-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  if db.experiment_states().get(EXPERIMENT) is None:
    db.register_experiment_shards(EXPERIMENT, [f'{run_name(lr)}' for lr in RECIPE['learning_rates']])
    db.set_experiment_lifecycle(EXPERIMENT, 'ACTIVE', note='olmicro-27b-sft-b20k launcher')
  print(f'Jobman: {EXPERIMENT} registered; lifecycle {db.experiment_states()[EXPERIMENT]["lifecycle"]}')


def configure():
  sweep.RECIPE = RECIPE
  sweep.EXPERIMENT_ID = EXPERIMENT
  sweep.HOST_BASE, sweep.RUNTIME, sweep.UNIT = HOST_BASE, RUNTIME, 'olmsft'
  sweep.REGION, sweep.BUCKET, sweep.ZONES = REGION, BUCKET, ZONES
  # compiled programs persist in this region's bucket, so a new spot slice of the same layout skips recompiling
  # (user 2026-12-06 'Yes, both': a compile cache, and resume checkpoints every 5 updates instead of 20)
  sweep.JAX_CACHE_DIR = f'gs://{BUCKET}/olmicro-label-budget/xla-cache/sft'
  sweep.PREFERENCE = ACCELERATORS
  sweep.SWEEP = dict(sweep.SWEEP, experiment=EXPERIMENT, prefix=PREFIX, base_checkpoint=CKPT, model_revision=REVISION,
                     wandb=dict(sweep.SWEEP['wandb'], project='olmicro-label-budget'))
  # every 5 updates from 2026-12-06; lr 4e-5 finished at 468 saving every 20, and keeps that value in its record
  sweep.RUNS = {run_name(lr): dict(lr=lr, epochs=RECIPE['epochs'], output='sft', keep=2,
                                   checkpoint_every=20 if run_name(lr) == 'olmicro27b-sft-b20k-lr4e-05' else 5,
                                   epoch_checkpoints=True) for lr in RECIPE['learning_rates']}
  # an epochs_in_file recipe (data/build_reshuffled_sft.py) holds all its epoch orders in the data file: MaxText reads it
  # once; run_sft.py checks the file and this override
  if RECIPE.get('epochs_in_file'):
    for spec in sweep.RUNS.values():
      spec['maxtext_overrides'] = {'num_epoch': 1}
  sweep.eval_labels = lambda: []
  # whole-batch layouts only: a pdbs-0.5 fallback reads a full device batch but trains on half, so the 3-epoch iterator
  # runs out around halfway (Codex 2026-12-03)
  CANON_LAYOUTS.update({acc: list(lays) for acc, lays in sweep.LAYOUTS.items()})   # before any filtering
  sweep.LAYOUTS = {acc: [x for x in lays if x['per_device_batch_size'] >= 1] for acc, lays in sweep.LAYOUTS.items()}
  sweep.LAYOUTS = {acc: lays for acc, lays in sweep.LAYOUTS.items() if lays and acc in ACCELERATORS}
  # v5p-64 only in v6e-32's fsdp32-pdbs1 layout, so every run can move between the two (user 2026-12-04 'Allow v5p-64
  # fallback'); a run started there in another layout would be pinned to v5p-64
  if 'v5p-64' in sweep.LAYOUTS:
    sweep.LAYOUTS['v5p-64'] = [x for x in sweep.LAYOUTS['v5p-64'] if x['name'] == 'fsdp32-pdbs1']
  sweep.write_intent = lambda **kw: None       # not a member of the Gemma us-east5 pool: never write its intents
  sweep.RUN_DIR = RUN_DIR
  sweep.STATE_PATH = RUN_DIR / 'supervisor-state.json'
  sweep.STATUS_PATH = RUN_DIR / 'supervisor-status.json'


def main():
  cmd = sys.argv[1:]
  configure()
  if cmd == ['register']:
    register()
    return
  RUN_DIR.mkdir(parents=True, exist_ok=True)
  controller = Supervisor()
  if cmd == ['candidates']:
    controller.capacity(dry=True)
    print(json.dumps(dict(pool=controller.pool_note, verdicts=controller.verdicts), indent=1))
  elif cmd == ['run']:
    if not RECIPE.get('train_jsonl_sha256'):
      raise SystemExit('no training data yet: build olmicro-pool and set train_jsonl_sha256 in the recipe')
    controller.save()
    controller.run()
  else:
    raise SystemExit('Pass candidates, run or register')


if __name__ == '__main__':
  main()
