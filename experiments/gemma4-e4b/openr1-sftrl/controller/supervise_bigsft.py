"""Big packed SFT, stage 3 (plan item big-packed-sft, DESIGN-BIG-PACKED-SFT.md; user 2026-12-02: "Yes, start stage 3").

Epoch 1 of Gemma 4 E4B base on the 187,262-row big-sft-v1 set: packed (32 rows x 17,408 tokens per update), fp32 weights,
constant 3e-5 after a 3% warmup, seed 42, on one us-east5-a v5p-32 (fsdp16-pdbs2, the packed trial's layout) or one
us-east5-b v6e-32 (fsdp32-pdbs1; user 2026-12-02: "Yes, allow v6e-32"), whichever is READY first, reading and writing only
rebecca_east5. The run is pinned to the layout of its first optimizer step (supervisor.py), and so is the cooldown branch. Recipe sft/recipe-bigsft-packed.json; everything else is the packed trial's controller
(supervise_packed.py -> supervise_60k.py -> supervisor.py): Jobman claim, clone of the pinned commit, host setup, recipe and
worker staged over SSH, data copied in-region with a SHA-256 check, resume from checkpoints every 20 updates. The epoch-end
checkpoint (params + optimizer state) is kept for the cooldown branch.

What differs from the packed trial, all on the claimed slice, before training (WAIT_PREPARE -> COUNT -> READY):
  1. Data identity. Worker 0 reads summary.json and COMPLETE in the data prefix (one short line back). The full train.jsonl
     SHA-256 must start with the recipe's train_jsonl_sha256_prefix and total_rows must equal training_rows. The hash is
     kept in the state and written into a copy of the recipe (runs/<experiment>/recipe-staged.json), which is what the hosts
     get; run_sft.py then checks the staged file against it.
  2. Packed-row count, per layout (host count and per-host microbatch change the packing). Every host runs
     sft/tools/packing_count.py on its own row shard (rows i % H == w, what MaxText's loader gives host w) on CPU, with as many
     emulated devices as the host's microbatch rows (v5p-32: 4 hosts x 8 rows = pdbs 2 x 4 chips; v6e-32: 8 hosts x 4 rows =
     pdbs 1 x 4 chips). counted = hosts x the smallest shard's rows; the worker trains 98% of that (SHARD_MARGIN), / 32 per
     update. Each layout's result is kept in state['counts'] and runs/<experiment>/packing-count-<accelerator>.json. A launch
     copies its layout's count into state['packed_rows_counted'] / state['count'] (what the worker env and the cooldown read);
     once the run is pinned only the pinned layout can launch, so that number no longer changes.
  3. Chip-hour limit. Claimed chip-hours over all placements (claim to close, chips x hours) stop new claims at
     CLAIM_STOP_CHIP_HOURS; a live slice is left to finish (CLAUDE.md: stop claiming before the estimate, leaving room for live
     slices). CHIP_HOUR_CAP is the training estimate the room is sized to: us-east5-b v6e-32 spot slices live 5-35 min here,
     at most ~19 chip-h each. No hard release: inherited paths (unhealthy grace, a just-launched attempt) make it unsafe.

  python3 controller/supervise_bigsft.py run
  python3 controller/supervise_bigsft.py candidates
"""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import supervise_packed as packed  # noqa: E402

math = packed.math        # supervise_60k
sweep = packed.sweep      # supervisor.py
EXP = 'gemma4-e4b-bigsft-packed'
RECIPE_PATH = sweep.HERE / 'sft' / 'recipe-bigsft-packed.json'
COUNT_TOOL = sweep.HERE / 'sft' / 'tools' / 'packing_count.py'
# accelerator -> (zone, layout, chips). Both zones are us-east5 (bucket rebecca_east5). No out-of-memory fallback: the packed
# count is for this microbatch (v6e-32 fsdp32-pdbs1 trained the 26K run at 17,408 tokens; v5p-32 fsdp16-pdbs2 the packed trial).
LAYOUTS = {'v5p-32': ('us-east5-a', 'fsdp16-pdbs2', 16), 'v6e-32': ('us-east5-b', 'fsdp32-pdbs1', 32)}
ZONES = sorted({z for z, _, _ in LAYOUTS.values()})
# big-packed-sft-s3, user 2026-12-02 ~17:10 PST "Yes, raise it" (was 127 / 110, sized for a 16-chip v5p-32 without spot
# churn; the run is pinned to the 32-chip v6e-32 and gets ~3.9 updates per claimed chip-h). Item: training 520 + cooldown 70
# (cooldown_bigsft.py's own cap) + evals 35.
CHIP_HOUR_CAP = 520.0
CLAIM_STOP_CHIP_HOURS = 500.0  # no new claim past this; the live slice finishes (room: 20 chip-h, ~37 min of v6e-32)
COUNT_DEADLINE = 3 * 3600
COUNT_POLL = 120
MAX_COUNT_FAILURES = 2    # count attempts that ended without a result before the controller stops claiming
MAX_PREP_TRIES = 3        # data identity / staging failures on one slice before it is released
PREP_DEADLINE = 3 * 3600  # WAIT_PREPARE longer than this releases the slice


def data_uri(recipe):
  uri = recipe['train_jsonl']
  assert uri.startswith('gs://rebecca_east5/') and uri.endswith('/sft/train.jsonl'), uri   # in-region (us-east5) only
  return uri


def check_identity(line, recipe):
  """The full SHA-256 from worker 0's `DATA {json}` line, or ValueError when it does not match the recipe."""
  if not line.startswith('DATA '):
    raise ValueError(f'no data identity line: {line[-300:]}')
  d = json.loads(line[5:])
  sha, rows, complete = d.get('sha256'), d.get('rows'), d.get('complete')
  if not (isinstance(sha, str) and len(sha) == 64 and sha.startswith(recipe['train_jsonl_sha256_prefix'])):
    raise ValueError(f'summary.json train_jsonl_sha256 {sha!r} does not start with {recipe["train_jsonl_sha256_prefix"]}')
  if rows != recipe['training_rows']:
    raise ValueError(f'summary.json total_rows {rows} != recipe training_rows {recipe["training_rows"]}')
  if complete != sha[:12]:
    raise ValueError(f'COMPLETE marker {complete!r} != {sha[:12]}')
  return sha


def combine_counts(results, hosts, batch, length, rows_total):
  """packed_rows_counted from the per-host PACKING_COUNT results (ValueError when they are incomplete or inconsistent)."""
  by = {r['shard']: r for r in results}
  if sorted(by) != list(range(hosts)) or any(r['shards'] != hosts or r['batch'] != batch or r['count_len'] != length
                                             for r in by.values()):
    raise ValueError(f'count results do not cover {hosts} shards at batch {batch}, len {length}: {sorted(by)}')
  if sum(r['data_rows'] for r in by.values()) != rows_total:
    raise ValueError(f'shards hold {sum(r["data_rows"] for r in by.values())} rows, expected {rows_total}')
  for r in by.values():
    if r['packed_rows'] <= 0 or r['packed_examples'] < 0.99 * r['data_rows']:
      raise ValueError(f'shard {r["shard"]}: {r["packed_examples"]} of {r["data_rows"]} examples in {r["packed_rows"]} rows')
  return hosts * min(r['packed_rows'] for r in by.values())


def layout_key(acc):
  return f'{acc}/{LAYOUTS[acc][1]}'


def chip_hours(placements, now):
  """Chips x hours from claim to close (or now) over every placement this run made."""
  total = 0.0
  for p in placements.values():
    chips = (LAYOUTS.get(p.get('accelerator')) or (None, None, 32))[2]   # unknown type: counted as the largest
    end = p.get('closed') or now
    total += chips * max(0.0, end - (p.get('claimed_at') or end)) / 3600
  return total


class Supervisor(packed.Supervisor):

  def __init__(self):
    super().__init__()
    sha = self.state.get('data_sha256')
    if sha:
      self.adopt_sha(sha)

  # ---------------------------------------------------------------- data identity and the staged recipe
  def staged_recipe_path(self):
    return sweep.RUN_DIR / 'recipe-staged.json'

  def adopt_sha(self, sha):
    """Fill the hash into the recipe the controller trains with and write the copy the hosts get (once; never rewritten)."""
    recipe = math.RECIPE
    recipe['train_jsonl_sha256'] = sha   # the same dict as sweep.RECIPE
    path = self.staged_recipe_path()
    body = (json.dumps(recipe, indent=1) + '\n').encode()
    if path.exists():
      if path.read_bytes() != body:
        raise RuntimeError(f'{path} differs from the recipe with the data hash filled in; not overwriting it')
    else:
      path.parent.mkdir(parents=True, exist_ok=True)
      tmp = path.with_name(f'.{path.name}.tmp')
      tmp.write_bytes(body)
      tmp.replace(path)
    math.RECIPE_PATH = path
    self.state['data_sha256'] = sha
    self.state['prepare']['stats']['sha256']['sft_train_jsonl'] = sha

  def read_identity(self, p):
    prefix = data_uri(math.RECIPE).removesuffix('/sft/train.jsonl')
    code = ('python3 -c ' + shlex.quote(
        'import json,subprocess,sys\n'
        'p=sys.argv[1]\n'
        's=json.loads(subprocess.run(["gcloud","storage","cat",p+"/summary.json"],capture_output=True,text=True,check=True).stdout)\n'
        'c=subprocess.run(["gcloud","storage","cat",p+"/COMPLETE"],capture_output=True,text=True,check=True).stdout.strip()\n'
        'print("DATA "+json.dumps(dict(sha256=s.get("train_jsonl_sha256"),rows=s.get("total_rows"),complete=c)))')
        + ' ' + shlex.quote(prefix))
    return check_identity(sweep.last_line(sweep.ssh(p, code, 0, timeout=180)), math.RECIPE)

  # ---------------------------------------------------------------- packed-row count on the slice
  def count_dir(self):
    return f'{sweep.HOST_BASE}/count/{math.NAME}'

  def start_count(self, p):
    lay = self.layout(p['accelerator'])
    batch = int(lay['per_device_batch_size'] * lay['devices'] / lay['processes'])
    hosts, length = p['hosts'], math.RECIPE['max_length']
    attempt = uuid.uuid4().hex[:8]
    tool = f'{self.count_dir()}/packing_count.py'
    recipe = f'{self.src()}/experiments/gemma4-e4b/openr1-sftrl/sft/recipe.json'   # the staged recipe (stage() put it there)
    py = f'{sweep.RUNTIME}/venv/bin/python'
    env = dict(HOME=f'/home/{sweep.TPU_USER}', PYTHONUNBUFFERED='1', JAX_PLATFORMS='cpu',
               XLA_FLAGS=f'--xla_force_host_platform_device_count={batch}', TOKENIZERS_PARALLELISM='false',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')

    def start(w):
      sweep.ssh(p, f'mkdir -p {self.count_dir()}', w, timeout=60)
      self.configure_worker(p, w, COUNT_TOOL, tool)
      unit = f'{sweep.UNIT}-count-{attempt}-w{w}'
      log = f'{self.count_dir()}/count-{attempt}-w{w}.log'
      cmd = [py, '-u', tool, self.src(), sweep.RUNTIME, recipe, self.data_path(), '--shard', str(w), '--shards', str(hosts),
             '--batch', str(batch), '--len', str(length), '--out', f'{self.count_dir()}/w{w}']
      return sweep.last_line(sweep.ssh(p, sweep.systemd_run(unit, cmd, env, log, self.count_dir()), w, timeout=180))

    # recorded (and saved) before any unit can start, so a failed or interrupted launch, and release(), stop them all by name
    p['count'] = dict(id=attempt, units=None, batch=batch, hosts=hosts, length=length, key=layout_key(p['accelerator']),
                      started_at=time.time())
    self.set_phase(p, 'COUNT')
    try:
      p['count']['units'] = sweep.per_host(p, start)
    except Exception as e:  # pylint: disable=broad-except
      self.count_failed(p, f'count launch failed: {type(e).__name__}: {str(e)[-300:]}')
      return
    self.save()

  def stop_count(self, p):
    """Stop this placement's count units on every host (best effort; the slice is released right after)."""
    c = p.get('count') or {}
    if not c.get('id'):
      return
    def stop(w):
      unit = f'{sweep.UNIT}-count-{c["id"]}-w{w}'
      return sweep.ssh(p, f'sudo -n systemctl stop {unit} 2>/dev/null; sudo -n systemctl reset-failed {unit} 2>/dev/null; true',
                       w, timeout=120, check=False).returncode
    try:
      sweep.per_host(p, stop)
    except Exception as e:  # pylint: disable=broad-except
      sweep.log(f'{p["session"]} stopping count units failed: {type(e).__name__}: {str(e)[-200:]}')

  def count_failed(self, p, why):
    key = layout_key(p['accelerator'])
    by = self.state.setdefault('count_failures_by', {})
    fails = by[key] = by.get(key, 0) + 1
    self.state['count_failures'] = sum(by.values())
    self.state['count_blocked'] = self.count_blocked()
    sweep.log(f'{p["session"]} {why} ({fails}/{MAX_COUNT_FAILURES} on {key})')
    self.release(p, f'{why[:250]} ({fails}/{MAX_COUNT_FAILURES} on {key})')

  def prep_failed(self, p, why):
    """Data identity or staging failed on this slice: retried MAX_PREP_TRIES times, then the slice is released (and the next
    claim starts over); a data identity that does not match the recipe also blocks new claims (identity_refused)."""
    p['prep_failures'] = p.get('prep_failures', 0) + 1
    sweep.log(f'{p["session"]} {why} ({p["prep_failures"]}/{MAX_PREP_TRIES} on this slice)')
    if p['prep_failures'] >= MAX_PREP_TRIES:
      self.release(p, why[:300])
    else:
      self.save()

  def release(self, p, why):
    if p.get('count') and p.get('phase') in ('WAIT_PREPARE', 'COUNT'):
      self.stop_count(p)
    return super().release(p, why)

  def check_count(self, p):
    c = p['count']

    def probe(w):
      log = f'{self.count_dir()}/count-{c["id"]}-w{w}.log'
      unit = f'{sweep.UNIT}-count-{c["id"]}-w{w}'
      return sweep.ssh(p, f'if systemctl is-active --quiet {unit}; then echo ACTIVE; else echo INACTIVE; fi; '
                          f'grep -a "^PACKING_COUNT " {log} | tail -1; tail -c 300 {log} | tr "\\n" " "', w, timeout=120, check=False).stdout

    outs = sweep.per_host(p, probe)
    results = []
    try:
      for o in outs:
        line = next((x for x in o.splitlines() if x.startswith('PACKING_COUNT ')), None)
        if line:
          r = json.loads(line[len('PACKING_COUNT '):])
          if not (isinstance(r, dict) and r.get('eof') is True):
            raise ValueError(f'count result without verified end of data: {line[:200]}')
          results.append(r)
      counted = (combine_counts(results, c['hosts'], c['batch'], c['length'], math.RECIPE['training_rows'])
                 if len(results) == c['hosts'] else None)
    except (ValueError, KeyError, TypeError) as e:
      self.count_failed(p, f'count result rejected: {type(e).__name__}: {str(e)[-300:]}')
      return
    if counted is not None:
      key = layout_key(p['accelerator'])
      if c.get('key', key) != key:
        raise RuntimeError(f'count {c} was started for another layout than {key}')
      record = dict(key=key, accelerator=p['accelerator'], layout=LAYOUTS[p['accelerator']][1], packed_rows_counted=counted, shard_margin=packed.SHARD_MARGIN,
                    packed_rows_trained=int(counted * packed.SHARD_MARGIN),
                    updates_per_epoch=int(counted * packed.SHARD_MARGIN) // math.RECIPE['global_batch_size'],
                    data_sha256=self.state['data_sha256'], count_len=c['length'], batch=c['batch'], hosts=c['hosts'],
                    shards=sorted(results, key=lambda r: r['shard']), tpu=p['tpu_name'], commit=self.commit(), at=time.time())
      sweep.atomic(sweep.RUN_DIR / f'packing-count-{p["accelerator"]}.json', record)
      self.state.setdefault('counts', {})[key] = {k: v for k, v in record.items() if k != 'shards'}
      sweep.log(f'{p["session"]} packed-row count on {key}: {counted} (hosts x min shard), {record["updates_per_epoch"]} updates per epoch; '
                f'shards {[(r["packed_rows"], r["packed_examples"], r["seconds"]) for r in record["shards"]]}')
      self.set_phase(p, 'READY')
      return
    stopped = [o for o in outs if o.startswith('INACTIVE') and 'PACKING_COUNT ' not in o]
    if stopped or time.time() - c['started_at'] > COUNT_DEADLINE:
      self.count_failed(p, f'count {"stopped" if stopped else "timed out"}: {(stopped or outs)[0][-400:]}')

  # ---------------------------------------------------------------- controller hooks
  def packed_rows(self):
    rows = (getattr(self, 'state', None) or {}).get('packed_rows_counted')
    return int(rows * packed.SHARD_MARGIN) if rows else None

  def layout_blocked(self, acc):
    """No count for this layout and MAX_COUNT_FAILURES count attempts on it failed."""
    key = layout_key(acc)
    return ((self.state.get('count_failures_by') or {}).get(key, 0) >= MAX_COUNT_FAILURES
            and key not in (self.state.get('counts') or {}))

  def count_blocked(self):
    """Every layout this run may still use is blocked (a pinned run may use only its pin's)."""
    return all(self.layout_blocked(a) for a in self.allowed())

  def allowed(self):
    pin = self.state['runs'][math.NAME].get('pin')
    return [pin['accelerator']] if pin else list(LAYOUTS)

  def used_chip_hours(self):
    return chip_hours(self.state['placements'], time.time())

  def wants_slot(self):
    if self.count_blocked():
      self.pool_note = f'packed-row count failed on every layout ({self.state.get("count_failures_by")}); not claiming'
      return False
    used = self.used_chip_hours()
    if used >= CLAIM_STOP_CHIP_HOURS:
      self.pool_note = f'{used:.1f} claimed chip-h >= {CLAIM_STOP_CHIP_HOURS} (cap {CHIP_HOUR_CAP}); not claiming. Needs the user.'
      return False
    return math.Supervisor.wants_slot(self)

  def capacity(self, dry=False):
    out = math.Supervisor.capacity(self, dry=dry)
    if self.count_blocked() or self.used_chip_hours() >= CLAIM_STOP_CHIP_HOURS:
      self.wants_slot()   # its note says why nothing is claimed
    return out

  def usable(self):
    # math.Supervisor.usable: the base pin filter, without supervise_packed's v5p-only filter
    return [a for a in math.Supervisor.usable(self) if a in self.allowed() and not self.layout_blocked(a)]

  def layout(self, acc):
    if acc not in LAYOUTS:
      raise RuntimeError(f'{acc}: this run trains only on {sorted(LAYOUTS)}')
    lay = next(x for x in sweep.LAYOUTS[acc] if x['name'] == LAYOUTS[acc][1])
    if sweep.RECIPE['global_batch_size'] % int(lay['per_device_batch_size'] * lay['devices']):
      raise RuntimeError(f'{acc} {lay["name"]}: microbatch does not divide {sweep.RECIPE["global_batch_size"]} packed rows')
    return lay

  def matches(self, rid, ident):
    acc = ident.get('accelerator')
    return acc in LAYOUTS and ident.get('zone') == LAYOUTS[acc][0]

  def drive(self, p):
    if p['phase'] == 'WAIT_PREPARE':
      now = time.time()
      if now - p.get('polled_at', 0) < COUNT_POLL:
        self.observe(p, 'RUNNING', phase=p['phase'])
        return
      p['polled_at'] = now
      live = self.slice_ok(p)
      if live is False:
        self.release(p, p.pop('gone_reason', None) or 'slice gone or replaced')
        return
      self.observe(p, 'RUNNING', phase=p['phase'])
      if not live or p.get('closed') or p['phase'] != 'WAIT_PREPARE':   # observe() may have closed the claim
        return
      if now - p['phase_at'] > PREP_DEADLINE:
        self.release(p, f'data staging not done after {PREP_DEADLINE // 3600} h')
        return
      if not self.state.get('data_sha256'):
        try:
          sha = self.read_identity(p)
        except (ValueError, RuntimeError, subprocess.SubprocessError, OSError) as e:
          self.prep_failed(p, f'data identity: {type(e).__name__}: {str(e)[-300:]}')
          return
        self.adopt_sha(sha)
        sweep.log(f'{p["session"]} data identity: sha256 {self.state["data_sha256"]}, {math.RECIPE["training_rows"]} rows')
        self.save()
      try:
        staged = self.stage(p)
      except (ValueError, RuntimeError, subprocess.SubprocessError, OSError) as e:
        self.prep_failed(p, f'staging: {type(e).__name__}: {str(e)[-300:]}')
        return
      if not staged:
        self.prep_failed(p, 'staging: the data prefix has no summary.json yet')
        return
      if p.get('closed'):
        return
      if layout_key(p['accelerator']) in (self.state.get('counts') or {}):
        self.set_phase(p, 'READY')
      else:
        self.start_count(p)
      return
    if p['phase'] == 'COUNT':
      now = time.time()
      if now - p.get('polled_at', 0) < COUNT_POLL:
        self.observe(p, 'RUNNING', phase=p['phase'])
        return
      p['polled_at'] = now
      live = self.slice_ok(p)
      if live is False:
        self.release(p, p.pop('gone_reason', None) or 'slice gone or replaced')
        return
      self.observe(p, 'RUNNING', phase=p['phase'])
      if p.get('closed') or p['phase'] != 'COUNT':
        self.stop_count(p)
        return
      if live:
        try:
          self.check_count(p)
        except (RuntimeError, subprocess.SubprocessError, OSError) as e:   # ssh errors: retried next poll, up to the deadline
          sweep.log(f'{p["session"]} count poll failed: {type(e).__name__}: {str(e)[-200:]}')
          if time.time() - p['count']['started_at'] > COUNT_DEADLINE:
            self.count_failed(p, 'count timed out (polls failing)')
      return
    return super().drive(p)

  def start_train(self, p, name):
    if p.get('closed'):
      return   # observe() found the Jobman claim CLOSED or LOST this tick
    key = layout_key(p['accelerator'])
    count = (self.state.get('counts') or {}).get(key)
    if not (self.state.get('data_sha256') and count):
      raise RuntimeError(f'data identity or the {key} packed-row count missing; not training')
    pin = self.state['runs'][name].get('pin')
    if pin and (pin['accelerator'] != p['accelerator'] or pin['layout'] != LAYOUTS[p['accelerator']][1]):
      raise RuntimeError(f'{name} is pinned to {pin}; not training on {key}')
    if math.RECIPE.get('train_jsonl_sha256') != self.state['data_sha256'] or math.RECIPE_PATH != self.staged_recipe_path():
      raise RuntimeError('staged recipe does not carry the data hash; not training')
    # this launch's layout count is what the worker env (SFT_PACKED_ROWS), the update total and the cooldown read
    self.state['packed_rows_counted'] = count['packed_rows_counted']
    self.state['count'] = dict(count)
    sweep.atomic(sweep.RUN_DIR / 'packing-count.json', dict(count, launched_on=p['tpu_name'], launched_at=time.time()))
    self.save()
    return super().start_train(p, name)

  def write_status(self, life):
    super().write_status(life)
    rows = self.packed_rows()
    try:   # the base status counts unpacked rows / 32 as the total; use the packed count once it exists
      s = json.loads(sweep.STATUS_PATH.read_text())
      s['progress']['total'] = (rows // math.RECIPE['global_batch_size']) * math.RECIPE['epochs'] if rows else None
      s['count'] = self.state.get('count')
      s['counts'] = self.state.get('counts')
      s['data_sha256'] = self.state.get('data_sha256')
      s['chip_hours'] = dict(claimed=round(self.used_chip_hours(), 2), claim_stop=CLAIM_STOP_CHIP_HOURS, cap=CHIP_HOUR_CAP)
      sweep.atomic(sweep.STATUS_PATH, s)
    except (OSError, ValueError, KeyError, TypeError) as e:
      sweep.log(f'status fix-up failed: {type(e).__name__}: {e}')


def main():
  recipe = json.loads(RECIPE_PATH.read_text())
  assert recipe['packing'] is True and 'packing=true' in recipe['maxtext_args'], 'not a packed recipe'
  assert recipe['epochs'] == 1, 'stage 3 trains epoch 1 only; epochs 2-3 need the user'
  data_uri(recipe)
  math.RECIPE_PATH, math.RECIPE, math.NAME = RECIPE_PATH, recipe, recipe['experiment']
  math.DATA_URI = data_uri(recipe)
  math.ZONE = None   # matches() checks the zone per accelerator (LAYOUTS)
  math.TARGET_NAME = math.TARGET_RESOURCE = math.TARGET_OWNER = None
  sweep.RECIPE = recipe
  sweep.RUNS = {math.NAME: dict(lr=recipe['learning_rate'], epochs=recipe['epochs'], checkpoint_every=recipe['checkpoint_every_updates'],
                                keep=recipe['keep_resume_checkpoints'], output='sft-packed', epoch_checkpoints=True)}
  sweep.eval_labels = lambda: []
  sweep.EXPERIMENT_ID = EXP
  sweep.POOL_RUN = 'E4B-BIGSFT-PACKED'   # not a pool run
  sweep.UNIT = 'e4bbig'
  sweep.REGION, sweep.ZONES = 'us-east5', ZONES
  sweep.RUN_DIR = sweep.HERE / 'runs' / math.NAME
  sweep.STATE_PATH = sweep.RUN_DIR / 'supervisor-state.json'
  sweep.STATUS_PATH = sweep.RUN_DIR / 'supervisor-status.json'
  controller = Supervisor()
  if sys.argv[1:] == ['candidates']:
    controller.capacity(dry=True)
    print(json.dumps(dict(pool=controller.pool_note, verdicts=controller.verdicts), indent=1))
  elif sys.argv[1:] == ['run']:
    controller.save()
    controller.run()
  else:
    raise SystemExit('Pass candidates or run')


if __name__ == '__main__':
  main()
