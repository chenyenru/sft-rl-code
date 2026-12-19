"""Read-only snapshot of Jobman and the experiment supervisors, and the events that a change between two snapshots means.

Nothing here touches the cloud: `jobman board status --json` reads Jobman's local database, supervisor status files are
local, and units come from `systemctl --user`. Polling costs no egress and no Cloud Storage operations.
"""
import copy
import datetime
import os
from pathlib import Path
import shutil
import subprocess
import time
import sys

from . import discovery
from . import fleet
from . import plan as planlib
from . import progress
from . import store
from . import tpus
from . import waiting

CLAIM_KEYS = ('claim_token', 'token')  # never copied into snapshots or events


def chips(accelerator):
  """Chips in a slice. v5e/v6e names count chips; v2/v3/v4/v5p names count TensorCores (two per chip)."""
  if not accelerator or '-' not in accelerator:
    return 0
  gen, _, n = accelerator.partition('-')
  try:
    n = int(n)
  except ValueError:
    return 0
  return n if gen in ('v5e', 'v5litepod', 'v6e') else max(1, n // 2)


def unit_states(units):
  units = sorted({u for u in units if u})
  if not units:
    return {}
  try:
    out = subprocess.run(['systemctl', '--user', 'is-active', *units], capture_output=True, text=True, timeout=20).stdout
  except (OSError, subprocess.TimeoutExpired):
    return {u: 'unknown' for u in units}
  states = out.split()
  return {u: (states[i] if i < len(states) else 'unknown') for i, u in enumerate(units)}


def board(cfg, wanted):
  """Compact view of Jobman's board for the wanted experiment ids plus any ACTIVE ones."""
  jobman = os.path.expanduser(cfg.get('jobman_bin', 'jobman'))
  try:
    r = subprocess.run([jobman, 'board', 'status', '--json'], capture_output=True, text=True, timeout=90)
    if r.returncode:   # never an empty error: an empty one would read as success with an empty board
      return None, None, f'jobman board status exit {r.returncode}: ' + ((r.stderr or r.stdout).strip()[-250:] or 'no output')
    import json  # pylint: disable=import-outside-toplevel
    data = json.loads(r.stdout)
  except (OSError, subprocess.TimeoutExpired, ValueError) as e:
    return None, None, f'{type(e).__name__}: {e}'[:300]
  out = {}
  for e in data.get('experiments', []):
    eid = e.get('experiment_id')
    if eid not in wanted and e.get('lifecycle') != 'ACTIVE':
      continue
    act = e.get('activity') or {}
    out[eid] = dict(
        title=e.get('title'), lifecycle=e.get('lifecycle'), state=act.get('state'), label=act.get('label'),
        reason=act.get('reason'), jobman_status=e.get('jobman_status'),
        assigned=[r if isinstance(r, str) else r.get('resource_id') for r in e.get('assigned_resources') or []])
  own = tpus.ownership(data)
  slots = dict(
      summary={f'{reg}|{acc}': dict(c) for (reg, acc), c in tpus.summary(own).items()},
      stale={rid: dict(owner=v['owner'], lifecycle=v['owner_lifecycle'], region=v['region'], accelerator=v['accelerator'])
             for rid, v in tpus.stale(own).items()},
      zones={v['tpu_name']: v['zone'] for v in own.values() if v.get('tpu_name') and v.get('zone')},
      tpu_resource={v['tpu_name']: rid for rid, v in own.items() if v.get('tpu_name')},
      owner=active_owners(data, own),
      claimed=claimed_map(data))
  return out, slots, None


def egress(cfg):
  """Today's controller egress from the meter (controller/egress/egress_meter.py summary), or None if not installed."""
  path = os.path.expanduser(cfg.get('egress_meter', '~/controller/egress/egress_meter.py'))
  if not os.path.exists(path):
    return None
  try:
    import importlib.util  # pylint: disable=import-outside-toplevel
    spec = importlib.util.spec_from_file_location('egress_meter', path)
    em = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(em)
    s = em.summary()
    return {k: s.get(k) for k in ('today_bytes', 'yesterday_bytes', 'target', 'cap', 'over_cap', 'over_target_two_days',
                                  'top_source', 'top_bytes')} if isinstance(s, dict) else None
  except Exception as e:  # pylint: disable=broad-except
    return dict(error=f'{type(e).__name__}: {e}'[:200])


def active_owners(data, own):
  """{resource_id: ACTIVE experiment} holding the slot by board assignment or by reservation, as supervisors read it."""
  life = {e['experiment_id']: e.get('lifecycle') for e in data.get('experiments', [])}
  out = {rid: v['owner'] for rid, v in own.items() if v.get('owner') and v.get('owner_lifecycle') == 'ACTIVE'}
  for r in data.get('resources', []):
    x = (r.get('reservation') or {}).get('experiment_id')
    if x and life.get(x) == 'ACTIVE':
      out.setdefault(r['resource_id'], x)
  return out


def claimed_map(data):
  """{resource_id: holder} for slots doing work: an open external claim (supervisors), or a native Jobman job or
  workload reservation on the slot."""
  out = {r['resource_id']: ((r.get('reservation') or {}).get('experiment_id') or r.get('job_id') or 'native job')
         for r in data.get('resources', [])
         if (r.get('reservation') or {}).get('kind') in ('WORKLOAD', 'EXTERNAL_RUN', 'UNKNOWN')
         or (not (r.get('reservation') or {}).get('kind') and r.get('job_status') in ('RUNNING', 'LAUNCHING', 'PREPARING'))}
  for r in data.get('resources', []):   # a hold Jobman has not verified is not known to be free
    res = r.get('reservation') or {}
    if res.get('kind') == 'CAPACITY_HOLD' and res.get('confirmed') is False:
      out.setdefault(r['resource_id'], 'unverified capacity hold')
  out.update({x.get('resource_id'): e.get('experiment_id') for e in data.get('experiments', [])
              for x in e.get('external_runs') or [] if x.get('state') in ('LAUNCHING', 'RUNNING', 'UNKNOWN')})
  return out


def run_view(path, now):
  s = store.load_json(path)
  if s is None:
    return dict(error=f'missing or unreadable: {path}')
  runs = {}
  for name, r in (s.get('runs') or {}).items():
    runs[name] = {k: r.get(k) for k in ('status', 'step', 'updates', 'loss', 'progress_at', 'finished_at', 'save_steps')}
  evals = {}
  for label, e in (s.get('evals') or {}).items():
    evals[label] = dict(status=e.get('status'), failures=e.get('failures', 0), checkpoint=e.get('checkpoint'))
  live = [{k: p.get(k) for k in ('session', 'tpu_name', 'accelerator', 'phase', 'phase_at', 'run', 'eval', 'error')}
          for p in s.get('placements') or [] if not p.get('closed')]
  ctl = s.get('controller') or {}
  return dict(
      at=s.get('at'), age=now - s['at'] if s.get('at') else None, experiment=s.get('experiment'),
      lifecycle=s.get('lifecycle'), phase=s.get('phase'), progress=s.get('progress'), commit=s.get('commit'),
      code_sha_matches_disk=ctl.get('code_sha_matches_disk'), prepare=(s.get('prepare') or {}).get('status'),
      pool=s.get('pool'), runs=runs, evals=evals, live=live)


def take_snapshot(cfg=None, reg=None, now=None, with_board=True):
  cfg = cfg or store.config()
  reg = store.registry() if reg is None else reg
  now = time.time() if now is None else now
  snap = dict(at=now, disk_free_gb=round(shutil.disk_usage(Path.home()).free / 1e9, 2), errors={})
  snap['units'] = unit_states([e.get('unit') for e in reg.values()] + cfg.get('protected_units', []))
  if with_board:
    b, slots, err = board(cfg, {e.get('jobman_experiment') for e in reg.values()})
    snap['board'] = b or {}
    snap['slots'] = slots or {}
    if err:
      snap['errors']['board'] = err
  snap['egress'] = egress(cfg)
  snap['runs'] = {}
  for key, e in reg.items():
    if e.get('status_path'):
      v = run_view(e['status_path'], now)
      if 'error' in v:
        snap['errors'][f'status:{key}'] = v['error']
      snap['runs'][key] = v
  try:   # local /proc and driver files only
    snap['waiting_drivers'] = waiting.drivers(now=now)
  except Exception as e:  # pylint: disable=broad-except
    snap['errors']['waiting'] = f'{type(e).__name__}: {e}'[:200]
  return snap


# ---------------------------------------------------------------- events from snapshots

def region_of(zone):
  return zone.rsplit('-', 1)[0] if zone and zone.count('-') >= 2 else None



def training_region_problem(e, cfg):
  """A training experiment must list the regions it may run in, each with that region's own bucket (user 2026-11-28)."""
  allowed = e.get('regions') or {}
  if not allowed:
    return 'training experiment lists no "regions" (region -> bucket) in harness/experiments.json'
  known = cfg.get('buckets', {})
  bad = [f'{r} -> {b}' for r, b in allowed.items() if known.get(b) != r]
  if bad:
    return (f'regions {bad} do not pair each region with its own bucket (harness/config.json "buckets"); training in a region '
            'must use that region\'s bucket')
  return None


def _save_steps(r):
  try:
    return sorted(int(x) for x in str(r.get('save_steps') or '').split(',') if x.strip())
  except ValueError:
    return []


def conditions(snap, cfg, reg, plan, ledger, prev=None):
  """Level-triggered problems: {key: (kind, sev, msg, data)}. An event fires when a key appears; it clears when it goes."""
  th = cfg.get('thresholds', {})
  out = {}
  if snap['disk_free_gb'] < th.get('disk_free_gb', 5):
    out['disk_low'] = ('disk_low', 'action', f'controller disk has {snap["disk_free_gb"]} GB free', {})
  eg = snap.get('egress') or {}
  if eg.get('over_cap') or eg.get('over_target_two_days'):
    out['egress_high'] = ('egress_high', 'action',
                          f'controller egress {eg.get("today_bytes", 0) / 1e6:.0f} MB today '
                          f'({"over the daily cap" if eg.get("over_cap") else "over target two days running"}); top source '
                          f'{eg.get("top_source")} ({(eg.get("top_bytes") or 0) / 1e6:.0f} MB)', {})
  prev_errors = (prev or {}).get('errors') or {}
  for src, err in snap.get('errors', {}).items():
    if src in prev_errors:  # two polls in a row: one failed read is not worth a wake
      out[f'watch_error:{src}'] = ('watch_error', 'action', f'watcher cannot read {src}: {err}', {})
  for u in cfg.get('protected_units', []):
    if snap['units'].get(u) not in ('active', None):
      out[f'unit_down:{u}'] = ('unit_down', 'user', f'{u} is {snap["units"][u]} (Jobman recovery or board; the user decides)', {})
  stale_s = th.get('status_stale_min', 30) * 60
  for key, e in reg.items():
    unit, st = e.get('unit'), snap['units'].get(e.get('unit'))
    v = snap['runs'].get(key) or {}
    fresh = v.get('age') is not None and v['age'] < stale_s
    pv = ((prev or {}).get('runs') or {}).get(key) or {}
    advancing = fresh and (pv.get('at') is None or (v.get('at') or 0) > pv['at'])  # no history: trust a fresh file
    if e.get('expect_running') and unit and st != 'active':
      if advancing:  # status still being written: the supervisor runs under another unit name (systemd-run relaunches)
        out[f'unit_mismatch:{key}'] = ('unit_mismatch', 'user',
                                       f'{key}: {unit} is {st}, but the status file is fresh, so the supervisor runs under '
                                       'another unit. Update "unit" in harness/experiments.json.', dict(experiment=key))
      else:
        out[f'unit_down:{key}'] = ('unit_down', 'action', f'{key}: supervisor {unit} is {st} and its status file is '
                                   f'{store.ago(v.get("at"), snap["at"])}', dict(experiment=key))
    if st == 'active' and v.get('age') and v['age'] > stale_s:
      out[f'status_stale:{key}'] = ('status_stale', 'action',
                                    f'{key}: {unit} is active but its status file is {store.ago(v["at"], snap["at"])}',
                                    dict(experiment=key))
    if v.get('code_sha_matches_disk') is False:
      out[f'stale_code:{key}'] = ('stale_code', 'action', f'{key}: supervisor runs code older than the tree', dict(experiment=key))
    train_since = {p.get('run'): p.get('phase_at') or 0 for p in v.get('live') or [] if p.get('phase') == 'TRAIN'}
    for name, r in (v.get('runs') or {}).items():
      # Measure from this placement's start of training, so a step from an earlier attempt cannot fire a stall at once,
      # and a placement that never measures a step still does.
      last = max(r.get('progress_at') or 0, train_since.get(name) or 0) or None
      if fresh and r.get('status') == 'PLACED' and name in train_since and last and snap['at'] - last > th.get('stall_min', 120) * 60:
        out[f'stalled:{key}/{name}'] = ('stalled', 'action',
                                        f'{key}/{name}: placed and training but no measured step since {store.ago(last, snap["at"])} '
                                        f'(step {r.get("step")}/{r.get("updates")})', dict(experiment=key, run=name))
    if v.get('prepare') == 'FAILED':
      out[f'prepare_failed:{key}'] = ('prepare_failed', 'action', f'{key}: data/host preparation FAILED', dict(experiment=key))
  idle_min = th.get('idle_tpu_min', 10)
  board_ok = 'board' not in (snap.get('errors') or {})   # a stale claim map must not mature an idle alert
  fl_at = (snap.get('fleet') or {}).get('listed_at')
  for row in (snap.get('fleet') or {}).get('rows', []):
    if row.get('accelerator') in cfg.get('idle_ignore_accelerators', ['v4-8']):
      continue   # the user's exception (2026-12-13: 'no idle slices (except for v4-8)')
    if board_ok and row.get('use') == 'idle' and snap['at'] - row.get('idle_since', snap['at']) >= idle_min * 60:
      reasons = {}
      fits, excluded = fleet.could_use(row, reg, snap.get('runs') or {}, reasons)
      for d in snap.get('waiting_drivers') or []:   # waiting eval/RL drivers of this TPU's region (not registered)
        if region_of(row.get('zone')) not in waiting.job_regions(d):
          continue
        ok, why = waiting.fits(d, row)
        key = f'driver:{d["name"]}'
        (fits if ok else excluded).append(key)
        reasons[key] = why
      items = (plan or {}).get('items', [])
      auto_evals = [i['id'] for i in items if i.get('status') == 'proposed' and i.get('auto')]
      ready = [i['id'] for i in items if i.get('status') == 'ready']
      out[f'idle_tpu:{row["zone"]}/{row["name"]}'] = (
          'idle_tpu', 'action',
          f'TPU {row["name"]} ({row["accelerator"]}, {row["zone"]}) is READY with no claim for '
          f'{(snap["at"] - row["idle_since"]) / 60:.0f} min (listed {store.ago(fl_at, snap["at"]) if fl_at else "?"}). '
          f'Waiting jobs it fits: {fits or "none"}; waiting jobs whose placement excludes it: {excluded or "none"}'
          + (f'; auto evals that could start: {auto_evals}' if auto_evals else '') + (f'; ready items: {ready}' if ready else '')
          + '. Resolve it as harness/ORCHESTRATOR.md "Idle TPUs" says.',
          dict(tpu=row['name'], zone=row['zone'], accelerator=row['accelerator'], resource_id=row.get('resource_id'),
               owner=row.get('owner'), fits=fits, excluded=excluded, reasons=reasons, auto_evals=auto_evals,
               ready_items=ready, listed_at=fl_at))
  wait_s = th.get('stranded_wait_min', 30) * 60
  if board_ok and snap.get('fleet') and 'fleet' not in (snap.get('errors') or {}):
    ignore = tuple(cfg.get('idle_ignore_accelerators', ['v4-8']))
    failed = {region_of(z) for z in (snap['fleet'].get('errors') or {})}
    rows = snap['fleet'].get('rows', [])
    # a job in a region whose listing failed this poll is not judged (carried() keeps its condition meanwhile)
    jobs = [j for j in list(snap.get('waiting_drivers') or []) + list(snap.get('waiting_supervisors') or [])
            if not failed & set(waiting.job_regions(j))]
    for job, idle in waiting.stranded(jobs, rows, snap['at'], wait_s, idle_min * 60, ignore):
      kind = job['kind']
      how = {'supervisor': 'a supervisor: never change its accelerator or layout without the user; check its pool note',
             'rl': 'an RL training driver: its resume layout is pinned, so never move it to another type; notify only',
             'eval': 'an eval driver: it may move to the v6e-32 path (ORCHESTRATOR.md "Stranded waits")',
             'mh_eval': 'a v6e-32 eval driver'}[kind]
      out[f'stranded_wait:{job["out"]}'] = (
          'stranded_wait', 'action',
          f'{job["name"]} ({kind}) has waited {(snap["at"] - job["waiting_since"]) / 3600:.1f} h for '
          f'{job["accs"]} in {waiting.job_regions(job)}, where none is idle, while these idle TPUs of other types sit '
          f'there: {idle}. It is {how}. Resolve it as harness/ORCHESTRATOR.md "Stranded waits" says.',
          dict(job=job['name'], kind=kind, out=job['out'], accs=job['accs'], regions=waiting.job_regions(job),
               waiting_since=job['waiting_since'], pids=job.get('pids'), idle=idle))
  for eid, title in discovery.unmonitored(snap, reg).items():
    out[f'unmonitored:{eid}'] = ('unmonitored', 'user', f'ACTIVE Jobman experiment {eid} ({title}) has no harness entry; add it '
                                 'to harness/experiments.json so the watcher follows it.', dict(jobman_experiment=eid))
  stale_slots = (snap.get('slots') or {}).get('stale') or {}
  if stale_slots:
    owners = sorted({f'{v["owner"]} ({v["lifecycle"]})' for v in stale_slots.values()})
    out['stale_assignments'] = ('stale_assignment', 'action',
                                f'{len(stale_slots)} TPU slot(s) are assigned to experiments that are not ACTIVE: '
                                f'{", ".join(owners[:4])}{" ..." if len(owners) > 4 else ""}. Those slots are free (user '
                                '2026-11-28). Release with `python3 harness/hx.py tpus --release-stale`.', dict(count=len(stale_slots)))
  zones = (snap.get('slots') or {}).get('zones') or {}
  region_bucket = {r: b for b, r in cfg.get('buckets', {}).items()}
  for key, e in reg.items():
    if e.get('kind') != 'training':
      continue
    why = training_region_problem(e, cfg)
    if why:
      out[f'training_regions:{key}'] = ('registry_error', 'action', f'{key}: {why}', dict(experiment=key))
    allowed = e.get('regions') or {}
    for p in (snap['runs'].get(key) or {}).get('live') or []:
      zone = zones.get(p.get('tpu_name'))
      region = region_of(zone)
      if region and region not in allowed:
        out[f'training_region:{key}/{p.get("session")}'] = (
            'training_region', 'action',
            f'{key}: training is placed in {region} ({p.get("tpu_name")}) but its data and checkpoints are in '
            f'{", ".join(f"{b} ({r})" for r, b in allowed.items()) or "no region"}. Training must read and write the bucket '
            f'of the region it runs in ({region_bucket.get(region, "no bucket configured for " + region)}); resume across '
            'regions only from a checkpoint already in that region (10-step rule), never by copying.',
            dict(experiment=key, region=region, tpu_name=p.get('tpu_name')))
  for eid, b in (snap.get('board') or {}).items():
    if 'mismatch' in (b.get('label') or '').lower():
      out[f'board_mismatch:{eid}'] = ('board_mismatch', 'action', f'Jobman board: {eid}: {b["label"]}: {b.get("reason")}',
                                      dict(jobman_experiment=eid))
  budget = (plan.get('budget') or {}).get('chip_hours')
  try:
    startable = planlib.launchable(plan) + planlib.auto_launchable(plan, ledger)
  except Exception as exc:  # pylint: disable=broad-except  # a bad plan.json must not stop the poll
    print(f'monitor: no plan_ready events this poll: {type(exc).__name__}: {exc}', file=sys.stderr)
    startable = []
  for item in startable:
    ready = item.get('status') == 'ready'
    how = 'is ready to start' if ready else 'may auto-start (proposed auto, inside the caps)'
    # Separate keys, so an auto item the user later marks ready raises a fresh event instead of reusing an acked one.
    out[f'plan_{"ready" if ready else "auto"}:{item["id"]}'] = ('plan_ready', 'action',
                                       f'plan item {item["id"]} {how}: {item.get("title")} '
                                       f'(est {item.get("est_chip_hours")} chip-h; spent {ledger.get("total", 0):.0f}/{budget} chip-h)',
                                       dict(item=item['id']))
  return out


def transitions(prev, snap):
  """Edge-triggered changes between two snapshots: list of (kind, sev, key, msg, data)."""
  out = []
  if not prev:
    return out
  for key, v in snap['runs'].items():
    pv = prev.get('runs', {}).get(key) or {}
    if v.get('error'):
      continue
    if not pv or pv.get('error'):  # first good view of this experiment: no history to diff against
      for name, r in (v.get('runs') or {}).items():
        if r.get('status') == 'FAILED':
          out.append(('run_failed', 'action', f'{key}/{name}', f'{key}/{name} is FAILED at step {r.get("step")} (first seen)',
                      dict(experiment=key, run=name, step=r.get('step'))))
      out.append(('experiment_seen', 'info', key, f'{key}: first readable status', {}))
      continue
    for name, r in (v.get('runs') or {}).items():
      pr = (pv.get('runs') or {}).get(name)
      if pr is None:
        out.append(('run_added', 'info', f'{key}/{name}', f'{key}/{name} appeared ({r.get("status")})', {}))
        continue
      s0, s1 = pr.get('status'), r.get('status')
      d = dict(experiment=key, run=name, step=r.get('step'), updates=r.get('updates'), loss=r.get('loss'))
      if s0 != s1:
        if s1 == 'DONE':
          out.append(('run_done', 'action', f'{key}/{name}', f'{key}/{name} finished training ({r.get("step")}/{r.get("updates")})', d))
        elif s1 == 'FAILED':
          out.append(('run_failed', 'action', f'{key}/{name}', f'{key}/{name} FAILED at step {r.get("step")}', d))
        elif s1 == 'PLACED':
          out.append(('placed', 'info', f'{key}/{name}', f'{key}/{name} placed on a TPU', d))
        elif s0 == 'PLACED':
          out.append(('unplaced', 'info', f'{key}/{name}', f'{key}/{name} lost its TPU ({s0} -> {s1}) at step {r.get("step")}', d))
      a, b = pr.get('step') or 0, r.get('step') or 0
      if b > a:
        if a == 0:
          out.append(('first_step', 'info', f'{key}/{name}', f'{key}/{name} measured its first step ({b})', d))
        for s in _save_steps(r):
          if a < s <= b and s != r.get('updates'):
            out.append(('checkpoint', 'action', f'{key}/{name}@{s}',
                        f'{key}/{name} reached save step {s}/{r.get("updates")} (epoch checkpoint)', dict(d, save_step=s)))
      elif b < a:
        out.append(('step_regressed', 'action', f'{key}/{name}', f'{key}/{name} step went back from {a} to {b} (resumed from an older checkpoint?)', d))
    for label, e in (v.get('evals') or {}).items():
      pe = (pv.get('evals') or {}).get(label) or {}
      if pe.get('status') != e.get('status'):
        d = dict(experiment=key, eval=label)
        if e.get('status') == 'DONE':
          out.append(('eval_done', 'action', f'{key}:{label}', f'{key}: eval {label} finished', d))
        elif e.get('status') == 'FAILED':
          out.append(('eval_failed', 'action', f'{key}:{label}', f'{key}: eval {label} FAILED after {e.get("failures")} attempts', d))
      elif (e.get('failures') or 0) > (pe.get('failures') or 0):
        out.append(('eval_retry', 'info', f'{key}:{label}', f'{key}: eval {label} attempt failed ({e.get("failures")})', {}))
  for eid, b in (snap.get('board') or {}).items():
    pb = (prev.get('board') or {}).get(eid)
    if pb and pb.get('lifecycle') != b.get('lifecycle'):
      out.append(('lifecycle', 'action', eid, f'Jobman lifecycle of {eid}: {pb.get("lifecycle")} -> {b.get("lifecycle")}', {}))
    elif pb and pb.get('label') != b.get('label'):
      out.append(('board_activity', 'info', eid, f'Jobman board: {eid}: {pb.get("label")} -> {b.get("label")}', {}))
  for u, st in snap['units'].items():
    p = prev.get('units', {}).get(u)
    if p and p != st:
      out.append(('unit_state', 'info', u, f'{u}: {p} -> {st}', {}))
  return out


def accrue(ledger, prev, snap, reg, cfg):
  """Add chip-hours for slices live in both snapshots, only while that supervisor is alive (fresh status file: a dead
  supervisor's last placement record must not bill forever). A gap longer than 3 poll intervals bills 3 intervals."""
  ledger.setdefault('total', 0.0)
  ledger.setdefault('by_experiment', {})
  ledger.setdefault('since', snap['at'])
  if not prev:
    return ledger
  window = 3 * cfg.get('poll_minutes', 10) * 60
  dt = min(snap['at'] - prev['at'], window)
  if dt <= 0:
    return ledger
  for key, v in snap['runs'].items():
    if v.get('error') or v.get('age') is None or v['age'] > window:
      continue
    before = {p.get('session') for p in (prev.get('runs', {}).get(key) or {}).get('live') or []}
    h = sum(chips(p.get('accelerator')) * dt / 3600 for p in v.get('live') or [] if p.get('session') in before)
    if h:
      ledger['by_experiment'][key] = ledger['by_experiment'].get(key, 0.0) + h
      ledger['total'] += h
  return ledger


def daily_review_due(cfg, last_review_date, now):
  hour = (cfg.get('wake') or {}).get('daily_review_hour')
  if hour is None:
    return False
  t = datetime.datetime.fromtimestamp(now)
  return t.hour >= int(hour) and last_review_date != t.date().isoformat()


CLEAR_AFTER_POLLS = 2
BOARD_CLEAR_AFTER_POLLS = 6  # Jobman board labels flap with 10-20 minute gaps; an hour absorbs that


def clear_after(key):
  return BOARD_CLEAR_AFTER_POLLS if key.startswith(('board_mismatch:', 'stale_assignments')) else CLEAR_AFTER_POLLS


def carried(key, snap):
  """Conditions whose source could not be read this poll keep their last state instead of clearing."""
  errs = snap.get('errors') or {}
  if 'board' in errs and key.startswith(('stale_assignments', 'board_mismatch:', 'training_region:', 'unmonitored:', 'idle_tpu:')):
    return True
  if key.startswith('idle_tpu:') and key.split(':', 1)[1].split('/', 1)[0] in ((snap.get('fleet') or {}).get('errors') or {}):
    return True
  if key.startswith('stranded_wait:'):
    if 'board' in errs or 'fleet' in errs or 'waiting' in errs or not snap.get('fleet'):
      return True   # no evidence either way this poll: keep it
    out = key.split(':', 1)[1]
    jobs = [j for j in list(snap.get('waiting_drivers') or []) + list(snap.get('waiting_supervisors') or []) if j['out'] == out]
    failed = {region_of(z) for z in ((snap.get('fleet') or {}).get('errors') or {})}
    if jobs and failed & set(waiting.job_regions(jobs[0])):
      return True   # still waiting, but its region's listing failed: keep it (a job that stopped waiting clears)
  for src in errs:
    if src.startswith('status:'):
      k = src.split(':', 1)[1]
      if key.startswith((f'stalled:{k}/', f'status_stale:{k}', f'training_region:{k}/', f'prepare_failed:{k}',
                         f'stale_code:{k}', f'unit_mismatch:{k}', f'unit_down:{k}')):
        return True
  return False


def watch_once(cfg=None, now=None, snap=None):
  """One poll: snapshot, diff, record events and the chip-hour ledger. Returns (snapshot, new events)."""
  cfg = cfg or store.config()
  with store.locked('watch', cfg):
    return _watch_once(cfg, now, snap)


def _watch_once(cfg, now, snap):
  reg = store.registry()
  now = time.time() if now is None else now
  sd = store.state_dir(cfg)
  snap = snap or take_snapshot(cfg, reg, now)
  prev = store.load_json(sd / 'snapshot.json')
  # Diff each experiment against its last readable view, so one unreadable poll neither re-fires old evals nor hides
  # a run that finished during the gap.
  last_good = store.load_json(sd / 'last-good.json', {})
  prev_eff = None
  if prev is not None:
    prev_eff = dict(prev, runs=dict(prev.get('runs') or {}))
    for key in snap.get('runs', {}):
      pv = prev_eff['runs'].get(key)
      if (pv is None or pv.get('error')) and key in last_good:
        prev_eff['runs'][key] = last_good[key]
    if 'board' in (snap.get('errors') or {}):
      snap = dict(snap, board=prev.get('board') or {}, slots=prev.get('slots') or {})
  if 'fleet' not in snap and cfg.get('fleet_enabled', True):
    idle_state = store.load_json(sd / 'fleet-state.json', {})
    board_ok = 'board' not in (snap.get('errors') or {})
    try:
      gap = 3 * float(cfg.get('fleet_poll_minutes', 30)) * 60
      state = idle_state if board_ok else copy.deepcopy(idle_state)
      listing = fleet.refresh(cfg, now)
      fl = fleet.classify(listing, snap.get('slots') or {}, now, state, gap_s=gap)
      idle_s = cfg.get('thresholds', {}).get('idle_tpu_min', 10) * 60
      # A NEW idle alert about to fire on a listing older than the idle threshold: list again first, so a TPU that was
      # reclaimed or went into maintenance since the cached listing is not reported (2026-11-29: two such alerts).
      # Only with a healthy board and only for TPUs not already alerted, so it cannot re-list every tick.
      active = store.load_json(sd / 'conditions.json', {})
      if (board_ok and now - listing.get('at', now) >= idle_s
          and any(r.get('use') == 'idle' and now - r.get('idle_since', now) >= idle_s
                  and f'idle_tpu:{r["zone"]}/{r["name"]}' not in active for r in fl['rows'])):
        listing = fleet.refresh(cfg, now, force=True)
        fl = fleet.classify(listing, snap.get('slots') or {}, now, state, gap_s=gap)
      snap = dict(snap, fleet=fl)
      if board_ok:   # stale claim data must not start or stop idle timers
        store.save_json(sd / 'fleet-state.json', idle_state)
    except Exception as e:  # pylint: disable=broad-except
      snap = dict(snap, errors=dict(snap.get('errors') or {}, fleet=f'{type(e).__name__}: {e}'[:200]))
  renames = []
  stale_s = cfg.get('thresholds', {}).get('status_stale_min', 30) * 60
  keys = discovery.candidates(reg, snap, prev_eff, stale_s)
  if keys:   # only then ask systemd: two bounded calls
    renames = discovery.apply_renames(discovery.find_renames(reg, snap, discovery.running_units(), stale_s, keys=keys))
    for key, old, new in renames:
      reg[key]['unit'] = new
      snap['units'][new] = 'active'
  try:
    progress.append(cfg, snap, reg, now, stale_s=stale_s)
  except Exception as e:  # pylint: disable=broad-except   history is a nicety; never let it stop event processing
    snap = dict(snap, errors=dict(snap.get('errors') or {}, progress=f'{type(e).__name__}: {e}'[:200]))
  try:
    wstate = store.load_json(sd / 'waiting-state.json', {})
    wstate = wstate if isinstance(wstate, dict) else {}
    snap = dict(snap, waiting_supervisors=waiting.supervisors(reg, snap.get('runs') or {}, wstate, now, stale_s))
    store.save_json(sd / 'waiting-state.json', wstate)
  except Exception as e:  # pylint: disable=broad-except
    snap = dict(snap, errors=dict(snap.get('errors') or {}, waiting=f'{type(e).__name__}: {e}'[:200]))
  plan = planlib.load()
  ledger = accrue(store.load_json(sd / 'ledger.json', {}), prev, snap, reg, cfg)
  events = []
  for key, old, new in renames:
    events.append(store.make_event('unit_renamed', 'info', key, f'{key}: supervisor unit {old} -> {new} (found by its launcher; '
                                   'harness/experiments.json updated)', dict(experiment=key, old=old, new=new), at=now))
  if prev is None:
    events.append(store.make_event('harness_started', 'info', 'harness', 'harness watcher took its first snapshot', at=now))
  for kind, sev, key, msg, data in transitions(prev_eff, snap):
    events.append(store.make_event(kind, sev, key, msg, data, at=now))
  for key, v in snap.get('runs', {}).items():
    if not v.get('error'):
      last_good[key] = v

  cond_path = sd / 'conditions.json'
  old = store.load_json(cond_path, {})
  cur = conditions(snap, cfg, reg, plan, ledger, prev_eff)
  new_cond = {}
  for key, (kind, sev, msg, data) in cur.items():
    if key in old:
      new_cond[key] = dict(old[key], missing=0)
      continue
    e = store.make_event(kind, sev, key, msg, dict(data, condition=key), at=now)
    events.append(e)
    new_cond[key] = dict(since=now, event=e['id'], missing=0)
  cleared = []
  for key, c in old.items():
    if key in cur:
      continue
    if carried(key, snap):
      new_cond[key] = c
    elif c.get('missing', 0) + 1 < clear_after(key):  # debounce: a condition that flaps must stay gone a while
      new_cond[key] = dict(c, missing=c.get('missing', 0) + 1)
    else:
      cleared.append(key)
  for key in cleared:
    events.append(store.make_event('cleared', 'info', key, f'cleared: {key}', dict(condition=key), at=now))

  state = store.load_json(sd / 'watch-state.json', {})
  if daily_review_due(cfg, state.get('last_review_date'), now):
    state['last_review_date'] = datetime.datetime.fromtimestamp(now).date().isoformat()
    events.append(store.make_event('daily_review', 'action', state['last_review_date'],
                                   'daily review: check progress against the plan, update the journal and plan', at=now))

  store.append_events(events, cfg)
  if cleared:  # a condition that went away needs no more attention
    ids = [old[k]['event'] for k in cleared if old[k].get('event')]
    if ids:
      store.ack(ids, 'auto: condition cleared', 'watcher', cfg=cfg)
  store.save_json(cond_path, new_cond)
  store.save_json(sd / 'ledger.json', ledger)
  store.save_json(sd / 'last-good.json', {k: v for k, v in last_good.items() if k in reg})
  store.save_json(sd / 'snapshot.json', snap)
  state['last_poll'] = now
  store.save_json(sd / 'watch-state.json', state)
  return snap, events
