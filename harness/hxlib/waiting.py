"""Jobs on this controller that wait for a TPU, and which idle TPUs they could use.

Placement is otherwise decided by each driver or supervisor alone: an eval driver that asks only for v6e-8 waits for
hours or days while v6e-32 slices in its region sit idle, and nothing notices (2026-12-13: 18 of 32 slices idle while
four evals waited on preempted v6e-8s). The watcher therefore lists, every poll:

  drivers      live `rl_driver.py`, `eval_driver.py` and `mh_eval_driver.py` processes (they share rl_driver's main:
               `python [opts] SCRIPT STAGE OUT [--region R] [--accs A,B]`) whose OUT/state.json has no open claim
               ("open": null, or no state.json yet). Several processes with one OUT (a wrapper and its child) are one job.
  supervisors  registered experiments in PENDING_CAPACITY that are really asking for a slot (fleet.could_use's rule),
               with the zones and accelerators of their registry placement.

and `stranded` names the waiting jobs none of whose accelerator types has an idle READY TPU in their region while
another type does. Reads only /proc, local driver files and the snapshot: no cloud call.
"""
import calendar
import json
import os
import re
import time
from pathlib import Path

DRIVER_SCRIPTS = {'rl_driver.py': 'rl', 'eval_driver.py': 'eval', 'mh_eval_driver.py': 'mh_eval'}
# each script's own --region / --accs defaults (rl_driver.py, eval_driver.py, mh_eval_driver.py argparse)
DEFAULTS = {'rl': ('europe-west4', 'v6e-8'), 'eval': ('us-east5', 'v6e-8,v5p-8'), 'mh_eval': ('us-central1', 'v6e-32')}
LOG_END = re.compile(r'^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)( .*)$')
LOG_END_WORDS = (' released ', ' ended: ')   # '<ts> released NAME (LOST)' and '<ts> NAME ended: ...'


def _opt(argv, name):
  """Value of `--name V` or `--name=V` (the last one wins, as argparse does), or None."""
  val = None
  for i, a in enumerate(argv):
    if a == name and i + 1 < len(argv):
      val = argv[i + 1]
    elif a.startswith(name + '='):
      val = a.split('=', 1)[1]
  return val


def parse_driver(argv, cwd):
  """(kind, out, region, accs, name) of a driver command line, or None. The script must come right after the
  interpreter and up to two interpreter options (the parse of mh_auto_eval.rl_driver_out); OUT is resolved against the
  process's cwd."""
  if not argv or not os.path.basename(argv[0]).startswith('python'):
    return None
  for k in range(1, min(len(argv), 4)):
    kind = DRIVER_SCRIPTS.get(os.path.basename(argv[k]))
    if kind:
      if len(argv) <= k + 2 or argv[k + 1].startswith('-') or argv[k + 2].startswith('-'):
        return None
      rest = argv[k + 3:]
      region, accs = DEFAULTS[kind]
      region = _opt(rest, '--region') or region
      accs = _opt(rest, '--accs') or accs
      if kind == 'mh_eval':   # the multi-host eval runs on v6e-32 only, whatever --accs says
        accs = 'v6e-32'
      name = _opt(rest, '--label') or _opt(rest, '--run') or os.path.basename(argv[k + 2].rstrip('/'))
      out = os.path.normpath(os.path.join(cwd, argv[k + 2]))
      return kind, out, region, sorted({a.strip() for a in accs.split(',') if a.strip()}), name
    if not argv[k].startswith('-'):
      return None
  return None


def _boot_time(proc):
  try:
    for line in (proc / 'stat').read_text().splitlines():
      if line.startswith('btime '):
        return float(line.split()[1])
  except OSError:
    pass
  return None


def _start_time(proc, pid, btime):
  """Process start (epoch seconds) from /proc/<pid>/stat field 22, or None."""
  if btime is None:
    return None
  try:
    stat = (proc / pid / 'stat').read_text()
    fields = stat[stat.rindex(')') + 2:].split()   # the command name may hold spaces or ')'
    return btime + int(fields[19]) / os.sysconf('SC_CLK_TCK')
  except (OSError, ValueError, IndexError):
    return None


def _last_end(log, max_bytes=1 << 20):
  """Time of the last claim release/end line in a driver.log (its own clock, UTC ISO), or None."""
  try:
    with open(log, 'rb') as f:
      f.seek(0, os.SEEK_END)
      f.seek(max(0, f.tell() - max_bytes))
      lines = f.read().decode(errors='replace').splitlines()
  except OSError:
    return None
  for line in reversed(lines):
    m = LOG_END.match(line)
    if m and any(w in m.group(2) for w in LOG_END_WORDS):
      try:
        return float(calendar.timegm(time.strptime(m.group(1), '%Y-%m-%dT%H:%M:%SZ')))
      except (ValueError, OverflowError):
        return None
  return None


def open_claim(out):
  """True when OUT/state.json names an open claim, False when it says none or does not exist yet, None when it cannot
  be read (being rewritten: not counted as waiting this poll)."""
  p = Path(out) / 'state.json'
  try:
    d = json.loads(p.read_text())
  except FileNotFoundError:
    return False
  except (OSError, ValueError):
    return None
  if not isinstance(d, dict):
    return None
  return d.get('open') is not None


def drivers(proc='/proc', now=None):
  """Waiting drivers: [{kind, out, region, accs, name, pids, waiting_since}], one per OUT. waiting_since is the last
  claim release/end in OUT/driver.log, else OUT/state.json's mtime, else the earliest process start."""
  proc = Path(proc)
  now = time.time() if now is None else now
  btime = _boot_time(proc)
  jobs = {}
  pids = [d.name for d in proc.iterdir() if d.name.isdigit()]   # an unreadable /proc raises: the poll records an error
  for pid in pids:
    try:
      argv = (proc / pid / 'cmdline').read_bytes().decode(errors='replace').rstrip('\0').split('\0')
      cwd = os.readlink(proc / pid / 'cwd')
    except OSError:
      continue
    parsed = parse_driver(argv, cwd)
    if not parsed:
      continue
    kind, out, region, accs, name = parsed
    j = jobs.setdefault(out, dict(kind=kind, out=out, region=region, accs=accs, name=name, pids=[], started=None))
    j['pids'].append(int(pid))
    st = _start_time(proc, pid, btime)
    if st is not None and (j['started'] is None or st < j['started']):
      j['started'] = st
  out = []
  for o, j in sorted(jobs.items()):
    if open_claim(o) is not False:   # holding a claim (busy), or unreadable this poll
      continue
    since = _last_end(Path(o) / 'driver.log')
    if since is None:
      try:
        since = os.path.getmtime(Path(o) / 'state.json')
      except OSError:
        since = j['started']
    if since is not None and j['started'] is not None:
      since = max(since, j['started'])   # a reused OUT's older lines never predate this process
    j['waiting_since'] = min(since, now) if since is not None else now
    j['pids'].sort()
    out.append(j)
  return out


def region_of(zone):
  return zone.rsplit('-', 1)[0] if zone and zone.count('-') >= 2 else None


def supervisors(reg, runs, waiting_state, now, stale_s=1800):
  """Registered experiments asking for a slot (fleet.could_use's rule), as jobs, if their status file is fresher than
  stale_s (a supervisor that stopped long ago still says PENDING_CAPACITY). waiting_state ({key: since}) is updated in
  place: a key starts at the poll that first sees it waiting and is dropped when it stops."""
  out, seen = [], set()
  for key, e in reg.items():
    v = runs.get(key) or {}
    if v.get('age') is None or v['age'] > stale_s:
      continue
    if not (v.get('phase') == 'PENDING_CAPACITY' and not v.get('error') and e.get('expect_running', True)
            and str(v.get('pool') or '').startswith('waiting:')):
      continue
    pl = e.get('placement') or {}
    zones = list(pl.get('zones') or [])
    regions = sorted({region_of(z) for z in zones if region_of(z)} or set((e.get('regions') or {}).keys()))
    seen.add(key)
    since = waiting_state.get(key)
    if not isinstance(since, (int, float)) or isinstance(since, bool):
      since = waiting_state[key] = now
    out.append(dict(kind='supervisor', out=key, name=key, regions=regions, zones=zones,
                    accs=sorted(pl.get('accelerators') or []), waiting_since=since,
                    jobman_experiment=e.get('jobman_experiment')))
  for key in list(waiting_state):
    if key not in seen:
      del waiting_state[key]
  return out


def job_regions(job):
  return job.get('regions') or ([job['region']] if job.get('region') else [])


def fits(job, row):
  """(fits, why) for an idle fleet row: same region (and zone, when the job names zones) and an accepted accelerator.
  A slot assigned to an ACTIVE experiment is not free for a driver (supervisors leave other experiments' slots alone)."""
  why = []
  regions = job_regions(job)
  if regions and region_of(row.get('zone')) not in regions:
    why.append(f'region {region_of(row.get("zone"))} not in {regions}')
  if job.get('zones') and row.get('zone') not in job['zones']:
    why.append(f'zone {row.get("zone")} not in {job["zones"]}')
  if job.get('accs') and row.get('accelerator') not in job['accs']:
    why.append(f'accelerator {row.get("accelerator")} not in {job["accs"]}')
  if not owner_ok(job, row):
    why.append(f'slot assigned to ACTIVE experiment {row["owner"]}')
  return not why, '; '.join(why) or 'fits'


def owner_ok(job, row):
  """A slot assigned to an ACTIVE experiment is free only for that experiment's own supervisor."""
  return not row.get('owner') or (job.get('kind') == 'supervisor' and job.get('jobman_experiment') == row['owner'])


def usable(row, now, idle_s, ignore_acc=()):
  """An idle fleet row worth offering: idle at least idle_s, healthy (or health unknown), not an ignored type."""
  return (row.get('use') == 'idle' and now - row.get('idle_since', now) >= idle_s
          and row.get('health') in (None, 'HEALTHY') and row.get('accelerator') not in ignore_acc)


def stranded(jobs, rows, now, wait_s, idle_s, ignore_acc=()):
  """Jobs that have waited at least wait_s while none of their accelerator types has a usable idle TPU (idle at least
  idle_s, unassigned) in their regions, but another type does. Returns [(job, {accelerator: [tpu names]})]."""
  idle = [r for r in rows if usable(r, now, idle_s, ignore_acc)]
  out = []
  for j in jobs:
    if not j.get('accs') or now - j['waiting_since'] < wait_s:
      continue   # a job that takes any type never strands on one
    regions = set(job_regions(j))
    local = [r for r in idle if region_of(r.get('zone')) in regions and (not j.get('zones') or r.get('zone') in j['zones'])
             and owner_ok(j, r)]
    if any(r.get('accelerator') in j['accs'] for r in local):
      continue   # one of its types is idle: an idle_tpu event lists it as a fit
    others = {}
    for r in local:
      others.setdefault(r['accelerator'], []).append(r['name'])
    if others:
      out.append((j, {a: sorted(n) for a, n in sorted(others.items())}))
  return out
