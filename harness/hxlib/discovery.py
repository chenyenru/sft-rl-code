"""Keep the harness registry in step with what actually runs.

- An ACTIVE Jobman experiment that no harness entry follows is reported (`unmonitored`), so a run another session
  started does not go unwatched.
- A registered supervisor whose unit is no longer active while its status file stays fresh was usually relaunched
  under another unit name (sessions use systemd-run). When exactly one running user unit runs the entry's `launcher`
  (its script plus arguments), the registry's `unit` is updated to it and an info event records the rename.
"""
import json
import os
import re
import subprocess

from . import store


def running_units(timeout=20):
  """{unit: ExecStart text} for running user services: two systemctl calls in all, with a hard timeout each."""
  try:
    listing = subprocess.run(['systemctl', '--user', 'list-units', '--type=service', '--state=running', '--no-legend', '--plain'],
                             capture_output=True, text=True, timeout=timeout).stdout
    units = [l.split(' ', 1)[0].strip() for l in listing.splitlines() if l.split(' ', 1)[0].strip().endswith('.service')]
    if not units:
      return {}
    shown = subprocess.run(['systemctl', '--user', 'show', '-p', 'Id', '-p', 'ExecStart', *units], capture_output=True, text=True,
                           timeout=timeout).stdout
  except (OSError, subprocess.TimeoutExpired):
    return {}
  out, current = {}, {}
  for block in shown.split('\n\n'):
    current = dict(l.split('=', 1) for l in block.splitlines() if '=' in l)
    if current.get('Id'):
      out[current['Id']] = current.get('ExecStart', '')
  return out


def argv_of(execstart):
  """The argv[] of a systemd ExecStart property (`{ path=... ; argv[]=a b c ; ... }`), or the plain words."""
  m = re.search(r'argv\[\]=([^;]*)', execstart)
  return (m.group(1) if m else execstart).split()


def launcher_matches(execstart, launcher):
  """True when the unit runs `<python> [-flags] <launcher script> <exactly the launcher's arguments>`."""
  script, *args = launcher.split()
  script = os.path.realpath(script if os.path.isabs(script) else str(store.REPO / script))   # /home/<alias> paths too
  argv = argv_of(execstart)
  if not argv or not os.path.basename(argv[0]).startswith('python'):
    return False
  i = 1
  while i < len(argv) and argv[i].startswith('-'):
    i += 1
  return i < len(argv) and os.path.realpath(argv[i]) == script and argv[i + 1:] == args


def candidates(reg, snap, prev, stale_s):
  """Entries worth a unit search: launcher known, unit not active, and the status file still being written (fresh now and
  newer than at the previous poll). A crashed supervisor leaves a fresh but frozen status file: not a candidate."""
  out = []
  prev_runs = (prev or {}).get('runs') or {}
  for key, e in reg.items():
    if not e.get('launcher') or not e.get('unit') or snap.get('units', {}).get(e['unit']) == 'active':
      continue
    v, pv = (snap.get('runs') or {}).get(key) or {}, prev_runs.get(key) or {}
    if v.get('age') is None or v['age'] > stale_s or not v.get('at') or not pv.get('at') or v['at'] <= pv['at']:
      continue
    out.append(key)
  return out


def find_renames(reg, snap, units, stale_s, prev=None, keys=None):
  """[(key, old_unit, new_unit)] for candidate entries that exactly one running unit runs the launcher of."""
  out = []
  for key in (keys if keys is not None else candidates(reg, snap, prev, stale_s)):
    e = reg[key]
    hits = [u for u, cmd in units.items() if launcher_matches(cmd, e['launcher'])]
    if len(hits) == 1 and hits[0] != e['unit']:
      out.append((key, e['unit'], hits[0]))
  return out


def apply_renames(renames, path=None):
  """Write the new unit names into harness/experiments.json (under the registry lock); returns those applied."""
  if not renames:
    return []
  path = path or os.environ.get('HARNESS_EXPERIMENTS') or (store.HARNESS / 'experiments.json')
  applied = []
  lock = store.try_lock('registry')
  if lock is None:   # someone else is writing the registry: try again next poll rather than block the watcher
    return []
  try:
    data = json.loads(open(path).read())
    for key, old, new in renames:
      e = data.get('experiments', {}).get(key)
      if e is not None and e.get('unit') == old:   # someone may have corrected it meanwhile: never overwrite that
        e['unit'] = new
        applied.append((key, old, new))
    if applied:
      store.save_json(path, data)
  finally:
    lock.close()
  return applied


def unmonitored(snap, reg):
  """ACTIVE Jobman experiments with no harness entry: {experiment_id: title}."""
  followed = {e.get('jobman_experiment') for e in reg.values()}
  return {eid: b.get('title') for eid, b in (snap.get('board') or {}).items()
          if b.get('lifecycle') == 'ACTIVE' and eid not in followed}
