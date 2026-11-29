"""Your live TPUs and whether each one is doing work.

Every `fleet_poll_minutes` (default 30) the watcher lists TPU VMs once per zone that has a Jobman queue (TPU API only,
a few KB per zone: no Cloud Storage). A TPU counts as yours when its name starts with `<user>-` (config "user").
Each READY one is busy when its Jobman slot has an open claim, idle when it has none, and unmanaged when no Jobman slot
points at it. Between listings the cached list is reused, so the watcher's 10-minute poll stays cheap.
"""
import concurrent.futures
import json
import sqlite3
import subprocess
import time
from pathlib import Path

from . import store

JOBMAN_DB = Path.home() / '.local/state/jobman/jobman.db'


def queue_zones(db=JOBMAN_DB):
  """Zones of every Jobman queue, read-only from Jobman's database."""
  try:
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True)
    zones = set()
    for (cfg,) in con.execute('SELECT config_json FROM queues'):
      try:
        zones.add(json.loads(cfg)['tpu']['zone'])
      except (ValueError, KeyError, TypeError):
        continue
    return sorted(zones)
  except sqlite3.Error:
    return []


def list_zone(zone, timeout=60):
  r = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'list', f'--zone={zone}',
                      '--format=json(name,acceleratorType,state,health)'], capture_output=True, text=True, timeout=timeout)
  if r.returncode:
    raise RuntimeError((r.stderr or r.stdout).strip()[-200:])
  return [dict(name=n['name'].rsplit('/', 1)[-1], zone=zone, accelerator=(n.get('acceleratorType') or '').rsplit('/', 1)[-1],
               state=n.get('state'), health=n.get('health')) for n in json.loads(r.stdout or '[]')]


def refresh(cfg, now=None, lister=list_zone, zones=None, force=False):
  """Return the cached fleet listing, re-listing every fleet_poll_minutes (or now, with force: the watcher forces it
  before an idle alert would rest on an old listing). {at, tpus: [...], errors: {zone: msg}}."""
  now = time.time() if now is None else now
  path = store.state_dir(cfg) / 'fleet.json'
  cached = store.load_json(path)
  every = float(cfg.get('fleet_poll_minutes', 30)) * 60
  if cached and not force and now - cached.get('at', 0) < every:
    return cached
  zones = zones if zones is not None else (cfg.get('fleet_zones') or queue_zones())
  prefix = f'{cfg.get("user", "rebecca")}-'
  tpus, errors = [], {}
  with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(zones))) as pool:
    futures = {pool.submit(lister, z): z for z in zones}
    for f in concurrent.futures.as_completed(futures):
      z = futures[f]
      try:
        tpus += [t for t in f.result() if t['name'].startswith(prefix)]
      except Exception as e:  # pylint: disable=broad-except
        errors[z] = f'{type(e).__name__}: {e}'[:200]
  out = dict(at=now, zones=list(zones), tpus=sorted(tpus, key=lambda t: (t['zone'], t['name'])), errors=errors)
  store.save_json(path, out)
  return out


def classify(listing, slots, now, idle_state, gap_s=1800):
  """Busy/idle/unmanaged for each READY TPU. slots: monitor snapshot 'slots' (tpu_resource, claimed).
  idle_state: {tpu_name: {since, zone, seen}}, updated in place. The idle time starts at the poll that first sees the
  TPU unclaimed (`now`), never at the listing's time: a listing is up to fleet_poll_minutes old, and a claim that
  closed a minute ago must not read as idle since that listing. `seen` is the newest listing time that showed it; an
  idle TPU keeps its start while it stays idle, also while its zone's listing fails (no evidence either way), and
  starts afresh after a gap of gap_s without a fresh listing. Returns {live, busy, idle, unmanaged, not_ready, rows}."""
  tpu_resource, claimed = slots.get('tpu_resource') or {}, slots.get('claimed') or {}
  for name, rec in list(idle_state.items()):   # older state stored a bare timestamp
    if not isinstance(rec, dict):
      idle_state[name] = dict(since=float(rec), zone=None)
  ev = listing.get('at', now)   # evidence time: when the zones were actually listed (a cached listing is reused between)
  rows, seen = [], set()
  for t in listing.get('tpus', []):
    rid = tpu_resource.get(t['name'])
    row = dict(t, resource_id=rid, claimed_by=claimed.get(rid) if rid else None, owner=(slots.get('owner') or {}).get(rid))
    if t.get('state') != 'READY':
      row['use'] = 'not_ready'
    elif rid is None:
      row['use'] = 'unmanaged'
    elif row['claimed_by']:
      row['use'] = 'busy'
    else:
      row['use'] = 'idle'
      seen.add(t['name'])
      rec = idle_state.setdefault(t['name'], dict(since=now, zone=t['zone'], seen=ev))
      if ev - rec.get('seen', rec['since']) > gap_s:   # no fresh listing for a while: count afresh
        rec['since'] = now
      rec['seen'] = max(rec.get('seen', ev), ev)
      row['idle_since'] = rec['since']
    rows.append(row)
  failed = set(listing.get('errors') or {})
  for name, rec in list(idle_state.items()):
    if name not in seen and rec.get('zone') not in failed:
      del idle_state[name]
  count = lambda u: sum(1 for r in rows if r['use'] == u)
  return dict(live=sum(1 for r in rows if r.get('state') == 'READY'), busy=count('busy'), idle=count('idle'),
              unmanaged=count('unmanaged'), not_ready=count('not_ready'), rows=rows, listed_at=listing.get('at'),
              errors=listing.get('errors') or {})


def could_use(tpu, reg, runs, reasons=None):
  """Registered experiments waiting for capacity, split into those whose placement allows this TPU and those whose
  placement excludes it (by zone or accelerator). A TPU whose slot is assigned to an ACTIVE experiment fits only that
  experiment's runs (supervisors leave other experiments' slots alone). `reasons`, when given, gets {key: why} for every
  waiting entry, so the orchestrator can tell a relocatable run (zone only) from one that cannot use this TPU."""
  fits, excluded = [], []
  owner = tpu.get('owner')
  for key, e in reg.items():
    v = runs.get(key) or {}
    # really asking for a slot: a gated or holding supervisor writes another note than the capacity search's "waiting: ..."
    waiting = (v.get('phase') == 'PENDING_CAPACITY' and not v.get('error') and e.get('expect_running', True)
               and str(v.get('pool') or '').startswith('waiting:'))
    if not waiting:
      continue
    pl = e.get('placement') or {}
    zone_ok = not pl.get('zones') or tpu['zone'] in pl['zones']
    acc_ok = not pl.get('accelerators') or tpu['accelerator'] in pl['accelerators']
    owner_ok = not owner or e.get('jobman_experiment') == owner
    (fits if zone_ok and acc_ok and owner_ok else excluded).append(key)
    if reasons is not None:
      why = [w for ok, w in ((zone_ok, f'zone {tpu["zone"]} not in placement {pl.get("zones")}'),
                             (acc_ok, f'accelerator {tpu["accelerator"]} not in {pl.get("accelerators")}'),
                             (owner_ok, f'slot assigned to ACTIVE experiment {owner}')) if not ok]
      reasons[key] = '; '.join(why) or 'fits'
  return fits, excluded
