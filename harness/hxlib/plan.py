"""The research plan (harness/plan.json) and its chip-hour budget.

Statuses: proposed -> ready -> running -> done, plus blocked and dropped. Only the user moves an item to `ready`; that is
the approval. The orchestrator may propose items, start ready ones inside the budget, and close running ones.
"""
import os
from pathlib import Path
import time

from . import store

STATUSES = ('proposed', 'ready', 'running', 'done', 'blocked', 'dropped')


def path():
  return Path(os.environ.get('HARNESS_PLAN', store.HARNESS / 'plan.json'))


def load():
  return store.load_json(path(), {'budget': {}, 'items': []})


def save(plan):
  store.save_json(path(), plan)


def item(plan, item_id):
  for it in plan.get('items', []):
    if it['id'] == item_id:
      return it
  raise SystemExit(f'No plan item {item_id!r}')


def deps_done(plan, it):
  status = {i['id']: i.get('status') for i in plan.get('items', [])}
  return all(status.get(d) == 'done' for d in it.get('depends_on') or [])


def launchable(plan):
  return [i for i in plan.get('items', []) if i.get('status') == 'ready' and deps_done(plan, i)]


def spent(cfg=None):
  return store.load_json(store.state_dir(cfg) / 'ledger.json', {}).get('total', 0.0)


def committed(plan, ledger):
  """Chip-hours still expected from running items. An experiment's use since its earliest running item started is
  shared out across its running items in start order, so two items on one experiment do not both subtract it all."""
  by = ledger.get('by_experiment', {})
  groups = {}
  for it in plan.get('items', []):
    if it.get('status') == 'running' and it.get('est_chip_hours'):
      groups.setdefault(it.get('experiment'), []).append(it)
  total = 0.0
  for exp, items in groups.items():
    items.sort(key=lambda i: i.get('started_at', 0))
    pool = max(0.0, by.get(exp, 0.0) - min(i.get('chip_hours_at_start', 0.0) for i in items))
    for it in items:
      used = min(pool, it['est_chip_hours'])
      pool -= used
      total += it['est_chip_hours'] - used
  return total


def check_start(plan, it, ledger):
  """Reason the item cannot start, or None."""
  if it.get('status') != 'ready':
    return f'{it["id"]} is {it.get("status")}; only the user moves an item to ready'
  if not deps_done(plan, it):
    return f'{it["id"]} depends on unfinished items: {it.get("depends_on")}'
  budget = (plan.get('budget') or {}).get('chip_hours')
  if budget is None:
    return 'plan.json budget.chip_hours is not set; the user sets it'
  est = it.get('est_chip_hours')
  if not est:
    return f'{it["id"]} has no est_chip_hours'
  used, held = ledger.get('total', 0.0), committed(plan, ledger)
  if used + held + est > budget:
    return f'over budget: spent {used:.0f} + still expected from running items {held:.0f} + {est} > {budget} chip-hours'
  if not it.get('experiment'):
    return f'{it["id"]} names no experiment key from harness/experiments.json to monitor'
  e = store.registry().get(it['experiment'])
  if e is None:
    return (f'register {it["experiment"]} in harness/experiments.json first (title, kind, regions for training, unit, '
            'status_path) so the watcher can follow it')
  if e.get('kind') == 'training':
    from . import monitor  # pylint: disable=import-outside-toplevel
    why = monitor.training_region_problem(e, store.config())
    if why:
      return why
  return None


def start(item_id, note, cfg=None):
  with store.locked('plan'):
    return _start(item_id, note, cfg)


def _start(item_id, note, cfg=None):
  plan = load()
  it = item(plan, item_id)
  ledger = store.load_json(store.state_dir(cfg) / 'ledger.json', {})
  why = check_start(plan, it, ledger)
  if why:
    raise SystemExit(f'Refused: {why}')
  it.update(status='running', started_at=time.time(),
            chip_hours_at_start=ledger.get('by_experiment', {}).get(it['experiment'], 0.0))
  it.setdefault('history', []).append(dict(at=time.time(), status='running', note=note, by=by()))
  save(plan)
  return it


def set_status(item_id, status, note):
  if status not in STATUSES:
    raise SystemExit(f'Status must be one of {STATUSES}')
  if status == 'ready' and store.orchestrator_mode():
    raise SystemExit('Refused: only the user moves an item to ready (that is the approval)')
  if status == 'running':
    raise SystemExit('Use `hx plan start` so the budget is checked')
  with store.locked('plan'):
    plan = load()
    it = item(plan, item_id)
    it['status'] = status
    it.setdefault('history', []).append(dict(at=time.time(), status=status, note=note, by=by()))
    save(plan)
  return it


def propose(item_id, title, launch, est, depends, experiment, why):
  with store.locked('plan'):
    return _propose(item_id, title, launch, est, depends, experiment, why)


def _propose(item_id, title, launch, est, depends, experiment, why):
  plan = load()
  if any(i['id'] == item_id for i in plan.get('items', [])):
    raise SystemExit(f'Plan item {item_id!r} exists')
  it = dict(id=item_id, title=title, status='proposed', experiment=experiment, est_chip_hours=est,
            depends_on=depends or [], launch=launch, why=why,
            history=[dict(at=time.time(), status='proposed', note=why, by=by())])
  plan.setdefault('items', []).append(it)
  save(plan)
  return it


def by():
  return f'orchestrator:{os.environ.get("HARNESS_WAKE_ID", "?")}' if store.orchestrator_mode() else 'user-session'
