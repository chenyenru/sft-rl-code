"""The research plan (harness/plan.json) and its chip-hour budget.

Statuses: proposed -> ready -> running -> done, plus blocked and dropped. Only the user moves an item to `ready`; that is
the approval. The orchestrator may propose items, start ready ones inside the budget, and close running ones.

Auto-start (user 2026-11-29: "have the eval build be automatic ... ask about it but try to start a run before it"): an
item proposed with `auto` and a kind in AUTO_KINDS (evals) may be started without `ready`, inside the main budget AND
the separate caps budget.auto_chip_hours (all auto-started items together) and budget.auto_item_max_chip_hours (one
item). Such an item records `auto_started` and carries a `question` for the user; the brief shows it until the user
answers (`hx.py plan answer`). Unset caps turn auto-start off.
"""
import math
import os
from pathlib import Path
import time

from . import store

STATUSES = ('proposed', 'ready', 'running', 'done', 'blocked', 'dropped')
AUTO_KINDS = ('eval',)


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


def valid_est(est):
  return isinstance(est, (int, float)) and not isinstance(est, bool) and math.isfinite(est) and est > 0


def auto_used(plan):
  """The auto cap's running total: the estimate of every auto start, each time an item was started that way (an item
  set back to proposed and restarted counts again)."""
  return sum(i['est_chip_hours'] * sum(1 for h in i.get('history', []) if h.get('auto_started'))
             for i in plan.get('items', []) if valid_est(i.get('est_chip_hours')))


def auto_problem(plan, it):
  """Why a proposed auto item cannot auto-start, or None."""
  if has_run(it) and store.orchestrator_mode():
    return f'{it["id"]} has run before; another auto start needs the user (set it ready)'
  if not it.get('auto') or it.get('kind') not in AUTO_KINDS:
    return (f'{it["id"]} is proposed; only the user moves an item to ready (auto-start covers only items proposed with '
            f'--auto and a kind in {AUTO_KINDS})')
  if not str(it.get('question') or '').strip():
    return f'{it["id"]} needs a question for the user before it auto-starts (`hx.py plan ask`)'
  e = store.registry().get(it.get('experiment') or '')
  if e is None or e.get('kind') != 'eval':
    return (f'{it["id"]}: auto-start needs its experiment registered in harness/experiments.json with kind "eval" '
            f'(got {e.get("kind") if e else "no entry"}); training never auto-starts')
  b = plan.get('budget') or {}
  cap, item_cap = b.get('auto_chip_hours'), b.get('auto_item_max_chip_hours')
  if cap is None or item_cap is None:
    return 'auto-start is off: plan.json budget.auto_chip_hours and auto_item_max_chip_hours are not set'
  est = it.get('est_chip_hours')
  if not valid_est(est):
    return f'{it["id"]} needs a positive est_chip_hours'
  if est > item_cap:
    return f'{it["id"]} estimates {est} chip-hours, over the auto per-item cap of {item_cap}: ask the user'
  if auto_used(plan) + est > cap:
    return f'auto cap reached: {auto_used(plan):.0f} + {est} > {cap} chip-hours for auto-started items: ask the user'
  return None


def check_start(plan, it, ledger):
  """Reason the item cannot start, or None."""
  if it.get('status') == 'proposed':
    why = auto_problem(plan, it)
    if why:
      return why
  elif it.get('status') != 'ready':
    return f'{it["id"]} is {it.get("status")}; only the user moves an item to ready'
  if not deps_done(plan, it):
    return f'{it["id"]} depends on unfinished items: {it.get("depends_on")}'
  budget = (plan.get('budget') or {}).get('chip_hours')
  if budget is None:
    return 'plan.json budget.chip_hours is not set; the user sets it'
  est = it.get('est_chip_hours')
  if not valid_est(est):
    return f'{it["id"]} needs a positive, finite est_chip_hours (got {est!r})'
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
  auto = it.get('status') == 'proposed'
  it.update(status='running', started_at=time.time(),
            chip_hours_at_start=ledger.get('by_experiment', {}).get(it['experiment'], 0.0))
  it['ran'] = True
  if auto:
    it['auto_started'] = True
  it.setdefault('history', []).append(dict(at=time.time(), status='running', note=note, by=by(),
                                           **({'auto_started': True} if auto else {})))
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
    ran = has_run(it)
    if store.orchestrator_mode() and status == 'proposed' and (ran or it.get('status') not in ('blocked', 'proposed')):
      raise SystemExit('Refused: only a blocked item that never ran goes back to proposed; one that ran goes to done, '
                       'blocked or dropped')
    if ran:
      it['ran'] = True   # sticky: a later blocked -> proposed cannot make it look fresh
    it['status'] = status
    it.setdefault('history', []).append(dict(at=time.time(), status=status, note=note, by=by()))
    save(plan)
  return it


def has_run(it):
  """Whether the item has ever run: running or done now, marked `ran`, or a running entry in its history."""
  return bool(it.get('ran') or it.get('status') in ('running', 'done')
              or any(h.get('status') == 'running' for h in it.get('history', [])))


def propose(item_id, title, launch, est, depends, experiment, why, kind=None, auto=False, question=None):
  with store.locked('plan'):
    return _propose(item_id, title, launch, est, depends, experiment, why, kind, auto, question)


def _propose(item_id, title, launch, est, depends, experiment, why, kind=None, auto=False, question=None):
  if auto and kind not in AUTO_KINDS:
    raise SystemExit(f'--auto is only for kinds {AUTO_KINDS}')
  if (est is not None or auto) and not valid_est(est):
    raise SystemExit(f'--est must be a positive, finite number of chip-hours (got {est!r}; required with --auto)')
  if question is not None and not question.strip():
    raise SystemExit('--question must not be blank')
  plan = load()
  if any(i['id'] == item_id for i in plan.get('items', [])):
    raise SystemExit(f'Plan item {item_id!r} exists')
  it = dict(id=item_id, title=title, status='proposed', experiment=experiment, est_chip_hours=est,
            depends_on=depends or [], launch=launch, why=why,
            history=[dict(at=time.time(), status='proposed', note=why, by=by())])
  if kind:
    it['kind'] = kind
  if auto:
    it['auto'] = True
  if question:
    it['question'] = question
  plan.setdefault('items', []).append(it)
  save(plan)
  return it


def make_auto(item_id, kind, question):
  """Turn a proposed item into an auto-startable one (kind in AUTO_KINDS), with its question for the user."""
  if kind not in AUTO_KINDS:
    raise SystemExit(f'auto is only for kinds {AUTO_KINDS}')
  if not question.strip():
    raise SystemExit('the question must not be blank')
  with store.locked('plan'):
    plan = load()
    it = item(plan, item_id)
    if it.get('status') != 'proposed':
      raise SystemExit(f'{item_id} is {it.get("status")}; only a proposed item can be made auto')
    it.update(kind=kind, auto=True, question=question)
    it.setdefault('history', []).append(dict(at=time.time(), status='proposed', note=f'auto-start allowed; asked: {question}',
                                             by=by()))
    save(plan)
  return it


def ask(item_id, question):
  """Attach a question for the user to an item; the brief shows it until the user answers."""
  if not question.strip():
    raise SystemExit('the question must not be blank')
  with store.locked('plan'):
    plan = load()
    it = item(plan, item_id)
    it['question'] = question
    it.setdefault('history', []).append(dict(at=time.time(), status=it.get('status'), note=f'asked: {question}', by=by()))
    save(plan)
  return it


def answer(item_id, text):
  """Record the user's answer and clear the question (user sessions only)."""
  if store.orchestrator_mode():
    raise SystemExit('Refused: only the user answers questions')
  with store.locked('plan'):
    plan = load()
    it = item(plan, item_id)
    q = it.pop('question', None)
    it.setdefault('history', []).append(dict(at=time.time(), status=it.get('status'), note=f'user answered {q!r}: {text}',
                                             by=by()))
    save(plan)
  return it


def questions(plan):
  """Items with an open question for the user, auto-started ones first. A finished item keeps its question until the
  user answers (a fast eval can finish before the user is back); only dropped items hide it."""
  qs = [i for i in plan.get('items', []) if i.get('question') and i.get('status') != 'dropped']
  return sorted(qs, key=lambda i: not i.get('auto_started'))


def by():
  return f'orchestrator:{os.environ.get("HARNESS_WAKE_ID", "?")}' if store.orchestrator_mode() else 'user-session'
