"""hx: the sft-rl research harness CLI. Run `python3 harness/hx.py --help`."""
import argparse
import json
import os
import sys
import time

from . import agents
from . import codexw
from . import hooks
from . import monitor
from . import plan as planlib
from . import store
from . import tpus
from . import wake


def cmd_status(a, cfg):
  if a.json:
    print(json.dumps(monitor.take_snapshot(cfg), indent=1, default=str))
  else:
    print(hooks.brief(cfg, journal_entries=0 if a.short else 2))


def cmd_watch(a, cfg):
  snap, events = monitor.watch_once(cfg)
  for e in events:
    print(f'[{e["id"]}] {e["sev"]:6} {e["kind"]}: {e["msg"]}')
  go, why = wake.should_wake(cfg)
  if a.no_wake:
    print(f'wake: {"would wake" if go else "no"} ({why}); --no-wake given')
  elif go:
    print(f'wake: {why}: {wake.trigger(cfg)}')
  else:
    print(f'wake: no ({why})')


def cmd_events(a, cfg):
  if a.wake:
    w = store.load_json(store.state_dir(cfg) / 'wakes' / f'{a.wake}.json', {})
    ids = set(w.get('events', []))
    evs = [e for e in store.read_events(cfg) if e['id'] in ids]
  elif a.pending:
    evs = store.pending(cfg)
  else:
    evs = [e for e in store.read_events(cfg) if a.all or e['sev'] != 'info'][-a.n:]
  acks = store.acks(cfg)
  for e in evs:
    k = acks.get(e['id'])
    tag = f' (acked: {k["note"][:80]})' if k else ''
    print(f'[{e["id"]}] {time.strftime("%m-%d %H:%M", time.localtime(e["at"]))} {e["sev"]:6} {e["kind"]}: {e["msg"]}{tag}')
    if a.verbose and e.get('data'):
      print(f'    {json.dumps(e["data"], default=str)}')


def cmd_ack(a, cfg):
  events = {e['id']: e for e in store.read_events(cfg)}
  ids = [i for i in a.ids if i in events]
  missing = sorted(set(a.ids) - set(events))
  if a.ids == ['all-pending']:
    # A headless run acks only action events; messages meant for the user stay in their brief.
    ids = [e['id'] for e in store.pending(cfg, sevs=('action',) if store.orchestrator_mode() else ('action', 'user'))]
    missing = []
  if missing:
    raise SystemExit(f'Unknown event ids: {missing}')
  if store.orchestrator_mode():
    user_ids = [i for i in ids if events[i]['sev'] == 'user']
    if user_ids:
      raise SystemExit(f'Refused: {user_ids} are messages for the user; only the user acks them')
  snooze = store.parse_duration(a.snooze) if a.snooze else None
  store.ack(ids, a.note, planlib.by(), snooze, cfg)
  print(f'acked {len(ids)}' + (f', snoozed {a.snooze}' if snooze else ''))


def cmd_notify(a, cfg):
  store.append_events([store.make_event('notify', 'user', planlib.by(), a.message)], cfg)
  print('recorded for the user (shown at the start of every session in this repo)')


def cmd_journal(a, cfg):
  wid = os.environ.get('HARNESS_WAKE_ID')
  head = time.strftime('%Y-%m-%d %H:%M %Z') + (f' · wake {wid}' if wid else ' · session')
  path = store.HARNESS / 'JOURNAL.md'
  with store.locked('journal', cfg), open(path, 'a') as f:
    if path.stat().st_size == 0:
      f.write('# Research journal\n')
    f.write(f'\n## {head}\n\n{a.message.strip()}\n')
  if wid:
    with store.locked('wake', cfg):
      wp = store.state_dir(cfg) / 'wakes' / f'{wid}.json'
      w = store.load_json(wp)
      if w is not None:
        w['journaled'] = True
        store.save_json(wp, w)
  print(f'appended to {path}')


def cmd_plan(a, cfg):
  if a.plan_cmd in (None, 'show'):
    p = planlib.load()
    ledger = store.load_json(store.state_dir(cfg) / 'ledger.json', {})
    print(f'budget: {ledger.get("total", 0):.1f} used, {planlib.committed(p, ledger):.1f} still expected from running '
          f'items, limit {(p.get("budget") or {}).get("chip_hours")} chip-hours')
    b = p.get('budget') or {}
    print(f'auto-start: {planlib.auto_used(p):.0f} of {b.get("auto_chip_hours")} chip-hours used, at most '
          f'{b.get("auto_item_max_chip_hours")} per item (evals proposed with --auto)')
    for it in p.get('items', []):
      check = it.get('status') == 'ready' or (it.get('status') == 'proposed' and it.get('auto'))
      why = planlib.check_start(p, it, ledger) if check else None
      tags = (' auto' if it.get('auto') else '') + (' auto-started' if it.get('auto_started') else '')
      print(f'- {it["id"]} [{it.get("status")}{tags}] est {it.get("est_chip_hours")} chip-h: {it.get("title")}'
            + (f'\n    cannot start: {why}' if why else '') + (f'\n    question: {it["question"]}' if it.get('question') else ''))
  elif a.plan_cmd == 'start':
    it = planlib.start(a.id, a.note, cfg)
    print(f'{it["id"]} is running. Launch it now as its "launch" field says, then verify measured progress.')
  elif a.plan_cmd == 'set':
    planlib.set_status(a.id, a.status, a.note)
    print(f'{a.id} -> {a.status}')
  elif a.plan_cmd == 'propose':
    planlib.propose(a.id, a.title, a.launch, a.est, a.depends, a.experiment, a.why, a.kind, a.auto, a.question)
    print(f'proposed {a.id}; ' + ('it may auto-start inside the auto caps (`hx.py plan start`)' if a.auto else
                                   'the user approves it by setting status "ready"'))
  elif a.plan_cmd == 'auto':
    planlib.make_auto(a.id, a.kind, a.question)
    print(f'{a.id}: may auto-start inside the auto caps (`hx.py plan start {a.id} --note ...`)')
  elif a.plan_cmd == 'ask':
    planlib.ask(a.id, a.question)
    print(f'{a.id}: question recorded; the brief shows it until the user answers')
  elif a.plan_cmd == 'answer':
    planlib.answer(a.id, a.text)
    print(f'{a.id}: answer recorded, question cleared')


def cmd_tpus(a, cfg):
  if a.release_stale or a.dry_run:
    r = tpus.release_stale(cfg.get('jobman_python', '~/.venvs/jobman-v4/bin/python'), dry_run=a.dry_run)
    n = sum(len(v['slots']) for v in r['released'].values())
    m = sum(len(v) for v in r['routing_released'].values())
    print(f'{"would release" if a.dry_run else "released"} {n} registry assignment(s) and {m} routing entr(ies) of non-ACTIVE '
          f'experiments' + (f'; backup {r["backup"]}' if r.get('backup') else ''))
    for eid, v in r['released'].items():
      print(f'  {v["lifecycle"]} {eid}: {len(v["slots"])} slot(s)')
    if r.get('applied'):
      store.append_events([store.make_event('slots_released', 'info', 'jobman', f'released {n} stale assignment(s), {m} routing '
                                            f'entr(ies); backup {r["backup"]}')], cfg)
    return
  snap = monitor.take_snapshot(cfg)
  slots = snap.get('slots') or {}
  if a.fleet:
    from . import fleet  # pylint: disable=import-outside-toplevel
    fl = fleet.classify(fleet.refresh(dict(cfg, fleet_poll_minutes=0) if a.refresh else cfg), slots, time.time(),
                        dict(store.load_json(store.state_dir(cfg) / 'fleet-state.json', {})))
    print(f'Your TPUs (listed {store.ago(fl["listed_at"])}): {fl["live"]} live, {fl["busy"]} busy, {fl["idle"]} idle, '
          f'{fl["unmanaged"]} outside Jobman, {fl["not_ready"]} not READY')
    for r in fl['rows']:
      print(f'  {r.get("zone") or "?":16} {r.get("accelerator") or "?":9} {r.get("state") or "UNKNOWN":10} {r["use"]:10} {r["name"]}'
            + (f'  slot {r["resource_id"]}' if r.get('resource_id') else '') + (f'  claimed by {r["claimed_by"]}' if r.get('claimed_by') else ''))
    for z, err in fl['errors'].items():
      print(f'  {z}: listing failed: {err}')
    return
  print('Jobman slots by owner class (active = assigned to an ACTIVE experiment; stale = assigned to a finished, abandoned or '
        'paused one, which is free). Ownership only: READY/idle needs a probe.')
  for k, v in sorted((slots.get('summary') or {}).items()):
    region, acc = k.split('|')
    if a.region and region != a.region:
      continue
    print(f'  {region:16} {acc:9} ' + '  '.join(f'{c} {n}' for c, n in sorted(v.items())))
  for rid, v in sorted((slots.get('stale') or {}).items()):
    print(f'  stale: {rid} -> {v["owner"]} ({v["lifecycle"]})')


def cmd_agents(a, cfg):
  if a.sync:
    for p in agents.sync():
      print(f'wrote {p}')
    return
  for x in agents.claude_agents():
    print(f'- {x["name"]} (model {x.get("model", "inherit")}): {x["description"][:150]}')
  d = agents.drift()
  print('Codex roles in sync with .claude/agents' if not d else f'Codex roles out of date: {d}; run `hx.py agents --sync`')
  if a.check and d:
    return 1


def cmd_codex(a, cfg):
  rec = codexw.run(a.task, write=a.write, timeout_min=a.timeout, model=a.model, cfg=cfg)
  print(json.dumps(dict(id=rec['id'], exit=rec['exit'], seconds=rec['seconds']), indent=None))
  last = store.state_dir(cfg) / 'codex' / f'{rec["id"]}.last.txt'
  if rec.get('protected_changed'):
    print(f'WARNING: the worker changed protected harness files {rec["protected_changed"]}; review with '
          f'`git diff -- {" ".join(rec["protected_changed"])}`.\n')
  print((last.read_text().strip() if last.exists() else '') or '(no final message; see ~/.local/state/sftrl-harness/codex/' + rec['id'] + '.log)')
  return 0 if rec['exit'] == 0 else 1


def cmd_orchestrate(a, cfg):
  return wake.orchestrate(cfg, force=a.force)


def cmd_wake(a, cfg):
  go, why = wake.should_wake(cfg)
  if not go and not a.force:
    raise SystemExit(f'not waking: {why} (use --force)')
  # Pending events: start the unit (it loads ~/.config/sftrl-harness/env and is not tied to this terminal). Forced with
  # nothing pending: run here (orchestrate reads the env file itself).
  if go or store.pending(cfg, sevs=('action',)):
    print(wake.trigger(cfg))
  else:
    print('forced: ' + str(wake.orchestrate(cfg, force=True)))


def main(argv=None):
  ap = argparse.ArgumentParser(prog='hx', description=__doc__)
  sub = ap.add_subparsers(dest='cmd', required=True)
  s = sub.add_parser('status', help='brief of runs, pending events, plan and budget')
  s.add_argument('--json', action='store_true', help='raw snapshot JSON')
  s.add_argument('--short', action='store_true', help='leave out the journal')
  s.set_defaults(fn=cmd_status)
  s = sub.add_parser('watch', help='one poll: record events, wake the orchestrator if needed (the timer runs this)')
  s.add_argument('--no-wake', action='store_true')
  s.set_defaults(fn=cmd_watch)
  s = sub.add_parser('events', help='list events')
  s.add_argument('--pending', action='store_true')
  s.add_argument('--all', action='store_true', help='include info events')
  s.add_argument('--wake', help='events of one wake')
  s.add_argument('-n', type=int, default=30)
  s.add_argument('-v', '--verbose', action='store_true')
  s.set_defaults(fn=cmd_events)
  s = sub.add_parser('ack', help='acknowledge events (ids, or all-pending)')
  s.add_argument('ids', nargs='+')
  s.add_argument('--note', required=True)
  s.add_argument('--snooze', help='re-raise after this long, e.g. 6h')
  s.set_defaults(fn=cmd_ack)
  s = sub.add_parser('notify', help='leave a message for the user')
  s.add_argument('message')
  s.set_defaults(fn=cmd_notify)
  s = sub.add_parser('journal', help='append an entry to harness/JOURNAL.md')
  s.add_argument('message')
  s.set_defaults(fn=cmd_journal)
  s = sub.add_parser('plan', help='show or change the research plan')
  ps = s.add_subparsers(dest='plan_cmd')
  ps.add_parser('show')
  x = ps.add_parser('start', help='mark a ready (or auto) item running (checks dependencies, budget and auto caps)')
  x.add_argument('id')
  x.add_argument('--note', required=True)
  x = ps.add_parser('set', help='set status: done, blocked, dropped, proposed (ready only by the user)')
  x.add_argument('id')
  x.add_argument('status', choices=planlib.STATUSES)
  x.add_argument('--note', required=True)
  x = ps.add_parser('propose', help='add a proposed item')
  x.add_argument('id')
  x.add_argument('--title', required=True)
  x.add_argument('--launch', required=True, help='how to launch it, concretely')
  x.add_argument('--est', type=float, help='estimated chip-hours')
  x.add_argument('--experiment', help='harness/experiments.json key that will monitor it')
  x.add_argument('--depends', nargs='*', default=[])
  x.add_argument('--why', required=True)
  x.add_argument('--kind', choices=('training', 'eval', 'analysis'), help='eval and training items may auto-start with --auto')
  x.add_argument('--auto', action='store_true', help='may start without "ready", inside the auto caps (evals; training only from a user session)')
  x.add_argument('--question', help='what to ask the user about it (required before an auto item starts)')
  x = ps.add_parser('auto', help='let a proposed eval or training item auto-start inside the auto caps, with a question for the user (training: user sessions only)')
  x.add_argument('id')
  x.add_argument('--kind', required=True, choices=planlib.AUTO_KINDS)
  x.add_argument('--question', required=True)
  x = ps.add_parser('ask', help='attach a question for the user to an item (shown in the brief)')
  x.add_argument('id')
  x.add_argument('question')
  x = ps.add_parser('answer', help="record the user's answer and clear the question (user sessions only)")
  x.add_argument('id')
  x.add_argument('text')
  s.set_defaults(fn=cmd_plan)
  s = sub.add_parser('tpus', help='Jobman slot ownership; release assignments of non-ACTIVE experiments')
  s.add_argument('--region')
  s.add_argument('--release-stale', action='store_true', help='back up and release assignments of non-ACTIVE experiments')
  s.add_argument('--dry-run', action='store_true', help='show what --release-stale would release')
  s.add_argument('--fleet', action='store_true', help='your live TPUs and which are busy or idle (cached listing)')
  s.add_argument('--refresh', action='store_true', help='with --fleet: list the zones now instead of using the cache')
  s.set_defaults(fn=cmd_tpus)
  s = sub.add_parser('agents', help='list subagents; --sync writes the Codex roles from .claude/agents')
  s.add_argument('--sync', action='store_true')
  s.add_argument('--check', action='store_true', help='exit 1 if the Codex roles are out of date')
  s.set_defaults(fn=cmd_agents)
  s = sub.add_parser('codex', help='hand a self-contained task to a headless Codex worker; prints its answer')
  s.add_argument('task')
  s.add_argument('--write', action='store_true', help='let it edit files in the repo (workspace-write sandbox)')
  s.add_argument('--timeout', type=int, default=30, help='minutes')
  s.add_argument('--model')
  s.set_defaults(fn=cmd_codex)
  s = sub.add_parser('orchestrate', help='run one headless orchestrator session now (the orchestrator unit runs this)')
  s.add_argument('--force', action='store_true', help='run even with no pending action events')
  s.set_defaults(fn=cmd_orchestrate)
  s = sub.add_parser('wake', help='wake the orchestrator if the wake policy allows')
  s.add_argument('--force', action='store_true')
  s.set_defaults(fn=cmd_wake)
  s = sub.add_parser('hook', help='Claude Code hook entry point')
  s.add_argument('name', choices=sorted(hooks.HANDLERS))
  s.set_defaults(fn=lambda a, cfg: hooks.main(a.name))
  a = ap.parse_args(argv)
  return a.fn(a, store.config()) or 0


if __name__ == '__main__':
  sys.exit(main())
