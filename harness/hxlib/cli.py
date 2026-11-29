"""hx: the sft-rl research harness CLI. Run `python3 harness/hx.py --help`."""
import argparse
import json
import os
import sys
import time

from . import hooks
from . import monitor
from . import plan as planlib
from . import store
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
  known = {e['id'] for e in store.read_events(cfg)}
  ids = [i for i in a.ids if i in known]
  missing = sorted(set(a.ids) - known)
  if a.ids == ['all-pending']:
    ids = [e['id'] for e in store.pending(cfg)]
    missing = []
  if missing:
    raise SystemExit(f'Unknown event ids: {missing}')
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
  text = path.read_text() if path.exists() else '# Research journal\n'
  path.write_text(text.rstrip('\n') + f'\n\n## {head}\n\n{a.message.strip()}\n')
  if wid:
    wp = store.state_dir(cfg) / 'wakes' / f'{wid}.json'
    w = store.load_json(wp, {})
    w['journaled'] = True
    store.save_json(wp, w)
  print(f'appended to {path}')


def cmd_plan(a, cfg):
  if a.plan_cmd in (None, 'show'):
    p = planlib.load()
    ledger = store.load_json(store.state_dir(cfg) / 'ledger.json', {})
    print(f'budget: {ledger.get("total", 0):.1f} used, {planlib.committed(p, ledger):.1f} still expected from running '
          f'items, limit {(p.get("budget") or {}).get("chip_hours")} chip-hours')
    for it in p.get('items', []):
      why = planlib.check_start(p, it, ledger) if it.get('status') == 'ready' else None
      print(f'- {it["id"]} [{it.get("status")}] est {it.get("est_chip_hours")} chip-h: {it.get("title")}'
            + (f'\n    cannot start: {why}' if why else ''))
  elif a.plan_cmd == 'start':
    it = planlib.start(a.id, a.note, cfg)
    print(f'{it["id"]} is running. Launch it now as its "launch" field says, then verify measured progress.')
  elif a.plan_cmd == 'set':
    planlib.set_status(a.id, a.status, a.note)
    print(f'{a.id} -> {a.status}')
  elif a.plan_cmd == 'propose':
    planlib.propose(a.id, a.title, a.launch, a.est, a.depends, a.experiment, a.why)
    print(f'proposed {a.id}; the user approves it by setting status "ready"')


def cmd_orchestrate(a, cfg):
  return wake.orchestrate(cfg, force=a.force)


def cmd_wake(a, cfg):
  go, why = wake.should_wake(cfg)
  if not go and not a.force:
    raise SystemExit(f'not waking: {why} (use --force)')
  print(wake.trigger(cfg) if go else 'forced: ' + str(wake.orchestrate(cfg, force=True)))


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
  x = ps.add_parser('start', help='mark a ready item running (checks dependencies and budget)')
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
  s.set_defaults(fn=cmd_plan)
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
