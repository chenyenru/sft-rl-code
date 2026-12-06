"""Claude Code hook entry points: `hx.py hook <name>` reads the hook JSON on stdin and prints the hook's JSON answer.

session-start   brief: monitored runs, pending events, plan, budget, last wake, recent journal
user-prompt     events that arrived since this session last saw the queue
pre-tool        policy guard (guard.py)
post-tool       reminders after supervisor/host code edits; audit log of orchestrator commands
stop            in a headless orchestrator run, refuse to stop until this wake's events are acked and journaled
"""
import json
import os
import sys
import time
import traceback

from . import guard
from . import monitor
from . import plan as planlib
from . import progress
from . import store

MAX_STOP_BLOCKS = 3


def out(obj):
  if obj is not None:
    sys.stdout.write(json.dumps(obj))


def context(event, text):
  return {'hookSpecificOutput': {'hookEventName': event, 'additionalContext': text}} if text else None


def fresh_snapshot(cfg, max_age=900):
  sd = store.state_dir(cfg)
  snap = store.load_json(sd / 'snapshot.json')
  if snap is None or time.time() - snap.get('at', 0) > max_age:
    snap = monitor.take_snapshot(cfg)  # read-only, local; events stay the watcher's job
    snap['_fresh_from_hook'] = True
  return snap


def run_line(key, e, v, units, board):
  unit = e.get('unit')
  bits = [f'**{key}** ({e.get("title", "")})', f'unit {unit}: {units.get(unit, "?")}' if unit else '']
  if v.get('error'):
    bits.append(v['error'])
  else:
    bits.append(f'phase {v.get("phase")}, status file {store.ago(v.get("at"))}')
    samples = progress.read(store.config(), key)
    for name, r in (v.get('runs') or {}).items():
      if r.get('status') == 'DONE':
        continue
      loss = f', loss {r["loss"]:.3f}' if isinstance(r.get('loss'), (int, float)) else ''
      pace = progress.describe(progress.stats(samples, name, time.time()), r.get('step') or 0, r.get('updates'))
      bits.append(f'run {name}: {r.get("status")} step {r.get("step")}/{r.get("updates")}{loss}, '
                  f'last step {store.ago(r.get("progress_at"))}; {pace}')
    for p in v.get('live') or []:
      bits.append(f'on {p.get("tpu_name")} ({p.get("accelerator")}, {p.get("phase")})')
    ev = v.get('evals') or {}
    if ev:
      counts = {}
      for x in ev.values():
        counts[x.get('status')] = counts.get(x.get('status'), 0) + 1
      bits.append('evals ' + ', '.join(f'{k} {n}' for k, n in sorted(counts.items(), key=str)))
  b = board.get(e.get('jobman_experiment'))
  if b:
    bits.append(f'Jobman: {b.get("lifecycle")} / {b.get("label")}')
  return '- ' + '; '.join(x for x in bits if x)


def brief(cfg=None, journal_entries=2):
  cfg = cfg or store.config()
  reg = store.registry()
  snap = fresh_snapshot(cfg)
  sd = store.state_dir(cfg)
  lines = [f'# sft-rl research harness (snapshot {store.ago(snap.get("at"))}; watcher last polled '
           f'{store.ago(store.load_json(sd / "watch-state.json", {}).get("last_poll"))})',
           'Evidence rule: only an increasing measured step or completed count is progress. '
           'Policies: harness/POLICIES.md. CLI: `python3 harness/hx.py --help`.', '', '## Experiments']
  for key, e in reg.items():
    lines.append(run_line(key, e, snap.get('runs', {}).get(key) or {}, snap.get('units', {}), snap.get('board') or {}))
  fl = snap.get('fleet') or {}
  if fl.get('rows') is not None:
    idle = [f'{r["name"]} ({r["accelerator"]}, {r["zone"]}, idle {(time.time() - r["idle_since"]) / 60:.0f} min)'
            for r in fl['rows'] if r['use'] == 'idle']
    lines.append(f'- your TPUs (listed {store.ago(fl.get("listed_at"))}): {fl["live"]} live, {fl["busy"]} busy, {fl["idle"]} idle'
                 + (f', {fl["unmanaged"]} outside Jobman' if fl.get('unmanaged') else '')
                 + (f' -- idle: {"; ".join(idle)}' if idle else '')
                 + (f' (zone listing failed: {sorted(fl["errors"])})' if fl.get('errors') else ''))
  slots = snap.get('slots') or {}
  regions = {r for e in reg.values() for r in (e.get('regions') or {})} or {'us-east5'}
  for region in sorted(regions):
    parts = [f'{k.split("|")[1]} ' + '/'.join(f'{n} {c}' for c, n in sorted(v.items()))
             for k, v in sorted((slots.get('summary') or {}).items()) if k.split('|')[0] == region]
    if parts:
      lines.append(f'- Jobman slots in {region} by owner (only ACTIVE experiments own slots; READY state needs a probe): '
                   + '; '.join(parts))
  if slots.get('stale'):
    lines.append(f'- {len(slots["stale"])} slot(s) assigned to non-ACTIVE experiments: they are free; '
                 '`python3 harness/hx.py tpus --release-stale`')
  lines.append(f'- controller disk: {snap.get("disk_free_gb")} GB free')
  eg = snap.get('egress') or {}
  if eg.get('today_bytes') is not None:
    lines.append(f'- controller egress today: {eg["today_bytes"] / 1e6:.0f} MB (target {(eg.get("target") or 0) / 1e6:.0f} MB, '
                 f'cap {(eg.get("cap") or 0) / 1e6:.0f} MB; top: {eg.get("top_source")})')
  for src, err in (snap.get('errors') or {}).items():
    lines.append(f'- watcher cannot read {src}: {err}')
  pend = store.pending(cfg)
  lines += ['', f'## Pending events ({len(pend)}; ack with `hx.py ack ID --note ...`)']
  for e in pend[-12:]:
    lines.append(f'- [{e["id"]}] {e["sev"]} {e["kind"]} {store.ago(e["at"])}: {e["msg"]}')
  if len(pend) > 12:
    lines.append(f'- ... {len(pend) - 12} older: `hx.py events --pending`')
  plan = planlib.load()
  qs = planlib.questions(plan)
  if qs:
    lines += ['', f'## Questions for the user ({len(qs)}; raise these first, then `hx.py plan answer ID "..."`)']
    for it in qs:
      lines.append(f'- {it["id"]} [{it.get("status")}{", auto-started" if it.get("auto_started") else ""}]: {it["question"]}')
  ledger = store.load_json(sd / 'ledger.json', {})
  budget = (plan.get('budget') or {}).get('chip_hours')
  lines += ['', f'## Plan (budget: {ledger.get("total", 0):.0f} of {budget} chip-hours used since '
                f'{time.strftime("%Y-%m-%d", time.localtime(ledger["since"])) if ledger.get("since") else "start"})']
  for it in plan.get('items', []):
    if it.get('status') in ('ready', 'running', 'blocked', 'proposed'):
      lines.append(f'- {it["id"]} [{it["status"]}] {it.get("title", "")}')
  wakes = store.load_json(sd / 'wakes.json', [])
  if wakes:
    w = wakes[-1]
    lines += ['', f'## Last orchestrator wake: {w["id"]} {store.ago(w.get("at"))}: {w.get("status")}'
                  f'{" - " + w["summary"][:300] if w.get("summary") else ""}']
  jpath = store.HARNESS / 'JOURNAL.md'
  if journal_entries and jpath.exists():
    entries = jpath.read_text().split('\n## ')[1:]
    if entries:
      lines += ['', '## Recent journal'] + ['## ' + x.strip()[:1200] for x in entries[-journal_entries:]]
  if store.orchestrator_mode():
    lines += ['', 'You are the headless orchestrator. Follow harness/ORCHESTRATOR.md.']
  return '\n'.join(lines)


def session_start(inp, cfg):
  with store.locked('cursors', cfg):
    cur = store.load_json(store.state_dir(cfg) / 'cursors.json', {})
    cur[inp.get('session_id', '?')] = time.time()
    cur = {k: v for k, v in cur.items() if time.time() - v < 14 * 86400}
    store.save_json(store.state_dir(cfg) / 'cursors.json', cur)
  return context('SessionStart', brief(cfg))


def user_prompt(inp, cfg):
  path = store.state_dir(cfg) / 'cursors.json'
  sid = inp.get('session_id', '?')
  with store.locked('cursors', cfg):
    cur = store.load_json(path, {})
    since = cur.get(sid, time.time())
    cur[sid] = time.time()
    store.save_json(path, cur)
  new = [e for e in store.pending(cfg) if e['at'] > since]
  if not new:
    return None
  text = '[harness] New experiment events since your last turn:\n' + '\n'.join(
      f'- [{e["id"]}] {e["sev"]} {e["kind"]}: {e["msg"]}' for e in new[-10:])
  return context('UserPromptSubmit', text)


def pre_tool(inp, cfg):
  ctx = guard.Ctx(cfg=cfg, cwd=inp.get('cwd'))
  try:
    r = guard.check(inp.get('tool_name'), inp.get('tool_input'), ctx)
  except Exception as e:  # pylint: disable=broad-except
    if store.orchestrator_mode():  # fail closed when nobody is watching
      r = ('deny', f'harness guard error ({type(e).__name__}: {e}); refusing in headless mode')
    else:
      sys.stderr.write(f'harness guard error: {traceback.format_exc()[-500:]}')
      return None
  if not r:
    return None
  if store.orchestrator_mode() or r[0] == 'deny':
    store.append_events([store.make_event('guard', 'info', inp.get('tool_name', '?'), f'{r[0]}: {r[1][:300]}',
                                          dict(input=str(inp.get('tool_input'))[:500]))], cfg)
  return {'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': r[0],
                                 'permissionDecisionReason': f'[harness policy] {r[1]}'}}


def post_tool(inp, cfg):
  tool, ti = inp.get('tool_name'), inp.get('tool_input') or {}
  if store.orchestrator_mode() and tool == 'Bash':
    with open(store.state_dir(cfg) / 'actions.jsonl', 'a') as f:
      f.write(json.dumps(dict(at=time.time(), wake=os.environ.get('HARNESS_WAKE_ID'), cmd=ti.get('command', '')[:800])) + '\n')
  if tool == 'apply_patch':  # Codex
    cwd = inp.get('cwd') or os.getcwd()
    paths = [os.path.normpath(p if os.path.isabs(p) else os.path.join(cwd, p))
             for p in guard.patch_paths(ti.get('command') or ti.get('patch') or '')]
  elif tool in ('Edit', 'Write', 'MultiEdit'):
    paths = [os.path.normpath(ti.get('file_path', ''))]
  else:
    return None

  def under(roots):
    return any(p == c or p.startswith(c.rstrip('/') + '/') for p in paths for c in roots)
  reg = store.registry()
  sup = [(k, e.get('unit')) for k, e in reg.items() if under(e.get('code_paths', []))]
  host = [k for k, e in reg.items() if under(e.get('host_paths', []))]
  notes = []
  if sup:
    running = [u for _, u in sup if u]
    notes.append(f'You edited supervisor code used by {", ".join(k for k, _ in sup)}. Restart the running unit(s) among '
                 f'{running} (`systemctl --user restart <unit>`) and confirm the status file reports the new code and fresh '
                 'progress; a supervisor must not keep running older code (AGENTS.md "Observability"). Never edit '
                 'supervisor-state.json while the unit runs.')
  if host:
    notes.append(f'This file runs on TPU hosts for {", ".join(host)}. Hosts clone the pinned commit, so the change takes '
                 'effect only after it is committed, pushed and the pin moved (HANDOFF "How it runs").')
  return context('PostToolUse', '[harness] ' + ' '.join(notes)) if notes else None


def stop(inp, cfg):
  wid = os.environ.get('HARNESS_WAKE_ID')
  if not (store.orchestrator_mode() and wid):
    return None
  with store.locked('wake', cfg):
    return _stop(wid, cfg)


def _stop(wid, cfg):
  sd = store.state_dir(cfg)
  wpath = sd / 'wakes' / f'{wid}.json'
  w = store.load_json(wpath)
  if w is None:  # not a harness-started wake (e.g. a manual run with the env set): nothing to enforce
    return None
  a = store.acks(cfg)
  open_ids = [i for i in w.get('events', []) if i not in a]
  problems = []
  if open_ids:
    problems.append(f'events not acked: {open_ids} (`python3 harness/hx.py ack ID --note "..."`, or `--snooze 6h` while waiting)')
  if not w.get('journaled'):
    problems.append('no journal entry for this wake (`python3 harness/hx.py journal "..."`)')
  if not problems or w.get('stop_blocks', 0) >= MAX_STOP_BLOCKS:
    return None
  w['stop_blocks'] = w.get('stop_blocks', 0) + 1
  store.save_json(wpath, w)
  return {'decision': 'block', 'reason': '[harness] Before finishing this wake: ' + '; '.join(problems)}


HANDLERS = {'session-start': session_start, 'user-prompt': user_prompt, 'pre-tool': pre_tool, 'post-tool': post_tool,
            'stop': stop}


def main(name):
  raw = sys.stdin.read()
  try:
    inp = json.loads(raw) if raw.strip() else {}
  except json.JSONDecodeError:
    inp = None
  if not isinstance(inp, dict):
    if name == 'pre-tool' and store.orchestrator_mode():  # cannot see the tool call: refuse when nobody is watching
      out({'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'deny',
                                  'permissionDecisionReason': '[harness] unreadable hook input; refusing in headless mode'}})
      return 0
    inp = {}
  cfg = store.config()
  try:
    out(HANDLERS[name](inp, cfg))
  except Exception:  # pylint: disable=broad-except
    if name == 'pre-tool' and store.orchestrator_mode():
      out({'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'deny',
                                  'permissionDecisionReason': '[harness] guard crashed; refusing in headless mode'}})
    sys.stderr.write(f'harness hook {name} failed: {traceback.format_exc()[-800:]}')
  return 0
