"""Decide when to wake the orchestrator, and run one headless Claude Code session for a wake."""
import datetime
import glob
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from . import store

UNIT = 'sftrl-harness-orchestrator.service'


def wcfg(cfg):
  w = dict(enabled=True, min_interval_min=30, max_per_day=12, model='claude-opus-5-5', max_budget_usd=10,
           timeout_min=90, cli='auto', permission_mode='bypassPermissions')
  w.update(cfg.get('wake') or {})
  return w


def wakes(cfg):
  return store.load_json(store.state_dir(cfg) / 'wakes.json', [])


def save_wakes(cfg, ws):
  store.save_json(store.state_dir(cfg) / 'wakes.json', ws[-200:])


def should_wake(cfg, now=None):
  """(bool, reason)."""
  now = time.time() if now is None else now
  w = wcfg(cfg)
  if not w['enabled']:
    return False, 'wake disabled in config'
  todo = store.pending(cfg, sevs=('action',), now=now)
  if not todo:
    return False, 'no pending action events'
  ws = wakes(cfg)
  if ws and ws[-1].get('status') == 'running' and now - ws[-1]['at'] < w['timeout_min'] * 60 + 600:
    return False, f'wake {ws[-1]["id"]} is still running'
  today = datetime.date.fromtimestamp(now).isoformat()
  n_today = sum(1 for x in ws if datetime.date.fromtimestamp(x['at']).isoformat() == today)
  if n_today >= w['max_per_day']:
    return False, f'{n_today} wakes today (max_per_day {w["max_per_day"]})'
  fails = 0
  for x in reversed(ws):
    if x.get('status') != 'failed':
      break
    fails += 1
  interval = w['min_interval_min'] * 60 * (2 ** min(fails, 5))
  if ws and now - ws[-1]['at'] < interval:
    newest = max(e['at'] for e in todo)
    if not (newest > ws[-1]['at'] and fails == 0 and now - ws[-1]['at'] >= 600):
      return False, f'last wake {store.ago(ws[-1]["at"], now)}; waiting {interval / 60:.0f} min between wakes'
  return True, f'{len(todo)} pending action events'


def trigger(cfg):
  """Start the orchestrator unit without waiting, or a detached process if the unit is not installed."""
  r = subprocess.run(['systemctl', '--user', 'cat', UNIT], capture_output=True, text=True)
  if r.returncode == 0:
    subprocess.run(['systemctl', '--user', 'start', '--no-block', UNIT], check=True)
    return f'started {UNIT}'
  log = open(store.state_dir(cfg) / 'orchestrator.out', 'a')
  subprocess.Popen([sys.executable, str(store.HARNESS / 'hx.py'), 'orchestrate'], cwd=store.REPO, stdout=log, stderr=log,
                   stdin=subprocess.DEVNULL, start_new_session=True)
  return 'started a detached orchestrate process (unit not installed)'


def resolve_cli(w):
  if w['cli'] != 'auto':
    return os.path.expanduser(w['cli'])
  found = shutil.which('claude')
  if found:
    return found
  cands = [p for p in glob.glob(os.path.expanduser('~/.claude/remote/ccd-cli/*')) if os.access(p, os.X_OK) and os.path.isfile(p)]
  return max(cands, key=os.path.getmtime) if cands else None


def prompt(wake_id, events):
  lines = [f'Harness wake {wake_id} at {time.strftime("%Y-%m-%d %H:%M %Z")}. Events that need your judgment:']
  for e in events:
    lines.append(f'- [{e["id"]}] {e["kind"]} ({store.ago(e["at"])}): {e["msg"]}')
    if e.get('data'):
      lines.append(f'  data: {json.dumps(e["data"], default=str)[:400]}')
  lines += ['', 'Handle them as harness/ORCHESTRATOR.md describes. Before you finish: ack every event above with '
                '`python3 harness/hx.py ack ID --note "..."` (or `--snooze 6h` while waiting on something), and write one '
                'journal entry with `python3 harness/hx.py journal "..."`.']
  return '\n'.join(lines)


def orchestrate(cfg=None, force=False):
  cfg = cfg or store.config()
  w = wcfg(cfg)
  lock = store.try_lock('orchestrator', cfg)
  if lock is None:
    print('another orchestrator run holds the lock')
    return 0
  events = store.pending(cfg, sevs=('action',))
  if not events and not force:
    print('no pending action events')
    return 0
  sd = store.state_dir(cfg)
  wake_id = time.strftime('w%Y%m%d-%H%M%S')
  rec = dict(id=wake_id, at=time.time(), events=[e['id'] for e in events], status='running')
  store.save_json(sd / 'wakes' / f'{wake_id}.json', rec)
  ws = wakes(cfg)
  ws.append(dict(id=wake_id, at=rec['at'], status='running', events=len(events)))
  save_wakes(cfg, ws)

  cli = resolve_cli(w)
  result, status, summary = None, 'failed', ''
  if not cli:
    summary = 'no Claude Code CLI found (install `claude` or set wake.cli in harness/config.json)'
  else:
    system = (store.HARNESS / 'ORCHESTRATOR.md').read_text()
    cmd = [cli, '-p', prompt(wake_id, events), '--output-format', 'json', '--model', w['model'],
           '--permission-mode', w['permission_mode'], '--append-system-prompt', system]
    if w.get('max_budget_usd'):
      cmd += ['--max-budget-usd', str(w['max_budget_usd'])]
    env = dict(os.environ, HARNESS_ORCHESTRATOR='1', HARNESS_WAKE_ID=wake_id)
    try:
      p = subprocess.run(cmd, cwd=store.REPO, env=env, capture_output=True, text=True, timeout=w['timeout_min'] * 60)
      try:
        result = json.loads(p.stdout.strip().splitlines()[-1]) if p.stdout.strip() else None
      except (json.JSONDecodeError, IndexError):
        result = None
      if result is None:
        summary = f'CLI exit {p.returncode}: {(p.stderr or p.stdout)[-400:]}'
      else:
        status = 'failed' if result.get('is_error') else 'done'
        summary = str(result.get('result') or '')[-1500:]
    except subprocess.TimeoutExpired:
      summary = f'timed out after {w["timeout_min"]} min'
  rec = store.load_json(sd / 'wakes' / f'{wake_id}.json', rec)
  rec.update(status=status, finished_at=time.time(), summary=summary,
             cost_usd=(result or {}).get('total_cost_usd'), session_id=(result or {}).get('session_id'),
             turns=(result or {}).get('num_turns'))
  store.save_json(sd / 'wakes' / f'{wake_id}.json', rec)
  ws = wakes(cfg)
  for x in ws:
    if x['id'] == wake_id:
      x.update(status=status, summary=summary[:400], cost_usd=rec['cost_usd'])
  save_wakes(cfg, ws)
  if status == 'failed':
    hint = (' Authenticate a standalone CLI for headless runs (see harness/README.md "Authentication").'
            if 'authenticat' in summary.lower() or 'oauth' in summary.lower() or 'api key' in summary.lower() else '')
    store.append_events([store.make_event('wake_failed', 'user', wake_id, f'orchestrator wake {wake_id} failed: {summary[:300]}.{hint}')], cfg)
  prune(sd)
  print(json.dumps(dict(wake=wake_id, status=status, summary=summary[:500]), indent=1))
  return 0 if status == 'done' else 1


def prune(sd, keep=100):
  files = sorted(Path(sd, 'wakes').glob('w*.json'))
  for f in files[:-keep]:
    f.unlink(missing_ok=True)
  actions = Path(sd, 'actions.jsonl')
  if actions.exists() and actions.stat().st_size > 2_000_000:
    lines = actions.read_text().splitlines()
    actions.write_text('\n'.join(lines[-5000:]) + '\n')
