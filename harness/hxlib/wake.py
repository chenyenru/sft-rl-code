"""Decide when to wake the orchestrator, and run one headless Claude Code session for a wake."""
import datetime
import glob
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from . import store

UNIT = 'sftrl-harness-orchestrator.service'
ENV_FILE = Path.home() / '.config/sftrl-harness/env'   # the unit's EnvironmentFile (CLAUDE_CODE_OAUTH_TOKEN)


def env_file_vars(path=ENV_FILE):
  """KEY=VALUE lines of the orchestrator's env file, the file its systemd unit loads, so a run started outside the unit
  (`hx.py wake --force` with no pending events, or the detached fallback) authenticates the same way. The values go
  only into the CLI's environment: never printed, logged or stored."""
  out = {}
  try:
    text = Path(path).read_text()
  except OSError:
    return out
  for line in text.splitlines():
    line = line.strip()
    if not line or line.startswith('#') or '=' not in line:
      continue
    k, v = (x.strip() for x in line.split('=', 1))   # like systemd: no `export`, so `export K=v` is skipped
    if len(v) >= 2 and v[0] == v[-1] and v[0] in '"\'':
      v = v[1:-1]
    if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', k):
      out[k] = v
  return out


TOKEN_RE = re.compile(r'sk-ant-[A-Za-z0-9_\-]{8,}')


def secrets(env, file_keys=()):
  """Credential values in the environment handed to the CLI: the env file's keys plus the auth variables."""
  keys = set(file_keys) | {'CLAUDE_CODE_OAUTH_TOKEN', 'ANTHROPIC_API_KEY'}
  return sorted({env[k] for k in keys if env.get(k) and len(env[k]) >= 8}, key=len, reverse=True)


def redact(text, secret_values):
  """Text with every known credential value and anything shaped like an Anthropic token replaced by [redacted]."""
  for s in secret_values:
    text = text.replace(s, '[redacted]')
  return TOKEN_RE.sub('[redacted]', text)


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
  for x in reversed(ws):  # a wake that failed, or ended with its events unacked, backs the next one off
    if x.get('status') not in ('failed', 'incomplete'):
      break
    fails += 1
  interval = w['min_interval_min'] * 60 * (2 ** min(fails, 5))
  if ws and now - ws[-1]['at'] < interval:
    urgent = [e for e in todo if e['kind'] in URGENT and e['at'] > ws[-1]['at']]
    if not (urgent and fails == 0 and now - ws[-1]['at'] >= 600):
      return False, f'last wake {store.ago(ws[-1]["at"], now)}; waiting {interval / 60:.0f} min between wakes'
  return True, f'{len(todo)} pending action events'


URGENT = {'run_failed', 'eval_failed', 'unit_down', 'disk_low', 'egress_high', 'training_region', 'step_regressed'}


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
    # the unit already has the env file loaded; outside it, read it here (variables already set win)
    file_vars = env_file_vars()
    env = {**file_vars, **os.environ, 'HARNESS_ORCHESTRATOR': '1', 'HARNESS_WAKE_ID': wake_id}
    hidden = secrets(env, file_vars)   # what the CLI gets; its logs, the wake record and events must never hold one of them
    out_path, err_path = sd / 'wakes' / f'{wake_id}.out', sd / 'wakes' / f'{wake_id}.err'
    # Output goes to files and the CLI gets its own process group: on timeout the whole group is killed, so children
    # holding pipes cannot leave this runner (and the wake record) hanging.
    with open(out_path, 'w') as fo, open(err_path, 'w') as fe:
      p = subprocess.Popen(cmd, cwd=store.REPO, env=env, stdin=subprocess.DEVNULL, stdout=fo, stderr=fe,
                           start_new_session=True)
      try:
        rc = p.wait(timeout=w['timeout_min'] * 60)
      except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGTERM)
        try:
          p.wait(timeout=30)
        except subprocess.TimeoutExpired:
          os.killpg(p.pid, signal.SIGKILL)
          p.wait()
        rc = None
    stdout, stderr = out_path.read_text(errors='replace'), err_path.read_text(errors='replace')
    if rc is None:
      summary = f'timed out after {w["timeout_min"]} min'
    else:
      try:
        result = json.loads(stdout.strip().splitlines()[-1]) if stdout.strip() else None
      except (json.JSONDecodeError, IndexError):
        result = None
      # parse the raw output, then redact the decoded text before slicing it (no credential fragment survives a cut)
      if not isinstance(result, dict):
        result = None
        summary = f'CLI exit {rc}: {redact(stderr or stdout, hidden)[-400:]}'
      else:
        status = 'failed' if result.get('is_error') else 'done'
        summary = redact(str(result.get('result') or ''), hidden)[-1500:]
    for f in (out_path, err_path):
      text = f.read_text(errors='replace')
      clean = redact(text, hidden)[-1_000_000:]   # redact first, so truncation cannot leave part of a value
      if clean != text:
        f.write_text(clean)
    summary = redact(summary, hidden)
  acked = store.acks(cfg)
  unacked = [i for i in rec['events'] if i not in acked]
  if status == 'done' and unacked:
    status = 'incomplete'  # counts toward the backoff, so unresolved events do not buy a fresh $-capped run every 30 min
  rec = store.load_json(sd / 'wakes' / f'{wake_id}.json', rec)
  rec.update(status=status, finished_at=time.time(), summary=summary, unacked=unacked,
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
  ids = sorted({f.name.split('.')[0] for f in Path(sd, 'wakes').glob('w*.*')})
  for wid in ids[:-keep]:
    for f in Path(sd, 'wakes').glob(f'{wid}.*'):
      f.unlink(missing_ok=True)
  actions = Path(sd, 'actions.jsonl')
  if actions.exists() and actions.stat().st_size > 2_000_000:
    lines = actions.read_text().splitlines()
    actions.write_text('\n'.join(lines[-5000:]) + '\n')
