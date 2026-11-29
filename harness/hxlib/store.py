"""Paths, config, atomic JSON files and the event queue shared by the watcher, the hooks and the CLI."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

HARNESS = Path(__file__).resolve().parents[1]
REPO = HARNESS.parent


def load_json(path, default=None):
  try:
    return json.loads(Path(path).read_text())
  except (FileNotFoundError, json.JSONDecodeError):
    return default


def save_json(path, data):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
  tmp.write_text(json.dumps(data, indent=1, default=str) + '\n')
  os.replace(tmp, path)


def save_text(path, text):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
  tmp.write_text(text)
  os.replace(tmp, path)


def config():
  cfg = load_json(Path(os.environ.get('HARNESS_CONFIG', HARNESS / 'config.json')), {})
  cfg.setdefault('state_dir', '~/.local/state/sftrl-harness')
  return cfg


def state_dir(cfg=None):
  d = Path(os.environ.get('HARNESS_STATE_DIR') or (cfg or config())['state_dir']).expanduser()
  d.mkdir(parents=True, exist_ok=True)
  return d


def registry():
  """Monitored experiments, keyed by a short harness key. Paths are relative to the repo root."""
  data = load_json(Path(os.environ.get('HARNESS_EXPERIMENTS', HARNESS / 'experiments.json')), {})
  out = {}
  for key, e in (data.get('experiments') or {}).items():
    e = dict(e)
    for k in ('status_path', 'log_path'):
      if e.get(k):
        e[k] = str((REPO / e[k]).resolve()) if not os.path.isabs(e[k]) else e[k]
    e['code_paths'] = [str((REPO / p).resolve()) for p in e.get('code_paths', [])]
    e['host_paths'] = [str((REPO / p).resolve()) for p in e.get('host_paths', [])]
    out[key] = e
  return out


def orchestrator_mode():
  return os.environ.get('HARNESS_ORCHESTRATOR') == '1'


@contextlib.contextmanager
def locked(name, cfg=None):
  path = state_dir(cfg) / f'{name}.lock'
  with open(path, 'a+') as f:
    fcntl.flock(f, fcntl.LOCK_EX)
    try:
      yield
    finally:
      fcntl.flock(f, fcntl.LOCK_UN)


def try_lock(name, cfg=None):
  """Non-blocking exclusive lock held for the life of the returned file object, or None if taken."""
  f = open(state_dir(cfg) / f'{name}.lock', 'a+')
  try:
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return f
  except BlockingIOError:
    f.close()
    return None


# ---------------------------------------------------------------- events
# An event is {id, at, kind, sev, key, msg, data}. sev: "action" wakes the orchestrator, "user" needs a human (shown in
# sessions, never wakes), "info" is history. Acks live in acks.json: {id: {at, note, by, snooze_until}}.

SEVERITIES = ('info', 'action', 'user')


def event_id(at, kind, key):
  return hashlib.sha1(f'{at:.6f}|{kind}|{key}'.encode()).hexdigest()[:8]


def make_event(kind, sev, key, msg, data=None, at=None):
  at = time.time() if at is None else at
  assert sev in SEVERITIES, sev
  return dict(id=event_id(at, kind, key), at=at, kind=kind, sev=sev, key=key, msg=msg, data=data or {})


def append_events(events, cfg=None):
  if not events:
    return
  cfg = cfg or config()
  path = state_dir(cfg) / 'events.jsonl'
  with locked('events', cfg):
    with open(path, 'a') as f:
      for e in events:
        f.write(json.dumps(e, default=str) + '\n')
    keep = int(cfg.get('events_keep', 3000))
    lines = path.read_text().splitlines()
    if len(lines) > keep * 1.2:  # atomic replace: a concurrent reader sees the old or the new file, never half of one
      tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
      tmp.write_text('\n'.join(lines[-keep:]) + '\n')
      os.replace(tmp, path)


def read_events(cfg=None):
  path = state_dir(cfg) / 'events.jsonl'
  out = []
  if path.exists():
    for line in path.read_text().splitlines():
      try:
        out.append(json.loads(line))
      except json.JSONDecodeError:
        continue
  return out


def acks(cfg=None):
  return load_json(state_dir(cfg) / 'acks.json', {})


def ack(ids, note, by, snooze_s=None, cfg=None):
  cfg = cfg or config()
  with locked('events', cfg), locked('acks', cfg):  # same order everywhere: events, then acks
    a = acks(cfg)
    now = time.time()
    for i in ids:
      a[i] = dict(at=now, note=note, by=by, snooze_until=now + snooze_s if snooze_s else None)
    known = {e['id'] for e in read_events(cfg)}
    a = {k: v for k, v in a.items() if k in known}
    save_json(state_dir(cfg) / 'acks.json', a)


def pending(cfg=None, sevs=('action', 'user'), now=None):
  """Unacknowledged events of the given severities, plus snoozed ones whose snooze has expired."""
  now = time.time() if now is None else now
  a = acks(cfg)
  out = []
  for e in read_events(cfg):
    if e['sev'] not in sevs:
      continue
    k = a.get(e['id'])
    if k is None or (k.get('snooze_until') and k['snooze_until'] <= now):
      out.append(e)
  return out


def ago(ts, now=None):
  if not ts:
    return 'never'
  s = max(0, (time.time() if now is None else now) - ts)
  if s < 90:
    return f'{s:.0f}s ago'
  if s < 5400:
    return f'{s / 60:.0f}m ago'
  if s < 172800:
    return f'{s / 3600:.1f}h ago'
  return f'{s / 86400:.1f}d ago'


def parse_duration(text):
  """'90m', '6h', '2d', '45s' or plain seconds."""
  text = str(text).strip()
  units = dict(s=1, m=60, h=3600, d=86400)
  if text and text[-1] in units:
    return float(text[:-1]) * units[text[-1]]
  return float(text)
