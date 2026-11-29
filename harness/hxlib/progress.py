"""Per-run progress history: step rate while placed, share of time placed, preemptions, and an ETA.

The watcher appends one line per run per poll to state/progress/<experiment>.jsonl (at, run, step, placed) and keeps
three days. From the last 24 hours:
  placed share  time with a placement / time covered (gaps over 3 polls are not counted);
  step rate     optimizer steps gained / hours placed;
  interruptions placed -> not placed transitions before the run finished (lost slices and failed attempts alike);
  ETA           remaining steps / (step rate x placed share), i.e. wall-clock hours at the recent mix of training and
                waiting for capacity.
"""
import json
import math
import time

from . import store

KEEP_S = 3 * 86400
WINDOW_S = 86400


def path(cfg, key):
  d = store.state_dir(cfg) / 'progress'
  d.mkdir(parents=True, exist_ok=True)
  return d / f'{key}.jsonl'


def _num(x, hi):
  if isinstance(x, bool) or not isinstance(x, (int, float)):
    return False
  if isinstance(x, float) and not math.isfinite(x):
    return False
  return 0 <= x <= hi   # an int compares exactly with a float bound, however large it is


def valid(rec):
  """A usable progress record: a dict with a plausible time and step, a run name and a placed flag."""
  return (isinstance(rec, dict) and _num(rec.get('at'), 4e9) and _num(rec.get('step'), 1e8)
          and (rec.get('updates') is None or _num(rec.get('updates'), 1e8))
          and isinstance(rec.get('run'), str) and isinstance(rec.get('placed'), bool))


def append(cfg, snap, reg, now=None, stale_s=1800):
  """Record each run's step and placement. A supervisor whose status file is stale is not sampled: its last PLACED
  record would otherwise count as placed time forever."""
  now = time.time() if now is None else now
  for key in reg:
    v = (snap.get('runs') or {}).get(key) or {}
    if v.get('error') or not v.get('runs') or v.get('age') is None or v['age'] > stale_s:
      continue
    p = path(cfg, key)
    old = read(cfg, key)
    # The supervisor has not written since the last sample (crashed or stopped): record the time as not placed, marked
    # frozen, so it counts neither as placed time nor as an interruption.
    frozen = bool(old) and old[-1].get('status_at') == v.get('at')
    lines = [json.dumps(dict(at=now, run=name, step=r.get('step') or 0, updates=r.get('updates'), status_at=v.get('at'),
                             placed=(r.get('status') == 'PLACED') and not frozen, done=r.get('status') == 'DONE', frozen=frozen))
             for name, r in v['runs'].items()]
    keep = [json.dumps(r) for r in old if r['at'] > now - KEEP_S]
    store.save_text(p, '\n'.join(keep + lines) + '\n')


def read(cfg, key):
  """Valid records only: a corrupt or hand-edited line is skipped, never fatal."""
  p = path(cfg, key)
  out = []
  if p.exists():
    for line in p.read_text(errors='replace').splitlines():
      try:
        rec = json.loads(line)
      except ValueError:
        continue
      if valid(rec):
        out.append(rec)
  return out


def stats(samples, run, now, poll_s=600, window_s=WINDOW_S):
  """Progress figures for one run from its samples (sorted by time). None values when there is too little history."""
  start = now - window_s
  mine = sorted((s for s in samples if valid(s) and s['run'] == run and s['at'] <= now), key=lambda s: s['at'])
  before = [s for s in mine if s['at'] < start][-1:]   # the sample just before the window bounds its first interval
  xs = before + [s for s in mine if s['at'] >= start]
  out = dict(placed_share=None, steps_per_hour=None, preemptions=0, eta_hours=None, covered_hours=0.0)
  if len(xs) < 2:
    return out
  covered = placed = 0.0
  gained = 0
  for a, b in zip(xs, xs[1:]):
    full = b['at'] - a['at']
    if full <= 0 or full > 3 * poll_s:
      continue
    dt = b['at'] - max(a['at'], start)
    if dt <= 0:
      continue
    covered += dt
    if a['placed']:
      placed += dt
      gained += max(0, b['step'] - a['step']) * (dt / full)
    if a['placed'] and not b['placed'] and not b.get('done') and not b.get('frozen'):
      out['preemptions'] += 1
  out['covered_hours'] = round(covered / 3600, 2)
  if covered < 1800:
    return out
  out['placed_share'] = round(placed / covered, 3)
  if placed >= 1800:
    out['steps_per_hour'] = round(gained / (placed / 3600), 1)
  last = xs[-1]
  if last.get('done'):
    out['eta_hours'] = 0.0
    return out
  if not isinstance(last.get('updates'), (int, float)) or last['updates'] <= 0:
    return out                                       # total unknown: no ETA rather than a wrong one
  remaining = last['updates'] - last['step']
  if remaining <= 0:
    out['eta_hours'] = 0.0
  elif out['steps_per_hour'] and out['placed_share']:
    out['eta_hours'] = round(remaining / (out['steps_per_hour'] * out['placed_share']), 1)
  return out


def describe(st, step, updates):
  """One short phrase for the brief."""
  if updates and step >= updates:
    return 'done'
  bits = []
  if st['steps_per_hour'] is not None:
    bits.append(f'{st["steps_per_hour"]:.0f} steps/h while placed')
  if st['placed_share'] is not None:
    bits.append(f'placed {100 * st["placed_share"]:.0f}% of the last {st["covered_hours"]:.0f}h')
  bits.append(f'{st["preemptions"]} interruption(s) in 24h')   # lost slices and failed attempts alike
  if st['eta_hours'] is not None:
    bits.append(f'ETA ~{st["eta_hours"]:.0f}h' if st['eta_hours'] >= 1 else 'ETA <1h')
  elif st['covered_hours'] < 0.5:
    bits.append('ETA: not enough history yet')
  return ', '.join(bits)
