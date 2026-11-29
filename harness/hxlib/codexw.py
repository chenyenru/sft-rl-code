"""Run a self-contained task in a headless Codex session (`codex exec`) and return its final message.

The orchestrator uses this to hand off code work, such as fixing a supervisor bug, adding a test, or writing an analysis
script. Codex works in this repo with:
- the same policy guard and brief, through `.codex/hooks.json`;
- HARNESS_ORCHESTRATOR=1, so every `ask` is a `deny`;
- Codex's own sandbox: `read-only` by default, or `workspace-write` with --write. Both keep the network off, so a
  worker cannot reach TPUs, Jobman or buckets. Operations stay with the orchestrator.
"""
import glob
import hashlib
import json
import os
import shutil
import signal
import subprocess
import time

from . import store


def resolve(cfg):
  c = (cfg.get('codex') or {}).get('cli', 'auto')
  if c != 'auto':
    return os.path.expanduser(c)
  found = shutil.which('codex')
  if found:
    return found
  cands = sorted(glob.glob(os.path.expanduser('~/.nvm/versions/node/*/bin/codex')))
  return cands[-1] if cands else None


PROTECTED = ('harness/hxlib', 'harness/hx.py', 'harness/config.json', 'harness/ORCHESTRATOR.md', 'harness/POLICIES.md',
             'harness/systemd', 'harness/plan.json', '.claude', '.codex')


def protected_hashes():
  out = {}
  for rel in PROTECTED:
    root = store.REPO / rel
    files = [root] if root.is_file() else sorted(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts) if root.exists() else []
    for f in files:
      out[str(f.relative_to(store.REPO))] = hashlib.sha256(f.read_bytes()).hexdigest()
  return out


def run(task, write=False, timeout_min=30, model=None, cfg=None):
  cfg = cfg or store.config()
  cli = resolve(cfg)
  if not cli:
    raise SystemExit('No Codex CLI found (install it or set codex.cli in harness/config.json)')
  sd = store.state_dir(cfg) / 'codex'
  sd.mkdir(parents=True, exist_ok=True)
  tid = time.strftime('c%Y%m%d-%H%M%S')
  last = sd / f'{tid}.last.txt'
  cmd = [cli, 'exec', '-C', str(store.REPO), '--trust', '--sandbox', 'workspace-write' if write else 'read-only',
         '-o', str(last)]
  if (cfg.get('codex') or {}).get('bypass_hook_trust', True):
    cmd.append('--dangerously-bypass-hook-trust')  # the hooks are this repo's guard; headless runs can't edit them
  if model or (cfg.get('codex') or {}).get('model'):
    cmd += ['-m', model or cfg['codex']['model']]
  cmd.append(task)
  env = dict(os.environ, HARNESS_ORCHESTRATOR='1', HARNESS_CODEX_WORKER=tid)
  env.pop('HARNESS_WAKE_ID', None)  # the worker answers to the orchestrator, not to the wake's Stop hook
  env['PATH'] = os.path.dirname(os.path.realpath(cli)) + os.pathsep + os.path.dirname(cli) + os.pathsep + env.get('PATH', '')
  started = time.time()
  before = protected_hashes()
  log_path = sd / f'{tid}.log'
  # Own process group and file output, as in wake.py: on timeout the whole group is killed, so no child holding a pipe
  # can hang this call.
  with open(log_path, 'w') as lf:
    p = subprocess.Popen(cmd, cwd=store.REPO, env=env, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                         start_new_session=True)
    try:
      code = p.wait(timeout=timeout_min * 60)
    except subprocess.TimeoutExpired:
      os.killpg(p.pid, signal.SIGTERM)
      try:
        p.wait(timeout=30)
      except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
      code = 124
  if log_path.stat().st_size > 200_000:
    log_path.write_text(log_path.read_text(errors='replace')[-200_000:])
  answer = last.read_text().strip() if last.exists() else ''
  after = protected_hashes()
  changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
  if changed:  # the guard should have stopped this; say so loudly rather than trust it silently
    answer = (f'WARNING: the worker changed protected harness files {changed}; review with `git diff -- {" ".join(changed)}`.\n\n'
              + answer)
  rec = dict(id=tid, at=started, seconds=round(time.time() - started), exit=code, write=write, task=task[:500],
             answer=answer[:2000], wake=os.environ.get('HARNESS_WAKE_ID'), protected_changed=changed)
  with open(sd / 'tasks.jsonl', 'a') as f:
    f.write(json.dumps(rec) + '\n')
  store.append_events([store.make_event('codex_task', 'info', tid, f'codex worker {tid} exit {code}: {task[:120]}')], cfg)
  for old in sorted(sd.glob('c*.log'))[:-100]:
    old.unlink(missing_ok=True)
  return rec
