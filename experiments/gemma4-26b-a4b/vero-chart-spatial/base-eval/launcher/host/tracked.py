"""Tracked wrapper for one host runner: persistent combined log + atomic status (run/worker identity, heartbeat, phase,
exit code, latest measured progress = jobs completed by this host's engine).
(From the October 26B runner, gemma4-26b-a4b-base-aime26-completion-20261026/code/tracked.py; base-eval added a lock around write.)

usage: tracked.py --log L --status S --progress P --run-id R --experiment E --worker W -- cmd...
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import threading
import time


def main():
  ap = argparse.ArgumentParser()
  for k in ('log', 'status', 'progress', 'run_id', 'experiment', 'worker'):
    ap.add_argument('--' + k.replace('_', '-'), required=True)
  ap.add_argument('cmd', nargs=argparse.REMAINDER)
  a = ap.parse_args()
  cmd = a.cmd[1:] if a.cmd and a.cmd[0] == '--' else a.cmd
  status = Path(a.status)
  state = dict(run_id=a.run_id, experiment=a.experiment, worker=a.worker, host=os.uname().nodename, pid=None, started_at=time.time(),
               phase='STARTING', exit_code=None, jobs_done=0)

  lock = threading.Lock()   # base-eval: the heartbeat thread and the exit path share one temporary file

  def write():
    with lock:
      p = {}
      try:
        p = json.loads(Path(a.progress).read_text())
      except (OSError, ValueError):
        pass
      state.update(heartbeat=time.time(), progress=p)
      if p.get('phase') and state['exit_code'] is None:
        state['phase'] = p['phase']
      state['jobs_done'] = p.get('jobs_done', state['jobs_done'])
      tmp = status.with_name('.' + status.name + '.tmp')
      tmp.write_text(json.dumps(state))
      tmp.replace(status)

  with open(a.log, 'ab', buffering=0) as log:
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    state['pid'] = proc.pid
    stop = threading.Event()

    def beat():
      while not stop.wait(20):
        write()
    threading.Thread(target=beat, daemon=True).start()
    write()
    rc = proc.wait()
    stop.set()
    state.update(exit_code=rc, phase='EXITED' if rc == 0 else 'FAILED', ended_at=time.time())
    write()
  return rc


if __name__ == '__main__':
  raise SystemExit(main())
