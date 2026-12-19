# Stage-0 overlay copy (Gemma 4 26B-A4B image SFT gate; staged as worker/tracked.py).
# Source: experiments/gemma4-e4b/openr1-sftrl/sft/worker/tracked.py
#         (sha256 644f4fc2113810a04ce7b9b20c7446240dc15619a4fe49e07f569f31e72f8b99, last commit db9d8b85).
# Changes: none besides this note. host/sft_run.py starts it as a child in the step's own session (no systemd unit).
"""Tracked wrapper for one host process (copied from gemma4-e4b-aime26-minerva4-20261026/code/tracked.py): persistent combined log + atomic status (run/worker identity, heartbeat, phase,
exit code, latest measured progress = jobs completed by this host's engine).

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

  def write():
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
