"""Generic base-eval worker: one process per chip group of a TPU VM, started by launcher/supervisor.py under tracked.py.

Contract (any job kind, e.g. math now, visual later):
  $EVAL_TASK      task.json: root, src, session, group, kind_module (path under src), kind_config (the suite's group_config)
  kind module     setup(task, progress) once; run(job, ctx) -> result dict per job, ctx = {work, session, group};
                  raises kind.JobError for a failed job the worker survives (any other exception stops the worker)
  <root>/jobs/NNNN.json   jobs written by the controller ({job_id, lease, kind, ...}); <root>/jobs/STOP: exit when idle
  <root>/out/NNNN.json    the result, written atomically once the job's outputs are durable: the kind's dict plus
                          seq, job_id, lease, seconds, error (None, or the JobError text)
  <root>/progress.json    phase (SETUP, READY, IDLE, RUNNING_JOB, kind phases such as LOADING_ENGINE, STOPPED, FAILED)
A job whose result exists is never run again by this worker; the controller collects a result only for the lease it
dispatched.
"""
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

TASK = json.loads(Path(os.environ['EVAL_TASK']).read_text())
ROOT = Path(TASK['root'])
JOBS, OUT, WORK = ROOT / 'jobs', ROOT / 'out', ROOT / 'work'
PROGRESS = ROOT / 'progress.json'
_STATE = {}


def atomic(path, value):
  tmp = path.with_name('.' + path.name + '.tmp')
  tmp.write_text(json.dumps(value, ensure_ascii=False, default=str))
  tmp.replace(path)


def progress(**kw):
  _STATE.update(kw)
  atomic(PROGRESS, dict(_STATE, at=time.time(), session=TASK['session'], group=TASK['group']))


def load_kind():
  path = Path(TASK['src']) / TASK['kind_module']
  sys.path.insert(0, str(path.parent))
  spec = importlib.util.spec_from_file_location(path.stem, path)
  mod = importlib.util.module_from_spec(spec)
  sys.modules[path.stem] = mod
  spec.loader.exec_module(mod)
  return mod


def main():
  for d in (JOBS, OUT, WORK):
    d.mkdir(parents=True, exist_ok=True)
  progress(phase='SETUP')
  kind = load_kind()
  job_error = getattr(kind, 'JobError', None)
  kind.setup(TASK, progress)
  done = sum(1 for _ in OUT.glob('*.json'))
  progress(phase='READY', jobs_done=done)
  while True:
    pending = sorted(p for p in JOBS.glob('*.json') if not (OUT / p.name).exists())
    if not pending:
      if (JOBS / 'STOP').exists():
        progress(phase='STOPPED', job=None)
        return 0
      progress(phase='IDLE', job=None)
      time.sleep(5)
      continue
    p = pending[0]
    job = json.loads(p.read_text())
    t0 = time.time()
    progress(phase='RUNNING_JOB', job=job['job_id'], seq=p.stem, job_started=t0)
    ctx = dict(work=str(WORK / f'{job["job_id"]}-{job["lease"]}'), session=TASK['session'], group=TASK['group'])
    try:
      result, error = kind.run(job, ctx), None
    except Exception as e:  # pylint: disable=broad-except
      if job_error is None or not isinstance(e, job_error):
        raise
      result, error = {}, f'{type(e).__name__}: {e}'[-1500:]
      print(f'JOB_ERROR {p.stem} {job["job_id"]}: {error}', flush=True)
    atomic(OUT / p.name, dict(result, seq=p.stem, job_id=job['job_id'], lease=job['lease'], seconds=time.time() - t0,
                              finished_at=time.time(), error=error))
    done += 1
    print(f'JOB_DONE {p.stem} {job["job_id"]} {time.time() - t0:.0f}s error={error is not None}', flush=True)
    progress(phase='IDLE', job=None, jobs_done=done, last_job=job['job_id'])


if __name__ == '__main__':
  try:
    sys.exit(main())
  except Exception:  # pylint: disable=broad-except
    traceback.print_exc()
    try:
      progress(phase='FAILED', error=traceback.format_exc()[-2000:])
    except Exception:  # pylint: disable=broad-except
      pass
    sys.exit(1)
