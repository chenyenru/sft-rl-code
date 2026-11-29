"""Packing isolation test as a Jobman side job (plan item packing-isolation-test).

It reuses the E4B supervisor's claim, clone, host setup and release, then runs sft/tools/packing_test.py once on
worker 0 and records the verdict and MaxText's packed-row count for the 60K data in runs/packing-isolation-test/
result.json. The packed 60K trial (controller/supervise_packed.py) waits for that file.

One instance per zone, each claiming only its own single-host type: us-east5-a v5p-8 (4 devices), us-east5-b v6e-8
and europe-west4-a v6e-8 (8 devices). Whichever claims first runs the test; the other stays idle while that claim is open and exits once
the result exists. Inputs are uploaded from this machine (into GCP: free); the test reads no bucket.

  python3 controller/packing_test_job.py run --zone us-east5-a
  python3 controller/packing_test_job.py candidates --zone europe-west4-a
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import supervisor as sweep  # noqa: E402

EXP = 'gemma4-e4b-packing-isolation-test'
HERE = sweep.HERE
REPO_ROOT = HERE.parents[2]
RESULT_DIR = HERE / 'runs' / 'packing-isolation-test'
RESULT = RESULT_DIR / 'result.json'
DATA = REPO_ROOT / 'data/openr1-math-sft-gemma-16384-seed0/sft/train.jsonl'
TOOL = HERE / 'sft/tools/packing_test.py'
RECIPE60 = json.loads((HERE / 'sft/recipe-60k-constant.json').read_text())
PIN = 'c2eeacf2933f4a12d3d87f94bf9d833f4e4d4774'   # same code the 60K run clones; the test script is uploaded on top
ZONES = {'us-east5-a': dict(region='us-east5', accelerators=['v5p-8'], short='east5a'),
         'us-east5-b': dict(region='us-east5', accelerators=['v6e-8'], short='east5b'),   # user 2026-11-29: use the idle v6e-8
         'europe-west4-a': dict(region='europe-west4', accelerators=['v6e-8'], short='euw4')}
TEST_RUN = 'packing-test'
TEST_DEADLINE = 4 * 3600   # setup is separate; the count tokenizes 60K long examples on the host CPU
MAX_ATTEMPTS = 3
SAMPLE_ROWS, SAMPLE_MAX_CHARS = 400, 7000   # short examples, so several fit a 4,096-token test row


def sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 22), b''):
      h.update(chunk)
  return h.hexdigest()


def build_sample(dst):
  """The first SAMPLE_ROWS training rows short enough to pack several per test row (deterministic)."""
  if dst.exists():
    return dst
  picked = []
  with open(DATA, encoding='utf-8') as f:
    for line in f:
      if len(line) < SAMPLE_MAX_CHARS:
        picked.append(line)
        if len(picked) == SAMPLE_ROWS:
          break
  dst.parent.mkdir(parents=True, exist_ok=True)
  dst.write_text(''.join(picked))
  return dst


def verdict_from_log(text):
  """The PACKING_RESULT json line the tool prints last, or None."""
  for line in reversed(text.splitlines()):
    if line.startswith('PACKING_RESULT '):
      return json.loads(line[len('PACKING_RESULT '):])
  return None


class Job(sweep.Supervisor):

  def __init__(self, zone):
    super().__init__()
    self.zone = zone
    self.state['commit'] = PIN
    self.state['prepare'] = dict(status='READY', stats={
        'sft': {'rows': RECIPE60['training_rows'], 'problems': RECIPE60['training_rows']},
        'sha256': {'sft_train_jsonl': RECIPE60['train_jsonl_sha256']}})
    self.state.setdefault('attempts', 0)
    if RESULT.exists():
      self.state['runs'][TEST_RUN]['status'] = 'DONE'

  def usable(self):
    return list(ZONES[self.zone]['accelerators'])

  def wants_slot(self):
    if RESULT.exists() or self.live():
      return False
    mine = {p['resource_id'] for p in self.live()}
    if any(c['experiment_id'] == EXP and c['resource_id'] not in mine for c in sweep.jobman('active_claims')):
      self.pool_note = 'the other zone holds the test; idle'
      return False
    return True

  def probe_slot(self, rid, acc, central, allowed):
    got = super().probe_slot(rid, acc, central, allowed)
    if not isinstance(got, str) and got[0].get('zone') != self.zone:
      return f'outside {self.zone}'
    return got

  def claim(self, rid, ident, node_id, acc, pool_exps):
    if ident.get('zone') != self.zone or acc not in self.usable():
      raise ValueError(f'refusing {acc} in {ident.get("zone")}: this instance runs only {self.usable()} in {self.zone}')
    return super().claim(rid, ident, node_id, acc, [])

  # ---------------------------------------------------------------- staging and the test itself
  def remote(self, name=''):
    return f'{sweep.HOST_BASE}/packtest/{name}'

  def upload(self, p, local, name):
    """Copy a local file to worker 0 unless the same bytes are already there (checked by sha256)."""
    digest, dst = sha256(local), self.remote(name)
    check = f'echo {shlex.quote(digest + "  " + dst)} | sha256sum --check --status'
    if sweep.ssh(p, check, 0, timeout=120, check=False).returncode == 0:
      return
    proc = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', str(local), f'{sweep.TPU_USER}@{p["tpu_name"]}:{dst}.tmp',
                           f'--project={sweep.PROJECT}', f'--zone={p["zone"]}', '--worker=0', f'--ssh-key-file={sweep.SSH_KEY}',
                           '--quiet'], capture_output=True, text=True, timeout=3600)
    if proc.returncode:
      raise RuntimeError(f'upload {name}: {proc.stderr[-400:]}')
    sweep.ssh(p, f'set -e; echo {shlex.quote(digest + "  " + dst + ".tmp")} | sha256sum --check --status; mv {dst}.tmp {dst}', 0,
              timeout=300)

  def stage(self, p):
    sweep.ssh(p, f'mkdir -p {self.remote()}', 0, timeout=60)
    self.upload(p, TOOL, 'packing_test.py')
    self.upload(p, build_sample(RESULT_DIR / 'sample.jsonl'), 'sample.jsonl')
    self.upload(p, DATA, 'train.jsonl')   # ~0.9 GB into GCP; only for MaxText's packed-row count

  def start_test(self, p):
    attempt = uuid.uuid4().hex[:8]
    unit, log_path = f'{sweep.UNIT}-{attempt}', self.remote(f'test-{attempt}.log')
    py = f'{sweep.RUNTIME}/venv/bin/python'
    cmd = [py, '-u', self.remote('packing_test.py'), self.src(), sweep.RUNTIME, self.remote('sample.jsonl'), '--len', '4096',
           '--count', self.remote('train.jsonl'), '--count-len', str(RECIPE60['max_length'])]
    env = dict(HOME=f'/home/{sweep.TPU_USER}', PYTHONUNBUFFERED='1', JAX_PLATFORMS='tpu', NEW_MODEL_DESIGN='1',
               TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    prep = ('d=$(ls /dev/vfio | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); '
            'if test -e /tmp/libtpu_lockfile && ! sudo -n fuser $d >/dev/null 2>&1; then sudo -n rm -f /tmp/libtpu_lockfile; fi; ')
    sweep.ssh(p, prep + sweep.systemd_run(unit, cmd, env, log_path, self.remote()), 0, timeout=180)
    self.state['attempts'] += 1
    p.update(run=TEST_RUN, attempt=dict(id=attempt, units=[unit], log=log_path, started_at=time.time()))
    self.state['runs'][TEST_RUN].update(status='PLACED', session=p['session'])
    self.set_phase(p, 'TEST')
    sweep.log(f'{p["session"]} packing test started on {p["tpu_name"]} ({p["accelerator"]}), attempt {self.state["attempts"]}')

  def check_test(self, p):
    a = p['attempt']
    probe = (f'if systemctl is-active --quiet {a["units"][0]}; then echo ACTIVE; else echo INACTIVE; fi; '
             f'grep -a "^PACKING_RESULT " {a["log"]} | tail -1 | head -c 4000')
    out = sweep.ssh(p, probe, 0, timeout=120, check=False).stdout
    verdict = verdict_from_log(out)
    if verdict is not None:
      self.finish(p, verdict)
      return
    if out.startswith('INACTIVE') or time.time() - a['started_at'] > TEST_DEADLINE:
      tail = sweep.ssh(p, f'tail -c 1500 {a["log"]}', 0, timeout=120, check=False).stdout
      self.fail(p, f'test {"stopped" if out.startswith("INACTIVE") else "timed out"} without a result: {tail[-800:]}')

  def finish(self, p, verdict):
    verdict = dict(verdict, at=time.time(), tpu=p['tpu_name'], zone=p['zone'], accelerator=p['accelerator'],
                   commit=PIN, data_sha256=RECIPE60['train_jsonl_sha256'], tool_sha256=sha256(TOOL))
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    sweep.atomic(RESULT, verdict)
    sweep.log(f'{p["session"]} packing test {"PASSED" if verdict["pass"] else "FAILED"}: {json.dumps(verdict)[:400]}')
    self.state['runs'][TEST_RUN].update(status='DONE', session=None)
    p['run'] = None
    self.release(p, 'packing test finished')
    sweep.jobman('lifecycle', experiment=EXP, state='COMPLETED',
                 note=f'Packing isolation test {"passed" if verdict["pass"] else "failed"}; result {RESULT}')

  def fail(self, p, why):
    sweep.log(f'{p["session"]} packing test attempt {self.state["attempts"]} failed: {why[:300]}')
    if self.state['attempts'] >= MAX_ATTEMPTS:
      sweep.atomic(RESULT, {'pass': False, 'error': why[-1500:], 'attempts': self.state['attempts'], 'at': time.time()})
      self.state['runs'][TEST_RUN].update(status='DONE', session=None)
      p['run'] = None
    self.release(p, f'packing test failed: {why[:200]}')

  def drive(self, p):
    if p['phase'] not in ('READY', 'TEST'):
      return super().drive(p)
    ok = self.slice_ok(p)
    if ok is None:
      self.observe(p, 'RUNNING', phase=p['phase'])
      return
    if not ok:
      self.release(p, p.pop('gone_reason', None) or 'slice gone or replaced')
      return
    self.observe(p, 'RUNNING', phase=p['phase'])
    if p['phase'] == 'READY':
      self.start_test(p)
    else:
      self.check_test(p)

  def tick(self):
    if RESULT.exists() and self.state['runs'][TEST_RUN]['status'] != 'DONE':
      self.state['runs'][TEST_RUN]['status'] = 'DONE'   # the other zone finished it
    return super().tick()


def configure(zone):
  cfg = ZONES[zone]
  short = cfg['short']
  sweep.EXPERIMENT_ID = EXP
  sweep.POOL_RUN = 'E4B-PACKING-TEST'   # not a pool run: only unowned slots
  sweep.UNIT = f'e4bpack{short}'
  sweep.REGION, sweep.ZONES = cfg['region'], [zone]
  sweep.RUN_DIR = RESULT_DIR / short
  sweep.STATE_PATH = sweep.RUN_DIR / 'supervisor-state.json'
  sweep.STATUS_PATH = sweep.RUN_DIR / 'supervisor-status.json'
  sweep.RECIPE = RECIPE60
  sweep.RUNS = {TEST_RUN: dict(lr=0.0, epochs=1, checkpoint_every=1, keep=1, output='none', epoch_checkpoints=False)}
  sweep.eval_labels = lambda: []


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('action', choices=('run', 'candidates'))
  ap.add_argument('--zone', required=True, choices=sorted(ZONES))
  a = ap.parse_args()
  if sha256(DATA) != RECIPE60['train_jsonl_sha256']:
    raise SystemExit(f'{DATA} does not match the 60K recipe checksum')
  configure(a.zone)
  job = Job(a.zone)
  if a.action == 'candidates':
    job.capacity(dry=True)
    print(json.dumps(dict(pool=job.pool_note, verdicts=job.verdicts, result_exists=RESULT.exists()), indent=1))
  else:
    job.save()
    job.run()


if __name__ == '__main__':
  main()
