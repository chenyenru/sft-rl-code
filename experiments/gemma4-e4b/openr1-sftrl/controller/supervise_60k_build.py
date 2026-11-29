"""Retry the 60K bucket build on a claimable us-east5 TPU. No training jobs."""
import base64
import io
import json
import shlex
import tarfile
import time

from supervise_60k import NAME, Supervisor as TrainingSupervisor, sweep

BUILD = f'{NAME}-bucket-build'
UNIT = 'e4bsft-build-sft60k-hf'
WORK = f'{sweep.HOST_BASE}/build-sft60k'
LOG = f'{WORK}/build.log'
EXP = 'experiments/gemma4-e4b/openr1-sftrl'
DEST = f'{sweep.SWEEP["prefix"]}/data/openr1-math-sft-gemma-16384-seed0'


def build_payload():
  buffer = io.BytesIO()
  with tarfile.open(fileobj=buffer, mode='w:gz') as archive:
    for rel in ('runtime/build_60k_dataset.sh', 'build_balanced_sft.py',
                'eval/build_benchmarks.py', 'eval/protocol.json'):
      archive.add(sweep.HERE / rel, arcname=f'{EXP}/{rel}', recursive=False)
  return base64.b64encode(buffer.getvalue()).decode()


class Supervisor(TrainingSupervisor):
  def train_rows(self):
    return None

  def matches(self, rid, ident):
    return ident['zone'] in sweep.ZONES

  def drive(self, p):
    if p['phase'] not in ('WAIT_PREPARE', 'BUCKET_BUILD'):
      return super().drive(p)
    live = self.slice_ok(p)
    if live is False:
      super().release(p, p.pop('gone_reason', None) or 'slice gone or replaced during build')
      return
    self.observe(p, 'RUNNING', phase=p['phase'])
    if live is None:
      return
    if p['phase'] == 'WAIT_PREPARE':
      self.start_build(p)
      return
    status = self.build_status(p)
    if status.startswith('DONE'):
      self.state['runs'][BUILD].update(status='DONE', step=1, session=None, finished_at=time.time())
      self.set_phase(p, 'RELEASING', release_reason='verified 60K build published to us-east5')
    elif status.startswith('FAILED'):
      self.state['node_failures'][p['node_id']]['count'] = sweep.MAX_FAILURES
      self.release(p, status)
    else:
      p['build_progress'] = status

  def start_build(self, p):
    script = f'{WORK}/{EXP}/runtime/build_60k_dataset.sh'
    command = (
        f'set -e; mkdir -p {WORK}/data; '
        f'if systemctl is-active --quiet {UNIT}; then echo ALREADY_RUNNING; exit 0; fi; '
        f'cp -a {self.src()}/data/prompts {WORK}/data/; '
        f'echo {shlex.quote(build_payload())} | base64 -d | tar -xz -C {WORK}; '
        + sweep.systemd_run(UNIT, ['bash', script, WORK], {'HOME': f'/home/{sweep.TPU_USER}'}, LOG, WORK)
        .replace('2>/dev/null; ', '2>/dev/null || true; ', 1)
    )
    result = sweep.ssh(p, command, 0, timeout=180)
    if sweep.last_line(result) not in (UNIT, 'ALREADY_RUNNING'):
      raise RuntimeError(f'Unexpected build launch result: {sweep.last_line(result)}')
    self.set_phase(p, 'BUCKET_BUILD')

  def build_status(self, p):
    command = (
        f'if systemctl is-active --quiet {UNIT}; then '
        f'printf "RUNNING "; grep -E "^(BUILD_PHASE=|Scanned )" {LOG} | tail -1; '
        f'elif grep -Fqx {shlex.quote("BUILD_DONE " + DEST)} {LOG}; then echo DONE; '
        f'else printf "FAILED "; tail -c 650 {LOG} | tr "\\n" " "; echo; fi'
    )
    return sweep.last_line(sweep.ssh(p, command, 0, timeout=120))

  def release(self, p, why):
    if p['phase'] == 'BUCKET_BUILD' and not p.get('gone_reason'):
      try:
        sweep.ssh(p, f'sudo -n systemctl stop {UNIT}', 0, timeout=15, check=False)
      except (OSError, RuntimeError, TimeoutError, sweep.subprocess.TimeoutExpired):
        pass
    return super().release(p, why)


def main():
  sweep.RUNS = {BUILD: dict(epochs=1)}
  sweep.eval_labels = lambda: []
  sweep.RUN_DIR = sweep.HERE / 'runs' / BUILD
  sweep.STATE_PATH = sweep.RUN_DIR / 'supervisor-state.json'
  sweep.STATUS_PATH = sweep.RUN_DIR / 'supervisor-status.json'
  sweep.PLACEMENT_KEYS = (*sweep.PLACEMENT_KEYS, 'build_progress')
  controller = Supervisor()
  old_state = sweep.RUN_DIR.parent / NAME / 'supervisor-state.json'
  if not controller.state['placements'] and old_state.is_file():
    for session, placement in json.loads(old_state.read_text())['placements'].items():
      if placement.get('closed') or placement.get('run') or placement.get('eval'):
        continue
      node = sweep.describe(placement['tpu_name'], placement['zone'])
      if node and str(node['id']) == placement['node_id'] and node['state'] == 'READY':
        continue
      controller.state['placements'][session] = dict(
          placement, phase='RELEASING', release_reason='previous build slice preempted or replaced')
  controller.save()
  controller.run()


if __name__ == '__main__':
  main()
