"""OLMicro-2.7B RL layouts on multi-host v5p (v5p-32: 4 workers x 4 chips, v5p-64: 8 x 4), added 2026-12-08 (user
'build the v5p layout for olmicro rl-zero'): the layout file parses, remote.sh rl maps each layout to its worker count,
rl_driver.py accepts --accs v5p-32,v5p-64, and the four older layouts are unchanged. No TPU, no ssh: remote.sh runs with a
fake gcloud on a PATH with no cloud CLI (it only logs its arguments and fails), and rl_driver's claim, remote and TPU calls are stubbed.
  python3 -I -m pytest -q test_v5p_layouts.py
"""
import argparse
import importlib.util
import json
import os
import pathlib
import signal
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
import probe_driver as pd  # noqa: E402  pylint: disable=wrong-import-position
import rl_driver  # noqa: E402  pylint: disable=wrong-import-position

_spec = importlib.util.spec_from_file_location('_v5p_test_layouts', REPO / 'experiments/olmicro/label-budget/rl/layouts.py')
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)
# the four layouts as they were before v5p-32/v5p-64 (SWITCH_PLAN.md step 2 fixture: dicts and argv, string for string)
BASELINE = json.load(open(REPO / 'src/sftrl/hw/tests/fixtures/step2_baseline.json'))['tables']['olmicro-2.7b-rl']
OLD = ['v6e-8', 'v5p-8', 'v6e-32', 'v6e-64']
NEW = ['v5p-32', 'v5p-64']
V5P16 = ['v5p-16']   # 2026-12-12, user 'Use it for the profile': the v6e-8 shapes on 2 hosts (tests below)
Q_HEADS, KV_HEADS, PROMPTS, GENERATIONS = 16, 8, 32, 8


def test_existing_layouts_unchanged():
  assert list(BASELINE) == OLD
  assert list(L.LAYOUTS) == OLD + NEW + V5P16       # the old entries keep their order; the new ones come after
  for acc in OLD:
    assert L.LAYOUTS[acc] == BASELINE[acc]['layout'], acc
    assert {k: type(v) for k, v in L.LAYOUTS[acc].items()} == {k: type(v) for k, v in BASELINE[acc]['layout'].items()}
    assert L.command_args(acc) == BASELINE[acc]['argv'], acc


def test_v5p_32_layout():
  assert L.LAYOUTS['v5p-32'] == dict(hosts=4, devices=16, micro=1, fsdp=8, tp=2, rollout_dp=1, rollout_tp=16,
                                     max_num_seqs=128, offload=False, dp_attention=True, hbm=0.3, block_size=256)
  assert L.command_args('v5p-32') == [
      'train_micro_batch_size=1', 'ici_fsdp_parallelism=8', 'ici_tensor_parallelism=2', 'rollout_data_parallelism=1',
      'rollout_tensor_parallelism=16', 'max_num_seqs=128', 'rl_offload_to_cpu=false', 'enable_dp_attention=true',
      'skip_jax_distributed_system=false', 'hbm_utilization_vllm=0.3']


def test_v5p_64_is_the_v6e_32_layout():
  assert L.LAYOUTS['v5p-64'] == L.LAYOUTS['v6e-32']
  assert L.command_args('v5p-64') == L.command_args('v6e-32')
  assert L.LAYOUTS['v5p-64']['hosts'] == 8 and L.LAYOUTS['v5p-64']['devices'] == 32


@pytest.mark.parametrize('acc', NEW)
def test_v5p_layout_constraints(acc):
  """The rules the notes rely on: v5p is one JAX device per chip (4 per host), trainer and rollout meshes cover every
  device, vLLM TP divides the query heads, each microbatch's completions divide over FSDP, and the attention-DP ranks x
  max_num_seqs admit the same 256 sequences at once as the v6e-32 layout."""
  l = L.LAYOUTS[acc]
  chips = int(acc.split('-')[1]) // 2
  assert l['devices'] == chips and l['devices'] // l['hosts'] == 4
  assert l['fsdp'] * l['tp'] == l['devices']
  ep = l.get('rollout_ep', 1)
  assert l['rollout_dp'] * l['rollout_tp'] * ep == l['devices'] and l['rollout_dp'] == 1
  assert Q_HEADS % l['rollout_tp'] == 0 and l['rollout_tp'] >= KV_HEADS and l['dp_attention']
  assert PROMPTS % l['micro'] == 0 and (l['micro'] * GENERATIONS) % l['fsdp'] == 0
  ranks = l['rollout_dp'] * ep * (l['rollout_tp'] // KV_HEADS)
  assert ranks * l['max_num_seqs'] == 256
  assert not l['offload'] and 0 < l['hbm'] <= 1 and 'kv_blocks' not in l


def test_v5p_16_is_the_v6e_8_shape_on_two_hosts():
  """v5p-16: 8 chips (one JAX device each) on 2 hosts. Trainer and rollout shapes are v6e-8's (FSDP 8, micro 1; vLLM TP 8
  equal to the KV heads, so no attention DP, 256 sequences at once); like the other multi-host layouts it runs without
  offload, at hbm 0.3, with the jax distributed system."""
  l, base = L.LAYOUTS['v5p-16'], L.LAYOUTS['v6e-8']
  assert l == dict(hosts=2, devices=8, micro=1, fsdp=8, tp=1, rollout_dp=1, rollout_tp=8, max_num_seqs=256,
                   offload=False, hbm=0.3, block_size=256)
  assert {k: l[k] for k in ('devices', 'micro', 'fsdp', 'tp', 'rollout_dp', 'rollout_tp', 'max_num_seqs', 'block_size')} == \
      {k: base[k] for k in ('devices', 'micro', 'fsdp', 'tp', 'rollout_dp', 'rollout_tp', 'max_num_seqs', 'block_size')}
  assert not l.get('dp_attention') and not base.get('dp_attention') and 'rollout_ep' not in l
  assert L.command_args('v5p-16') == [
      'train_micro_batch_size=1', 'ici_fsdp_parallelism=8', 'ici_tensor_parallelism=1', 'rollout_data_parallelism=1',
      'rollout_tensor_parallelism=8', 'max_num_seqs=256', 'rl_offload_to_cpu=false', 'skip_jax_distributed_system=false',
      'hbm_utilization_vllm=0.3']
  assert Q_HEADS % l['rollout_tp'] == 0 and l['rollout_tp'] == KV_HEADS
  assert (l['micro'] * GENERATIONS) % l['fsdp'] == 0
  assert rl_driver.HOSTS['v5p-16'] == 2 and pd.CHIPS['v5p-16'] == 8


def test_v5p_16_passes_the_shared_validator():
  sys.path.insert(0, str(REPO / 'src'))
  from sftrl.hw import store, validate  # pylint: disable=import-outside-toplevel
  layouts, model, recipe = store.load('olmicro-2.7b-rl')
  lay = [x for x in layouts if x.accelerator == 'v5p-16']
  assert len(lay) == 1
  errors = [f for f in validate.check(lay[0], model, recipe) if f.level == 'error']
  assert errors == [], errors


# ---- remote.sh rl: worker count per layout ----

CLOUD_TOOLS = ('gcloud', 'gsutil', 'bq', 'docker-credential-gcloud')


@pytest.fixture(scope='module')
def tool_path(tmp_path_factory):
  """A PATH with no cloud CLI on it: links to every program in /usr/bin and /bin except the Google Cloud tools, plus a
  fake gcloud that only logs its arguments and fails. Fail-closed: if the fake cannot run (a noexec mount), remote.sh
  finds no gcloud at all, never the installed one."""
  d = tmp_path_factory.mktemp('toolpath')
  for src in (pathlib.Path('/usr/bin'), pathlib.Path('/bin')):
    for f in src.iterdir():
      if f.name not in CLOUD_TOOLS and not f.name.startswith('gcloud') and not os.path.lexists(d / f.name):
        (d / f.name).symlink_to(f)
  (d / 'gcloud').write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$FAKE_LOG"\nexit 1\n')
  (d / 'gcloud').chmod(0o755)
  found = subprocess.run(['/bin/bash', '-c', 'command -v gcloud'], env=dict(PATH=str(d)), capture_output=True,
                         text=True, check=False).stdout.strip()
  assert found == str(d / 'gcloud'), f'the fake gcloud is not what remote.sh would run: {found!r}'
  return d


def _remote_rl(tmp_path, tool_path, acc, hosts, op='rl'):
  """remote.sh rl / rl-stage / rl-staged with the fake gcloud: (last stdout line, gcloud calls). rl-stage and rl-staged
  first check for files an earlier rl-stage put on the workers (it fails here); then (and first for rl) the mkdir on the
  workers, so a run that gets past the worker-count check stops at STAGE_FAIL mkdir."""
  log = tmp_path / 'gcloud.log'
  log.write_text('')
  claim = tmp_path / 'claim.json'
  claim.write_text(json.dumps(dict(tpu='t', zone='us-east5-a', accelerator=acc)))
  data = tmp_path / 'pool.parquet'
  data.write_bytes(b'x')
  env = dict(PATH=str(tool_path), HOME=str(tmp_path), FAKE_LOG=str(log), OLMICRO_HOSTS=str(hosts))
  r = subprocess.run(['/bin/bash', str(HERE / 'remote.sh'), op, str(claim), 'r1', '2', 'rebecca_east5', str(data),
                      '17408', acc], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120, check=False)
  lines = r.stdout.strip().splitlines()
  return (lines[-1] if lines else ''), [x for x in log.read_text().splitlines() if x]


@pytest.mark.parametrize('op', ['rl', 'rl-stage', 'rl-staged'])
@pytest.mark.parametrize('acc', OLD + NEW + V5P16)
def test_remote_rl_takes_the_layouts_worker_count(acc, op, tmp_path, tool_path):
  hosts = L.LAYOUTS[acc]['hosts']
  last, calls = _remote_rl(tmp_path, tool_path, acc, hosts, op)
  assert last == 'STAGE_FAIL mkdir', last
  if op == 'rl':   # older drivers: the copy path exactly as before, no probe for pre-staged files
    assert len(calls) == 1 and 'mkdir -p' in calls[0]
  else:
    assert len(calls) == 2 and 'echo HAVE ' in calls[0] and 'mkdir -p' in calls[1]
  assert all(f"--worker={'0' if hosts == 1 else 'all'}" in c for c in calls)


@pytest.mark.parametrize('acc,need', [('v6e-8', 1), ('v5p-8', 1), ('v6e-32', 8), ('v6e-64', 16), ('v5p-32', 4),
                                      ('v5p-64', 8), ('v5p-16', 2)])
def test_remote_rl_refuses_another_worker_count(acc, need, tmp_path, tool_path):
  assert L.LAYOUTS[acc]['hosts'] == need
  for wrong in sorted({1, 2, 4, 8, 16} - {need}):
    last, calls = _remote_rl(tmp_path, tool_path, acc, wrong)
    assert last == f'STAGE_FAIL {acc} needs OLMICRO_HOSTS={need}, got {wrong}', last
    assert calls == []                              # refused before any ssh


def test_remote_rl_refuses_an_accelerator_without_a_layout(tmp_path, tool_path):
  last, calls = _remote_rl(tmp_path, tool_path, 'v5p-128', 16)
  assert last == 'STAGE_FAIL no RL layout for v5p-128' and calls == []


# ---- rl_driver.py ----

def test_driver_tables():
  assert set(NEW) <= set(rl_driver.RL_ACCS)
  assert {a: rl_driver.HOSTS[a] for a in NEW} == {'v5p-32': 4, 'v5p-64': 8}
  assert {a: pd.CHIPS[a] for a in NEW} == {'v5p-32': 16, 'v5p-64': 32}
  assert {a: rl_driver.HOSTS[a] for a in OLD} == {'v6e-8': 1, 'v5p-8': 1, 'v6e-32': 8, 'v6e-64': 16}
  assert {a: pd.CHIPS[a] for a in OLD} == {'v6e-8': 8, 'v5p-8': 4, 'v6e-32': 32, 'v6e-64': 64}


@pytest.fixture(autouse=True)
def _driver_globals(monkeypatch):
  """main() sets pd.OUT, pd.CLAIM_EXPERIMENT and a SIGTERM handler, and keeps a lock file open per OUT_DIR: restore
  them after each test."""
  monkeypatch.setattr(pd, 'OUT', pd.OUT)
  monkeypatch.setattr(pd, 'CLAIM_EXPERIMENT', getattr(pd, 'CLAIM_EXPERIMENT', None))
  handler = signal.getsignal(signal.SIGTERM)
  locks = dict(pd._LOCKS)  # pylint: disable=protected-access
  yield
  signal.signal(signal.SIGTERM, handler)
  for key in set(pd._LOCKS) - set(locks):  # pylint: disable=protected-access
    try:
      pd._LOCKS.pop(key).close()  # pylint: disable=protected-access
    except Exception:  # pylint: disable=broad-except
      pass


def _main_env(monkeypatch, tmp_path, accs, cap='100'):
  an = tmp_path / 'an'
  an.mkdir()
  (an / 'claim_slot.py').write_text('')
  data = tmp_path / 'p.parquet'
  data.write_bytes(b'')
  monkeypatch.setattr(pd, 'AN', an)
  monkeypatch.setattr(pd, 'log', lambda msg: None)
  monkeypatch.setattr(pd, 'other_drivers', lambda out: [])   # no /proc scan of other processes' command lines
  monkeypatch.setattr(sys, 'argv', ['rl_driver.py', str(tmp_path), str(tmp_path / 'out'), '--run', 'olmicro27b-rlzero-t',
                                    '--num-batches', '1', '--data', str(data), '--accs', accs, '--cap', cap,
                                    '--region', 'us-east5'])
  return an


def test_driver_accepts_v5p_accs(monkeypatch, tmp_path):
  _main_env(monkeypatch, tmp_path, 'v5p-32,v5p-64')
  asked = []

  def claim_one(name, region, accs):
    asked.append((region, accs))
    raise pd.ClaimConfigError('test: stop before claiming')
  monkeypatch.setattr(pd, 'claim_one', claim_one)
  assert rl_driver.main() == 2
  assert asked == [('us-east5', 'v5p-32,v5p-64')]


def test_driver_refuses_an_accelerator_without_a_layout(monkeypatch, tmp_path):
  _main_env(monkeypatch, tmp_path, 'v5p-32,v5p-128')
  monkeypatch.setattr(pd, 'claim_one', lambda *a: pytest.fail('must not claim'))
  with pytest.raises(SystemExit) as e:
    rl_driver.main()
  assert e.value.code == 2


RESULT_CMD = "grep -E '^RL_(DONE|FAIL)' ~/olmicro-parity/logs/rl.log | tail -1 | head -c 600"   # rl_driver.drive's read


def test_drive_runs_every_step_on_the_v5p_32_workers(monkeypatch, tmp_path):
  calls = []

  def remote(op, cj, *args, hosts=1, timeout=600):
    calls.append((op, args, hosts, timeout))
    return {'stage': (0, 'STAGED 1G abcdefabcdef', ''), 'pipe': (0, 'started pipeline on 4 workers', ''),
            'status': (0, 'DONE: all 4 workers; ok', ''), 'rl': (0, 'started rl 0123456789abcdef on 4 workers', ''),
            'rl-stage': (0, 'PRESTAGED 0123456789abcdef', ''),
            'rl-staged': (0, 'started rl 0123456789abcdef on 8 workers', '')}[op]
  monkeypatch.setattr(rl_driver, 'remote', remote)
  monkeypatch.setattr(pd, 'tpu_state', lambda claim: 'READY')
  results = []   # the result read on worker 0: RL_DONE only when the driver reads the run log

  def result(op, cj, cmd, timeout=600):
    results.append((op, cmd))
    return (0, 'RL_DONE run=R 1 config-ok', '') if op == 'sh' and cmd == RESULT_CMD else (1, '', '')
  monkeypatch.setattr(pd, 'remote', result)
  monkeypatch.setattr(pd, 'log', lambda msg: None)
  monkeypatch.setattr(pd, 'OUT', tmp_path)
  monkeypatch.setattr(rl_driver.time, 'sleep', lambda s: None)
  st = pd.State(tmp_path / 'state.json')
  a = argparse.Namespace(run='R', num_batches=121, region='us-east5', data=pathlib.Path('/x/pool.parquet'),
                         max_target=17408, task='math')
  claim = dict(accelerator='v5p-32', tpu='t', zone='us-east5-a')
  assert rl_driver.drive(tmp_path, st, float('inf'), claim, 'c', a, 0.0) == 'done'
  # the resume-point checkpoint listing (user 2026-12-09) runs once on worker 0 (hosts=1, sh op, 60 s) right before the
  # launch; this fake has no 'sh' answer, so it fails ('unknown'), which must not stop the launch
  listing = [c for c in calls if c[0] == 'sh']
  assert len(listing) == 1 and listing[0][2] == 1 and listing[0][3] == rl_driver.STEPS_TIMEOUT_S
  assert 'checkpoints/actor/' in listing[0][1][0]
  assert calls.index(listing[0]) == 4   # after the pipeline's DONE, before the rl launch
  calls = [c for c in calls if c[0] != 'sh']
  assert {c[2] for c in calls} == {4}
  args = ('R', '121', 'rebecca_east5', '/x/pool.parquet', '17408', 'v5p-32')
  assert [(c[0], c[1]) for c in calls] == [
      ('stage', (str(tmp_path),)), ('pipe', ('setup-base', 'setup-vllm')), ('rl-stage', args), ('status', ('pipeline',)),
      ('rl-staged', args), ('status', ('rl',))]
  assert calls[0][3] == 1800 and calls[2][3] == rl_driver.PRESTAGE_S and calls[4][3] == 1800   # staging, pre-stage, launch
  assert results == [('sh', RESULT_CMD)]   # worker 0's result read
  assert (tmp_path / 'result.txt').read_text() == 'RL_DONE run=R 1 config-ok\n'
  rl = [c for c in calls if c[0] in ('rl', 'rl-staged')]
  assert [c[1] for c in rl] == [('R', '121', 'rebecca_east5', '/x/pool.parquet', '17408', 'v5p-32')]


@pytest.mark.parametrize('chips,hosts', [(16, 4), (32, 8), (64, 16), (4, 1)])
def test_recovery_worker_count_from_metered_chips(monkeypatch, tmp_path, chips, hosts):
  """An open claim whose receipt is this record's claim (fingerprint matches, Jobman says active) but names no
  accelerator: the kill goes to as many workers as the chips state.json metered (16 = a v5p-32's 4 workers; the older
  counts unchanged). Only Jobman's answer, the kill and the TPU lookup are stubbed; the receipt check is the real one."""
  an = _main_env(monkeypatch, tmp_path, 'v5p-32')
  receipt = dict(resource_id='us-east5-a-v5p-test:0', tpu='t', zone='us-east5-a', claim=dict(claim_token='tok', run_id='olmicro-rl-x-run'))
  (an / 'claim-olmicro-rl-x.json').write_text(json.dumps(receipt))
  (tmp_path / 'out').mkdir()
  (tmp_path / 'out' / 'state.json').write_text(json.dumps(
      {'chip_hours': 1.0, 'claims': 1,
       'open': {'name': 'olmicro-rl-x', 'chips': chips, 't0': 0, 'fp': pd.claim_fingerprint(receipt)}}))
  monkeypatch.setattr(pd, 'claim_status', lambda name, timeout=None: ('active', 'test'))
  monkeypatch.setattr(pd, 'tpu_state', lambda claim: 'READY')
  monkeypatch.setattr(pd, 'release', lambda *a: pytest.fail('must not release an unconfirmed claim'))
  monkeypatch.setattr(pd, 'claim_one', lambda *a: pytest.fail('must not claim'))
  seen = []
  monkeypatch.setattr(rl_driver, 'kill_remote', lambda cj, oh, cmd: (seen.append(oh), (False, 'test'))[1])
  assert rl_driver.main() == 6
  assert seen == [hosts]


@pytest.mark.parametrize('tpu_state,kills', [('READY', []), ('GONE', [1])])
def test_recovery_eight_chips_without_accelerator_fails_closed(monkeypatch, tmp_path, tpu_state, kills):
  """8 metered chips are a v6e-8 (1 worker) or a v5p-16 (2): with no accelerator in the receipt the driver does not guess
  while the TPU lives (no kill, no release, exit 6; Codex c20261212-020630); once the TPU is gone nothing runs on it."""
  an = _main_env(monkeypatch, tmp_path, 'v5p-16')
  receipt = dict(resource_id='us-east5-a-v5p-test:0', tpu='t', zone='us-east5-a', claim=dict(claim_token='tok', run_id='olmicro-rl-x-run'))
  (an / 'claim-olmicro-rl-x.json').write_text(json.dumps(receipt))
  (tmp_path / 'out').mkdir()
  (tmp_path / 'out' / 'state.json').write_text(json.dumps(
      {'chip_hours': 1.0, 'claims': 1,
       'open': {'name': 'olmicro-rl-x', 'chips': 8, 't0': 0, 'fp': pd.claim_fingerprint(receipt)}}))
  monkeypatch.setattr(pd, 'claim_status', lambda name, timeout=None: ('active', 'test'))
  monkeypatch.setattr(pd, 'tpu_state', lambda claim: tpu_state)
  monkeypatch.setattr(pd, 'release', lambda *a: pytest.fail('must not release'))
  monkeypatch.setattr(pd, 'claim_one', lambda *a: pytest.fail('must not claim'))
  seen = []
  monkeypatch.setattr(rl_driver, 'kill_remote', lambda cj, oh, cmd: (seen.append(oh), (False, 'test'))[1])
  released = []
  if kills:   # TPU gone: the kill runs (and "fails"), the release path is reached through the GONE check
    monkeypatch.setattr(pd, 'release', lambda *a: (released.append(a[0]), False)[1])   # Codex c20261212-021118
  assert rl_driver.main() == 6
  assert seen == kills and released == (['olmicro-rl-x'] if kills else [])
