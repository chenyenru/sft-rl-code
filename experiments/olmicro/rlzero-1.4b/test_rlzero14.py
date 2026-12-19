"""Local checks for the OLMicro-1.4B RL-Zero launcher (no TPU, no MaxText):
  uv run --no-project --with pytest --with pyyaml --with pyarrow python -I -m pytest -q test_rlzero14.py
"""
import base64
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import types

import pyarrow.parquet as pq
import pytest
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LB = HERE.parent / 'label-budget/rl'
POOL = REPO / 'experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis/olmicro-pool-v1/pool.parquet'
sys.path.insert(0, str(HERE))


def _yaml(path):
  text = path.read_text()
  return yaml.safe_load(re.sub(r'\$\{([A-Z_]+)\}', lambda m: '1' if m.group(1) in ('NUM_BATCHES', 'MAX_TARGET') else 'x', text))


def test_recipe_is_the_27b_recipe_with_the_14b_model():
  ours, theirs = _yaml(HERE / 'recipe.yml'), _yaml(LB / 'recipe.yml')
  assert ours['model_name'] == 'olmicro-1.4b' and ours['vllm_additional_config']['maxtext_config']['model_name'] == 'olmicro-1.4b'
  assert ours['wandb_project_name'] == 'olmicro-rlzero-1.4b'
  for c in (ours, theirs):
    c.pop('model_name')
    c['vllm_additional_config']['maxtext_config'].pop('model_name')
    c.pop('wandb_project_name')
  assert ours == theirs
  assert ours['reward_functions'] == 'shared_format_math' and ours['rl']['num_generations'] == 8 and ours['batch_size'] == 32


def test_entry_differs_only_by_model_and_update_count():
  ours, theirs = (HERE / 'entry.py').read_text(), (LB / 'entry.py').read_text()
  assert "expected = dict(model_name='olmicro-1.4b'" in ours and 'OLMICRO_RL_UPDATES' in ours
  assert 'stop=' not in ours.split('def main():', 1)[1]
  body = lambda s: s.split('"""', 2)[2]
  core = body(ours).replace("model_name='olmicro-1.4b'", "model_name='olmicro-2.7b'")
  assert core.count('\n') - body(theirs).count('\n') < 30


def test_pool_fits_the_prompt_limit():
  t = pq.read_table(POOL, columns=['problem', 'answer', 'prompt_tokens'])
  assert t.num_rows == 57799 and t.num_rows // 32 >= 400
  assert max(t.column('prompt_tokens').to_pylist()) <= _yaml(HERE / 'recipe.yml')['max_prefill_predict_length']


def test_staged_files_exist():
  src = (HERE / 'remote_rl.sh').read_text()
  names = re.search(r'names="([^"]+)"', src).group(1).replace('\\\n', ' ').split()
  for n in names:
    base = n.split('/')[-1]
    if n.startswith('prompts/'):
      assert (REPO / 'data/prompts' / base).is_file(), n
    elif n.startswith('data/'):
      continue
    elif base in ('process_data.py', 'reward.py'):
      assert (LB / base).is_file(), n
    elif base == 'parity.py':
      assert (HERE.parent / 'tpu-parity/tools' / base).is_file(), n
    else:
      assert (HERE / base).is_file(), n


def test_driver_wiring():
  code = ("import sys; sys.argv=['driver.py','x']; import driver, rl_driver; "
          "print(rl_driver.RL_ACCS, sorted(rl_driver.BUCKETS), rl_driver.CLAIM_PREFIX, rl_driver.KILL == driver.NOOP_KILL, "
          "all(p in driver.SHARED_KILL for p in ('[g]ate14.py', '[s]pawn_main', '[t]ar xzf', '[u]v python install')), "
          "rl_driver.remote is driver.remote, rl_driver.drive is driver.drive, rl_driver.kill_remote is driver.kill_remote, "
          "driver.pd.release is driver.release)")
  out = subprocess.run([sys.executable, '-c', code], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
  assert out == "('v6e-8', 'v6e-32', 'v6e-64') ['europe-west4', 'us-central1'] olmicro14b-rlzero True True True True True True", out


def test_multihost_layouts_are_the_27b_ones():
  code = ("import sys; sys.argv=['driver.py','x']; import driver, rl_driver; "
          "sys.path.insert(0, '../label-budget/rl'); import layouts as L27; "
          "print(rl_driver.HOSTS, driver.CHIPS_PER_WORKER, driver.REGION_ACCS, "
          "all(driver.LAYOUTS14.LAYOUTS[a] == L27.LAYOUTS[a] and driver.LAYOUTS14.command_args(a) == L27.command_args(a) "
          "for a in ('v6e-32', 'v6e-64')))")
  out = subprocess.run([sys.executable, '-c', code], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
  assert out == ("{'v6e-8': 1, 'v6e-32': 8, 'v6e-64': 16} {'v6e-8': 8, 'v6e-32': 4, 'v6e-64': 4} "
                 "{'europe-west4': ('v6e-8',), 'us-central1': ('v6e-32', 'v6e-64')} True"), out


def test_idle_probe_needs_every_worker():
  driver = importlib.import_module('driver')
  assert driver.idle_ok(0, '@@W a CHIPS_IDLE\n@@W b CHIPS_IDLE', 2)
  assert not driver.idle_ok(0, '@@W a CHIPS_IDLE\n@@W b CHIPS_BUSY', 2)
  assert not driver.idle_ok(0, '@@W a CHIPS_IDLE\n@@W a CHIPS_IDLE', 2)   # one worker twice
  assert not driver.idle_ok(1, '@@W a CHIPS_IDLE\n@@W b CHIPS_IDLE', 2)   # ssh failed somewhere
  assert '!= 4 ]' in driver.idle_cmd(4) and driver.IDLE == driver.idle_cmd(8)


def test_launcher_region_and_hosts_checks(tmp_path):
  # remote_rl.sh refuses before any ssh: wrong worker count, region/accelerator mismatch, or another region's bucket
  def run(zone, acc, hosts, bucket):
    cj = tmp_path / 'c.json'
    cj.write_text(json.dumps(dict(tpu='t', zone=zone, accelerator=acc)))
    env = dict(os.environ, OLMICRO_HOSTS=str(hosts), PATH='/usr/bin:/bin')   # no gcloud on PATH: any ssh attempt fails
    r = subprocess.run(['bash', str(HERE / 'remote_rl.sh'), 'rl', str(cj), 'r1', '2', bucket, str(POOL), '17408', acc],
                       capture_output=True, text=True, env=env, check=False)
    return r.stdout.strip()
  assert 'needs OLMICRO_HOSTS=8' in run('us-central1-b', 'v6e-32', 1, 'rebecca_central1')
  assert 'needs OLMICRO_HOSTS=1' in run('europe-west4-a', 'v6e-8', 8, 'rebecca_europe_west4')
  assert 'not this region' in run('us-central1-b', 'v6e-64', 16, 'rebecca_europe_west4')
  assert 'runs a v6e-8 in europe-west4' in run('europe-west4-a', 'v6e-32', 8, 'rebecca_europe_west4')
  assert 'runs a v6e-8 in europe-west4' in run('us-central1-b', 'v6e-8', 1, 'rebecca_central1')
  assert 'no OLMicro-1.4B layout' in run('us-central1-b', 'v5p-8', 1, 'rebecca_central1')
  assert 'bad OLMICRO_HOSTS' in run('us-central1-b', 'v6e-32', 4, 'rebecca_central1')
  cj = tmp_path / 'c2.json'   # a receipt for another accelerator than the layout's
  cj.write_text(json.dumps(dict(tpu='t', zone='us-central1-b', accelerator='v6e-64')))
  r = subprocess.run(['bash', str(HERE / 'remote_rl.sh'), 'rl', str(cj), 'r1', '2', 'rebecca_central1', str(POOL), '17408',
                      'v6e-32'], capture_output=True, text=True, env=dict(os.environ, OLMICRO_HOSTS='8', PATH='/usr/bin:/bin'),
                     check=False)
  assert 'claim is a v6e-64, not the v6e-32' in r.stdout, r.stdout


def test_region_accelerator_pairs_checked_before_claiming(tmp_path):
  for extra in (['--region', 'us-central1'], ['--reg', 'us-central1', '--accs', 'v6e-8'],
                ['--accs', 'v6e-32'], ['--region=us-central1', '--accs=v6e-32,v6e-8']):
    r = subprocess.run([sys.executable, str(HERE / 'driver.py'), 'st', str(tmp_path / 'out'), '--cap', 'inf'] + extra,
                       capture_output=True, text=True, check=False)
    assert r.returncode != 0 and 'allowed pairs' in r.stderr, (extra, r.stderr[-200:])
  assert not (tmp_path / 'out').exists()


def test_idle_probe_fails_closed():
  driver = importlib.import_module('driver')

  def scan(procs):   # procs: {pid: list of fd targets, or an exception class for the fd listing}
    out = []
    fake_os = types.SimpleNamespace()

    def listdir(d):
      if d == '/proc':
        return list(procs) + ['self', 'sys']
      if d.endswith('/task'):   # one thread per process here, whose table is the process's
        return [d.split('/')[2]]
      v = procs[d.split('/')[2]]
      if isinstance(v, type):
        raise v(d)
      return [str(i) for i in range(len(v))]

    def readlink(f):
      v = procs[f.split('/')[2]][int(f.split('/')[-1])]
      if isinstance(v, type):
        raise v(f)
      return v
    fake_os.listdir, fake_os.readlink = listdir, readlink
    code = driver.SCAN.replace('import os\n', '')
    exec(code, dict(os=fake_os, print=out.append))   # pylint: disable=exec-used
    return out[0]
  many = ['/dev/null'] * 25
  assert scan({'1': many}) == 'CHIPS_IDLE'
  assert scan({'1': many, '2': ['/dev/vfio/3']}) == 'CHIPS_BUSY'
  assert scan({'1': many, '2': PermissionError}) == 'PROBE_ERROR'         # partial scan
  assert scan({'1': many + [PermissionError]}) == 'PROBE_ERROR'
  assert scan({'1': many, '2': FileNotFoundError}) == 'CHIPS_IDLE'        # process exited mid-scan
  assert scan({'1': many + [FileNotFoundError]}) == 'CHIPS_IDLE'
  assert scan({'1': ['/dev/null'] * 5}) == 'PROBE_ERROR'                  # too few descriptors seen
  assert scan({'1': ['/dev/null'] * 12}) == 'PROBE_ERROR'                 # threads' shared tables are not counted again
  assert scan({'1': many, '2': ['/dev/vfio/vfio']}) == 'CHIPS_IDLE'       # the VFIO control node is no chip
  cmd = driver.idle_cmd(4)
  assert '!= 4 ]' in cmd and "'" not in cmd.split('echo ', 2)[2].split(' |')[0]   # base64 only, no quotes
  assert base64.b64decode(re.search(r'echo ([A-Za-z0-9+/=]+) \| base64 -d', cmd).group(1)).decode() == driver.SCAN


def test_region_recorded_per_out_dir(tmp_path):
  driver = importlib.import_module('driver')
  assert driver.region_ok(tmp_path / 'a', 'us-central1') and (tmp_path / 'a/region.txt').read_text() == 'us-central1\n'
  assert driver.region_ok(tmp_path / 'a', 'us-central1')
  assert not driver.region_ok(tmp_path / 'a', 'europe-west4')
  (tmp_path / 'b').mkdir()   # an older Europe dir: claims, no region.txt
  (tmp_path / 'b/state.json').write_text(json.dumps(dict(chip_hours=23.6, claims=4, open=None)))
  assert not driver.region_ok(tmp_path / 'b', 'us-central1')
  assert driver.region_ok(tmp_path / 'b', 'europe-west4') and (tmp_path / 'b/region.txt').exists()


def test_nothing_started_releases_without_kill(tmp_path, monkeypatch):
  driver = importlib.import_module('driver')
  monkeypatch.setattr(driver.pd, 'AN', tmp_path)
  monkeypatch.setattr(driver.pd, 'log', lambda m: None)
  monkeypatch.setattr(driver.pd, 'GONE_STATES', ('PREEMPTED',))
  monkeypatch.setattr(driver.pd, 'tpu_state', lambda claim: 'READY')
  (tmp_path / 'claim-c7.json').write_text(json.dumps(dict(tpu='t', zone='us-central1-b', accelerator='v6e-32')))
  calls = []
  monkeypatch.setattr(driver, '_shared_release', lambda name, t0: calls.append(name) or True)
  monkeypatch.setattr(driver.rl_driver, 'remote', lambda *a, **k: (0, '@@W a CHIPS_IDLE\n@@W b CHIPS_BUSY', ''))
  driver.SAFE.clear()
  driver.NOTHING_STARTED.clear()
  a = types.SimpleNamespace(region='us-central1')
  claim = dict(tpu='t', zone='us-central1-b', accelerator='v6e-32')
  assert driver.drive('st', None, 1, claim, 'c7', a, 0) == 'fail' and driver.rl_driver.KILL == driver.NOOP_KILL
  monkeypatch.setattr(driver, '_shared_kill_remote', lambda cj, hosts, cmd: (False, 'unreachable'))
  assert driver.kill_remote(tmp_path / 'claim-c7.json', 8, driver.NOOP_KILL)[0] is True   # no SSH needed
  assert driver.release('c7', 0) is True and calls == ['c7']
  # a receipt in another region: stopped before the probe, also released
  assert driver.drive('st', None, 1, dict(claim, zone='europe-west4-a'), 'c8', a, 0) == 'fail'
  assert 'c8' in driver.NOTHING_STARTED


def test_release_only_when_safe(tmp_path, monkeypatch):
  driver = importlib.import_module('driver')
  monkeypatch.setattr(driver.pd, 'AN', tmp_path)
  monkeypatch.setattr(driver.pd, 'OUT', tmp_path)
  monkeypatch.setattr(driver.pd, 'log', lambda m: None)
  monkeypatch.setattr(driver.pd, 'GONE_STATES', ('PREEMPTED',))
  (tmp_path / 'claim-c1.json').write_text(json.dumps(dict(tpu='t', zone='europe-west4-a')))
  calls = []
  monkeypatch.setattr(driver, '_shared_release', lambda name, t0: calls.append(name) or True)
  monkeypatch.setattr(driver.pd, 'tpu_state', lambda claim: 'READY')
  driver.SAFE.clear()
  assert driver.release('c1', 0) is False and not calls          # no kill ran (e.g. SIGTERM before cleanup)
  monkeypatch.setattr(driver, '_shared_kill_remote', lambda cj, hosts, cmd: (False, 'STILL_RUNNING'))
  driver.kill_remote(tmp_path / 'claim-c1.json', 1, 'k')
  assert driver.release('c1', 0) is False and not calls          # unconfirmed kill
  monkeypatch.setattr(driver.pd, 'tpu_state', lambda claim: 'PREEMPTED')
  assert driver.release('c1', 0) is True and calls == ['c1']     # TPU gone
  monkeypatch.setattr(driver.pd, 'tpu_state', lambda claim: 'READY')
  monkeypatch.setattr(driver, '_shared_kill_remote', lambda cj, hosts, cmd: (True, 'KILLED'))
  driver.kill_remote(tmp_path / 'claim-c1.json', 1, 'k')
  assert driver.release('c1', 0) is True                          # confirmed kill
  assert driver.rl_driver.KILL == driver.NOOP_KILL               # disarmed after the release


def test_release_of_a_claim_recorded_as_stopped(tmp_path, monkeypatch):
  """rl_driver records a claim with nothing started on it as stopped (a claim attempt recovered at start, or a TERM held
  during the claim): released without a kill, though it is in neither SAFE nor NOTHING_STARTED (Codex c20261213-211251)."""
  driver = importlib.import_module('driver')
  monkeypatch.setattr(driver.pd, 'AN', tmp_path)
  monkeypatch.setattr(driver.pd, 'OUT', tmp_path)
  monkeypatch.setattr(driver.pd, 'log', lambda m: None)
  monkeypatch.setattr(driver.pd, 'tpu_state', lambda claim: 'READY')
  (tmp_path / 'claim-c2.json').write_text(json.dumps(dict(tpu='t', zone='europe-west4-a')))
  calls = []
  monkeypatch.setattr(driver, '_shared_release', lambda name, t0: calls.append(name) or True)
  driver.SAFE.clear()
  for o, want in ((dict(name='c2'), False), (dict(name='other', stopped=True), False), (dict(name='c2', stopped=True), True)):
    (tmp_path / 'state.json').write_text(json.dumps(dict(chip_hours=0, claims=1, open=o)))
    assert driver.release('c2', 0) is want
  assert calls == ['c2']


def test_a_stopped_record_goes_on_to_the_shared_recovery(tmp_path):
  driver = importlib.import_module('driver')
  (tmp_path / 'state.json').write_text(json.dumps(dict(open=dict(name='c3', stopped=True))))
  assert driver.open_claim_stop(tmp_path) is False                        # released there without a kill
  (tmp_path / 'state.json').write_text(json.dumps(dict(open=dict(name='c3'))))
  assert driver.open_claim_stop(tmp_path) is True                         # anything else still stops for a person


def test_drive_keeps_the_claim_stopped_until_the_shared_drive():
  """rl_driver.main leaves the open record stopped while this wrapper's idle probe runs (drive.marks_start); the shared
  drive() clears it once the probe passed."""
  driver = importlib.import_module('driver')
  assert driver.drive.marks_start is True


def test_open_claim_stops_and_clear(tmp_path):
  driver = importlib.import_module('driver')
  (tmp_path / 'state.json').write_text(json.dumps(dict(chip_hours=1.0, claims=1, open=dict(name='c9', chips=8, t0=0))))
  assert driver.open_claim_stop(tmp_path) is True
  driver.clear_open('c9', tmp_path)
  assert json.loads((tmp_path / 'state.json').read_text())['open'] is None
  assert driver.open_claim_stop(tmp_path) is False


def test_kill_pattern_matches():
  driver = importlib.import_module('driver')
  pat = re.search(r"p='([^']+)'", driver.SHARED_KILL).group(1)
  bucket = 'g' + 's://b/x'
  for cmd in (f'python3 /usr/lib/google-cloud-sdk/lib/gcloud.py storage rm -r {bucket}', f'gcloud storage ls {bucket}',
              'python -u /d/gate14.py logits /w', 'python -c from multiprocessing.spawn import spawn_main; spawn_main()',
              'bash /d/rl_host.sh /d', 'python -u /d/entry.py', 'sha256sum --check --quiet --strict', 'sha256sum -c x'):
    assert subprocess.run(['grep', '-qE', pat], input=cmd, text=True, check=False).returncode == 0, cmd


def test_cap_required_and_bounded():
  for caps in ([], ['--cap', 'nan'], ['--cap', '-1'], ['--cap=0'], ['--cap', '17', '--cap', '20'],
               ['--cap', '17', '--ca=inf'], ['--ca', '17']):
    r = subprocess.run([sys.executable, str(HERE / 'driver.py'), 'st', 'out'] + caps, capture_output=True, text=True,
                       check=False)
    assert r.returncode != 0 and '--cap' in r.stderr, (caps, r.stderr[-200:])


def test_shell_and_python_syntax():
  for f in ('rl_host.sh', 'remote_rl.sh', 'prepare_base.sh', 'build_bundle.sh'):
    subprocess.run(['bash', '-n', str(HERE / f)], check=True)
  for f in ('entry.py', 'gate14.py', 'convert_base.py', 'driver.py', 'layouts.py'):
    compile((HERE / f).read_text(), f, 'exec')


@pytest.mark.parametrize('folder', [HERE, LB])
def test_config_dumps_carry_no_credentials(folder):
  """resolved-trainer.json / resolved-sampler.json: MaxText fills hf_access_token from HF_TOKEN on the worker."""
  import importlib.util  # pylint: disable=import-outside-toplevel
  spec = importlib.util.spec_from_file_location(f'entry_{folder.name.replace("-", "_").replace(".", "_")}', folder / 'entry.py')
  entry = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(entry)
  dumped = entry.redacted({'hf_access_token': 'hf_secret', 'tokenizer_path': '/t', 'max_num_batched_tokens': 2048,
                           'wandb_api_key': 'k', 'nested': dict(some_token='x', learning_rate=1e-6), 'empty_token': '',
                           'listed': [dict(api_key='k2', name='n'), 3],
                           # special-token settings are not secrets; other spellings of a secret are
                           'reasoning_start_token': '<think>', 'solution_end_token': '</answer>', 'eos_token': '<eos>',
                           'Authorization': 'Bearer abc', 'password': 'p', 'token': 't',
                           # integer keys (a nested override such as a logit bias) must not raise on the worker
                           'overrides': {7: 'seven', 8: dict(client_secret='s')},
                           # a Hugging Face token under a key that says nothing
                           'extra_headers': ['x-auth: hf_' + 'A' * 34], 'note': 'hf_short'})
  assert dumped == {'hf_access_token': '<redacted>', 'tokenizer_path': '/t', 'max_num_batched_tokens': 2048,
                    'wandb_api_key': '<redacted>', 'nested': dict(some_token='<redacted>', learning_rate=1e-6),
                    'empty_token': '', 'listed': [dict(api_key='<redacted>', name='n'), 3],
                    'reasoning_start_token': '<think>', 'solution_end_token': '</answer>', 'eos_token': '<eos>',
                    'Authorization': '<redacted>', 'password': '<redacted>', 'token': '<redacted>',
                    'overrides': {7: 'seven', 8: dict(client_secret='<redacted>')},
                    'extra_headers': ['<redacted>'], 'note': 'hf_short'}
  more = entry.redacted({'x-api-key': 'k', 'backend_token': 'b', 'padding_token': '<pad>', 'image_token_id': 5,
                         'hf_' + 'B' * 30: 'v', 'secret_arr': Truthless(), 'plain_arr': Truthless()})
  assert more['x-api-key'] == more['backend_token'] == more['secret_arr'] == '<redacted>'
  assert more['padding_token'] == '<pad>' and more['image_token_id'] == 5 and isinstance(more['plain_arr'], Truthless)
  assert '<redacted key 4>' in more and not any(str(k).startswith('hf_') for k in more)
  # whole-key matches only: a secret whose name merely contains a special-token name is still hidden
  assert entry.redacted({'stop_token_secret': 's', 'service_image_token': 't'}) == {
      'stop_token_secret': '<redacted>', 'service_image_token': '<redacted>'}
  clash = entry.redacted({'<redacted key 1>': 'kept', 'hf_' + 'C' * 30: 'v'})
  assert clash['<redacted key 1>'] == 'kept' and len(clash) == 2
  body = (folder / 'entry.py').read_text()
  assert "json.dumps(redacted(config)" in body and "json.dumps(redacted(sampler.model_dump())" in body
  assert 'json.dumps(config,' not in body and 'json.dumps(sampler.model_dump(),' not in body

class Truthless:
  """An array-like override value: testing it for truth raises, as a numpy array of more than one element does."""
  def __bool__(self):
    raise ValueError('truth value of an array is ambiguous')
