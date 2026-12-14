"""eval_metrics_runner.py without hosts or buckets: targets, guards, the remote-output parse, host fallback, try counting
and the per-prefix ledger. ssh / scp / hosts are stubs.
  cd experiments/olmicro/tpu-parity/tools && uv run --no-project --with pytest python -I -m pytest -q test_eval_metrics_runner.py
"""
import json
import pathlib
import subprocess
import sys
import types

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_metrics_runner as er  # noqa: E402  pylint: disable=wrong-import-position

GS = er.GS
MATH = er.proto_sha12('math')
SCI = er.proto_sha12('science')


def P(region, sha, label):
  return f"{GS}{er.rd.BUCKETS[region]}/olmicro-label-budget/eval/{sha}-v6e32/{label}"


def test_check_target_guards():
  assert er.check_target(P('us-east5', MATH, 'x'), 'us-east5', 'math', MATH, 'x') is None
  assert er.check_target(P('us-east5', MATH, 'x').replace('-v6e32', ''), 'us-east5', 'math', MATH, 'x') is None
  assert 'prefix is not' in er.check_target(P('us-central1', MATH, 'x'), 'us-east5', 'math', MATH, 'x')   # wrong bucket
  assert 'current' in er.check_target(P('us-east5', 'aaaaaaaaaaaa', 'x'), 'us-east5', 'math', 'aaaaaaaaaaaa', 'x')
  assert 'prefix is not' in er.check_target(P('us-east5', MATH, 'x'), 'us-east5', 'math', None, 'x')
  assert 'prefix is not' in er.check_target(P('us-east5', MATH + '0', 'x'), 'us-east5', 'math', MATH, 'x')   # <sha>0
  assert 'prefix is not' in er.check_target(P('us-east5', MATH, 'x') + '/eval/' + MATH, 'us-east5', 'math', MATH, 'x')
  assert 'prefix is not' in er.check_target(P('us-east5', MATH, 'y'), 'us-east5', 'math', MATH, 'x')   # another label
  assert er.metrics_out(P('us-east5', MATH, 'x')).endswith(f'/olmicro-label-budget/eval-metrics/{MATH}-v6e32/x')


def test_parse_metrics():
  ok = 'METRICS label=L {"m":{"loops":1.0}}\nTAIL x\nRC=0\n'
  line, m = er.parse_metrics(ok, 'L')
  assert m == {'m': {'loops': 1.0}}
  with pytest.raises(RuntimeError):
    er.parse_metrics('METRICS label=L {"m":{}}\nRC=1\n', 'L')            # a failed remote exit
  with pytest.raises(RuntimeError):
    er.parse_metrics('METRICS_FAIL boom\nTAIL boom\nRC=1\n', 'L')
  with pytest.raises(RuntimeError):
    er.parse_metrics('METRICS label=OTHER {"m":{}}\nRC=0\n', 'L')        # another label's line
  with pytest.raises(RuntimeError):
    er.parse_metrics('METRICS label=L {}\nRC=0\n', 'L')                  # empty


def out(stdout='', rc=0):
  return types.SimpleNamespace(returncode=rc, stdout=stdout, stderr='')


def test_run_one_no_host_has_not_run(tmp_path):
  with pytest.raises(RuntimeError) as ei:
    er.run_one('L', P('us-east5', MATH, 'L'), 'us-east5', 'math', 'math-x', tmp_path, hosts_fn=lambda r: [])
  assert ei.value.args[1] is False


def test_run_one_stages_then_falls_back_to_the_next_host(tmp_path):
  calls = []

  def ssh_fn(host, cmd, timeout):
    calls.append((host[0], cmd.split(' ')[0]))
    if 'sha256sum -c' in cmd and 'echo HAVE' in cmd:
      return out('NEED')
    if host[0] == 'a':
      return out('STARTED\nMETRICS_FAIL x\nTAIL x\nRC=1')
    return out('STARTED\nMETRICS label=L {"m":{"loops":0.0}}\nRC=0')
  staged = []
  line, m, ran = er.run_one('L', P('us-east5', MATH, 'L'), 'us-east5', 'math', 'math-x', tmp_path,
                            hosts_fn=lambda r: [('a', 'us-east5-a'), ('b', 'us-east5-b')], ssh_fn=ssh_fn,
                            scp_fn=lambda h, s, r: staged.append(h[0]) or out('STAGED'))
  assert staged == ['a', 'b'] and m == {'m': {'loops': 0.0}} and ran


def test_run_one_quotes_and_keeps_the_exit_status(tmp_path):
  seen = []

  def ssh_fn(host, cmd, timeout):
    seen.append(cmd)
    return out('HAVE') if 'echo HAVE' in cmd else out('METRICS label=L {"m":{"a":1}}\nRC=0')
  er.run_one('L', P('us-east5', MATH, 'L'), 'us-east5', 'math', 'math-x', tmp_path,
             hosts_fn=lambda r: [('a', 'z')], ssh_fn=ssh_fn)
  run = seen[-1]
  assert 'echo RC=$rc' in run and 'timeout -k 30' in run and '--workers 4' in run and "--label L" in run


def test_poll_counts_only_tries_that_ran(tmp_path, monkeypatch):
  monkeypatch.setattr(er, 'ROOT', tmp_path)
  pre = P('us-east5', MATH, 'rl-x-s50')
  monkeypatch.setattr(er, 'targets', lambda: [('rl-x-s50', pre, 'us-east5', 'math', MATH)])
  stage = lambda ds: ('math-x', tmp_path)

  def no_host(*a):
    raise RuntimeError('no live host', False)
  led = {}
  for _ in range(5):
    er.poll_once(led, run=no_host, stage_fn=stage)
  assert led[pre]['tries'] == 0 and led[pre]['status'] == 'retry'

  def ran_and_failed(*a):
    raise RuntimeError('remote rc 1', True)
  for _ in range(er.MAX_TRIES):
    er.poll_once(led, run=ran_and_failed, stage_fn=stage)
  assert led[pre]['status'] == 'failed'


def test_poll_keys_by_prefix_and_appends_once(tmp_path, monkeypatch):
  monkeypatch.setattr(er, 'ROOT', tmp_path)
  a, b = P('us-east5', MATH, 'sft-b20k-r075-lr4e-05-ep1'), P('us-central1', MATH, 'sft-b20k-r075-lr4e-05-ep1')
  monkeypatch.setattr(er, 'targets', lambda: [('sft-b20k-r075-lr4e-05-ep1', a, 'us-east5', 'math', MATH),
                                              ('sft-b20k-r075-lr4e-05-ep1', b, 'us-central1', 'math', MATH)])
  ran = []
  led = {}
  er.poll_once(led, run=lambda label, prefix, *r: ran.append(prefix) or ('METRICS', {'m': {}}, True),
               stage_fn=lambda ds: ('math-x', tmp_path))
  er.poll_once(led, run=lambda label, prefix, *r: ran.append(prefix) or ('METRICS', {'m': {}}, True),
               stage_fn=lambda ds: ('math-x', tmp_path))
  assert ran == [a, b] and led[a]['status'] == led[b]['status'] == 'done'
  assert len((tmp_path / 'metrics.jsonl').read_text().splitlines()) == 2


def test_a_broken_stage_blocks_only_its_dataset(tmp_path, monkeypatch):
  monkeypatch.setattr(er, 'ROOT', tmp_path)
  m, s = P('us-east5', MATH, 'm'), f"{GS}rebecca_central1/olmicro-label-budget/eval/{SCI}-v6e32/s"
  monkeypatch.setattr(er, 'targets', lambda: [('s', s, 'us-central1', 'science', SCI), ('m', m, 'us-east5', 'math', MATH)])

  def stage(ds):
    if ds == 'science':
      raise RuntimeError('bad benchmark file')
    return ('math-x', tmp_path)
  ran = []
  er.poll_once({}, run=lambda label, prefix, *r: ran.append(label) or ('METRICS', {'m': {}}, True), stage_fn=stage)
  assert ran == ['m']


def test_ssh_failure_before_start_is_not_a_try(tmp_path):
  def ssh_fn(host, cmd, timeout):
    if 'echo HAVE' in cmd:
      return out('HAVE')
    raise OSError('connection reset')
  with pytest.raises(RuntimeError) as ei:
    er.run_one('L', P('us-east5', MATH, 'L'), 'us-east5', 'math', 'math-abcdefabcdef', tmp_path,
               hosts_fn=lambda r: [('a', 'z')], ssh_fn=ssh_fn)
  assert ei.value.args[1] is False


def test_manifest_check_names_the_expected_digest():
  assert '= abcdefabcdef ]' in er.manifest_ok('olmicro-metrics/math-abcdefabcdef')


def test_stage_has_the_import_time_files():
  name, d = er.build_stage('math')
  have = {p.name for p in d.iterdir()}
  assert {'eval_metrics.py', 'answers.json', 'MANIFEST', *er.FMT_FILES} <= have and name.startswith('math-')
  lines = (d / 'MANIFEST').read_text().splitlines()
  assert len(lines) == len(have) - 1
  import hashlib  # pylint: disable=import-outside-toplevel
  assert hashlib.sha256((d / 'MANIFEST').read_bytes()).hexdigest()[:12] == name.rsplit('-', 1)[1]
