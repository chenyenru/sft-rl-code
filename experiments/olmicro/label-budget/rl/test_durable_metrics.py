"""entry.DurableMetrics / install_durable_metrics: every step's scalars reach ROOT/<axis>/<step>.<launch>.json from
process 0 only, within one flush of being logged (user 2026-12-12 'Yes, save them', 'we want to do minute check';
Codex c20261212-045213). The writer is a fake and flushes are called directly; no bucket is touched.

  python3 -I -m pytest -q test_durable_metrics.py
"""
import json
import os
import sys
import threading

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
np = pytest.importorskip('numpy')
import entry  # noqa: E402  pylint: disable=wrong-import-position

ROOT = 'gs://b/olmicro-label-budget/rl/r1/metrics'


class Sink:
  def __init__(self, fail=0):
    self.files, self.fail, self.calls = {}, fail, 0
    self.lock = threading.Lock()

  def __call__(self, path, text):
    with self.lock:
      self.calls += 1
      if self.calls <= self.fail:
        raise OSError('test: bucket unavailable')
      self.files[path] = json.loads(text, parse_constant=lambda c: pytest.fail(f'non-strict JSON constant {c}'))


def _dm(sink, lead=True, launch='L1'):
  # flush_s large: the background thread never fires during a test; flush() is called by hand
  return entry.DurableMetrics(ROOT + '/', 'r1', write=sink, is_lead=lambda: lead, flush_s=3600, launch=launch)


def _p(axis, step, launch='L1'):
  return f'{ROOT}/{axis}/{step:07d}.{launch}.json'


def test_step_in_progress_is_written_at_each_flush():
  sink = Sink()
  dm = _dm(sink)
  dm.listener('rewards/train/mean', 0.25, step=35)
  dm.flush()                                                         # no later step needed (Codex P1)
  assert sink.files[_p('rollout_step', 35)]['metrics'] == {'rewards/train/mean': 0.25}
  dm.listener('/rewards/train/max', np.float32(1.0), step=35)        # more for the same step: rewritten whole
  dm.listener('actor/train/loss', np.array([0.5]), step=140)
  dm.listener('actor/train/loss', 0.4, step=140)
  dm.flush()
  s35 = sink.files[_p('rollout_step', 35)]
  assert s35['metrics'] == {'rewards/train/mean': 0.25, 'rewards/train/max': 1.0}
  assert s35['run'] == 'r1' and s35['launch'] == 'L1' and s35['axis'] == 'rollout_step' and s35['step'] == 35 and s35['host']
  loss = sink.files[_p('actor_step', 140)]['metrics']['actor/train/loss']
  assert loss == dict(n=2, last=0.4, mean=pytest.approx(0.45), min=0.4, max=0.5, nonfinite=0)
  calls = sink.calls
  dm.flush()                                                         # nothing changed: nothing written
  assert sink.calls == calls


def test_late_event_never_publishes_a_partial_newer_step():
  sink = Sink()
  dm = _dm(sink)
  dm.listener('rewards/train/mean', 0.25, step=10)
  dm.listener('rewards/train/mean', 0.3, step=11)
  dm.listener('dapo/kept', 7.0, step=10)              # late event for 10 (Codex P2 order 10, 11, 10)
  dm.listener('dapo/kept', 5.0, step=11)
  dm.flush()
  assert sink.files[_p('rollout_step', 10)]['metrics'] == {'rewards/train/mean': 0.25, 'dapo/kept': 7.0}
  assert sink.files[_p('rollout_step', 11)]['metrics'] == {'rewards/train/mean': 0.3, 'dapo/kept': 5.0}


def test_a_replaying_launch_never_overwrites_an_earlier_launch():
  sink = Sink()
  first, second = _dm(sink, launch='L1'), _dm(sink, launch='L2')
  first.listener('rewards/train/mean', 0.25, step=7)
  first.listener('dapo/kept', 3.0, step=7)
  first.flush()
  second.listener('rewards/train/mean', 0.2, step=7)   # the step replayed after a resume, partly
  second.flush()
  assert sink.files[_p('rollout_step', 7, 'L1')]['metrics'] == {'rewards/train/mean': 0.25, 'dapo/kept': 3.0}
  assert sink.files[_p('rollout_step', 7, 'L2')]['metrics'] == {'rewards/train/mean': 0.2}


def test_failed_writes_are_retried_on_the_next_flush_and_never_raise(capsys):
  sink = Sink(fail=2)
  dm = _dm(sink)
  dm.listener('rewards/train/mean', 0.1, step=1)
  dm.listener('rewards/train/mean', 0.2, step=2)
  dm.flush()                                          # both fail
  assert sink.files == {} and 'OLMICRO_METRICS (2) write ' in capsys.readouterr().out
  dm.flush()                                          # both retried
  assert set(sink.files) == {_p('rollout_step', 1), _p('rollout_step', 2)}


def test_memory_keeps_only_recent_steps_and_pending_ones(monkeypatch):
  sink = Sink()
  dm = _dm(sink)
  monkeypatch.setattr(dm, 'KEEP_STEPS', 3)
  for step in range(10):
    dm.listener('rewards/train/mean', float(step), step=step)
    dm.listener('actor/train/loss', float(step), step=100 + step)
  dm.flush()
  assert sorted(dm.data) == [('actor_step', 107), ('actor_step', 108), ('actor_step', 109),
                             ('rollout_step', 7), ('rollout_step', 8), ('rollout_step', 9)]
  assert len(sink.files) == 20                        # every step was written before it was dropped


def test_non_finite_values_are_strict_json():
  sink = Sink()
  dm = _dm(sink)
  dm.listener('actor/train/x', float('nan'), step=1)
  dm.listener('actor/train/y', float('inf'), step=1)
  dm.listener('actor/train/z', -np.inf, step=1)
  dm.listener('actor/train/w', 1.0, step=1)
  dm.listener('actor/train/w', float('nan'), step=1)
  dm.flush()                                          # Sink parses strictly (no NaN/Infinity constants)
  m = sink.files[_p('actor_step', 1)]['metrics']
  assert (m['actor/train/x'], m['actor/train/y'], m['actor/train/z']) == ('nan', 'inf', '-inf')
  assert m['actor/train/w'] == dict(n=2, last='nan', mean=1.0, min=1.0, max=1.0, nonfinite=1)


def test_other_processes_write_nothing():
  sink = Sink()
  dm = _dm(sink, lead=False)
  dm.listener('rewards/train/mean', 0.25, step=1)
  dm.close()
  assert sink.calls == 0 and dm.thread is None


def test_stepless_events_do_not_touch_the_backend():
  calls = []
  dm = entry.DurableMetrics(ROOT, 'r1', write=Sink(), is_lead=lambda: calls.append(1) or True, flush_s=3600)
  dm.listener('startup/x', 1.0)                       # no step: process index not asked yet
  assert calls == [] and dm.active is None


def test_non_scalars_are_skipped():
  sink = Sink()
  dm = _dm(sink)
  dm.listener('a/vector', np.arange(3), step=1)
  dm.listener('a/text', 'x', step=1)
  dm.listener('a/none', None, step=1)
  dm.listener('a/ok', np.int32(2), step=1)
  dm.flush()
  assert [f['metrics'] for f in sink.files.values()] == [{'a/ok': 2.0}]


def test_errors_never_raise_even_when_printing_fails(monkeypatch):
  dm = entry.DurableMetrics(ROOT, 'r1', write=Sink(), is_lead=lambda: 1 / 0, flush_s=3600)

  def broken_print(*a, **k):
    raise OSError('test: stdout gone')
  monkeypatch.setattr('builtins.print', broken_print)
  dm.listener('rewards/train/mean', 0.1, step=1)      # raises inside: swallowed, counted, not printed on this thread
  assert dm.listener_errors == 1 and dm.failures == 0
  dm.flush()                                          # the writer side reports it; its print failing is swallowed too
  assert dm.failures == 1


def test_close_flushes_and_stops_the_thread():
  sink = Sink()
  dm = _dm(sink)
  dm.listener('rewards/train/mean', 0.1, step=1)
  assert dm.thread is not None and dm.thread.is_alive()
  dm.close(timeout=5)
  assert not dm.thread.is_alive() and set(sink.files) == {_p('rollout_step', 1)}


def test_background_thread_flushes_on_its_own():
  sink = Sink()
  dm = entry.DurableMetrics(ROOT, 'r1', write=sink, is_lead=lambda: True, flush_s=0.05, launch='L1')
  dm.listener('rewards/train/mean', 0.1, step=1)
  for _ in range(100):
    if sink.files:
      break
    threading.Event().wait(0.05)
  dm.close(timeout=5)
  assert _p('rollout_step', 1) in sink.files


def test_install_registers_a_listener_and_needs_output(monkeypatch):
  jax = pytest.importorskip('jax')
  got = []
  monkeypatch.setattr(jax.monitoring, 'register_scalar_listener', got.append)
  dm = entry.install_durable_metrics(dict(OUTPUT='gs://rebecca_east5/olmicro-label-budget/rl/', RUN_NAME='r1'))
  assert dm.root == 'gs://rebecca_east5/olmicro-label-budget/rl/r1/metrics' and got == [dm.listener]
  assert entry.install_durable_metrics(dict(RUN_NAME='r1')) is None and len(got) == 1


def test_real_jax_monitoring_reaches_the_listener():
  jax = pytest.importorskip('jax')
  from jax._src import monitoring as mon  # pylint: disable=import-outside-toplevel
  sink = Sink()
  dm = _dm(sink)
  jax.monitoring.register_scalar_listener(dm.listener)
  try:
    jax.monitoring.record_scalar('rewards/train/mean', 0.5, step=7)
    jax.monitoring.record_scalar('rewards/train/mean', 0.6, step=8)
  finally:
    mon.unregister_scalar_listener(dm.listener)
  dm.close(timeout=5)
  assert {f['step']: f['metrics']['rewards/train/mean'] for f in sink.files.values()} == {7: 0.5, 8: 0.6}


def test_a_failed_write_never_loses_an_old_step_or_the_next_batch(monkeypatch):
  """Codex c20261212-045948: nine steps, one transient failure on the oldest, then a new step."""
  sink = Sink(fail=1)
  dm = _dm(sink)
  monkeypatch.setattr(dm, 'KEEP_STEPS', 8)
  for step in range(9):
    dm.listener('rewards/train/mean', float(step), step=step)
  dm.flush()                                       # step 0 fails and must stay held
  assert ('rollout_step', 0) in dm.data and _p('rollout_step', 0) not in sink.files
  dm.listener('rewards/train/mean', 9.0, step=9)
  dm.flush()
  assert {f['step'] for f in sink.files.values()} == set(range(10))
  assert sink.files[_p('rollout_step', 0)]['metrics'] == {'rewards/train/mean': 0.0}


def test_late_event_for_a_dropped_step_is_counted_not_written(monkeypatch):
  sink = Sink()
  dm = _dm(sink)
  monkeypatch.setattr(dm, 'KEEP_STEPS', 2)
  for step in range(4):
    dm.listener('rewards/train/mean', float(step), step=step)
  dm.listener('dapo/kept', 1.0, step=0)
  dm.flush()                                       # 0 and 1 written, then dropped
  dm.listener('dapo/late', 5.0, step=0)            # late: must not replace the fuller object
  dm.listener('rewards/train/mean', 4.0, step=4)
  dm.flush()
  assert sink.files[_p('rollout_step', 0)]['metrics'] == {'rewards/train/mean': 0.0, 'dapo/kept': 1.0}
  assert dm.late == 1 and sink.files[_p('rollout_step', 4)]['late_skipped'] == 1


def test_default_launch_ids_differ():
  a = entry.DurableMetrics(ROOT, 'r1', write=Sink(), is_lead=lambda: True)
  b = entry.DurableMetrics(ROOT, 'r1', write=Sink(), is_lead=lambda: True)
  assert a.launch != b.launch and a.flush_s == 30


def test_flushes_never_overlap():
  active, peak = [0], [0]
  gate = threading.Lock()

  def slow_write(path, text):
    with gate:
      active[0] += 1
      peak[0] = max(peak[0], active[0])
    threading.Event().wait(0.05)
    with gate:
      active[0] -= 1
  dm = entry.DurableMetrics(ROOT, 'r1', write=slow_write, is_lead=lambda: True, flush_s=3600, launch='L1')
  for step in range(3):
    dm.listener('rewards/train/mean', float(step), step=step)
  threads = [threading.Thread(target=dm.flush) for _ in range(3)]
  for t in threads:
    t.start()
  for t in threads:
    t.join()
  dm.close(timeout=5)
  assert peak[0] == 1


def test_close_returns_on_time_even_if_a_write_hangs():
  import time  # pylint: disable=import-outside-toplevel
  release = threading.Event()

  def hang(path, text):
    release.wait(30)
  dm = entry.DurableMetrics(ROOT, 'r1', write=hang, is_lead=lambda: True, flush_s=0.01, launch='L1')
  dm.listener('rewards/train/mean', 0.1, step=1)
  threading.Event().wait(0.1)                     # the daemon is now stuck inside a write
  t0 = time.monotonic()
  dm.close(timeout=0.5)                           # Codex c20261212-052153 P1
  assert time.monotonic() - t0 < 2
  release.set()


def test_close_retries_a_transient_final_failure():
  sink = Sink(fail=1)
  dm = _dm(sink)
  dm.listener('rewards/train/mean', 0.1, step=1)
  dm.close(timeout=5)
  assert set(sink.files) == {_p('rollout_step', 1)} and sink.calls == 2


def test_late_count_reaches_the_bucket_at_close(monkeypatch):
  sink = Sink()
  dm = _dm(sink)
  monkeypatch.setattr(dm, 'KEEP_STEPS', 1)
  dm.listener('rewards/train/mean', 0.0, step=0)
  dm.listener('rewards/train/mean', 1.0, step=1)
  dm.flush()                                      # step 0 written and dropped
  dm.listener('dapo/late', 5.0, step=0)
  dm.close(timeout=5)
  assert sink.files[_p('rollout_step', 1)]['late_skipped'] == 1
  assert sink.files[_p('rollout_step', 0)]['metrics'] == {'rewards/train/mean': 0.0}


def test_a_hung_write_is_abandoned_and_everything_is_written_once_storage_recovers():
  release, calls, files = threading.Event(), [], {}

  def write(path, text):
    calls.append(path)
    if len(calls) == 1:
      release.wait(30)                            # the first upload hangs (Codex c20261212-052535)
    files[path] = json.loads(text)
  dm = entry.DurableMetrics(ROOT, 'r1', write=write, is_lead=lambda: True, flush_s=3600, launch='L1', write_timeout=0.2)
  for step in range(3):
    dm.listener('rewards/train/mean', float(step), step=step)
  dm.flush()                                      # step 0 in flight; 1 and 2 stay pending, nothing else started
  assert len(calls) == 1 and dm.dirty == {('rollout_step', 1), ('rollout_step', 2)} and dm.hung[1] == ('rollout_step', 0)
  dm.listener('rewards/train/mean', 3.0, step=3)
  dm.flush()                                      # still hung: no new write started
  assert len(calls) == 1
  release.set()
  dm.hung[0].join(5)
  dm.flush()
  assert {f['step'] for f in files.values()} == {0, 1, 2, 3}


def test_a_slow_write_that_succeeds_is_not_redone_and_later_steps_follow():
  release, calls, files = threading.Event(), [], {}

  def write(path, text):
    calls.append(path)
    if len(calls) == 1:
      release.wait(30)
    files[path] = json.loads(text)
  dm = entry.DurableMetrics(ROOT, 'r1', write=write, is_lead=lambda: True, flush_s=3600, launch='L1', write_timeout=0.2)
  for step in range(3):
    dm.listener('rewards/train/mean', float(step), step=step)
  dm.flush()
  release.set()
  dm.hung[0].join(5)
  dm.flush()                                      # Codex c20261212-052941: step 0 succeeded late, so 1 and 2 now
  assert calls.count(_p('rollout_step', 0)) == 1 and {f['step'] for f in files.values()} == {0, 1, 2}


def test_close_waits_for_an_in_flight_write_within_its_budget():
  release, files = threading.Event(), {}
  first = [True]

  def write(path, text):
    if first[0]:
      first[0] = False
      release.wait(30)
    files[path] = json.loads(text)
  dm = entry.DurableMetrics(ROOT, 'r1', write=write, is_lead=lambda: True, flush_s=3600, launch='L1', write_timeout=0.1)
  dm.listener('rewards/train/mean', 0.0, step=0)
  dm.listener('rewards/train/mean', 1.0, step=1)
  dm.active = True
  dm.flush()                                      # step 0 in flight, step 1 pending
  threading.Timer(0.3, release.set).start()
  dm.close(timeout=5)
  assert {f['step'] for f in files.values()} == {0, 1}


def test_a_failed_thread_start_keeps_the_steps_pending(monkeypatch):
  sink = Sink()
  dm = _dm(sink)
  dm.listener('rewards/train/mean', 0.0, step=0)
  dm.listener('rewards/train/mean', 1.0, step=1)
  real = threading.Thread.start
  state = {'n': 0}

  def flaky_start(self):
    if self.name == 'olmicro-metrics-write':
      state['n'] += 1
      if state['n'] == 1:
        raise RuntimeError('test: cannot start thread')
    return real(self)
  monkeypatch.setattr(threading.Thread, 'start', flaky_start)
  dm.flush()                                      # the first start fails: both steps stay pending
  assert dm.dirty == {('rollout_step', 0), ('rollout_step', 1)} and sink.files == {}
  dm.flush()
  assert {f['step'] for f in sink.files.values()} == {0, 1}


def test_a_failed_writer_start_is_retried_on_the_next_event(monkeypatch):
  sink = Sink()
  dm = _dm(sink)
  real = threading.Thread.start
  state = {'n': 0}

  def flaky_start(self):
    if self.name == 'olmicro-metrics':
      state['n'] += 1
      if state['n'] == 1:
        raise RuntimeError('test: cannot start thread')
    return real(self)
  monkeypatch.setattr(threading.Thread, 'start', flaky_start)
  dm.listener('rewards/train/mean', 0.0, step=0)   # start fails: reported, not active yet
  assert dm.active is None
  dm.listener('rewards/train/mean', 1.0, step=1)   # retried: active now (this event is kept, the first was lost)
  assert dm.active is True and dm.thread.is_alive()
  dm.close(timeout=5)
  assert {f['step'] for f in sink.files.values()} == {1}


def test_close_keeps_trying_until_its_deadline():
  release, files = threading.Event(), {}
  calls = []

  def write(path, text):
    calls.append(path)
    if len(calls) == 1:
      release.wait(30)
    files[path] = json.loads(text)
  dm = entry.DurableMetrics(ROOT, 'r1', write=write, is_lead=lambda: True, flush_s=3600, launch='L1', write_timeout=0.05)
  dm.listener('rewards/train/mean', 0.0, step=0)
  dm.listener('rewards/train/mean', 1.0, step=1)
  threading.Timer(0.25, release.set).start()       # storage recovers well inside the 3 s budget
  dm.close(timeout=3)
  assert {f['step'] for f in files.values()} == {0, 1}


def test_huge_values_never_block_later_steps():
  sink = Sink()
  dm = _dm(sink)
  dm.listener('a/big', 1.7e308, step=0)
  dm.listener('a/big', 1.7e308, step=0)              # a plain sum would overflow to inf (Codex c20261212-054003)
  dm.listener('rewards/train/mean', 0.5, step=1)
  dm.flush()
  m = sink.files[_p('rollout_step', 0)]['metrics']['a/big']
  assert m['mean'] == pytest.approx(1.7e308) and m['n'] == 2
  assert _p('rollout_step', 1) in sink.files


def test_extreme_repeats_never_block_and_tiny_values_keep_their_mean():
  sink = Sink()
  dm = _dm(sink)
  for _ in range(3):
    dm.listener('a/max', 1.7976931348623157e308, step=0)   # fsum overflows (Codex c20261212-054903)
  dm.listener('a/sub', 5e-324, step=0)
  dm.listener('a/sub', 5e-324, step=0)
  dm.listener('rewards/train/mean', 0.5, step=1)
  dm.flush()
  m = sink.files[_p('rollout_step', 0)]['metrics']
  assert m['a/max']['mean'] == pytest.approx(1.7976931348623157e308) and m['a/max']['n'] == 3
  assert m['a/sub']['mean'] == 5e-324
  assert _p('rollout_step', 1) in sink.files
