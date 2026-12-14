"""entry.decode_profile on a fake vLLM engine (CPU, no TPU): every scenario prints its line, prefill steps and each
scenario's first 3 decode steps are left out, the timers attach to the engine instances only and come off afterwards,
the gate matches only '-profile-' run names, and the perfetto summary reads a synthetic trace.

Needs jax (the controller's AOT env, or a TPU host); the vllm import is stubbed.
"""
import gzip
import json
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
jax = pytest.importorskip('jax')
import entry  # noqa: E402  pylint: disable=wrong-import-position


class SamplingParams:
  def __init__(self, **kw):
    self.__dict__.update(kw)


@pytest.fixture(autouse=True)
def stub_vllm(monkeypatch):
  monkeypatch.setitem(sys.modules, 'vllm', types.SimpleNamespace(SamplingParams=SamplingParams))


class Runner:
  enable_continue_decode = False

  def __init__(self):
    self.model_fn = 'tpu-inference run_model'

  def _prepare_inputs(self):
    return None


class Sched:
  def __init__(self):
    self.plan = []

  def schedule(self):
    n_tokens, n_reqs = self.plan.pop(0)
    return types.SimpleNamespace(total_num_scheduled_tokens=n_tokens, num_scheduled_tokens={i: 1 for i in range(n_reqs)})

  def update_from_output(self, *a):
    return None


class Exec:
  def __init__(self):
    self.driver_worker = types.SimpleNamespace(worker=types.SimpleNamespace(model_runner=Runner()))

  def execute_model(self, out):
    self.driver_worker.worker.model_runner._prepare_inputs()  # pylint: disable=protected-access
    return None

  def sample_tokens(self, *a):
    return None


class Engine:
  def __init__(self):
    self.engine_core = types.SimpleNamespace(engine_core=types.SimpleNamespace(scheduler=Sched(), model_executor=Exec()))
    self.vllm_config = types.SimpleNamespace(scheduler_config=types.SimpleNamespace(max_num_seqs=96, async_scheduling=False),
                                             model_config=types.SimpleNamespace(max_model_len=17408),
                                             parallel_config=types.SimpleNamespace(tensor_parallel_size=16))

  def step(self):
    core = self.engine_core.engine_core
    out = core.scheduler.schedule()
    core.model_executor.execute_model(out)
    core.model_executor.sample_tokens(None)
    core.scheduler.update_from_output(out, None)
    return []


class LLM:
  def __init__(self):
    self.llm_engine = Engine()
    self.calls = []
    self.stagger = False
    self.fns = []
    self.ab_shift = 0
    self.resets = 0
    self.drop_placed = False

  def get_tokenizer(self):
    return types.SimpleNamespace(encode=lambda text: list(range(1, 40)))

  def generate(self, prompts, sampling_params, use_tqdm):
    assert not use_tqdm and sampling_params.ignore_eos and sampling_params.min_tokens == sampling_params.max_tokens
    assert sampling_params.detokenize is False
    ids = [tuple(p['prompt_token_ids']) for p in prompts]
    assert len(set(ids)) == len(ids), 'requests must differ (no prefix-cache reuse)'
    self.calls.append((len(prompts), len(ids[0]), sampling_params.max_tokens))
    sched = self.llm_engine.engine_core.engine_core.scheduler
    if self.stagger and len(ids) > 1:   # admission over 2 steps: the first half decodes while the second half prefills
      half = len(ids) // 2
      sched.plan = ([(half * len(ids[0]), half), (half + half * len(ids[0]), len(ids))]
                    + [(len(ids), len(ids))] * (sampling_params.max_tokens - 2) + [(half, half)])
    else:
      sched.plan = [(sum(len(i) for i in ids), len(ids))] + [(len(ids), len(ids))] * (sampling_params.max_tokens - 1)
    while sched.plan:
      self.llm_engine.step()
    runner = self.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    if (self.drop_placed and runner.model_fn == 'placed run_model' and len(ids) == 4
        and sampling_params.max_tokens == 256):   # the placed function drops itself on the A/B's bucket
      runner._olmicro_gdn['broken'] = True  # pylint: disable=protected-access
      runner.model_fn = runner._olmicro_gdn['orig']  # pylint: disable=protected-access
    self.fns.append(runner.model_fn)
    shift = self.ab_shift if runner.model_fn == 'tpu-inference run_model' and self.ab_shift else 0
    return [types.SimpleNamespace(outputs=[types.SimpleNamespace(
        token_ids=[(7 * i + j + (shift if (i, j) == (2, 5) else 0)) for j in range(sampling_params.max_tokens)])])
            for i in range(len(ids))]

  def reset_prefix_cache(self):
    self.resets += 1
    return True


def test_gate():
  assert entry.is_profile_run('olmicro27b-rlzero-profile-e5-20261211')
  for name in entry.SPEEDUP_RUNS + ('olmicro27b-rlzero-b20k-euw4-v6e8-16k-20261211', None, ''):
    assert not entry.is_profile_run(name)


def test_profile_lines_and_cleanup(tmp_path, capsys):
  llm = LLM()
  entry.decode_profile(llm, str(tmp_path))
  out = capsys.readouterr().out
  lines = {l.split()[1]: l for l in out.splitlines() if l.startswith('OLMICRO_PROFILE ')}
  for name in ('config', 'warmup', 'prod_b1', 'nolp_b1', 'greedy_b1', 'prod_b8', 'prod_b64', 'prod_b256',
               'prod_b1_ctx12288', 'trace_b1'):
    assert name in lines, (name, out)
  # 384 new tokens: 1 prefill step + 383 decode steps, the first 3 decode steps dropped
  assert 'decode_steps=380 ' in lines['prod_b1'], lines['prod_b1']
  assert 'decode_steps=124 ' in lines['prod_b256'] and 'B=256 ' in lines['prod_b256']
  assert 'trace_b1 decode_steps=' in out or 'trace_b1 B=1' in out
  assert (1, 12288, 256) in llm.calls
  assert 'gdn_ab skipped: GDN cache placement not installed' in out
  for obj, name in ((llm.llm_engine, 'step'), (llm.llm_engine.engine_core.engine_core.scheduler, 'schedule'),
                    (llm.llm_engine.engine_core.engine_core.model_executor, 'execute_model'),
                    (llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner,
                     '_prepare_inputs')):
    assert name not in vars(obj), f'{type(obj).__name__}.{name} still wrapped'


def test_trace_summary(tmp_path):
  d = tmp_path / 'plugins' / 'profile' / 'x'
  d.mkdir(parents=True)
  ev = [{'ph': 'M', 'name': 'process_name', 'pid': 1, 'args': {'name': '/device:TPU:0'}},
        {'ph': 'M', 'name': 'thread_name', 'pid': 1, 'tid': 2, 'args': {'name': 'XLA Modules'}},
        {'ph': 'M', 'name': 'process_name', 'pid': 9, 'args': {'name': '/host:CPU'}},
        {'ph': 'X', 'pid': 9, 'tid': 1, 'name': 'execute_model: 1 reqs, 1 toks', 'ts': 0, 'dur': 5000},
        {'ph': 'X', 'pid': 9, 'tid': 1, 'name': 'execute_model: 1 reqs, 1 toks', 'ts': 40000, 'dur': 5000},
        {'ph': 'X', 'pid': 1, 'tid': 2, 'name': 'jit_model(123)', 'ts': 1000, 'dur': 3000},
        {'ph': 'X', 'pid': 1, 'tid': 2, 'name': 'jit_model(123)', 'ts': 41000, 'dur': 3000},
        {'ph': 'X', 'pid': 1, 'tid': 3, 'name': 'fusion.1', 'ts': 1000, 'dur': 100}]
  with gzip.open(d / 'h.perfetto_trace.json.gz', 'wt') as f:
    json.dump({'traceEvents': ev}, f)
  s = entry._trace_summary(str(tmp_path))  # pylint: disable=protected-access
  # decode window: the 2nd step only (40-45 ms); the prefill step's module (1-4 ms) is outside it
  assert s.startswith('decode_steps=1 wall_ms/step=5.00 device_busy_ms/step min=3.00 max=3.00 over 1 TPU planes'), s
  assert entry._trace_summary(str(tmp_path / 'none')).startswith('no perfetto trace')  # pylint: disable=protected-access


def test_only_full_batch_steps_count(tmp_path, capsys):
  llm = LLM()
  llm.stagger = True   # the mixed admission step and the half-batch tail must not count
  entry.decode_profile(llm, str(tmp_path))
  lines = {l.split()[1]: l for l in capsys.readouterr().out.splitlines() if l.startswith('OLMICRO_PROFILE ')}
  # 128 new tokens: 2 admission steps, 126 full-batch decode steps (first 3 dropped), 1 half-batch tail step
  assert 'decode_steps=123 ' in lines['prod_b256'], lines['prod_b256']


def test_trace_failure_still_generates(tmp_path, capsys, monkeypatch):
  def broken(*a, **k):
    raise RuntimeError('no profiler here')
  monkeypatch.setattr(jax.profiler, 'start_trace', broken)
  llm = LLM()
  entry.decode_profile(llm, str(tmp_path))
  out = capsys.readouterr().out
  assert 'OLMICRO_PROFILE trace_b1 no trace: RuntimeError: no profiler here' in out, out
  assert (1, 512, 48) in llm.calls   # the trace scenario's generate still ran on this controller


def test_trace_summary_all_planes_decode_window(tmp_path):
  d = tmp_path / 'plugins' / 'profile' / 'y'
  d.mkdir(parents=True)
  ev = []
  for pid in (1, 2):
    ev += [{'ph': 'M', 'name': 'process_name', 'pid': pid, 'args': {'name': f'/device:TPU:{pid - 1}'}},
           {'ph': 'M', 'name': 'thread_name', 'pid': pid, 'tid': 7, 'args': {'name': 'XLA Modules'}}]
  host = [{'ph': 'X', 'pid': 9, 'tid': 1, 'name': 'execute_model: 1 reqs, 9 toks', 'ts': t, 'dur': 4000}
          for t in (0, 20000, 40000)]
  dev = [{'ph': 'X', 'pid': pid, 'tid': 7, 'name': 'jit_step(1)', 'ts': t + 500, 'dur': 2000 * pid}
         for pid in (1, 2) for t in (0, 20000, 40000)]
  ev += [{'ph': 'M', 'name': 'process_name', 'pid': 3, 'args': {'name': '/device:TPU:2'}},   # an idle plane
         {'ph': 'M', 'name': 'thread_name', 'pid': 3, 'tid': 7, 'args': {'name': 'XLA Modules'}},
         {'ph': 'M', 'name': 'process_name', 'pid': 4, 'args': {'name': '/device:TPU:3'}}]   # idle, no module lane
  ev += list(reversed(host)) + dev   # file order is not time order
  ev.append({'ph': 'X', 'pid': 1, 'tid': 7, 'name': 'jit_sample(2)', 'ts': 45000, 'dur': 1000})   # after the last host step
  with gzip.open(d / 'h.perfetto_trace.json.gz', 'wt') as f:
    json.dump({'traceEvents': ev}, f)
  s = entry._trace_summary(str(tmp_path))  # pylint: disable=protected-access
  # decode window: from the 2nd step (20 ms) to the end of the last device module (46 ms) = 2 decode steps, 13 ms each;
  # TPU:0 busy 2+2+1 ms, TPU:1 4+4 ms, TPU:2 idle (0) but counted
  assert s.startswith('decode_steps=2 wall_ms/step=13.00 device_busy_ms/step min=0.00 max=4.00 over 4 TPU planes'), s
  assert 'jit_step:1x1.50ms/step' in s and 'jit_sample:0x0.12ms/step' in s, s


def _install(llm):
  runner = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
  runner._olmicro_gdn = {'orig': runner.model_fn, 'fns': {}}  # pylint: disable=protected-access
  runner.model_fn = 'placed run_model'
  return runner


def test_gdn_ab_tokens_equal(tmp_path, capsys):
  llm = LLM()
  runner = _install(llm)
  entry.decode_profile(llm, str(tmp_path))
  lines = {l.split()[1]: l for l in capsys.readouterr().out.splitlines() if l.startswith('OLMICRO_PROFILE ')}
  assert 'gdn_ab_placed' in lines and 'gdn_ab_original' in lines
  assert ('gdn_ab greedy B=4 new=256 tokens_equal=True requests=4/4 tokens=1024/1024 first_diff(request,position)=None '
          'reset=[True, True] placed_ran=True comparable=True' in lines['gdn_ab']), lines['gdn_ab']
  # the A/B ran the original then the placed function, and left the placed one in place; prefix cache reset each time
  assert llm.fns[-2:] == ['tpu-inference run_model', 'placed run_model'] and llm.resets == 2
  assert runner.model_fn == 'placed run_model'
  assert (4, 512, 256) in llm.calls


def test_gdn_ab_reports_a_difference(tmp_path, capsys):
  llm = LLM()
  llm.ab_shift = 1
  _install(llm)
  entry.decode_profile(llm, str(tmp_path))
  line = [l for l in capsys.readouterr().out.splitlines() if l.startswith('OLMICRO_PROFILE gdn_ab ')][0]
  assert 'tokens_equal=False' in line and 'first_diff(request,position)=(2, 5)' in line, line


def test_trace_summary_counts_all_to_all(tmp_path):
  d = tmp_path / 'plugins' / 'profile' / 'z'
  d.mkdir(parents=True)
  ev = [{'ph': 'M', 'name': 'process_name', 'pid': 1, 'args': {'name': '/device:TPU:0'}},
        {'ph': 'M', 'name': 'thread_name', 'pid': 1, 'tid': 2, 'args': {'name': 'XLA Modules'}},
        {'ph': 'M', 'name': 'thread_name', 'pid': 1, 'tid': 3, 'args': {'name': 'XLA Ops'}}]
  ev += [{'ph': 'X', 'pid': 9, 'tid': 1, 'name': 'execute_model: 1 reqs, 1 toks', 'ts': t, 'dur': 1000} for t in (0, 10000, 20000)]
  ev += [{'ph': 'X', 'pid': 1, 'tid': 2, 'name': 'jit_run_model(1)', 'ts': t + 100, 'dur': 5000} for t in (0, 10000, 20000)]
  ev += [{'ph': 'X', 'pid': 1, 'tid': 3, 'name': 'all-to-all.3', 'ts': t + 200, 'dur': 500} for t in (0, 10000, 20000)]
  ev += [{'ph': 'X', 'pid': 1, 'tid': 3, 'name': 'copy.1', 'ts': t + 900, 'dur': 100} for t in (10000, 20000)]
  ev.append({'ph': 'X', 'pid': 1, 'tid': 3, 'name': 'all-to-all.9', 'ts': 40000, 'dur': 700})   # after the last module
  with gzip.open(d / 'h.perfetto_trace.json.gz', 'wt') as f:
    json.dump({'traceEvents': ev}, f)
  s = entry._trace_summary(str(tmp_path))  # pylint: disable=protected-access
  # 2 decode steps (the prefill step's all-to-all and the one after the last module are outside the window): 1 all-to-all
  # of 0.5 ms per step
  assert '| all-to-all (mean per plane) 1.0x0.50ms/step over 1 planes ' in s, s
  # no XLA Ops lane in the trace: not a false zero
  ev = [e for e in ev if not (e.get('tid') == 3)]
  with gzip.open(d / 'h.perfetto_trace.json.gz', 'wt') as f:
    json.dump({'traceEvents': ev}, f)
  s = entry._trace_summary(str(tmp_path))  # pylint: disable=protected-access
  assert '| all-to-all (mean per plane) n/a (no XLA ops in the decode modules) ' in s, s


def test_gdn_ab_placed_dropped_is_not_comparable(tmp_path, capsys):
  llm = LLM()
  runner = _install(llm)
  llm.drop_placed = True
  entry.decode_profile(llm, str(tmp_path))
  line = [l for l in capsys.readouterr().out.splitlines() if l.startswith('OLMICRO_PROFILE gdn_ab ')][0]
  assert 'placed_ran=False comparable=False' in line, line
  assert runner.model_fn == 'tpu-inference run_model'   # not the function that dropped itself


def test_trace_summary_window_bounds_the_planes(tmp_path):
  d = tmp_path / 'plugins' / 'profile' / 'w'
  d.mkdir(parents=True)
  ev = []
  for pid in (1, 2):
    ev += [{'ph': 'M', 'name': 'process_name', 'pid': pid, 'args': {'name': f'/device:TPU:{pid - 1}'}},
           {'ph': 'M', 'name': 'thread_name', 'pid': pid, 'tid': 2, 'args': {'name': 'XLA Modules'}},
           {'ph': 'M', 'name': 'thread_name', 'pid': pid, 'tid': 3, 'args': {'name': 'XLA Ops'}}]
  ev += [{'ph': 'X', 'pid': 9, 'tid': 1, 'name': 'execute_model: 1 reqs, 1 toks', 'ts': t, 'dur': 1000} for t in (0, 10000)]
  ev.append({'ph': 'X', 'pid': 1, 'tid': 2, 'name': 'jit_run_model(1)', 'ts': 10100, 'dur': 5000})
  ev.append({'ph': 'X', 'pid': 1, 'tid': 3, 'name': 'all-to-all.1', 'ts': 10200, 'dur': 500})
  ev.append({'ph': 'X', 'pid': 2, 'tid': 3, 'name': 'copy.2', 'ts': 90000, 'dur': 100})   # TPU:1, after the window only
  with gzip.open(d / 'h.perfetto_trace.json.gz', 'wt') as f:
    json.dump({'traceEvents': ev}, f)
  s = entry._trace_summary(str(tmp_path))  # pylint: disable=protected-access
  assert '| all-to-all (mean per plane) 1.0x0.50ms/step over 1 planes ' in s, s


def test_trace_summary_ignores_a_late_unrelated_module(tmp_path):
  d = tmp_path / 'plugins' / 'profile' / 'v'
  d.mkdir(parents=True)
  ev = []
  for pid in (1, 2):
    ev += [{'ph': 'M', 'name': 'process_name', 'pid': pid, 'args': {'name': f'/device:TPU:{pid - 1}'}},
           {'ph': 'M', 'name': 'thread_name', 'pid': pid, 'tid': 2, 'args': {'name': 'XLA Modules'}},
           {'ph': 'M', 'name': 'thread_name', 'pid': pid, 'tid': 3, 'args': {'name': 'XLA Ops'}}]
  ev += [{'ph': 'X', 'pid': 9, 'tid': 1, 'name': 'execute_model: 1 reqs, 1 toks', 'ts': t, 'dur': 1000}
         for t in (0, 10000, 20000)]
  ev += [{'ph': 'X', 'pid': p, 'tid': 2, 'name': 'jit_run_model(1)', 'ts': t + 100, 'dur': 5000}
         for p in (1, 2) for t in (0, 10000, 20000)]
  ev.append({'ph': 'X', 'pid': 2, 'tid': 2, 'name': 'jit_other(3)', 'ts': 200000, 'dur': 80000})   # long after the steps
  ev.append({'ph': 'X', 'pid': 2, 'tid': 3, 'name': 'all-to-all.7', 'ts': 200100, 'dur': 9000})
  with gzip.open(d / 'h.perfetto_trace.json.gz', 'wt') as f:
    json.dump({'traceEvents': ev}, f)
  s = entry._trace_summary(str(tmp_path))  # pylint: disable=protected-access
  # window 10.0-25.1 ms: 2 decode steps of 7.55 ms; the late module and its all-to-all are outside it
  assert s.startswith('decode_steps=2 wall_ms/step=7.55 device_busy_ms/step min=5.00 max=5.00 over 2 TPU planes'), s
  assert 'n/a (no XLA ops in the decode modules)' in s and 'jit_other' not in s, s


def test_trace_summary_late_async_module_and_foreign_ops(tmp_path):
  d = tmp_path / 'plugins' / 'profile' / 'u'
  d.mkdir(parents=True)
  ev = []
  for pid in (1, 2):
    ev += [{'ph': 'M', 'name': 'process_name', 'pid': pid, 'args': {'name': f'/device:TPU:{pid - 1}'}},
           {'ph': 'M', 'name': 'thread_name', 'pid': pid, 'tid': 2, 'args': {'name': 'XLA Modules'}},
           {'ph': 'M', 'name': 'thread_name', 'pid': pid, 'tid': 3, 'args': {'name': 'XLA Ops'}}]
  ev += [{'ph': 'X', 'pid': 9, 'tid': 1, 'name': 'execute_model: 1 reqs, 1 toks', 'ts': t, 'dur': 1000}
         for t in (0, 10000, 20000)]
  # TPU:0: the last step's module starts at 31 ms, after its host annotation (dispatched asynchronously)
  ev += [{'ph': 'X', 'pid': 1, 'tid': 2, 'name': 'jit_run_model(1)', 'ts': t, 'dur': 5000} for t in (10100, 31000)]
  ev += [{'ph': 'X', 'pid': 1, 'tid': 3, 'name': 'all-to-all.1', 'ts': t + 100, 'dur': 500} for t in (10100, 31000)]
  # TPU:1: an op outside any counted module, inside the time window
  ev.append({'ph': 'X', 'pid': 2, 'tid': 3, 'name': 'all-to-all.8', 'ts': 31100, 'dur': 900})
  with gzip.open(d / 'h.perfetto_trace.json.gz', 'wt') as f:
    json.dump({'traceEvents': ev}, f)
  s = entry._trace_summary(str(tmp_path))  # pylint: disable=protected-access
  assert 'device_busy_ms/step min=0.00 max=5.00 over 2 TPU planes' in s, s   # TPU:0: 2 modules of 5 ms over 2 steps
  assert '| all-to-all (mean per plane) 1.0x0.50ms/step over 1 planes ' in s, s   # TPU:1's stray op left out
