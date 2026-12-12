#!/usr/bin/env python3
"""OLMicro-2.7B RL worker entry (one process per TPU host): fills the recipe, installs the few patches the run needs,
checks the resolved config, and runs MaxText's train_rl.

What it changes, and why (each one is checked or logged):
  - transformers_plugin.register_config(): vLLM parses the checkpoint's config.json (model_type "olmicro");
  - tunix DAPOConfig.advantage_estimator = "drgrpo": group mean-centering without std normalization, the OLMicro /
    Olmo 3 recipe ("no std normalization"); train_rl does not expose the estimator;
  - the vLLM rollout: engine dtype bf16 (train_rl copies weight_dtype=float32 into the engine otherwise), raw logprobs
    (the sampler/trainer mismatch metrics compare raw logps at T=1), stop on <|endoftext|> (100257) only;
  - packing must be off (RLConfig does not run the olmicro guards; tpu-parity RESULTS.md follow-ups);
  - tunix RLTrainingConfig.compute_logps_chunk_size = LOGPS_CHUNK (default 1024 tokens): log-probabilities in sequence
    chunks through the adapter's skip_lm_head / compute_final_logits (ported from upstream MaxText 02df2579 into the
    fork), so no full-vocabulary logits tensor is built (smoke attempt 3: 31.69 GB of HLO temporaries on a 31.24 GB
    chip); train_rl does not expose the setting.
  - multi-host layouts (v6e-32): jax.distributed.initialize() first thing (MaxText's train_rl.main initializes the JAX
    backend in print_system_information before its own distributed init could run), MAXTEXT_VLLM_GLOBAL_MESH=1 (the
    tpu-inference worker resolves the 32 global sampler device ids and keeps the controllers' dispatch order) and
    NUM_PRECOMPILE_WORKERS=1, as in the 2026-09/10 multi-host Gemma GRPO launches; the run stops before training unless
    JAX sees the layout's process and device counts and the tunix tree places host-replicated RL batches with shard_input(host_replicated=True) (without it every host's
    full rollout batch is read as its local slice, which scored other hosts' completions in the 2026-10 Gemma GRPO on
    v5p-64, gemma_shard_input_fix.py).
The Gemma DAPO entry's 26B-A4B memory guards (bounded init, serial residency, safe transfer, kernel contract) are not
ported: they target a 26B MoE on v5p, and a smoke test on this model decides whether any is needed.

Env: OLMICRO_RL_RECIPE (recipe.yml), OLMICRO_RL_VALUES (JSON of ${KEY} -> value), OLMICRO_RL_LAYOUT (accelerator),
     OLMICRO_RL_RUN_DIR (resolved config and audit files), OLMICRO_PROMPTS_DIR (data/prompts).
"""
import dataclasses
import functools
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
EOS_ID = 100257


def fill(text, values):
  out = re.sub(r'\$\{([A-Z_]+)\}', lambda m: str(values[m.group(1)]), text)
  left = re.findall(r'\$\{[A-Z_]+\}', out)
  if left:
    raise ValueError(f'unfilled recipe values: {left}')
  return out


def check(config, layout, values):
  # pure_nnx_decoder: the chunked log-probability head runs only on the NNX decoder (the Linen bridge advances RNG
  # counters inside tunix's rematerialized scan; Codex 2026-12-03)
  expected = dict(model_name='olmicro-2.7b', scan_layers=False, packing=False, pure_nnx_decoder=True, batch_size=32,
                  num_batches=int(values['NUM_BATCHES']), max_prefill_predict_length=1024,
                  max_target_length=int(values['MAX_TARGET']), rollout_micro_batch_size=32,
                  learning_rate=1e-6, adam_weight_decay=0.0, weight_dtype='float32', mu_dtype='float32',
                  grad_dtype='float32', dtype='bfloat16', decode_sampling_temperature=1.0, decode_sampling_nucleus_p=1.0,
                  use_weight_converter=False, ici_fsdp_parallelism=layout['fsdp'], ici_tensor_parallelism=layout['tp'],
                  rl_offload_to_cpu=layout['offload'], enable_dp_attention=layout.get('dp_attention', False),
                  skip_jax_distributed_system=layout['hosts'] == 1)
  bad = {k: (config.get(k), v) for k, v in expected.items() if config.get(k) != v}
  if layout['hosts'] > 1:
    # RL fields live in nested sub-configs (dataset, cluster) of the dump; a key not found is reported, not fatal
    nested = dict(train_micro_batch_size=layout['micro'], rollout_data_parallelism=layout['rollout_dp'],
                  rollout_tensor_parallelism=layout['rollout_tp'], rollout_expert_parallelism=layout.get('rollout_ep', 1))
    for k, v in nested.items():
      found = [d[k] for d in (config, config.get('dataset') or {}, config.get('cluster') or {}) if k in d]
      if not found:
        print(f'OLMICRO_RL check: {k} not in the resolved config dump', flush=True)
      elif any(x != v for x in found):
        bad[k] = (found, v)
  rl = config.get('rl') or {}
  rl_expected = dict(learner='dapo', num_generations=8, num_iterations=1, grpo_epsilon=0.2, epsilon_high=0.272,
                     loss_agg_mode='token-mean', mini_batch_size=32, dynamic_sampling=True, overlong_buffer_length=0,
                     return_rollout_logprobs=True)
  bad.update({f'rl.{k}': (rl.get(k), v) for k, v in rl_expected.items() if rl.get(k) != v})
  for key in ('load_parameters_path', 'base_output_directory'):
    if not str(config.get(key)).startswith(f"gs://{values['BUCKET']}/"):
      bad[key] = (config.get(key), f"gs://{values['BUCKET']}/...")
  if bad:
    raise ValueError(f'resolved config differs from the recipe: {bad}')


# GDN cache placement (user 2026-12-12 'Yes fix it', after the decode profile of 2026-12-12 00:03Z on a v6e-8: ~44 ms of
# TPU time per decode step, ~35 ms of it in two all-to-alls per Gated DeltaNet layer, 24 + 24 per step whatever the batch
# or context). tpu-inference's run_model jit (models/common/model_loader.py) gives every KV-cache leaf one out_sharding,
# P(BATCH, KV_CONTEXT, KV_HEAD). A GDN layer's cache is a (conv_state, recurrent_state) tuple that kv_cache_manager
# allocates as P(ATTN_DATA, None, ATTN_HEAD) and P(ATTN_DATA, ATTN_HEAD, None, None), the GDN kernel's in/out specs. For
# the recurrent state (slots, heads, d_k, d_v) the single out_sharding splits d_k instead of the heads, so each step moves
# the layer's whole state pool into the kernel's layout and back out (8 emulated CPU devices: 2 all-to-alls per GDN layer
# in the steady state, 0 with per-leaf out_shardings). install_gdn_cache_placement re-jits run_model (same function,
# donation, static args and compiler options) with out_shardings that keep each GDN state on its allocation sharding;
# attention caches keep tpu-inference's. It moves data only: the same values reach the same kernel.
# GDN_PLACEMENT_RUNS: the runs that get it. Revert: GDN_PLACEMENT_RUNS = ().
# On (user 2026-12-12 'Yes, if it passes'): profile olmicro27b-rlzero-profile-gdn-v5p16-e5-20261212 (v5p-16, 2 hosts,
# rollout TP 8) gave equal greedy tokens with and without it (1024/1024, B=4, 256 new), 0 all-to-alls in the decode
# trace, and a 30.3 -> 6.9 ms decode step on the same slice. The live layouts (TP 16 with dp_attention) were not profiled.
GDN_PLACEMENT_RUNS = ('olmicro27b-rlzero-science-e5-16k-20261208', 'olmicro27b-rlzero-full-e5-16k-20261208',
                      'olmicro27b-rlzero-b20k-e5-16k-20261208')
# the tpu-inference 0.0.0.post2 source this relies on: run_model's jit, and the wrapped_model_fn the runner holds as
# model_fn (it drops two keywords, then calls run_model). A loader that lacks either text: the placement stays off.
RUN_MODEL_JIT_SOURCE = '''    @jax.jit(
        out_shardings=(
            kv_cache_sharding,
            hidden_states_sharding,
            hidden_states_sharding,  # aux hidden states
            None,  # expert ids
        ),
        donate_argnums=1,  # 0 is state_leaves, 1 is kv_cache
        static_argnums=(
            6, 9, 10
        ),  # 6 is layer_name_to_kvcache_index, 9 is is_first_rank, 10 is is_last_rank
        compiler_options=get_step_fn_compiler_options(),
    )
    def run_model(state_leaves, *args):
'''
MODEL_FN_WRAPPER_SOURCE = '''    def wrapped_model_fn(*args, **kwargs):
        if not model_supports_spec_step:
            kwargs.pop("spec_step_idx", None)
        kwargs.pop("shared_attention_metadata", None)
        return jitted_model_fn(*args, **kwargs)
'''


def gdn_cache_out_shardings(kv_caches, default):
  """run_model's out_shardings entry for the KV caches: `default` for each attention cache (an array), each GDN
  (conv_state, recurrent_state) tuple's own shardings for that tuple. None (leave run_model alone) when the list holds
  no GDN tuple or some GDN leaf has no sharding."""
  if not isinstance(kv_caches, list) or not any(isinstance(c, tuple) for c in kv_caches):
    return None
  tree = []
  for c in kv_caches:
    if isinstance(c, tuple):
      shardings = tuple(getattr(x, 'sharding', None) for x in c)
      if not shardings or any(s is None for s in shardings):
        return None
      tree.append(shardings)
    else:
      tree.append(default)
  return tree


class GdnPlacementMismatch(RuntimeError):
  """Raised while the placed run_model is traced, so before any KV buffer is donated: the model's KV output is not shaped
  like the allocated caches (an array for each attention cache, a pair for each GDN cache)."""


def _normalized(py, pairs):
  """run_model's Python function, its KV output rebuilt as the allocation's containers (a list; a tuple per GDN cache),
  so the per-leaf out_shardings always match it; anything else raises GdnPlacementMismatch while tracing. pairs[i]:
  the leaf count of cache i's tuple, 0 for an array."""
  @functools.wraps(py)
  def run_model(state_leaves, *args):
    res = py(state_leaves, *args)
    if not isinstance(res, tuple) or len(res) != 4 or not isinstance(res[0], (list, tuple)) or len(res[0]) != len(pairs):
      raise GdnPlacementMismatch(f'run_model returned {type(res).__name__} of {len(res) if hasattr(res, "__len__") else "?"}'
                                 f', caches {len(res[0]) if isinstance(res, tuple) and res and hasattr(res[0], "__len__") else "?"}'
                                 f' for {len(pairs)} allocated')
    kv = []
    for i, (c, n) in enumerate(zip(res[0], pairs)):
      if n and (not isinstance(c, (tuple, list)) or len(c) != n or not all(hasattr(x, 'shape') for x in c)):
        raise GdnPlacementMismatch(f'cache {i}: {type(c).__name__}, not a GDN pair of {n} arrays')
      if not n and not hasattr(c, 'shape'):
        raise GdnPlacementMismatch(f'cache {i}: {type(c).__name__}, not an attention cache array')
      kv.append(tuple(c) if n else c)
    return (kv,) + tuple(res[1:])
  return run_model


def _placed_model_fn(runner, st, model_loader):
  """(model_fn, '') with run_model re-jitted for this runner's caches, or (None, why not). Made once per (mesh, sharding
  tree) and kept in st['fns'], so a reallocation reuses its compiled programs."""
  import jax  # pylint: disable=import-outside-toplevel
  from jax.sharding import NamedSharding, PartitionSpec  # pylint: disable=import-outside-toplevel
  from tpu_inference.layers.common.sharding import ShardingAxisName as axis  # pylint: disable=import-outside-toplevel
  wrapper = st['orig']
  code = getattr(wrapper, '__code__', None)
  if code is None or code.co_name != 'wrapped_model_fn' or not getattr(wrapper, '__closure__', None):
    return None, f'model_fn is {wrapper!r}, not tpu-inference\'s wrapped_model_fn'
  cells = dict(zip(code.co_freevars, (c.cell_contents for c in wrapper.__closure__)))
  run_model, spec_step = cells.get('jitted_model_fn'), cells.get('model_supports_spec_step')
  py = getattr(run_model, '__wrapped__', None)
  if getattr(py, '__name__', None) != 'run_model' or not isinstance(spec_step, bool):
    return None, f'wrapped_model_fn calls {py!r}, not run_model'
  mesh = runner.mesh
  default = NamedSharding(mesh, PartitionSpec(axis.BATCH, axis.KV_CONTEXT, axis.KV_HEAD))
  hidden = NamedSharding(mesh, PartitionSpec(axis.ATTN_DATA, None))
  tree = gdn_cache_out_shardings(runner.kv_caches, default)
  if tree is None:
    return None, 'no GDN cache tuples'
  key = (id(mesh), tuple(t if isinstance(t, tuple) else None for t in tree))
  if key in st['fns']:
    return st['fns'][key], ''
  pairs = tuple(len(t) if isinstance(t, tuple) else 0 for t in tree)
  jitted = jax.jit(_normalized(py, pairs), out_shardings=(tree, hidden, hidden, None), donate_argnums=1,
                   static_argnums=(6, 9, 10), compiler_options=model_loader.get_step_fn_compiler_options())

  def placed_model_fn(*args, **kwargs):   # wrapped_model_fn's keyword handling around the re-jitted run_model
    if not spec_step:
      kwargs.pop('spec_step_idx', None)
    kwargs.pop('shared_attention_metadata', None)
    try:
      return jitted(*args, **kwargs)
    except GdnPlacementMismatch as e:   # raised while tracing: no buffer donated yet
      if jax.process_count() > 1:   # a host-local switch could split the controllers' programs: fail instead
        raise
      st['broken'] = True
      runner.model_fn = st['orig']
      print(f'OLMICRO_RL gdn cache placement dropped, back to tpu-inference run_model: {e}'[:400], flush=True)
      return st['orig'](*args, **kwargs)
  placed_model_fn.jitted = jitted
  st['fns'][key] = placed_model_fn
  gdn = [t for t in tree if isinstance(t, tuple)]
  print(f'OLMICRO_RL gdn cache placement: run_model re-jitted; {len(gdn)} GDN caches keep '
        f'{[s.spec for s in gdn[0]]}, {len(tree) - len(gdn)} attention caches keep {default.spec}', flush=True)
  return placed_model_fn, ''


def install_gdn_cache_placement():
  """After every KVCacheManager.initialize_kv_cache (engine start, before tpu-inference's warmup compiles the model, and
  each reallocation after a weight sync or a KV free), point the runner's model_fn at _placed_model_fn's. The original
  stays on runner._olmicro_gdn['orig'] (a caller may put it back for a while). The hook goes in whatever the source check says, so on
  several hosts every host joins the same vote (one allgather per allocation) and all use the placement or none does.
  A failed source check or vote keeps tpu-inference's model_fn. A trace-time GdnPlacementMismatch puts it back on one
  host, and is raised on several (a host-local switch could split the controllers' programs)."""
  from tpu_inference.runner import kv_cache_manager as tpu_kvm  # pylint: disable=import-outside-toplevel
  model_loader, off = None, ''
  try:
    import inspect  # pylint: disable=import-outside-toplevel
    from tpu_inference.models.common import model_loader  # pylint: disable=import-outside-toplevel
    src = inspect.getsource(model_loader)
    if RUN_MODEL_JIT_SOURCE not in src or MODEL_FN_WRAPPER_SOURCE not in src:
      off = 'tpu-inference model_loader is not the expected source'
  except Exception as e:  # pylint: disable=broad-except
    off = f'source check failed: {e!r}'
  if off:
    print(f'OLMICRO_RL gdn cache placement off: {off}'[:300], flush=True)
  init = tpu_kvm.KVCacheManager.initialize_kv_cache

  @functools.wraps(init)
  def initialize_kv_cache(self, *a, **k):
    out = init(self, *a, **k)
    runner = self.runner
    st = runner.__dict__.get('_olmicro_gdn')
    fn, why = None, off
    if not off:
      try:
        if st is None or (runner.model_fn is not st['orig']
                          and all(runner.model_fn is not f for f in st['fns'].values())):
          st = runner._olmicro_gdn = {'orig': runner.model_fn, 'fns': {}}   # first call, or the model was reloaded
        fn, why = (None, 'dropped earlier') if st.get('broken') else _placed_model_fn(runner, st, model_loader)
      except Exception as e:  # pylint: disable=broad-except
        fn, why = None, f'failed: {e!r}'
    import jax  # pylint: disable=import-outside-toplevel
    if jax.process_count() > 1:   # every host takes the same program, or none switches
      import numpy as np  # pylint: disable=import-outside-toplevel
      from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel
      every = np.asarray(multihost_utils.process_allgather(np.array([0 if fn is None else 1], dtype=np.int32)))
      if fn is not None and not every.all():
        fn, why = None, f'not on every host ({int(every.sum())} of {every.size})'
    if fn is None:
      if st is not None:
        runner.model_fn = st['orig']
      print(f'OLMICRO_RL gdn cache placement: run_model unchanged ({why})'[:400], flush=True)
    else:
      runner.model_fn = fn
    return out
  tpu_kvm.KVCacheManager.initialize_kv_cache = initialize_kv_cache


# Durable per-step metrics (user 2026-12-12 'Yes, save them', then 'we want to do minute check'). W&B on the spot hosts
# can be lost: offline runs (rl_host.sh without the W&B key) live only on each launch's host and go with a deleted slice,
# and an online run misses whatever its host never uploaded. DurableMetrics is one more jax.monitoring scalar listener,
# the channel tunix's MetricsLogger already feeds its W&B backend. On process 0 it keeps every scalar per (axis, step),
# with tunix's axes: actor_step for actor/*, rollout_step otherwise. A daemon thread writes every step that changed,
# whole, every flush_s (30) seconds, the step in progress too, as one JSON object per launch and step:
# OUTPUT/RUN_NAME/metrics/<axis>/<step>.<launch>.json, beside the checkpoints in the run's own bucket. A lost host costs
# what arrived since the last pass took its snapshot: up to flush_s plus the uploads of that pass and the next (each
# bounded by write_timeout; a hung upload holds later ones back), plus whatever tunix itself still buffers (it logs an
# update's actor metrics during the next update). A step replayed by a later launch gets its own object and never
# overwrites an earlier launch's. A failed write stays pending and is retried on the next pass. Only the latest KEEP_STEPS
# steps per axis stay in memory once written; a late event for a step already dropped is counted and skipped, never
# written over the fuller object. Non-finite values are written as the strings "nan", "inf", "-inf" (strict JSON).
# Nothing raises into training.
# A write the client gave up on can still land on the server after a newer one and overwrite it (rare; W&B holds the same numbers when it is online).
# Codex c20261212-045213 .. -061746. Revert: drop the install_durable_metrics call in main().
class DurableMetrics:
  """jax.monitoring scalar listener; process 0 writes ROOT/<axis>/<step>.<launch>.json every flush_s seconds."""
  KEEP_STEPS = 8

  def __init__(self, root, run, write=None, is_lead=None, flush_s=30, launch=None, write_timeout=60):
    import os as os_lib  # pylint: disable=import-outside-toplevel
    import threading  # pylint: disable=import-outside-toplevel
    import time  # pylint: disable=import-outside-toplevel
    self.root, self.run = root.rstrip('/'), run
    self.launch = launch or f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os_lib.getpid()}-{os_lib.urandom(3).hex()}"
    self._write = write or self._gcs_write
    self._client = None
    self._init_lock = threading.Lock()   # the first event's setup runs once even if events race
    self._is_lead = is_lead
    self.flush_s, self.write_timeout = flush_s, write_timeout
    self.hung = None   # a write thread that outlived write_timeout (Codex c20261212-052535)
    self.active = None
    self.data, self.dirty, self.dropped, self.late = {}, set(), set(), 0
    self.lock = threading.Lock()
    self.flush_lock = threading.Lock()   # one flush at a time: an older snapshot never lands last
    self.stop = threading.Event()
    self.thread = None
    self.failures = 0
    self.listener_errors, self.listener_errors_reported, self.listener_error = 0, 0, ''

  @staticmethod
  def axis(event):
    return 'actor_step' if event.startswith('actor/') else 'rollout_step'

  @staticmethod
  def scalar(value):
    import numpy as np  # pylint: disable=import-outside-toplevel
    try:
      a = np.asarray(value)
      return float(a.reshape(())) if a.size == 1 and a.dtype.kind in 'biuf' else None
    except (TypeError, ValueError):
      return None

  @staticmethod
  def finite(v):
    import math  # pylint: disable=import-outside-toplevel
    return v if math.isfinite(v) else ('nan' if math.isnan(v) else ('inf' if v > 0 else '-inf'))

  def _gcs_write(self, path, text):
    """google-cloud-storage, pure Python with a per-request timeout; not etils/TensorFlow's GCS file system, whose native
    retries can hold the GIL and stall training (Codex c20261212-053534)."""
    from google.cloud import storage  # pylint: disable=import-outside-toplevel
    if not path.startswith('gs://'):
      raise ValueError(f'not a gs:// path: {path}')
    bucket, _, name = path[len('gs://'):].partition('/')
    if self._client is None:
      self._client = storage.Client()
    blob = self._client.bucket(bucket).blob(name)
    blob.upload_from_string(text, content_type='application/json', timeout=min(30, self.write_timeout))

  def _lead(self):
    if self._is_lead is not None:
      return self._is_lead()
    import jax  # pylint: disable=import-outside-toplevel
    return jax.process_index() == 0

  def listener(self, event, value, **kwargs):
    try:
      if kwargs.get('step') is None:
        return
      if self.active is None:   # first event with a step: the JAX backend is up by now
        with self._init_lock:   # one writer and one exit handler even if first events race (Codex c20261212-053534)
          if self.active is None:
            if not self._lead():
              self.active = False
            else:
              import atexit  # pylint: disable=import-outside-toplevel
              import threading  # pylint: disable=import-outside-toplevel
              thread = threading.Thread(target=self._loop, name='olmicro-metrics', daemon=True)
              thread.start()   # a failure leaves active None: the next event tries again (Codex c20261212-053325)
              self.thread, self.active = thread, True
              atexit.register(self.close)
      if not self.active:
        return
      v = self.scalar(value)
      if v is None:
        return
      event, step = str(event).lstrip('/'), int(kwargs['step'])
      key = (self.axis(event), step)
      with self.lock:
        if key in self.dropped:   # its object holds more than this event: leave it
          self.late += 1
          kept = [k for k in self.data if k[0] == key[0]]
          if kept:   # the newest step of the axis is rewritten, so late_skipped reaches the bucket
            self.dirty.add(max(kept))
          return
        self.data.setdefault(key, {}).setdefault(event, []).append(v)
        self.dirty.add(key)
    except Exception as e:  # pylint: disable=broad-except
      try:   # no print on the training thread (a blocked log write would stall it): the writer thread reports it
        self.listener_errors += 1
        self.listener_error = f'{type(e).__name__}: {e}'[:200]
      except Exception:  # pylint: disable=broad-except
        pass

  def _loop(self):
    while not self.stop.wait(self.flush_s):
      self.flush()

  def flush(self):
    """Writes every changed step whole; a failed write stays pending. Never raises."""
    with self.flush_lock:
      if self.listener_errors != self.listener_errors_reported:
        self.listener_errors_reported = self.listener_errors
        self._fail(f'listener errors so far {self.listener_errors}, last {self.listener_error}')
      try:
        self._flush()
      except Exception as e:  # pylint: disable=broad-except
        self._fail(f'flush {type(e).__name__}: {e}')

  def _flush(self):
    if self.hung is not None:
      t, hkey, box = self.hung
      if t.is_alive():   # storage still stuck: keep everything pending, start no more writes
        return
      self.hung = None
      if not box.get('ok'):   # the late write failed after all: that step is written again (Codex c20261212-052941)
        with self.lock:
          self.dirty.add(hkey)
    with self.lock:
      keys = sorted(self.dirty)
      self.dirty.clear()
      snap = {k: {name: list(vals) for name, vals in self.data[k].items()} for k in keys}
    done = 0
    try:
      for key in keys:
        err = self._write_step(key, snap[key])
        done += 1
        if err == 'timeout':   # this step is in flight (self.hung); the rest wait for it
          break
        if err is not None:
          with self.lock:
            self.dirty.add(key)   # its data is still held: retried on the next pass
    finally:
      with self.lock:   # whatever was not attempted (a timeout, or an error such as a failed thread start) stays pending
        self.dirty.update(keys[done:])
        hung_key = self.hung[1] if self.hung is not None else None
        for ax in {k[0] for k in self.data}:   # memory: once written, keep only the latest KEEP_STEPS steps per axis
          steps = sorted(k[1] for k in self.data if k[0] == ax)
          for old in steps[:-self.KEEP_STEPS]:
            if (ax, old) not in self.dirty and (ax, old) != hung_key:
              del self.data[(ax, old)]
              self.dropped.add((ax, old))

  def _write_step(self, key, snap):
    """Writes one step's object: None, 'timeout' (left in flight as self.hung), or the error text (reported)."""
    import json as json_lib  # pylint: disable=import-outside-toplevel
    import math  # pylint: disable=import-outside-toplevel
    import socket  # pylint: disable=import-outside-toplevel
    import threading  # pylint: disable=import-outside-toplevel
    import time  # pylint: disable=import-outside-toplevel
    metrics = {}
    for name, vals in snap.items():
      try:   # one bad metric never stops the step (Codex c20261212-054003, -054903)
        f = [self.finite(x) for x in vals]
        if len(vals) == 1:
          metrics[name] = f[0]
          continue
        ok = [x for x in vals if x == x and abs(x) != float('inf')]
        if not ok:
          mean = 'nan'
        else:
          try:
            mean = math.fsum(ok) / len(ok)
          except OverflowError:   # sums past the float range: a running mean stays in range
            mean = 0.0
            for i, x in enumerate(ok):
              mean += x / (i + 1) - mean / (i + 1)
          mean = self.finite(mean)
        metrics[name] = dict(n=len(vals), last=f[-1], mean=mean, min=min(ok) if ok else 'nan',
                             max=max(ok) if ok else 'nan', nonfinite=len(vals) - len(ok))
      except Exception as e:  # pylint: disable=broad-except
        metrics[name] = dict(error=f'{type(e).__name__}', n=len(vals))
    payload = dict(run=self.run, launch=self.launch, axis=key[0], step=key[1], metrics=metrics,
                   written_at=time.time(), host=socket.gethostname(), late_skipped=self.late)
    path = f'{self.root}/{key[0]}/{key[1]:07d}.{self.launch}.json'
    try:
      text = json_lib.dumps(payload, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as e:   # would fail on every pass: dropped, so later steps are not held up
      self._fail(f'step {key} not serializable, dropped: {type(e).__name__}: {e}')
      return None
    box = {}

    def run():
      try:
        self._write(path, text)
        box['ok'] = True
      except Exception as e:  # pylint: disable=broad-except
        box['err'] = f'{type(e).__name__}: {e}'
    t = threading.Thread(target=run, name='olmicro-metrics-write', daemon=True)
    t.start()
    t.join(self.write_timeout)
    if t.is_alive():
      self.hung = (t, key, box)
      self._fail(f'write {path}: still running after {self.write_timeout} s; later steps wait for it')
      return 'timeout'
    if box.get('ok'):
      return None
    self._fail(f'write {path}: {box.get("err", "no result")}')
    return box.get('err', 'no result')

  def _fail(self, msg):
    try:
      self.failures += 1
      if self.failures <= 5 or self.failures % 100 == 0:
        print(f'OLMICRO_METRICS ({self.failures}) {msg}'[:400], flush=True)
    except Exception:  # pylint: disable=broad-except
      pass

  def close(self, timeout=60):
    """Stops the thread and flushes what is pending (one retry), all within `timeout` seconds even if a write hangs: the
    final flush runs on its own daemon thread (Codex c20261212-052153). A SIGTERM'd process skips this (atexit): it
    loses what arrived since the last pass took its snapshot: up to flush_s plus that pass's writes plus the
    next pass's, each write bounded by write_timeout."""
    if not self.active:
      return
    import threading  # pylint: disable=import-outside-toplevel
    import time  # pylint: disable=import-outside-toplevel
    deadline = time.monotonic() + timeout
    self.stop.set()

    def final():   # until nothing is pending or the budget is spent (Codex c20261212-052941, -053325)
      while time.monotonic() < deadline:
        hung = self.hung
        if hung is not None:   # let an in-flight write finish if the budget allows
          hung[0].join(max(0.0, deadline - time.monotonic()))
        self.flush()
        with self.lock:
          if not self.dirty and self.hung is None:
            return
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))

    try:
      if self.thread is not None:
        self.thread.join(max(0.0, deadline - time.monotonic()))
      t = threading.Thread(target=final, name='olmicro-metrics-final', daemon=True)
      t.start()
      t.join(max(0.0, deadline - time.monotonic()))
      # past the deadline: no report (a blocked log write must not hold exit; Codex c20261212-053534)
    except Exception:  # pylint: disable=broad-except
      pass


def install_durable_metrics(values):
  """Registers a DurableMetrics listener for this run (see above); returns it, or None without OUTPUT and RUN_NAME."""
  import jax  # pylint: disable=import-outside-toplevel
  out, run = values.get('OUTPUT'), values.get('RUN_NAME')
  if not out or not run:
    print('OLMICRO_METRICS off: no OUTPUT or RUN_NAME in the values', flush=True)
    return None
  dm = DurableMetrics(f'{out.rstrip("/")}/{run}/metrics', run)
  jax.monitoring.register_scalar_listener(dm.listener)
  print(f'OLMICRO_METRICS per-step scalars -> {dm.root}/<axis>/<step>.<launch>.json (process 0)', flush=True)
  return dm


def main():
  import layouts  # pylint: disable=import-outside-toplevel
  values = json.loads(os.environ['OLMICRO_RL_VALUES'])
  acc = os.environ['OLMICRO_RL_LAYOUT']
  layout = layouts.LAYOUTS[acc]
  if layout['hosts'] > 1:   # before anything can initialize the JAX backend
    os.environ['MAXTEXT_VLLM_GLOBAL_MESH'] = '1'
    os.environ['NUM_PRECOMPILE_WORKERS'] = '1'
    import jax  # pylint: disable=import-outside-toplevel
    jax.distributed.initialize(initialization_timeout=600)
    print(f'OLMICRO_RL distributed process {jax.process_index()} of {jax.process_count()}', flush=True)
  run_dir = Path(os.environ['OLMICRO_RL_RUN_DIR'])
  run_dir.mkdir(parents=True, exist_ok=True)
  resolved = run_dir / 'recipe.resolved.yml'
  resolved.write_text(fill(Path(os.environ['OLMICRO_RL_RECIPE']).read_text(), values))
  os.environ.setdefault('NEW_MODEL_DESIGN', '1')
  os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
  install_durable_metrics(values)   # each step's scalars to the run's bucket (W&B on spot hosts can be lost)

  import transformers_plugin  # pylint: disable=import-outside-toplevel
  transformers_plugin.register_config()
  from tunix.rl.grpo import dapo_learner  # pylint: disable=import-outside-toplevel
  original_post_init = dapo_learner.DAPOConfig.__post_init__

  def drgrpo_post_init(self):
    self.advantage_estimator = 'drgrpo'
    original_post_init(self)
    if self.advantage_estimator != 'drgrpo':
      raise RuntimeError(f'advantage estimator reset to {self.advantage_estimator}')
    print(f'OLMICRO_RL advantage_estimator={self.advantage_estimator} beta={self.beta} '
          f'epsilon={self.epsilon}/{self.epsilon_high}', flush=True)
  dapo_learner.DAPOConfig.__post_init__ = drgrpo_post_init

  chunk = int(values.get('LOGPS_CHUNK', 1024))
  if chunk <= 0:   # tunix uses skip_lm_head only for a positive chunk; 0 would bring back the full logits tensor
    raise ValueError(f'LOGPS_CHUNK must be positive, got {chunk}')
  from tunix.rl import rl_cluster as rl_cluster_lib  # pylint: disable=import-outside-toplevel
  training_init = rl_cluster_lib.RLTrainingConfig.__init__

  @functools.wraps(training_init)
  def chunked_training_init(self, *args, **kwargs):
    kwargs.setdefault('compute_logps_chunk_size', chunk)
    training_init(self, *args, **kwargs)
    if self.compute_logps_chunk_size != chunk:
      raise RuntimeError(f'compute_logps_chunk_size={self.compute_logps_chunk_size}, expected {chunk}')
    print(f'OLMICRO_RL compute_logps_chunk_size={self.compute_logps_chunk_size}', flush=True)
  rl_cluster_lib.RLTrainingConfig.__init__ = chunked_training_init
  if layout['hosts'] > 1:
    import inspect  # pylint: disable=import-outside-toplevel
    from tunix.rl import trainer as rl_trainer  # pylint: disable=import-outside-toplevel
    from tunix.sft import sharding_utils  # pylint: disable=import-outside-toplevel
    if ('host_replicated' not in inspect.signature(sharding_utils.shard_input).parameters
        or getattr(rl_trainer.Trainer, 'host_replicated_inputs', False) is not True):
      raise RuntimeError('tunix tree without host-replicated RL batch placement; multi-host RL would mix hosts\' rows')
    print('OLMICRO_RL host_replicated_inputs=True', flush=True)
  from maxtext.integration.tunix import tunix_adapter  # pylint: disable=import-outside-toplevel
  if not hasattr(tunix_adapter.TunixMaxTextAdapter, 'compute_final_logits'):
    raise RuntimeError('MaxText tree without the chunked log-probability port (skip_lm_head / compute_final_logits)')

  from maxtext.trainers.post_train.rl import train_rl  # pylint: disable=import-outside-toplevel
  original_setup = train_rl.model_creation_utils.setup_configs_and_devices

  @functools.wraps(original_setup)
  def setup(*args, **kwargs):
    result = original_setup(*args, **kwargs)
    import jax  # pylint: disable=import-outside-toplevel
    topo = (jax.process_count(), jax.device_count())
    print(f'OLMICRO_RL topology processes={topo[0]} devices={topo[1]} local={jax.local_device_count()} '
          f'process_index={jax.process_index()}', flush=True)
    if topo != (layout['hosts'], layout['devices']):
      raise RuntimeError(f'JAX sees {topo[0]} processes and {topo[1]} devices; layout {acc} needs '
                         f'{layout["hosts"]} and {layout["devices"]}')
    trainer, sampler = result[0], result[1]
    config = trainer.model_dump()
    (run_dir / 'resolved-trainer.json').write_text(json.dumps(config, default=str, indent=1) + '\n')
    (run_dir / 'resolved-sampler.json').write_text(json.dumps(sampler.model_dump(), default=str, indent=1) + '\n')
    check(config, layout, values)
    print(f'OLMICRO_RL_CONFIG_OK layout={acc}', flush=True)
    return result
  train_rl.model_creation_utils.setup_configs_and_devices = setup

  from maxtext.integration.vllm import maxtext_vllm_rollout  # pylint: disable=import-outside-toplevel
  rollout_init = maxtext_vllm_rollout.MaxTextVllmRollout.__init__

  @functools.wraps(rollout_init)
  def rollout(self, rollout_actor, tokenizer, mesh, rollout_config, maxtext_config, cache_config_or_size=None):
    sampling = dict(rollout_config.rollout_vllm_sampling_kwargs or {}, stop_token_ids=[EOS_ID])
    engine = dict(rollout_config.rollout_vllm_kwargs or {}, dtype='bfloat16')
    if layout.get('block_size'):   # an explicit page size (layouts.py block_size): tpu-inference's default is 16 above 8K
      engine['block_size'] = int(layout['block_size'])
    rollout_config = dataclasses.replace(rollout_config, rollout_vllm_logprobs_mode='raw_logprobs',
                                         rollout_vllm_sampling_kwargs=sampling, rollout_vllm_kwargs=engine)
    print(f'OLMICRO_RL rollout stop_token_ids={sampling["stop_token_ids"]} engine_dtype={engine["dtype"]} '
          f'block_size={engine.get("block_size")}', flush=True)
    return rollout_init(self, rollout_actor, tokenizer, mesh, rollout_config, maxtext_config,
                        cache_config_or_size=cache_config_or_size)
  maxtext_vllm_rollout.MaxTextVllmRollout.__init__ = rollout

  # Compact GDN cache sizing (tpu-inference KVCacheManager._maybe_set_compact_mamba_num_blocks_override) sets
  # num_gpu_blocks_override from each host's measured free HBM; on several hosts slightly different readings give
  # different block counts and so different allocation programs, and a chip halts (E4B RL-Zero smoke 2026-12-04, as the
  # 26B GRPO before). On multi-host, every host sizes from the same reading: the most used and the smallest limit per
  # device over all hosts (one allgather, made by every host in that call at engine start).
  if layout['hosts'] > 1:
    from tpu_inference.runner import kv_cache_manager as tpu_kv  # pylint: disable=import-outside-toplevel
    compact = tpu_kv.KVCacheManager._maybe_set_compact_mamba_num_blocks_override  # pylint: disable=protected-access

    @functools.wraps(compact)
    def compact_same_on_all_hosts(self, *a, **k):
      import numpy as np  # pylint: disable=import-outside-toplevel
      from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel
      original_usage = tpu_kv.utils.hbm_usage_bytes
      failed = []

      def usage(devices):
        devices = list(devices)
        try:   # every host joins the allgather, with a status, even when its own reading fails
          local = original_usage(devices)
          mine = [1, -(-max(u for u, _ in local) // 1024), min(l for _, l in local) // 1024]   # KiB: fits int32
        except Exception as e:  # pylint: disable=broad-except
          local, mine = [], [0, 0, 0]
          failed.append(f'local reading: {e!r}')
        every = np.asarray(multihost_utils.process_allgather(np.array(mine, dtype=np.int32)))
        if every.ndim != 2 or (every[:, 0] != 1).any():
          failed.append(f'some host could not read HBM: {every.tolist()}')
          raise RuntimeError(failed[-1])
        used, limit = int(every[:, 1].max()) * 1024, int(every[:, 2].min()) * 1024
        print(f'OLMICRO_RL compact cache sizing from all {every.shape[0]} hosts: used {used} limit {limit} per device, '
              f'{len(devices)} devices', flush=True)
        # one reading per device the manager prices (the global mesh), not just this host's local chips
        return [(used, limit)] * len(devices)
      tpu_kv.utils.hbm_usage_bytes = usage
      try:
        out = compact(self, *a, **k)
      finally:
        tpu_kv.utils.hbm_usage_bytes = original_usage
      if failed:   # the manager swallows exceptions and falls back to per-host sizing: fail every host instead
        raise RuntimeError('compact cache sizing failed on some host: ' + '; '.join(failed))
      if getattr(self.runner.cache_config, 'num_gpu_blocks_override', None) is None:
        raise RuntimeError('compact cache sizing set no num_gpu_blocks_override (budget too small?); refusing per-host sizing')
      print(f'OLMICRO_RL compact cache sizing: num_gpu_blocks_override={self.runner.cache_config.num_gpu_blocks_override}',
            flush=True)
      return out
    tpu_kv.KVCacheManager._maybe_set_compact_mamba_num_blocks_override = compact_same_on_all_hosts  # pylint: disable=protected-access

  # Without offload, vLLM's KV/GDN cache (~7.5-8 GB of 31.24 per v6e chip at hbm 0.30) stays on the chips while the
  # trainer runs: tunix frees it only inside the weight sync (VllmSampler.update_params: delete_kv_cache, sync,
  # reinitialize_kv_cache). The first TP4 v6e-32 train step then failed to load its program (XLA E0101, all 8 workers,
  # 2026-12-05 11:59Z). Free the cache, as that sync does (reset_prefix_cache, then delete_kv_cache), before trainer-side
  # work (update_actor, actor/ref log-probs) and reallocate it from its stored config before vLLM generates again; a
  # weight sync reallocates it itself. Only when actor and rollout use the same chips (their meshes differ in shape:
  # MaxText FSDP/TP vs vLLM's attention mesh); there tunix's async rollout (rl_learner can_enable_async_rollout, which
  # compares the Mesh objects and so turns it on) is turned off, so the producer thread finishes a batch's rollouts before
  # the trainer starts on it, the order a colocated layout needs anyway. A vLLM call during trainer work, or the reverse,
  # raises instead of racing. Settings (batch, LR, lengths, sampling) unchanged. (Codex c20261205-041031)
  import threading  # pylint: disable=import-outside-toplevel
  from tunix.rl import rl_learner  # pylint: disable=import-outside-toplevel
  kv_lock = threading.Lock()
  kv = {'freed': False, 'vllm': 0, 'trainer': 0}

  def same_chips(meshes):
    ids = [{d.id for d in meshes[r].devices.flat} for r in (rl_cluster_lib.Role.ACTOR, rl_cluster_lib.Role.ROLLOUT)]
    return ids[0] == ids[1]

  learner_init = rl_learner.RLLearner.__init__

  @functools.wraps(learner_init)
  def colocated_learner_init(self, *a, **k):
    learner_init(self, *a, **k)
    if same_chips(self.rl_engine.cluster_config.role_to_mesh):
      self.can_enable_async_rollout = False
    print(f'OLMICRO_RL can_enable_async_rollout={self.can_enable_async_rollout}', flush=True)
  rl_learner.RLLearner.__init__ = colocated_learner_init

  def engine(rollout):
    sampler = rollout._sampler  # pylint: disable=protected-access
    if sampler.llm is not None:
      return sampler.llm
    if sampler._driver is not None:  # pylint: disable=protected-access
      return sampler._driver.llm_engine  # pylint: disable=protected-access
    raise RuntimeError('vLLM sampler has neither llm nor driver; cannot free its KV cache')

  def mem(tag):   # diagnostics only: per-chip HBM in use / largest free block (GiB) on this host; never raises
    try:
      import jax  # pylint: disable=import-outside-toplevel
      cells = []
      for d in jax.local_devices():
        try:
          st = d.memory_stats() or {}
          f = lambda key: 'na' if st.get(key, -1) < 0 else f'{st[key] / 2**30:.2f}'
          cells.append(f'{d.id}:{f("bytes_in_use")}/{f("largest_free_block_bytes")}/{f("bytes_limit")}')
        except Exception as e:  # pylint: disable=broad-except
          cells.append(f'{d.id}:err {type(e).__name__}')
      print(f'OLMICRO_RL mem {tag}: chip:in_use/largest_free/limit GiB ' + ' '.join(cells), flush=True)
    except Exception as e:  # pylint: disable=broad-except
      try:
        print(f'OLMICRO_RL mem {tag}: readout failed: {e!r}', flush=True)
      except Exception:  # pylint: disable=broad-except
        pass

  def trainer_side(name):
    original = getattr(rl_cluster_lib.RLCluster, name)

    @functools.wraps(original)
    def wrapped(self, *a, **k):
      if not same_chips(self.cluster_config.role_to_mesh):   # disjoint meshes: tunix may overlap them; leave it be
        return original(self, *a, **k)
      freed = False
      with kv_lock:
        if kv['vllm']:
          raise RuntimeError(f'{name} while vLLM is generating; refusing to free its KV cache')
        if not kv['freed']:
          import jax  # pylint: disable=import-outside-toplevel
          try:
            llm = engine(self.rollout)
            llm.reset_prefix_cache()
            llm.collective_rpc('delete_kv_cache')
            jax.effects_barrier()
          except Exception as e:
            try:
              print(f'OLMICRO_RL kv free failed before {name}: {e!r}'[:300], flush=True)
            except Exception:  # pylint: disable=broad-except
              pass
            raise
          kv['freed'] = freed = True
        kv['trainer'] += 1
      try:
        if freed:
          print(f'OLMICRO_RL kv cache freed before {name}', flush=True)
          mem(f'after kv free ({name})')
        return original(self, *a, **k)
      except Exception:
        mem(f'at failure in {name}')
        raise
      finally:
        with kv_lock:
          kv['trainer'] -= 1
    setattr(rl_cluster_lib.RLCluster, name, wrapped)
  for name in ('update_actor', 'get_actor_per_token_logps', 'get_ref_per_token_logps'):
    trainer_side(name)

  rollout_generate = maxtext_vllm_rollout.MaxTextVllmRollout.generate

  @functools.wraps(rollout_generate)
  def generate(self, *a, **k):   # every vLLM generation (RLCluster.generate, DAPO regeneration, eval) comes here
    restored = False
    with kv_lock:
      if kv['trainer']:   # counted only on a colocated layout
        raise RuntimeError('vLLM generate during trainer-side work (eval inside update_actor?); the KV cache is freed')
      if kv['freed']:
        engine(self).collective_rpc('reinitialize_kv_cache')
        kv['freed'], restored = False, True
      kv['vllm'] += 1
    try:
      if restored:
        print('OLMICRO_RL kv cache reallocated before generate', flush=True)
      return rollout_generate(self, *a, **k)
    finally:
      with kv_lock:
        kv['vllm'] -= 1
  maxtext_vllm_rollout.MaxTextVllmRollout.generate = generate

  rollout_update = maxtext_vllm_rollout.MaxTextVllmRollout.update_params

  @functools.wraps(rollout_update)
  def update_params(self, *a, **k):   # the sync deletes (a no-op once freed) and reallocates the cache
    with kv_lock:
      if kv['vllm']:
        raise RuntimeError('weight sync while vLLM is generating; it would delete a live KV cache')
      out = rollout_update(self, *a, **k)
      kv['freed'] = False
    return out
  maxtext_vllm_rollout.MaxTextVllmRollout.update_params = update_params

  # tpu-inference's reinitialize_kv_cache (KVCacheManager.initialize_kv_cache) builds a new InputBatch when the cache
  # groups' block sizes differ from the engine's (the hybrid GDN cache) but, unlike TPUModelRunner.initialize_kv_cache,
  # does not then set its has_mamba_layers or size its mamba slot pools to the allocated block count: after every
  # weight sync the pools would follow the default estimate, not the compact block count. Redo those two steps.
  from tpu_inference.runner import kv_cache_manager as tpu_kvm  # pylint: disable=import-outside-toplevel
  kvm_reinit = tpu_kvm.KVCacheManager.reinitialize_kv_cache

  @functools.wraps(kvm_reinit)
  def reinit_with_mamba_pools(self, *a, **k):
    before = self.runner.input_batch
    out = kvm_reinit(self, *a, **k)
    batch = self.runner.input_batch
    if batch is not before:
      batch.has_mamba_layers = self.runner.kv_cache_config.has_mamba_layers
      if self.actual_mamba_num_blocks is not None:
        batch.init_mamba_pools(self.actual_mamba_num_blocks)
      print(f'OLMICRO_RL reinit input batch: has_mamba_layers={batch.has_mamba_layers} '
            f'mamba_blocks={self.actual_mamba_num_blocks}', flush=True)
    return out
  tpu_kvm.KVCacheManager.reinitialize_kv_cache = reinit_with_mamba_pools
  if values.get('RUN_NAME') in GDN_PLACEMENT_RUNS:   # GDN states keep their layout across decode steps
    install_gdn_cache_placement()

  # vLLM is built from the base actor before the trainer restores an RL checkpoint, and train_rl resyncs the rollout
  # engine only inside its pre-training eval (num_test_batches > 0, 0 here): after a resume the first rollout would sample
  # from the base weights. Sync it from the (restored) actor right after the components are built (Codex 2026-12-04).
  original_create = train_rl.create_rl_components

  @functools.wraps(original_create)
  def create(trainer_config, sampler_config, sampler_devices, actor_model, *rest, **kwargs):
    out = original_create(trainer_config, sampler_config, sampler_devices, actor_model, *rest, **kwargs)
    trainer = out[0].actor_trainer   # with offload the cluster restores its own actor copy, not actor_model
    restored = int(getattr(trainer, 'train_steps', 0) or 0)
    if trainer_config.num_test_batches <= 0 and restored > 0:
      from flax import nnx  # pylint: disable=import-outside-toplevel
      out[0].rollout.update_params(nnx.state(trainer.model, nnx.Param))
      print(f'OLMICRO_RL rollout resynced from the restored actor (update {restored})', flush=True)
    return out
  train_rl.create_rl_components = create

  from absl import app  # pylint: disable=import-outside-toplevel
  argv = [sys.argv[0], str(resolved)] + layouts.command_args(acc)
  print('OLMICRO_RL_ARGV ' + ' '.join(argv), flush=True)
  app.run(train_rl.main, argv=argv)


if __name__ == '__main__':
  main()
