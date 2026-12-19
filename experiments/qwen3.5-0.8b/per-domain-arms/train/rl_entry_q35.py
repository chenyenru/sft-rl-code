#!/usr/bin/env python3
"""Qwen3.5-0.8B RL worker entry (one TPU host; TRACK-T.md, "RL"): the OLMicro-2.7B label-budget RL entry
(experiments/olmicro/label-budget/rl/entry.py, staged beside this file as lb_entry.py, unchanged) with:
  - layouts: this folder's layouts_q35.py, installed as the module `layouts` the entry imports;
  - EOS_ID 248046 (<|im_end|>, the post-trained model's end of turn): vLLM stops on it;
  - check(): the resolved config against this recipe (recipe_rl.yml): model qwen3.5-0.8b, the run's prompt cap,
    max target, learning rate and passes, and the same RL settings as the OLMicro check;
  - the run joins the entry's SPEEDUP_RUNS (no sampler-mismatch pass, padding-column trim), GDN_PLACEMENT_RUNS (GDN
    states keep their layout across decode steps) and OVERLONG_FILTER_RUNS (truncated completions get no loss), the
    settings every OLMicro RL run since 2026-12-13 used;
  - measurements for the smoke and the logs: each vLLM generate and each actor update prints its wall time
    (Q35_RL time ...), and after train_rl returns every chip's peak HBM (Q35_RL peak_hbm ...).
Everything else (drgrpo estimator, bf16 engine, raw logprobs, chunked log-probabilities, KV-cache free/realloc around
trainer work, resume resync, durable per-step metrics in the bucket, checkpoint pins) is the entry's own.
Env: as lb_entry.py (OLMICRO_RL_RECIPE, OLMICRO_RL_VALUES, OLMICRO_RL_LAYOUT, OLMICRO_RL_RUN_DIR, OLMICRO_PROMPTS_DIR),
plus Q35_MODE and Q35_DATA_DIR for process_data_q35.py / reward_q35.py. OLMICRO_RL_VALUES holds LR, PREFILL, PASSES
and CKPT_EVERY besides the entry's keys.
"""
import functools
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import layouts_q35  # noqa: E402
sys.modules['layouts'] = layouts_q35

_spec = importlib.util.spec_from_file_location('lb_entry', HERE / 'lb_entry.py')
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)
E.EOS_ID = 248046


def check(config, layout, values):
  expected = dict(model_name='qwen3.5-0.8b', scan_layers=False, packing=False, pure_nnx_decoder=True, batch_size=32,
                  num_batches=int(values['NUM_BATCHES']), num_epoch=1,
                  max_prefill_predict_length=int(values['PREFILL']), max_target_length=int(values['MAX_TARGET']),
                  rollout_micro_batch_size=32, adam_weight_decay=0.0, weight_dtype='float32', mu_dtype='float32',
                  grad_dtype='float32', dtype='bfloat16', decode_sampling_temperature=1.0, decode_sampling_nucleus_p=1.0,
                  use_weight_converter=False, ici_fsdp_parallelism=layout['fsdp'], ici_tensor_parallelism=layout['tp'],
                  rl_offload_to_cpu=layout['offload'], enable_dp_attention=layout.get('dp_attention', False),
                  skip_jax_distributed_system=layout['hosts'] == 1)
  bad = {k: (config.get(k), v) for k, v in expected.items() if config.get(k) != v}
  if abs(float(config.get('learning_rate', -1)) - float(values['LR'])) > 1e-12:
    bad['learning_rate'] = (config.get('learning_rate'), float(values['LR']))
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


E.check = check


def peak_hbm():
  """Every local chip's peak HBM in use since the process started (GiB), and the limit; never raises."""
  try:
    import jax  # pylint: disable=import-outside-toplevel
    stats = [d.memory_stats() or {} for d in jax.local_devices()]
    peaks = [s.get('peak_bytes_in_use', 0) / 2**30 for s in stats]
    limit = min(s.get('bytes_limit', 0) for s in stats) / 2**30
    print(f'Q35_RL peak_hbm max={max(peaks):.2f}GiB limit={limit:.2f}GiB per_chip=' + ','.join(f'{x:.2f}' for x in peaks),
          flush=True)
  except Exception as e:  # pylint: disable=broad-except
    print(f'Q35_RL peak_hbm unavailable: {e!r}'[:200], flush=True)


def install_timing():
  """Wall time of every vLLM generate and every actor update. Installed before lb_entry.main(), whose own wrappers then
  wrap these (they call the class attribute they find)."""
  from tunix.rl import rl_cluster as rl_cluster_lib  # pylint: disable=import-outside-toplevel
  from maxtext.integration.vllm import maxtext_vllm_rollout  # pylint: disable=import-outside-toplevel

  def timed(cls, name, label):
    original = getattr(cls, name)

    @functools.wraps(original)
    def wrapped(self, *a, **k):
      t0 = time.time()
      out = original(self, *a, **k)
      print(f'Q35_RL time {label} {time.time() - t0:.1f}s', flush=True)
      return out
    setattr(cls, name, wrapped)
  timed(rl_cluster_lib.RLCluster, 'update_actor', 'update_actor')
  timed(maxtext_vllm_rollout.MaxTextVllmRollout, 'generate', 'generate')
  from maxtext.trainers.post_train.rl import train_rl  # pylint: disable=import-outside-toplevel
  original_main = train_rl.main

  @functools.wraps(original_main)
  def main(*a, **k):
    t0 = time.time()
    try:
      return original_main(*a, **k)
    finally:
      print(f'Q35_RL train_rl_wall {time.time() - t0:.1f}s', flush=True)
      peak_hbm()
  train_rl.main = main


def main():
  values = json.loads(os.environ['OLMICRO_RL_VALUES'])
  run = values['RUN_NAME']
  for name in ('SPEEDUP_RUNS', 'GDN_PLACEMENT_RUNS', 'OVERLONG_FILTER_RUNS'):
    setattr(E, name, tuple(getattr(E, name)) + (run,))
  # the entry's speed-up layout overrides are keyed by accelerator name and sized for OLMicro's multi-host layouts
  # (v6e-32: max_num_seqs 96 for 8 workers); this run's layouts_q35.py values stand (Codex c20261218-195602)
  E.SPEEDUP_MAX_NUM_SEQS = {}
  E.SPEEDUP_HBM = {}
  for k in ('Q35_MODE', 'Q35_DATA_DIR'):
    if not os.environ.get(k):
      raise SystemExit(f'{k} is not set')
  layout = layouts_q35.LAYOUTS[os.environ['OLMICRO_RL_LAYOUT']]
  if layout['hosts'] > 1:
    raise SystemExit('rl_entry_q35.py: single-host layouts only (timing wrappers import JAX before the entry would '
                     'initialize the distributed system)')
  # the entry sets these before its imports; the timing wrappers import tunix / vLLM first, so set them here too
  os.environ.setdefault('NEW_MODEL_DESIGN', '1')
  os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
  install_timing()
  print(f"Q35_RL run={run} mode={os.environ['Q35_MODE']} prefill={values['PREFILL']} max_target={values['MAX_TARGET']} "
        f"num_batches={values['NUM_BATCHES']} passes={values['PASSES']} lr={values['LR']}", flush=True)
  E.main()


if __name__ == '__main__':
  main()
