"""Gemma 4 26B-A4B DeepScaleR DAPO worker entry (one process per TPU host).

Ported from the fp32 GSM8K GRPO production entry (grpo-gsm8k-20260912,
gemma_production_entry_20260919.py), which ran 233 steps on v5p-64. The guard
modules are unchanged apart from their layout gate; this file checks the
resolved config against the DAPO recipe and the layout in layouts.py.
Library fixes formerly installed here (shard_input, runtime_patch) now live in
the MaxText/tunix forks.
"""
import functools
import hashlib
import json
import os
from pathlib import Path
import sys

STOP_TOKEN_IDS = (1, 105, 106)  # <eos>, <|turn>, <turn|>


def encode(value):
  if hasattr(value, 'tolist'):
    return value.tolist()
  return str(value)


def validate_config(config, training_devices, sampling_devices, region, layout):
  import layouts
  devices = layout['devices']
  expected = dict(
      model_name='gemma4-26b', batch_size=16, train_micro_batch_size=layout['micro'], rollout_micro_batch_size=8,
      max_prefill_predict_length=layouts.PROMPT_TOKENS, max_target_length=layouts.TOTAL_TOKENS,
      num_test_batches=0, ici_fsdp_parallelism=layout['fsdp'], ici_tensor_parallelism=layout['tp'],
      ici_expert_parallelism=1, rollout_data_parallelism=1, rollout_tensor_parallelism=2,
      rollout_expert_parallelism=layout['rollout_ep'], async_scheduling=False, use_pathways=False,
      use_weight_converter=False, enable_dp_attention=True, enable_expert_parallel=True, scan_layers=False,
      max_num_seqs=layout['max_num_seqs'], rl_offload_to_cpu=layout['offload'],
      vllm_num_gpu_blocks_override=layout['kv_blocks'], enable_wandb=True,
      decode_sampling_temperature=1.0, decode_sampling_top_k=0, decode_sampling_nucleus_p=1.0,
      learning_rate=1e-6, adam_b1=0.9, adam_b2=0.999, adam_weight_decay=0.1, gradient_clipping_threshold=1.0,
      # fp32 master weights, Adam moments and gradient accumulation; bf16 compute (2026-10-01 GSM8K finding:
      # bf16 weights rounded away ~1e-6 Adam steps).
      weight_dtype='float32', mu_dtype='float32', grad_dtype='float32', dtype='bfloat16')
  for name, value in expected.items():
    if config.get(name) != value:
      raise ValueError(f'Resolved config mismatch: {name}={config.get(name)!r}, expected {value!r}')
  rl_expected = dict(
      learner='dapo', num_generations=layouts.GENERATIONS, num_iterations=1, mini_batch_size=layouts.PROMPTS_PER_UPDATE,
      grpo_epsilon=0.2, epsilon_high=0.28, loss_agg_mode='token-mean', return_rollout_logprobs=True,
      lr_schedule='warmup_constant', dynamic_sampling=True, dynamic_sampling_max_rounds=10,
      dynamic_sampling_extra_prompts=layouts.EXTRA_PROMPTS,
      overlong_buffer_length=2048, overlong_buffer_penalty=1.0, measure_sampler_mismatch=True,
      use_agentic_rollout=False, compute_logps_chunk_size=layout['logps_chunk'])
  for name, value in rl_expected.items():
    if config['rl'].get(name) != value:
      raise ValueError(f'Resolved rl config mismatch: {name}={config["rl"].get(name)!r}, expected {value!r}')
  if training_devices != devices or sampling_devices != devices:
    raise ValueError(f'Exactly {devices} colocated TPU devices required')
  if layouts.PROMPTS_PER_UPDATE % layout['micro'] or (layout['micro'] * layouts.GENERATIONS) % layout['fsdp']:
    raise ValueError('Micro-batch does not divide over the training mesh')
  if config.get('global_num_kv_heads', 2) % config['ici_tensor_parallelism']:
    raise ValueError('Global KV heads must divide tensor parallelism')
  if layout['fsdp'] * layout['tp'] != devices:
    raise ValueError('Training mesh does not cover all devices')
  if layout['max_num_seqs'] < (layouts.PROMPTS_PER_UPDATE + layouts.EXTRA_PROMPTS) * layouts.GENERATIONS:
    raise ValueError('max_num_seqs below one dynamic-sampling round')
  if not layouts.kv_capacity_ok(layout, config['vllm_num_gpu_blocks_override']):
    raise ValueError('Insufficient fixed KV capacity')
  buckets = {'us-central1': 'rebecca_central1', 'us-east5': 'rebecca_east5', 'europe-west4': 'rebecca_europe_west4'}
  if region not in buckets:
    raise ValueError('Unauthorized region')
  prefix = 'gs://' + buckets[region] + '/'
  for key in ('load_parameters_path', 'base_output_directory'):
    if not config[key].startswith(prefix):
      raise ValueError(f'{key} must stay in {region}')
  for prefix in ('sa_', 'local_sa_'):
    for suffix in ('block_q', 'block_kv', 'block_kv_compute', 'block_q_dkv', 'block_kv_dkv', 'block_kv_dkv_compute',
                   'block_q_dq', 'block_kv_dq'):
      if config.get(prefix + suffix) != 256 or layouts.TOTAL_TOKENS % 256:
        raise ValueError('Attention tiles must be 256 and divide the context: ' + prefix + suffix)
    if config.get(prefix + 'use_fused_bwd_kernel') is not False:
      raise ValueError('Unvalidated fused attention backward kernel: ' + prefix)
  if config.get('use_tokamax_splash') is not False:
    raise ValueError('Unvalidated attention kernel family')
  # Every model, attention, kernel, precision and sharding setting must equal the fp32 GSM8K production
  # run's (attempt 88bff6ed crashed after an hour because the recipe omitted 6 sliding-window keys).
  reference = json.loads((Path(__file__).parent / 'validated-gsm8k-settings.json').read_text())
  differing = {k: (config.get(k), v) for k, v in reference['settings'].items()
               if json.dumps(config.get(k), default=str) != json.dumps(v, default=str)}
  if differing:
    raise ValueError(f'Settings differ from the validated GSM8K run: {differing}')


def main():
  import layouts
  layout = layouts.current()
  devices = layout['devices']
  if os.environ.get('GEMMA_GRPO_HOST_OPTIMIZER', '0') != '0' or os.environ.get('GEMMA_GRPO_MEMORY_FIXES') != '1':
    raise RuntimeError('Unsupported runtime flags')
  total_steps = int(os.environ['TOTAL_OPTIMIZER_STEPS'])
  import gemma_production_kernel_contract as gemma_kernel_contract
  gemma_kernel_contract.validate_environment()
  import jax
  jax.distributed.initialize(initialization_timeout=300)
  assert jax.process_count() == layout['hosts'] and jax.device_count() == devices and jax.local_device_count() == 4
  import gemma_bounded_init
  gemma_bounded_init.install()
  from absl import app
  from maxtext.trainers.post_train.rl import train_rl
  from tunix.rl import rl_cluster, rl_learner
  import gemma_direct_sync_guard

  # Rollout cache outside the per-bundle source tree, so a restaged bundle can replay rollouts
  # (the cache key covers configs, prompts, policy step and kernel sources, not the bundle path).
  root = Path(os.environ.get('GRPO_CACHE_ROOT', Path(__file__).resolve().parent))
  audit = Path(os.environ['GRPO_AUDIT_DIR'])
  audit.mkdir(parents=True, exist_ok=True)
  import gemma_rollout_audit
  uploader = (gemma_rollout_audit.install_uploader(gemma_rollout_audit.output_directory(sys.argv),
              os.environ['GRPO_RUN_ID'], os.environ['TPU_ZONE'], total_steps)
              if os.environ['GRPO_WORKER'] == '0' else None)
  gemma_kernel_contract.install(audit)
  placement = {}
  original_setup = train_rl.model_creation_utils.setup_configs_and_devices

  @functools.wraps(original_setup)
  def setup(*args, **kwargs):
    result = original_setup(*args, **kwargs)
    trainer, sampler, training, sampling = result
    if set(training) != set(sampling) or len(set(training)) != devices:
      raise ValueError('Actor and rollout must use the same unique physical devices')
    placement['devices'] = set(training)
    config = trainer.model_dump()
    (audit / 'resolved-trainer.json').write_text(json.dumps(config, default=encode, indent=2) + '\n')
    (audit / 'resolved-sampler.json').write_text(json.dumps(sampler.model_dump(), default=encode, indent=2) + '\n')
    validate_config(config, len(training), len(sampling), os.environ['TPU_ZONE'].rsplit('-', 1)[0], layout)
    print('DAPO_RESOLVED_CONFIG_PASSED layout=' + layout['accelerator'], flush=True)
    return result
  train_rl.model_creation_utils.setup_configs_and_devices = setup
  gemma_direct_sync_guard.install()
  import gemma_production_safe_transfer as gemma_safe_transfer
  gemma_safe_transfer.install()

  import dataclasses
  from maxtext.integration.vllm import maxtext_vllm_rollout
  rollout_cls = maxtext_vllm_rollout.MaxTextVllmRollout
  rollout_init = rollout_cls.__init__

  @functools.wraps(rollout_init)
  def raw_backend(self, rollout_actor, tokenizer, mesh, rollout_config, maxtext_config, cache_config_or_size=None):
    # Gemma's only EOS is <eos>; the turn markers are special tokens, so string stops never match.
    # Stop on token IDs so a rollout is exactly one model turn.
    sampling = dict(rollout_config.rollout_vllm_sampling_kwargs or {}, stop_token_ids=list(STOP_TOKEN_IDS))
    # train_rl copies weight_dtype into the vLLM engine kwargs; with fp32 master weights that would make the
    # engine and KV cache fp32. The rollout always runs bf16.
    engine = dict(rollout_config.rollout_vllm_kwargs or {}, dtype='bfloat16')
    rollout_config = dataclasses.replace(rollout_config, rollout_vllm_logprobs_mode='raw_logprobs',
                                         rollout_vllm_sampling_kwargs=sampling, rollout_vllm_kwargs=engine)
    return rollout_init(self, rollout_actor, tokenizer, mesh, rollout_config, maxtext_config,
                        cache_config_or_size=cache_config_or_size)
  rollout_cls.__init__ = raw_backend

  import gemma_rollout_ownership
  gemma_rollout_ownership.install(rl_cluster.RLEngine, audit)

  generate = rl_cluster.RLEngine.generate

  @functools.wraps(generate)
  def generation(self, prompts, *args, **kwargs):
    if not getattr(self, '_production_provenance_written', False):
      from maxtext.integration.vllm.maxtext_vllm_rollout import MaxTextVllmRollout, MaxTextVllmSampler
      if not isinstance(self.rollout, MaxTextVllmRollout) or not isinstance(self.rollout._sampler, MaxTextVllmSampler):
        raise ValueError('Requires the actual MaxText vLLM rollout and sampler')
      runner = self.rollout._sampler._model_runner
      if set(runner.mesh.devices.flat) != placement['devices']:
        raise ValueError('vLLM physical device membership differs from actor placement')
      effective = dict(runner.model.maxtext_config.get_keys())
      for key, value in {'model_name': 'gemma4-26b', 'enable_dp_attention': True,
                         'prefuse_moe_weights': True, 'fuse_expert_scales': False}.items():
        if effective.get(key) != value:
          raise ValueError('Unvalidated inference kernel config: ' + key)
      if runner.mesh.shape.get('expert', 1) * runner.mesh.shape.get('model', 1) * runner.mesh.shape.get('attn_dp_expert', 1) <= 1:
        raise ValueError('Expected the expert-parallel inference kernel')
      hf_config = runner.model.cfg.hf_text_config.to_dict()
      backend = gemma_kernel_contract.validate_backend(
          len(runner.kv_cache_config.kv_cache_groups), runner.kv_cache_dtype,
          runner.model_config.logprobs_mode, engine_dtype=runner.model_config.dtype)
      contract = gemma_kernel_contract.validate_effective(
          json.loads((audit / 'resolved-trainer.json').read_text()),
          json.loads(json.dumps(effective, default=encode)), hf_config, dict(runner.mesh.shape))
      contract.update(backend)
      (audit / 'resolved-kernel-contract.json').write_text(json.dumps(contract, indent=2) + '\n')
      (audit / 'resolved-vllm-adapter.json').write_text(json.dumps(
          {'config': effective, 'mesh': dict(runner.mesh.shape),
           'device_order': [{'id': d.id, 'process_index': d.process_index} for d in runner.mesh.devices.flat],
           'axis_order': list(runner.mesh.axis_names), 'moe_layout': 'global gate/up halves; global MLP padding'},
          default=encode, indent=2) + '\n')
      prefixes = ('jax._src.dispatch', 'tunix.generate', 'tunix.rl', 'maxtext.integration.vllm', 'maxtext.layers',
                  'tpu_inference', 'gemma_', 'memory_kind_transfer', 'deepscaler_')
      sources = {}
      for name, module in sorted(sys.modules.copy().items()):
        path = getattr(module, '__file__', None)
        if name.startswith(prefixes) and path and Path(path).is_file():
          sources[name] = {'path': path, 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}
      proof = {'schema_version': 1, 'sources': sources,
               'trainer_sha256': hashlib.sha256((audit / 'resolved-trainer.json').read_bytes()).hexdigest(),
               'sampler_sha256': hashlib.sha256((audit / 'resolved-sampler.json').read_bytes()).hexdigest(),
               'prompt_sha256': hashlib.sha256(json.dumps(prompts, default=encode).encode()).hexdigest(),
               'layout': layout['accelerator'],
               'diagnostic': 'raw sampled-token logps at T=1; 1024+8192 padded scoring shape; rollouts stop at end of turn'}
      proof['kernel_artifacts'] = {name: hashlib.sha256((audit / name).read_bytes()).hexdigest()
                                   for name in ('kernel-contract.json', 'resolved-kernel-contract.json',
                                                'resolved-vllm-adapter.json', 'effective-fused-kernel.py',
                                                'effective-moe-binding.py')}
      proof['manifest_hash'] = hashlib.sha256(json.dumps(proof, sort_keys=True).encode()).hexdigest()
      (audit / 'runtime-provenance.json').write_text(json.dumps(proof, indent=2) + '\n')
      import wandb
      if wandb.run is not None:
        attempt_key = os.environ.get('GRPO_RUN_ID', 'unknown')
        resolved = json.loads((audit / 'resolved-trainer.json').read_text())
        metadata = {
            'runtime_provenance_hash': proof['manifest_hash'],
            'runtime_provenance_by_attempt': dict(wandb.run.config.get('runtime_provenance_by_attempt', {}),
                                                  **{attempt_key: proof['manifest_hash']}),
            'recipe_sha256': os.environ.get('RECIPE_SHA256'),
            'stop_token_ids': list(STOP_TOKEN_IDS), 'total_optimizer_steps': total_steps,
            'resolved_trainer': {k: v for k, v in resolved.items() if not isinstance(v, (dict, list)) or k == 'rl'},
        }
        wandb.run.config.update(metadata, allow_val_change=True)
    self._production_provenance_written = True
    print('GRPO_PRODUCTION_GENERATING expanded_prompts=' + str(len(prompts)), flush=True)
    import gemma_intermediate_cache
    output = gemma_intermediate_cache.run(self, generate, prompts, args, kwargs, audit, root)
    if os.environ['GRPO_WORKER'] == '0':
      with (audit / 'completions.jsonl').open('a') as handle:
        for prompt, text, tokens in zip(prompts, output.text, output.tokens, strict=True):
          handle.write(json.dumps(dict(prompt=prompt, completion=text, tokens=tokens), default=encode) + '\n')
    print('GRPO_PRODUCTION_GENERATION_COMPLETE completions=' + str(len(output.text)), flush=True)
    return output
  rl_cluster.RLEngine.generate = generation

  rewards = rl_learner.RLLearner._compute_rewards

  @functools.wraps(rewards)
  def reward(self, prompts, completions, mode, step=None, **kwargs):
    values = rewards(self, prompts, completions, mode, step=step, **kwargs)
    if os.environ['GRPO_WORKER'] == '0':
      import deepscaler_grading
      answers = kwargs.get('answer', [None] * len(completions))
      grades = list(deepscaler_grading.LAST_GRADES) or [None] * len(completions)
      with (audit / 'rewards.jsonl').open('a') as handle:
        for prompt, text, answer, value, grade in zip(prompts, completions, answers, values, grades, strict=True):
          handle.write(json.dumps(dict(prompt=prompt, completion=text, answer=answer, reward=value, grade=grade),
                                  default=encode) + '\n')
      if uploader:
        uploader.add(gemma_rollout_audit.rows_for(prompts, completions, answers, values, step))
    print('GRPO_PRODUCTION_REWARDS_COMPLETE count=' + str(len(values)), flush=True)
    return values
  rl_learner.RLLearner._compute_rewards = reward
  import gemma_split_train_step
  gemma_split_train_step.install()
  import gemma_serial_residency
  gemma_serial_residency.install(rl_cluster, rl_learner, audit)
  update = rl_cluster.RLEngine.update_actor

  @functools.wraps(update)
  def measured(self, *args, **kwargs):
    self._serial_prepared.wait()
    import gemma_intermediate_cache
    gemma_intermediate_cache.snapshot_batches(self, args[0] if args else kwargs['train_ds'], root)
    result = update(self, *args, **kwargs)
    import time
    with jax.transfer_guard('allow'):
      step = int(self.actor_trainer.optimizer.step[...])
    record = dict(phase='TRAINING', optimizer_step=step, rollout_step=int(self.global_steps),
                  microbatch=self.actor_trainer.iter_steps, total_optimizer_steps=total_steps,
                  observed_at=time.time())
    p = audit / 'production-progress.json'
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(record))
    t.replace(p)
    print('GRPO_PRODUCTION_PROGRESS ' + json.dumps(record), flush=True)
    if uploader:
      uploader.after_update(step)
    return result
  rl_cluster.RLEngine.update_actor = measured
  app.run(train_rl.main)


if __name__ == '__main__':
  main()
