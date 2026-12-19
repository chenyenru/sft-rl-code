"""The OLMicro-1.4B RL-Zero recipe as verl 0.10 Hydra overrides (DESIGN.md "Recipe").

overrides() is the recipe. tiny_overrides() is stage 0's 2-step check on one GPU: the recipe at small sizes, run to
exercise verl's real path (dataset, chat template, vLLM rollout with the weight sync from FSDP, the reward manager in
the reward loop). It isn't training. Stage 1 adds the 8-GPU layout and checkpointing.

Differences from the TPU recipe (rlzero-1.4b/recipe.yml) that remain:
- The TPU's 4-round cap on dynamic-sampling refills has no verl 0.10 equivalent: the built-in V1 replay buffer ignores
  algorithm.filter_groups.max_num_gen_batches, so it isn't set.
"""
MAX_PROMPT = 1024
MAX_RESPONSE = 16384     # user 2026-12-11: "Yes, at 16K" (the TPU 1.4B run's cap)


def overrides(model_dir, tokenizer_dir, bundle_dir, train_file, n_gpus=8):
  bundle_dir = str(bundle_dir).rstrip('/')
  return [
      # advantages and loss: Dr.GRPO (no std normalization), token-mean, asymmetric clipping, no KL anywhere
      'algorithm.adv_estimator=grpo',
      'algorithm.norm_adv_by_std_in_grpo=false',
      'algorithm.use_kl_in_reward=false',
      'actor_rollout_ref.actor.use_kl_loss=false',
      'actor_rollout_ref.actor.entropy_coeff=0',
      'actor_rollout_ref.actor.loss_agg_mode=token-mean',
      'actor_rollout_ref.actor.clip_ratio_low=0.2',
      'actor_rollout_ref.actor.clip_ratio_high=0.272',
      # no dual clip: tunix applies one only when epsilon_c is set, and the TPU recipe doesn't set it (verl's default
      # is 3.0; a huge bound makes verl's min() a no-op)
      'actor_rollout_ref.actor.clip_ratio_c=1.0e9',
      'actor_rollout_ref.actor.ppo_epochs=1',
      # old policy = the sampler's log-probs, as tunix with use_rollout_logps (its default) and
      # return_rollout_logprobs=True: verl's bypass mode, PPO-clip loss, no importance weights or rejection
      'algorithm.rollout_correction.bypass_mode=true',
      'algorithm.rollout_correction.loss_type=ppo_clip',
      'algorithm.rollout_correction.rollout_is=null',
      'algorithm.rollout_correction.rollout_rs=null',
      # DAPO dynamic sampling: drop groups whose 8 rewards are all equal and generate more
      'algorithm.filter_groups.enable=true',
      'algorithm.filter_groups.metric=reward',
      # batch: 32 prompts x 8 samples, one optimizer update per step
      'data.train_batch_size=32',
      'actor_rollout_ref.rollout.n=8',
      'actor_rollout_ref.actor.ppo_mini_batch_size=32',
      # optimizer, as the TPU recipe: AdamW b1 0.9, b2 0.999, weight decay 0.0 (verl's default is 0.01), gradient
      # clipping 1.0, constant LR 1e-6, no warmup. fp32 master weights are verl FSDP's default. verl 0.10 has two
      # clipping keys (actor.grad_clip, optim.clip_grad); both are set.
      'actor_rollout_ref.actor.optim.lr=1e-6',
      'actor_rollout_ref.actor.optim.lr_warmup_steps=0',
      'actor_rollout_ref.actor.optim.lr_scheduler_type=constant',
      'actor_rollout_ref.actor.optim.weight_decay=0.0',
      'actor_rollout_ref.actor.optim.betas=[0.9,0.999]',
      'actor_rollout_ref.actor.optim.clip_grad=1.0',
      'actor_rollout_ref.actor.grad_clip=1.0',
      # data and lengths
      f'data.train_files={train_file}',
      f'data.val_files={train_file}',
      f'data.max_prompt_length={MAX_PROMPT}',
      f'data.max_response_length={MAX_RESPONSE}',
      'data.truncation=error',
      'data.filter_overlong_prompts=true',
      # sampling: T 1.0, top-p 1.0; GDN recurrent state in fp32 in vLLM (AI2's setting)
      'actor_rollout_ref.rollout.name=vllm',
      'actor_rollout_ref.rollout.temperature=1.0',
      'actor_rollout_ref.rollout.top_p=1.0',
      'actor_rollout_ref.rollout.tensor_model_parallel_size=1',
      '+actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_ssm_cache_dtype=float32',
      # model: the local snapshot and its shipped modeling code (trust_remote_code); the tokenizer from setup_env.sh's
      # copy whose chat template is data/prompts/chat_template.jinja; no padding-removal or fused-kernel patches
      f'actor_rollout_ref.model.path={model_dir}',
      f'actor_rollout_ref.model.tokenizer_path={tokenizer_dir}',
      'actor_rollout_ref.model.trust_remote_code=true',
      'actor_rollout_ref.model.use_remove_padding=false',
      'actor_rollout_ref.model.use_fused_kernels=false',
      'actor_rollout_ref.model.enable_gradient_checkpointing=true',
      # PyTorch SDPA attention, as stage 0's HF check (verl otherwise asks for flash_attention_2, not installed)
      '+actor_rollout_ref.model.override_config.attn_implementation=sdpa',
      # dynamic batches must fit the longest legal sequence, 1,024 + 16,384 (the rollout's log-prob budget follows)
      f'actor_rollout_ref.actor.ppo_max_token_len_per_gpu={MAX_PROMPT + MAX_RESPONSE}',
      # reward: reward_verl.py's manager (special tokens kept, grading in a process pool, prompt check)
      'reward.reward_manager.source=importlib',
      'reward.reward_manager.name=OlmicroSharedRewardManager',
      f'reward.reward_manager.module.path={bundle_dir}/reward_verl.py',
      # one node
      'trainer.nnodes=1',
      f'trainer.n_gpus_per_node={n_gpus}',
  ]


TINY_PROMPTS, TINY_SAMPLES, TINY_STEPS = 8, 4, 2
TINY_LR = 1e-4


def tiny_overrides(model_dir, tokenizer_dir, bundle_dir, train_file, out_dir, n_cpus):
  """Stage 0's check run: 2 steps, 8 prompts x 4 samples, 1,024-token responses, one GPU.

  - Group filtering is off: a tiny batch of all-zero groups would refill forever.
  - Bypass mode is off, so verl recomputes the actor's log-probs and logs rollout_corr/kl between them and vLLM's.
  - LR 1e-4 (100x the recipe's): step 1's update moves the policy far enough that if the weight sync to vLLM failed,
    step 2's rollout-vs-actor mismatch would be large instead of within the gate.
  """
  return overrides(model_dir, tokenizer_dir, bundle_dir, train_file, n_gpus=1) + [
      'algorithm.filter_groups.enable=false',
      'algorithm.rollout_correction.bypass_mode=false',
      f'data.train_batch_size={TINY_PROMPTS}',
      'data.max_response_length=1024',
      f'actor_rollout_ref.rollout.n={TINY_SAMPLES}',
      f'actor_rollout_ref.actor.ppo_mini_batch_size={TINY_PROMPTS}',
      f'actor_rollout_ref.actor.optim.lr={TINY_LR}',
      'actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192',
      'actor_rollout_ref.rollout.max_model_len=2048',
      'actor_rollout_ref.rollout.gpu_memory_utilization=0.3',
      'actor_rollout_ref.rollout.agent.num_workers=2',
      'reward.num_workers=2',
      f'trainer.total_training_steps={TINY_STEPS}',
      'trainer.val_before_train=false',
      'trainer.test_freq=-1',
      'trainer.save_freq=-1',
      "trainer.logger=['console','file']",
      'trainer.project_name=olmicro-rlzero-gpu-stage0',
      'trainer.experiment_name=tiny',
      f'trainer.default_local_dir={out_dir}/tiny-ckpt',
      f'ray_kwargs.ray_init.num_cpus={n_cpus}',
  ]
