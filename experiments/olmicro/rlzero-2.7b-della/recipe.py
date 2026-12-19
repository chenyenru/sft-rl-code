"""The OLMicro-2.7B B=20K RL-Zero recipe as verl 0.10 Hydra overrides (DESIGN.md "Model, data and recipe").

Copied from ../rlzero-1.4b-gpu/recipe.py (not imported, so the 1.4B stage-0 files stay as approved), with 4 GPUs, raw
sampler log-probs, the vLLM context pinned to 1,024 + 16,384, no validation pass and a 400-step stop.

overrides() is the recipe. tiny_overrides() is stage 0's 2-step check on one GPU: the recipe at small sizes, run to
exercise verl's real path (dataset, chat template, vLLM rollout with the weight sync from FSDP, the reward manager in
the reward loop). It isn't training. Stage 1 adds checkpointing, the run folder and the W&B logger.

Differences from the TPU recipe (label-budget/rl/recipe.yml) that remain (DESIGN.md "Where the GPU port can't match"):
- verl 0.10's V1 replay buffer has no round cap (it ignores algorithm.filter_groups.max_num_gen_batches, so it isn't
  set), refills from the main iterator and never pads; tunix runs at most 4 rounds and pads with constant groups.
- Data order: verl shuffles all rows of the train file; the TPU reads a fixed 400 x 32-row slice.
"""
MAX_PROMPT = 1024
MAX_RESPONSE = 16384     # user 2026-12-11: "Yes, approve stage 0 at 16K" (both TPU 2.7B B=20K runs' cap)
TOTAL_STEPS = 400


def overrides(model_dir, tokenizer_dir, bundle_dir, train_file, n_gpus=4):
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
      # return_rollout_logprobs=True: verl's bypass mode, PPO-clip loss, no importance weights or rejection. The TPU
      # asks vLLM for raw log-probs (entry.py rollout_vllm_logprobs_mode='raw_logprobs'); verl's default is processed.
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
      # a fixed shuffle seed (verl leaves its sampler unseeded otherwise); 42 as the TPU's data_shuffle_seed
      'data.seed=42',
      'data.filter_overlong_prompts=true',
      # sampling: T 1.0, top-p 1.0; GDN recurrent state in fp32 in vLLM (AI2's setting)
      'actor_rollout_ref.rollout.name=vllm',
      'actor_rollout_ref.rollout.temperature=1.0',
      'actor_rollout_ref.rollout.top_p=1.0',
      'actor_rollout_ref.rollout.tensor_model_parallel_size=1',
      'actor_rollout_ref.rollout.logprobs_mode=raw_logprobs',
      # the engine's context is the longest legal sequence (verl's null would take the model's full context)
      f'actor_rollout_ref.rollout.max_model_len={MAX_PROMPT + MAX_RESPONSE}',
      '+actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_ssm_cache_dtype=float32',
      # FlashAttention for the full-attention layers, pinned: compute nodes are offline, and an auto fallback to
      # FlashInfer could need cubin downloads or a CUDA toolchain (Codex c20261211-075827)
      '+actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=FLASH_ATTN',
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
      # no validation pass: val_files is the train file, and verl validates after every checkpoint load by default,
      # which would generate on all 20,000 problems at each 24 h restart (Codex c20261211-073745)
      'trainer.val_before_train=false',
      'trainer.test_freq=-1',
      # stop at step 400: verl's epoch counter is optimizer steps / nominal steps per epoch (625 for 20,000 rows)
      'trainer.total_epochs=1',
      f'trainer.total_training_steps={TOTAL_STEPS}',
      # one node
      'trainer.nnodes=1',
      f'trainer.n_gpus_per_node={n_gpus}',
  ]


TINY_PROMPTS, TINY_SAMPLES, TINY_STEPS = 8, 4, 2
TINY_LR = 1e-4


def tiny_overrides(model_dir, tokenizer_dir, bundle_dir, train_file, out_dir, n_cpus, seed=1, n_gpus=1):
  """Stage 0's check run: 2 steps, 8 prompts x 4 samples, 1,024-token responses, on n_gpus GPUs: 1 on Della's A100
  80 GB, 2 on Neuronic's L40 46 GB, where the fp32 actor and Adam (~43 GB) must be sharded to leave room for vLLM.

  - Group filtering is off: a tiny batch of all-zero groups would refill forever.
  - Bypass mode is off, so verl recomputes the actor's log-probs and logs rollout_corr/kl between them and vLLM's.
  - LR 1e-4 (100x the recipe's): step 1's update moves the policy far enough that if the weight sync to vLLM failed,
    step 2's rollout-vs-actor mismatch would be large instead of within the gate. This is evidence, not proof: no
    stale-weight control runs here; stage 1's gate has one (DESIGN.md).
  - seed: the data shuffle seed, so a rerun after a zero-gradient step 1 draws other prompts (RLGPU_TINY_SEED).
  """
  return overrides(model_dir, tokenizer_dir, bundle_dir, train_file, n_gpus=n_gpus) + [
      'algorithm.filter_groups.enable=false',
      'algorithm.rollout_correction.bypass_mode=false',
      f'data.train_batch_size={TINY_PROMPTS}',
      f'data.seed={seed}',
      'data.max_response_length=1024',
      f'actor_rollout_ref.rollout.n={TINY_SAMPLES}',
      f'actor_rollout_ref.actor.ppo_mini_batch_size={TINY_PROMPTS}',
      f'actor_rollout_ref.actor.optim.lr={TINY_LR}',
      'actor_rollout_ref.actor.ppo_max_token_len_per_gpu=8192',
      'actor_rollout_ref.rollout.max_model_len=2048',
      # vLLM's share: 0.2 x 80 GB (one A100) or 0.2 x 46 GB per L40 (two engines), for 2.7B bf16 weights (~5.4 GB)
      # and KV for 32 x 2K tokens; the fp32 actor and Adam (~43 GB, sharded over n_gpus) stay resident
      'actor_rollout_ref.rollout.gpu_memory_utilization=0.2',
      'actor_rollout_ref.rollout.agent.num_workers=2',
      'reward.num_workers=2',
      f'trainer.total_training_steps={TINY_STEPS}',
      'trainer.save_freq=-1',
      "trainer.logger=['console','file']",
      'trainer.project_name=olmicro-rlzero-2.7b-della-stage0',
      'trainer.experiment_name=tiny',
      f'trainer.default_local_dir={out_dir}/tiny-ckpt',
      f'ray_kwargs.ray_init.num_cpus={n_cpus}',
  ]
