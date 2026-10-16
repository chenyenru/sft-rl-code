"""Write worker/protocol.json: the Gemma 4 base-start GSM8K GRPO recipe applied to Qwen3.5-4B-Base.

Source recipe (user 2026-10-12: exact mirror): Jobman experiment
gemma4-26b-a4b-gsm8k-grpo-stopturn4096-fp32-20261001 (W&B yec01764/gsm8k-grpo-maxtext-tunix/
gemma4-grpo-stopturn4096-fp32-v5p64-20261001-r1), resolved trainer config of its placements
5aeae43030ed / 3777db0cbc86, MaxText cc79eb8 + tunix c4ec573d. Only the model and what it forces
(tokenizer, chat-template markup, stop-token ids, MaxText model name) differ; these are labeled
cross-family differences.

The hash covers the training protocol only; checkpoint cadence and retention live in checkpoint_policy.py.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKER = HERE / 'worker'
BASE = '/home/rebecca/qwen35-gsm8k-grpo'
ORDER = json.loads((WORKER / 'data/gsm8k-order.json').read_text())
SOURCES = ['agent.py', 'broker.py', 'generate.py', 'update.py', 'objective.py', 'rewards.py', 'topology.py',
           'chat-template.jinja', 'data/gsm8k-order.json', 'maxtext_cc79eb8/utils_rl.py',
           'maxtext_cc79eb8/math_verify_pool.py', 'budget_metrics.py']

protocol = {
    'schema_version': 1,
    'experiment': 'qwen35-4b-base-gsm8k-grpo-20261012',
    'source_recipe': {
        'experiment': 'gemma4-26b-a4b-gsm8k-grpo-stopturn4096-fp32-20261001',
        'wandb': 'https://wandb.ai/yec01764/gsm8k-grpo-maxtext-tunix/runs/gemma4-grpo-stopturn4096-fp32-v5p64-20261001-r1',
        'code': 'MaxText cc79eb8b0172849875f9dd767946113dc9c40d28 + tunix c4ec573d29e4c3a3955b348256d464b119c8a6d1',
        'effective_objective_evidence': 'actor/train/pg_clipfrac == 0 and sampler_is/weight_mean == 1 at all 233 steps; '
                                        'no old-policy logps in the saved prepared batches',
    },
    'cross_family_differences': [
        'model: Qwen/Qwen3.5-4B-Base (dense, 4.21e9 params incl. tied embedding) instead of google/gemma-4-26B-A4B (MoE, 3.82e9 active)',
        'chat markup: <|im_start|>user ... <|im_end|> <|im_start|>assistant (Qwen) instead of <bos><|turn>user ... <turn|> <|turn>model (Gemma); identical user content',
        'stop tokens: <|endoftext|>, <|im_start|>, <|im_end|> (248044-248046) instead of Gemma eos, <|turn>, <|turn|> (1, 105, 106)',
        'execution: process-separated vLLM rollout / MaxText trainer phases per step (Qwen3.5 GRPO pipeline) instead of tunix RLCluster with resident weights',
        'v6e-32 fallback layout uses 16-row microbatches (v5p-64: 64 rows = the Gemma 8-prompt microbatch)',
    ],
    'model': 'Qwen/Qwen3.5-4B-Base',
    'model_revision': '1001bb4d826a52d1f399e183466143f4da7b741b',
    'model_note': 'Text decoder only (32 layers, 3:1 Gated DeltaNet : gated full attention); vision tower and MTP head not loaded',
    'dataset': 'openai/gsm8k',
    'dataset_revision': ORDER['dataset_revision'],
    'data': {'subset': 'main', 'split': 'train', 'parquet': 'gsm8k/' + ORDER['parquet'], 'parquet_sha256': ORDER['parquet_sha256'],
             'rows': ORDER['rows'], 'order': 'worker/data/gsm8k-order.json (233 x 32 row indices, the Gemma run\'s exact batches)',
             'order_construction': ORDER['construction'], 'order_verification': ORDER['verification']},
    'seed': 42,
    'prompt': {
        'system_prompt': ('You are given a math problem. Solve it carefully. Put your reasoning between {reasoning_start_token} '
                          'and {reasoning_end_token}. Then put only the final numerical answer between {solution_start_token} '
                          'and {solution_end_token}.'),
        'template': '{system_prompt}\n\n{question}',
        'source': 'MaxText cc79eb8 examples/chat_templates/gsm8k_rl_messages.json, as a single user turn',
        'chat_template_name': 'qwen_im_user_assistant_gsm8k',
        'chat_template': (WORKER / 'chat-template.jinja').read_text(),
        'thinking_mode': 'base model, no thinking prefix',
    },
    'max_prompt_tokens': 256,
    'max_new_tokens': 3840,
    'max_model_len': 4096,
    'sampling': {'n': 1, 'temperature': 0.9, 'top_k': 50, 'top_p': 0.95, 'min_p': 0.0, 'max_tokens': 3840, 'seed': None,
                 'stop': None, 'stop_token_ids': [248044, 248045, 248046], 'ignore_eos': False, 'repetition_penalty': 1.0,
                 'presence_penalty': 0.0, 'frequency_penalty': 0.0, 'logprobs': None, 'skip_special_tokens': True},
    'reward': {
        'functions': ['match_format_exactly', 'match_format_approximately', 'check_numbers'],
        'combination': 'sum per completion (tunix SequenceRewardManager np.nansum)',
        'answers': 'MaxText process_data(openai/gsm8k): text after ####, duplicated, JSON-encoded',
        'config': {'reasoning_start_token': '<reasoning>', 'reasoning_end_token': '</reasoning>',
                   'solution_start_token': '<answer>', 'solution_end_token': '</answer>',
                   'reward_exact_answer': 1.0, 'reward_white_space_format_match': 1.0, 'reward_exact_format_match': 0.1,
                   'reward_partial_format_match': 0.0, 'penalty_incorrect_format': 0.0, 'penalty_incorrect_answer': 0.0,
                   'reasoning_start_token_in_prompt': False, 'debug': False},
        'code': 'worker/maxtext_cc79eb8 (byte-identical MaxText cc79eb8 utils_rl.py and math_verify_pool.py)',
    },
    'engine': {
        'model': BASE + '/model',
        'hf_overrides': {'architectures': ['MaxTextForCausalLM']},
        'additional_config': {'maxtext_config': {
            'model_name': 'qwen3.5-4b', 'scan_layers': False, 'load_parameters_path': None,
            'weight_dtype': 'bfloat16', 'dtype': 'bfloat16', 'allow_split_physical_axes': True,
            'use_mrope': True, 'mrope_section': [11, 11, 10]}},
        'tensor_parallel_size': 4, 'max_model_len': 4096, 'max_num_seqs': 32, 'max_num_batched_tokens': 4096,
        'gpu_memory_utilization': 0.9, 'seed': 1, 'dtype': 'bfloat16', 'kv_cache_dtype': 'auto',
        'generation_config': 'vllm', 'enable_prefix_caching': False, 'enable_chunked_prefill': True,
    },
    'trainer': {
        'model_name': 'qwen3.5-4b', 'scan_layers': False, 'dtype': 'bfloat16', 'weight_dtype': 'bfloat16',
        'max_target_length': 4096, 'max_prefill_predict_length': 256, 'remat_policy': 'full',
        'attention': 'flash', 'enable_dropout': False, 'use_pathways': False,
        'skip_jax_distributed_system': True, 'enable_checkpointing': False, 'log_config': False,
        'allow_split_physical_axes': True, 'tokenizer_path': BASE + '/model',
        'run_name': 'qwen35-4b-base-gsm8k-grpo', 'base_output_directory': BASE + '/run/maxtext-output',
    },
    'training': {
        'mode': 'synchronous process-separated phases on one 8-host slice (v5p-64, v6e-32 fallback)',
        'prompts_per_step': 32, 'completions_per_prompt': 8, 'global_batch': 256, 'training_steps': 233,
        'optimizer': 'optax.inject_hyperparams(chain(clip_by_global_norm, adamw)) (MaxText cc79eb8 utils_rl.get_optimizer)',
        'lr': 5e-07, 'lr_schedule': 'warmup_cosine_decay_schedule(init 0, peak lr, warmup int(0.03*233)=6, decay 233, end 0)',
        'warmup_steps_fraction': 0.03, 'lr_schedule_steps': 233, 'betas': [0.9, 0.99], 'epsilon_adam': 1e-08,
        'weight_decay': 0.0, 'gradient_clipping_threshold': 1.0,
        'master_weights': 'float32', 'moments': 'float32', 'gradients': 'float32', 'compute': 'bfloat16',
        'num_iterations': 1, 'epsilon': 0.2, 'kl_beta': 0.05, 'kl_estimator': 'tunix "kl": logp - ref_logp',
        'reference': 'frozen base checkpoint (BF16)',
        'old_policy_logps': 'stop_gradient(current) (tunix with no stored old logps): ratio 1, clip inactive',
        'logp_temperature': 'policy and reference logits / 0.9 (tunix GRPOLearner sets algo temperature = rollout temperature)',
        'advantage': '(r - group mean) / (group std ddof=1 + 1e-6) (tunix "grpo")',
        'loss_aggregation': 'sequence-mean-token-mean over the 256 sequences',
        'group_filtering': False,
    },
    'budget': {'n_active': 4205751296, 'n_active_note': 'language-model params from the safetensors headers (dense; tied embedding counted once as LM head)',
               'flops': '6N per trained token, 2N per rollout/reference token; useful (real tokens) and padded (256 x 4096 rows)'},
    'tracking': {'wandb_entity': 'yec01764', 'wandb_project': 'qwen35-gsm8k-grpo', 'wandb_run_prefix': 'qwen35-4b-base-gsm8k-grpo'},
    'precision': {'weights': 'bfloat16 compute copy of FP32 masters', 'kv_cache': 'bfloat16',
                  'gdn_rollout_state': 'float32 recurrent state, bfloat16 convolution history (vLLM cache)'},
    # Predecessors differ only in worker/update.py (reference-model loading, 2026-10-13) and in broker.py/update.py
    # accepting this lineage: rollout, data order, rewards, template, objective and hyperparameters are identical, so
    # a rollout batch or durable checkpoint from them is valid here.
    'lineage': {'predecessor_protocol_hashes': ['281a30ad8442a48ade66aa8866a18d9a074772daa68d2b69c999c1ac84b3a956',
                                                'da65942afc9cae2dedc0830965b3045ccdb350b5563184e1d281d1a047894034',
                                                'eda59dc892b52ec25781ea9c6b26384aad6f8a66506ed6ac68c9bbb0092c0f7b',
                                                '258f1c184fa0f23732315a09634e29b9fcd446a3c7e430df254a4d163e68d510',
                                                # 2026-10-16: worker/topology.py gained v5p-32 and v6e-64 layouts (placement only).
                                                '2f9edbf0b3ef7dfb7e1d69de9ec8f5b9744250cc62d69f329f88071bdbfdd513']},
    'sources': {name: hashlib.sha256((WORKER / name).read_bytes()).hexdigest() for name in SOURCES},
}
protocol['protocol_hash'] = hashlib.sha256(
    json.dumps(protocol, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
(WORKER / 'protocol.json').write_text(json.dumps(protocol, indent=1, sort_keys=True) + '\n')
print(protocol['protocol_hash'])
