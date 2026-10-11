"""Write worker/protocol.json: the resolved GRPO protocol and its hash.

The recipe is arXiv 2609.13443 ("Learning to Solve Hard Problems in RL for LLMs by
Never Giving Up"), Section 5 / Appendix D.2 / Table 5, baseline N=8 prompts x K=16
completions, applied to Qwen3.5-4B-Base, synchronously. Everything except the model
(and what the model forces: tokenizer, EOS id, MaxText model name) is unchanged from
the Qwen3-4B-Base run of the same recipe (qwen3-4b-base-deepscaler-sync-grpo-20260917,
protocol 1fa79111...).

The hash covers the training protocol only. Operational settings (checkpoint cadence,
retention) live in checkpoint_policy.py so that changing them does not break lineage.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKER = HERE / 'worker'
BASE = '/home/rebecca/qwen35-grpo'

TEMPLATE = (WORKER / 'chat-template.jinja').read_text()
SOURCES = ['agent.py', 'broker.py', 'generate.py', 'update.py', 'objective.py', 'score.py', 'score_batch.py',
           'open_instruct/math_utils.py', 'chat-template.jinja', 'topology.py']

protocol = {
    'schema_version': 1,
    'experiment': 'qwen35-4b-base-deepscaler-grpo-20261009',
    'paper': {
        'arxiv': '2609.13443',
        'title': 'Learning to Solve Hard Problems in RL for LLMs by Never Giving Up',
        'setup': 'Section 5 / Appendix D.2 / Table 5 GRPO baseline (N=8 prompts, K=16 completions); no NGU',
        'deviations': [
            'Model: Qwen/Qwen3.5-4B-Base instead of Qwen3-4B-Base (user request 2026-10-09)',
            'Synchronous on-policy rollouts instead of 4 async steps (user choice 2026-10-09)',
            'Prompts with all-correct or all-wrong groups are skipped and the next prompt is drawn '
            'until 8 mixed groups fill the batch (active sampling), as in the Qwen3-4B run',
            'Truncated importance sampling (cap 2) corrects the vLLM/trainer probability mismatch',
        ],
    },
    'model': 'Qwen/Qwen3.5-4B-Base',
    'model_revision': '1001bb4d826a52d1f399e183466143f4da7b741b',
    'model_note': 'Text decoder only (32 layers, 3:1 Gated DeltaNet : gated full attention); '
                  'the vision tower and the MTP head are not loaded',
    'dataset': 'mnoukhov/deepscaler-10k-rlvr',
    'dataset_revision': '15ed42da39102688b5191028d2b9602e68bddb34',
    'dataset_sha256': '407820b08c0aef5630588269585ad12c25059b831f0cd46d7301a3274414a857',
    'split': 'train',
    'selection': 'all 10000 in parquet order, shuffled once with seed',
    'seed': 1,
    'samples_per_problem': 16,
    'num_fewshot': 0,
    'chat_template_name': 'qwen_instruct_user_boxed_math',
    'chat_template': TEMPLATE,
    'system_prompt': None,
    'thinking_mode': 'base model, no thinking prefix',
    'max_prompt_tokens': 2048,
    'max_new_tokens': 8192,
    'max_model_len': 10240,
    'eos_token_id': 248044,
    'stop_note': 'Model EOS only (<|endoftext|>, 248044), as the reference base generator; no extra <|im_end|> stop',
    'sampling': {
        'n': 1, 'temperature': 1, 'top_p': 1, 'top_k': -1, 'min_p': 0, 'max_tokens': 8192, 'seed': None,
        'stop': None, 'stop_token_ids': [], 'ignore_eos': False, 'repetition_penalty': 1,
        'presence_penalty': 0, 'frequency_penalty': 0, 'logprobs': 1,
    },
    'engine': {
        'model': BASE + '/model',
        'hf_overrides': {'architectures': ['MaxTextForCausalLM']},
        'additional_config': {'maxtext_config': {
            'model_name': 'qwen3.5-4b', 'scan_layers': False, 'load_parameters_path': None,
            'weight_dtype': 'bfloat16', 'dtype': 'bfloat16', 'allow_split_physical_axes': True,
            # vLLM feeds Qwen3.5's 3-channel MRoPE positions; for text all channels are equal,
            # so this matches the trainer's 1-D RoPE (as in the Qwen3.5-35B eval runtime).
            'use_mrope': True, 'mrope_section': [11, 11, 10]}},
        'tensor_parallel_size': 4, 'max_model_len': 10240, 'max_num_seqs': 32, 'max_num_batched_tokens': 4096,
        'gpu_memory_utilization': 0.9, 'seed': 1, 'dtype': 'bfloat16', 'kv_cache_dtype': 'auto',
        'generation_config': 'vllm', 'enable_prefix_caching': False, 'enable_chunked_prefill': True,
    },
    'trainer': {
        'model_name': 'qwen3.5-4b', 'scan_layers': False, 'dtype': 'bfloat16', 'weight_dtype': 'bfloat16',
        'max_target_length': 10240, 'max_prefill_predict_length': 2048, 'remat_policy': 'full',
        'attention': 'flash', 'enable_dropout': False, 'use_pathways': False,
        'skip_jax_distributed_system': True, 'enable_checkpointing': False, 'log_config': False,
        'allow_split_physical_axes': True, 'tokenizer_path': BASE + '/model',
        'run_name': 'qwen35-4b-base-deepscaler-grpo', 'base_output_directory': BASE + '/run/maxtext-output',
    },
    'training': {
        'mode': 'synchronous process-separated phases on one 8-host slice (v6e-32 or v5p-64)',
        'accepted_prompt_groups': 8, 'responses_per_group': 16, 'global_batch': 128,
        'optimizer': 'AdamW', 'lr': 1e-06, 'lr_schedule': 'constant', 'betas': [0.9, 0.999], 'epsilon': 1e-08,
        'weight_decay': 0, 'master_weights': 'float32', 'moments': 'float32', 'gradients': 'float32',
        'compute': 'bfloat16', 'clip_low': 0.2, 'clip_high': 0.272, 'tis_cap': 2, 'kl_beta': 0,
        'advantage': 'centered (reward minus group mean, no std division)', 'reward': 'binary verifier correctness',
        'loss_aggregation': 'sum over response tokens / total response tokens in the 128-completion batch',
        'active_sampling': True, 'no_stop_penalty': True, 'mask_truncated': False, 'training_steps': 1000,
    },
    'verifier': 'Reference MathVerifier flexible extraction (open-instruct 96e70fd0): boxed, Minerva, last LaTeX, '
                'full-output fallback; is_equiv or hendrycks_is_equiv',
    'reference_code_revision': '96e70fd001af0dc710136be66300b2b795f63bbb',
    'scorer_runtime': {'sympy': '1.14.0', 'antlr4-python3-runtime': '4.11.0', 'isolation': 'dedicated scorer venv'},
    'validation_guards': {'max_first_token_logprob_difference': 2, 'max_mean_absolute_logprob_difference': 0.2},
    'tracking': {'wandb_entity': 'yec01764', 'wandb_project': 'qwen35-deepscaler-grpo',
                 'wandb_run_prefix': 'qwen35-4b-base-grpo'},
    'precision': {'weights': 'bfloat16 compute copy of FP32 masters', 'kv_cache': 'bfloat16',
                  'gdn_rollout_state': 'float32 recurrent state, bfloat16 convolution history (vLLM cache)'},
    # Durable checkpoints of these protocols may be resumed under this one: they differ only in
    # execution (placement, microbatch split, rollout concurrency), never in the training recipe.
    'lineage': {
        'predecessor_protocol_hashes': ['299a5af594ff3c76ba6fd5ba5fe6d21e33e95bf9b894e6c6310273a041982b5d',
                                        '5be1b0b460f476f3020fc861ee5a4da9d6ac0731a54770844a85089c22a97bde',
                                        '31446571e8587cb7d6742539bc824a6b31f4a94490e9237ef98505dacd822fac'],
        'changes': ['v5p-64 placement (fsdp 8 x tensor 4, 32-row microbatches: 4 per step instead of 16)',
                    'two 16-completion groups per host engine batch (max_num_seqs 32 unchanged); '
                    'groups are still accepted strictly in cursor order',
                    '2026-10-10: trainer JAX persistent compilation cache shared in the regional bucket'],
        'at': '2026-10-10',
    },
    'sources': {name: hashlib.sha256((WORKER / name).read_bytes()).hexdigest() for name in SOURCES},
}
protocol['protocol_hash'] = hashlib.sha256(
    json.dumps(protocol, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
(WORKER / 'protocol.json').write_text(json.dumps(protocol, indent=1, sort_keys=True) + '\n')
print(protocol['protocol_hash'])
