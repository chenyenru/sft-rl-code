"""Write eval/manifest-v1.json of the RL-Zero step-233 behavior sampling (run with the supervisor venv)."""
import hashlib, json, subprocess, sys
from pathlib import Path
EV = Path(__file__).resolve().parent
W = EV.parents[3]
REL = 'experiments/gemma4-26b-a4b/rlzero-behavior-sampling'
sys.path.insert(0, str(EV))
import protocol
import score
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
git = lambda *a, cwd=W: subprocess.run(['git', *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()
cat = lambda uri: subprocess.run(['gcloud', 'storage', 'cat', uri], check=True, capture_output=True).stdout
V6 = Path('/home/rebecca/gemma4-behavior-sampling-east5-20261009')
OFF = 'gs://rebecca_east5/afterpretraining/grpo-gsm8k/gemma4-grpo-rlzero-beta0-fp32-20261016-r1/gemma4-grpo-rlzero-beta0-fp32-20261016-r1/checkpoints/actor/233'
ON = 'gs://rebecca_east5/afterpretraining/cross-region-copies/rl0-233-from-central1-20261015'
doc, body = protocol.build_prompts()
canon = lambda v: hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
mt_files = ['layers/attention_op.py', 'layers/attentions.py', 'inference/offline_engine.py', 'inference/maxengine/maxengine.py', 'inference/kvcache.py',
            'inference/inference_utils.py', 'inference/behavior_sampling.py', 'models/gemma4.py', 'common/checkpointing.py', 'configs/base.yml',
            'configs/models/gemma4-26b.yml', 'utils/maxtext_utils.py', 'configs/types.py']
files = [f'{REL}/eval/{n}' for n in ('protocol.py', 'runner.py', 'score.py', 'subset.json', 'runtime/host_setup.sh')] + \
        [f'{REL}/worker/chat-template.jinja', f'{REL}/worker/tracked_entry.py']
lay = lambda hosts, ld, fsdp, pdbs, **kw: dict(hosts=hosts, local_devices=ld, ep=4, tp=2, fsdp=fsdp, pdbs={ds: pdbs for ds in protocol.DATASETS}, **kw)
v6 = json.loads((V6 / 'manifest/protocol-v6.json').read_text())
v6_on = {ds: {k: v for k, v in json.loads((V6 / f'results/rl0_233/{ds}/summary.json').read_text()).items()
              if k in ('correct', 'samples', 'mean_sample_accuracy', 'pass_at_8', 'truncated', 'extraction_failures', 'tokens')}
         for ds in protocol.DATASETS}
m = dict(
  manifest='gemma4-26b-a4b-rlzero-behavior-sampling', version=1, written_at='2026-10-23',
  status='PINNED: protocol, scoring, checkpoints, layouts and evaluator files',
  manifest_sha256="sha256 of this file's bytes; recorded in manifest-v1.sha256, every row and summary, the bucket prefix and the W&B config",
  purpose=('Behavior sampling (8 samples per question, per-token log-prob, entropy and stop probability) of the KL-off (beta=0) RL-Zero r1 '
           'step 233 and, on the same code, the KL-on RL-Zero step 233, for the full KL-off evaluation (user 2026-10-23, relayed by the digest '
           'session: "last time\'s full evaluation setup"; choices: "Fork, re-run KL-on too", "Greedy first, then sampling, then KL"). '
           'The samples feed the base-scorer KL run and the behavior table.'),
  jobman_experiment='gemma4-rlzero-behavior-sampling-20261023',
  protocol_base=dict(experiment='gemma4-behavior-sampling-east5-20261009', manifest='protocol-v6', manifest_sha256=canon(v6),
                     behavior_sampling_sha256=sha(V6 / 'behavior_sampling.py'),
                     unchanged='subset, data, prompts (std + RL variants), template, seeds, sampling key, temperature, token budgets, stops, precision, scoring, per-token arrays',
                     changed='code base: this repo\'s MaxText fork (behavior_sampling module = the v6 patch, method unchanged) instead of cc79eb8b + shipped patch; layouts (v6e-32 runs on the fork); outputs collected through the controller'),
  checkpoints=[
    dict(label='rl0b0_233', optimizer_step=233, uri=OFF, item='model_params', load_parameters_path=OFF + '/model_params',
         checkpoint_metadata=OFF + '/_CHECKPOINT_METADATA', expected_metadata_sha256=hashlib.sha256(cat(OFF + '/_CHECKPOINT_METADATA')).hexdigest(),
         restore_overrides=['load_parameters_subtree=base'], experiment='gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-20261016',
         note='KL-off (beta=0) RL-Zero r1 final step 233 (the greedy eval\'s checkpoint); fp32 master weights evaluated in bf16'),
    dict(label='rl0_233', optimizer_step=233, uri=ON, item='model_params', load_parameters_path=ON + '/model_params',
         checkpoint_metadata=ON + '/model_params/_METADATA', commit_rule='item_metadata_sha256',
         expected_metadata_sha256=hashlib.sha256(cat(ON + '/model_params/_METADATA')).hexdigest(),
         restore_overrides=['load_parameters_subtree=base'], experiment='gemma4-26b-a4b-gsm8k-grpo-stopturn4096-fp32-20261001',
         note=('KL-on RL-Zero step 233: the user-approved one-off us-east5 copy of its actor/233/model_params (2026-10-15, sources/rl0_233.json of the '
               'v6 sampling run; 239 objects, names/sizes/crc32c verified). The copy holds the model_params item only (no root _CHECKPOINT_METADATA), so it '
               'is identified by the sha256 of model_params/_METADATA. Re-sampled here so both checkpoints come from the same code (user: "Fork, re-run KL-on too")'))],
  checkpoint_commit_rule='rl0b0_233: _CHECKPOINT_METADATA committed and equal to expected_metadata_sha256; rl0_233: model_params/_METADATA equal to expected_metadata_sha256; both: <uri>/model_params/_METADATA exists',
  datasets={ds: dict(rows=200, samples_per_question=8, base=protocol.BASE[ds], prompt_variant=protocol.VARIANT[ds],
                     prompt_hash=canon([x['prompt'] for x in doc['datasets'][ds]]),
                     source=v6['data'][protocol.BASE[ds]]['repo'] + '@' + v6['data'][protocol.BASE[ds]]['revision'] + ' (normalized sha ' + protocol.DATA[protocol.BASE[ds]][1][:8] + ')')
            for ds in protocol.DATASETS},
  queue_order=[[lab, ds] for lab in ('rl0b0_233', 'rl0_233') for ds in protocol.DATASETS],
  queue_note='KL-off first (all four keys, RL prompt first), then KL-on',
  subset=dict(path=f'{REL}/eval/subset.json', sha256=protocol.SUBSET_SHA256, note='verbatim copy of the v6 manifest/subset.json'),
  prompt=dict(shots=0, system_prompt=None, template_file=f'{REL}/worker/chat-template.jinja', template_sha256=sha(protocol.TEMPLATE),
              rendered='<bos><|turn>user\\n{content}<turn|>\\n<|turn>model\\n', rl_system_prompt=protocol.RL_SYSTEM, math500_standard_suffix=protocol.MATH_STD_SUFFIX,
              tokenizer_json_sha256=sha(protocol.TOKENIZER_DIR / 'tokenizer.json'),
              max_prompt_tokens={ds: max(len(x['prompt_ids']) for x in doc['datasets'][ds]) for ds in protocol.DATASETS}),
  prompts=dict(sha256=hashlib.sha256(body).hexdigest(), bytes=len(body), rows={ds: len(doc['datasets'][ds]) for ds in protocol.DATASETS}),
  decoding=dict(mode='ancestral sampling, full softmax(logits / T) over the vocabulary, no top-k / top-p', temperature=1, sample_seeds=list(protocol.SEEDS),
                samples_per_question=8, sampling_key=v6['decoding']['sampling_key'], stop_token_ids=[1, 106], stop_tokens=['<eos>', '<turn|>'],
                max_new_tokens={ds: 6144 for ds in protocol.DATASETS}, max_prefill_tokens=2048, max_context=8192,
                implementation='maxtext/inference/behavior_sampling.py (fork commit), Runner over the OfflineEngine worker: greedy MaxEngine forward programs, then a separate program redraws the token from the stored logits',
                verification='per placement, before its first job: greedy 2 questions x 256 tokens with the module off, off again (control) and on with the exact per-step check; tokens must match and the per-step check be exact (results/patch-verification/); per job: per-token range checks and the sampling sanity statistic mean(-logprob) - mean(entropy) ~ 0'),
  per_token_arrays=v6['per_token_arrays'],
  scoring=dict(metric='per sample: GSM8K numeric exact match; MATH-500 strict Math-Verify 0.9.0 (math500: the completion; math500_rl: the last <answer> block as boxed)',
               aggregates='pass@1 = mean correctness over the 8 samples x 200 questions; pass@8 = questions with at least one correct sample',
               math_worker_sha256=sha(score.MATHVERIFY_WORKER)),
  engine=dict(kind="MaxText OfflineEngine (this repo's fork) + inference/behavior_sampling.Runner", precision='bfloat16 weights, activations and KV cache; logits fp32',
              max_prefill_predict_length=2048, max_target_length=8192,
              maxtext_overrides=['model_name=gemma4-26b', 'use_multimodal=false', 'scan_layers=false', 'tokenizer_path={tokenizer_dir}',
                                 'load_parameters_path={load_parameters_path}', 'attention=dot_product', 'sparse_matmul=true', 'megablox=true',
                                 'dtype=bfloat16', 'weight_dtype=bfloat16', 'ici_fsdp_parallelism={fsdp}', 'ici_expert_parallelism={ep}',
                                 'ici_tensor_parallelism={tp}', 'allow_split_physical_axes=true', 'num_vocab_tiling=16', 'per_device_batch_size={pdbs}',
                                 'skip_jax_distributed_system=true', 'max_prefill_predict_length={prefill}', 'max_target_length={target}',
                                 'decode_sampling_strategy=greedy', 'return_log_prob=true', 'async_checkpointing=false', 'quantize_kvcache=false'],
              layouts={'v5p-64': lay(8, 4, 4, [1, 0.5]), 'v6e-32': lay(8, 4, 4, [2, 1], cache_batch_shards=16,
                                                                       extra_overrides=['inference_kv_cache_batch_axes=[data,fsdp,fsdp_transpose,expert]']),
                       'v5p-32': lay(4, 4, 2, [1, 0.5]), 'v5p-16': lay(2, 4, 1, [1, 0.5]), 'v6e-8': lay(1, 8, 1, [2, 1])},
              accelerator_preference=['v5p-64', 'v6e-32', 'v5p-32', 'v5p-16', 'v6e-8'],
              layouts_note='the greedy eval\'s layouts (rlzero-beta0-gsm8k-eval manifest v2), each with a fallback batch after RESOURCE_EXHAUSTED; the sampling module adds only small post programs over the replicated [batch, 1, vocab] fp32 logits'),
  capacity=dict(pool_file='/home/rebecca/grpo-gsm8k-20260912/pt98k-rlvr-20261020/pool.json', pool_run='SAMP', pool_accelerators=['v5p-64', 'v6e-32', 'v5p-32'],
                pool_min_remaining_questions=20, zones=['us-east5-a', 'us-east5-b', 'us-east5-c'],
                rule='right after the greedy eval in the us-east5 pool priority (user: "Greedy first, then sampling, then KL"); never stops running work; one pool placement at a time'),
  comparison={'rl0_233': {ds: dict(v6_runtime='MaxText cc79eb8b + behavior_sampling.py v6', **v6_on[ds]) for ds in protocol.DATASETS}},
  comparison_note='the v6 (old-runtime) KL-on rl0_233 sampling summaries, for disclosure: the table uses the fork re-sample of both checkpoints',
  protocol_summary='8 samples/question at T=1 (full softmax, seeds 0-7, fold_in key), 200 GSM8K + 200 MATH-500 (v6 subset), keys gsm8k_rl/math500_rl/gsm8k/math500, 6,144 new tokens, stops [1,106], per-token logprob/entropy/stop prob',
  evaluator=dict(repo='chenyenru/sft-rl-code', branch='rlzero-behavior-sampling', worktree=str(W), maxtext_commit=git('rev-parse', 'HEAD', cwd=W / 'third_party/maxtext'),
                 maxtext_branch='sft-rl/gemma4-behavior-sampling', maxtext_fork_commits=[git('log', '-2', '--format=%H %s', cwd=W / 'third_party/maxtext')],
                 tunix_commit=git('rev-parse', 'HEAD', cwd=W / 'third_party/tunix'),
                 maxtext_file_sha256={f: sha(W / 'third_party/maxtext/src/maxtext' / f) for f in mt_files}, files={f: sha(W / f) for f in files}),
  wandb=dict(entity='yec01764', project='gemma4-behavior-sampling', run_prefix='gemma4-rlzero-sampling',
             runs='one per checkpoint: gemma4-rlzero-sampling-<label>-<manifest_sha256[:8]>, logged from the controller'),
  inspection=dict(unit="each stream's first 2 questions (16 samples) run alone first", automatic_checks=['prompt rendering', 'no stop token inside the sliced completion',
                  'finish reasons', 'extraction flags consistent']),
  inputs_sha256={str(protocol.DATA['gsm8k'][0]): protocol.DATA['gsm8k'][1], str(protocol.DATA['math500'][0]): protocol.DATA['math500'][1],
                 str(protocol.TOKENIZER_DIR / 'tokenizer.json'): sha(protocol.TOKENIZER_DIR / 'tokenizer.json'),
                 str(protocol.TOKENIZER_DIR / 'tokenizer_config.json'): sha(protocol.TOKENIZER_DIR / 'tokenizer_config.json'),
                 str(score.MATHVERIFY_WORKER): sha(score.MATHVERIFY_WORKER)},
  outputs=dict(run_dir='/home/rebecca/gemma4-rlzero-behavior-sampling-20261023',
               bucket_prefix='gs://rebecca_east5/afterpretraining/evaluations/gemma4-rlzero-behavior-sampling-20261023',
               note='per job: results/<label>/jobs/<job>.{raw,scored}.jsonl, .npz, .meta.json; npz uploaded create-once to <prefix>/<manifest12>/arrays/; per stream: results/<label>/<key>/{generations.jsonl,summary.json} uploaded create-once',
               storage_estimate='~36M tokens x 12 bytes = ~0.4 GB uncompressed per-token arrays + text, < $0.02/month; ~400 create-once uploads'),
  never=['publish to Hugging Face', 'copy across regions', 'stop running work of another run for capacity'])
out = EV / 'manifest-v1.json'
out.write_text(json.dumps(m, indent=2, ensure_ascii=False) + '\n')
(EV / 'manifest-v1.sha256').write_text(sha(out) + '  manifest-v1.json\n')
print(sha(out), m['prompts']['sha256'][:12], m['prompt']['max_prompt_tokens'], {c['label']: c['expected_metadata_sha256'][:12] for c in m['checkpoints']})
