import hashlib, json, subprocess, sys
from pathlib import Path
W = Path('/home/rebecca/repo/sft-rl-code-rlzero-beta0-gsm8k-eval')
REL = 'experiments/gemma4-26b-a4b/rlzero-beta0-gsm8k-eval'
EV = W / REL / 'eval'
sys.path.insert(0, str(EV))
import protocol
import score
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
git = lambda *a, cwd=W: subprocess.run(['git', *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()
CK = 'gs://rebecca_east5/afterpretraining/grpo-gsm8k/gemma4-grpo-rlzero-beta0-fp32-20261016-r1/gemma4-grpo-rlzero-beta0-fp32-20261016-r1/checkpoints/actor/233'
meta = subprocess.run(['gcloud', 'storage', 'cat', CK + '/_CHECKPOINT_METADATA'], check=True, capture_output=True).stdout
doc, body = protocol.build_prompts()
LABEL = 'rlzero-beta0-r1-step233'
mt_files = ['layers/attention_op.py', 'layers/attentions.py', 'inference/offline_engine.py', 'inference/maxengine/maxengine.py', 'inference/kvcache.py',
            'models/gemma4.py', 'common/checkpointing.py', 'configs/base.yml', 'configs/models/gemma4-26b.yml', 'utils/maxtext_utils.py', 'configs/types.py']
files = [f'{REL}/eval/protocol.py', f'{REL}/eval/runner.py', f'{REL}/eval/score.py', f'{REL}/eval/runtime/host_setup.sh',
         f'{REL}/worker/chat-template.jinja', f'{REL}/worker/tracked_entry.py']
lay = lambda hosts, ld, fsdp, pdbs, **kw: dict(hosts=hosts, local_devices=ld, ep=4, tp=2, fsdp=fsdp, pdbs=dict(rlprompt=pdbs, standard=pdbs), **kw)
m = dict(
  manifest='gemma4-26b-a4b-rlzero-beta0-gsm8k-eval', version=2, written_at='2026-10-23',
  status='PINNED: protocol, scoring, checkpoint, layouts and evaluator files. v2 = v1 + MATH-500 under the RL prompt (user 2026-10-23: "RL prompt only"); no v1 row was produced',
  supersedes=dict(path=f'{REL}/eval/manifest-v1.json', sha256=sha(EV / 'manifest-v1.json')),
  manifest_sha256='sha256 of this file\'s bytes; recorded in manifest-v1.sha256, every result row and summary, the bucket prefix and the W&B run config',
  purpose=('GSM8K held-out (test) accuracy of the KL-off (beta=0) RL-Zero GRPO run r1 at its final step 233, under the protocol of the '
           'KL-on RL-Zero step-233 GSM8K evals, so the two are comparable (user 2026-10-23: "do we have gsm8k held out results of rl-zero '
           '(KL penalty off) run" -> "yes. i want you to put that evaluation finishing as the top priotity").'),
  experiment='gemma4-26b-a4b-gsm8k-grpo-rlzero-beta0-fp32-20261016', jobman_experiment='gemma4-rlzero-beta0-gsm8k-eval-20261023',
  checkpoints=[dict(label=LABEL, optimizer_step=233, uri=CK, item='model_params', load_parameters_path=CK + '/model_params',
                    checkpoint_metadata=CK + '/_CHECKPOINT_METADATA', expected_metadata_sha256=hashlib.sha256(meta).hexdigest(),
                    restore_overrides=['load_parameters_subtree=base'],
                    training_job='gemma4-grpo-rlzero-beta0-fp32-20261016-r1',
                    note=('final checkpoint of r1 (233/233, completion.json of grpo-gsm8k-20260912/rlzero-beta0-fp32-20261016); fp32 master weights, '
                          'evaluated in bf16 as every earlier GRPO eval; the tunix GRPO actor nests the model under the key base '
                          '(model_params/_METADATA keys start with base), restored with the fork option load_parameters_subtree=base'))],
  checkpoint_commit_rule='_CHECKPOINT_METADATA has a non-null commit_timestamp_nsecs, its sha256 equals expected_metadata_sha256, and <uri>/model_params/_METADATA exists',
  datasets={
    'gsm8k-rlprompt': dict(rows=1319, source='openai/gsm8k@740312add88f781978c0658806c59bc2815b9866 main/test (source order, all rows)',
                           prompt_variant='rl_training_system_prompt', user_content='RL_SYSTEM + "\\n\\n" + question',
                           rl_system_prompt=protocol.RL_SYSTEM, note='the KL-on eval\'s labeled RL-prompt variant (gemma4-grpo-stopturn4096-fp32-eval-rlprompt-20261003); the prompt this checkpoint was trained with'),
    'math500-rlprompt': dict(rows=500, source='HuggingFaceH4/MATH-500@6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be test.jsonl (source sha 35dc4108), normalized file sha 98804825 (source order, all rows)',
                             prompt_variant='rl_training_system_prompt', user_content='RL_SYSTEM + "\\n\\n" + problem (no boxed suffix)', rl_system_prompt=protocol.RL_SYSTEM,
                             note='as gemma4-grpo-stopturn4096-fp32-math500-rlprompt-20261004 (KL-on s233) and the math500_rl key of gemma4-sft80-rlvr-step153-eval-20261004'),
    'gsm8k-standard': dict(rows=1319, source='openai/gsm8k@740312add88f781978c0658806c59bc2815b9866 main/test (source order, all rows)',
                           prompt_variant='standard', user_content='question verbatim', note='the standard protocol (gemma4-grpo-stopturn4096-fp32-eval-20261003)')},
  queue_order=[[LABEL, 'rlprompt'], [LABEL, 'standard'], [LABEL, 'math500rl']],
  queue_note='rlprompt first: its KL-on counterpart is the complete result (1160/1319); standard second (its KL-on counterpart was paused at 209/1319)',
  prompt=dict(shots=0, system_prompt=None, template_file=f'{REL}/worker/chat-template.jinja', template_sha256=sha(W / REL / 'worker/chat-template.jinja'),
              rendered='<bos><|turn>user\\n{content}<turn|>\\n<|turn>model\\n', thinking_mode='native SFT chat template; no extra thinking prefix (as the KL-on eval)',
              tokenizer_json_sha256=sha(protocol.TOKENIZER_DIR / 'tokenizer.json'),
              max_prompt_tokens={ds: max(len(x['prompt_ids']) for x in doc['datasets'][ds]) for ds in protocol.DATASETS}),
  prompts=dict(sha256=hashlib.sha256(body).hexdigest(), bytes=len(body), rows={ds: len(doc['datasets'][ds]) for ds in protocol.DATASETS},
               builder=f'{REL}/eval/protocol.py build_prompts(); the TPU runner re-tokenizes with the runtime transformers tokenizer and refuses any difference'),
  decoding=dict(mode='greedy (argmax), one sample per question', seeds='none (deterministic up to TPU numerics)', stop_token_ids=[106, 1],
                stop_tokens=['<turn|>', '<eos>'], max_new_tokens={'gsm8k-rlprompt': 6144, 'gsm8k-standard': 6144, 'math500-rlprompt': 6144},
                completion_slicing='generated tokens after the prompt, cut at the first stop token, decoded with special tokens skipped',
                truncation='an output that reaches 6,144 tokens without a stop token is TRUNCATED; it is still scored and counted separately'),
  scoring=dict(metric='GSM8K: numeric exact match; MATH-500: strict Math-Verify 0.9.0 on the last <answer> block as boxed', math500=('score.math_scored_text + the pinned mathverify_scoring_worker.py (sha 4ecfefae; math-verify 0.9.0, latex2sympy2-extended 1.11.0, antlr4 4.13.2, sympy 1.14.0, mpmath 1.3.0): parse(scored) and verify($\\boxed{gold}$, scored), as the KL-on/step-153 math500_rl evals; a worker error is recorded and scored wrong'), extraction='#### then numeric boxed answer then last number (score.numeric, verbatim from the KL-on eval worker)',
               gold='last #### number of the reference solution, commas removed, as Decimal', comparison='Decimal(pred) == Decimal(gold); no parse = extraction failure (wrong)',
               diagnostics='truncated, extraction_failure, format_ok (<reasoning>..</reasoning><answer>..</answer>), answer_tag_correct, repetition, length: disclosed, never the metric'),
  engine=dict(kind="MaxText OfflineEngine (this repo's fork), checkpoint loaded directly with load_parameters_path",
              precision='bfloat16 weights, activations and KV cache', max_prefill_predict_length=2048, max_target_length=8192,
              maxtext_overrides=['model_name=gemma4-26b', 'use_multimodal=false', 'scan_layers=false', 'tokenizer_path={tokenizer_dir}',
                                 'load_parameters_path={load_parameters_path}', 'attention=dot_product', 'sparse_matmul=true', 'megablox=true',
                                 'dtype=bfloat16', 'weight_dtype=bfloat16', 'ici_fsdp_parallelism={fsdp}', 'ici_expert_parallelism={ep}',
                                 'ici_tensor_parallelism={tp}', 'allow_split_physical_axes=true', 'num_vocab_tiling=16', 'per_device_batch_size={pdbs}',
                                 'skip_jax_distributed_system=true', 'max_prefill_predict_length={prefill}', 'max_target_length={target}',
                                 'decode_sampling_strategy=greedy', 'return_log_prob=true', 'async_checkpointing=false', 'quantize_kvcache=false'],
              synchronous_detokenization=True,
              layouts={'v5p-64': lay(8, 4, 4, [1, 0.5]), 'v6e-32': lay(8, 4, 4, [2, 1], cache_batch_shards=16,
                                                                       extra_overrides=['inference_kv_cache_batch_axes=[data,fsdp,fsdp_transpose,expert]']),
                       'v5p-32': lay(4, 4, 2, [1, 0.5]), 'v5p-16': lay(2, 4, 1, [1, 0.5]), 'v6e-8': lay(1, 8, 1, [2, 1])},
              accelerator_preference=['v5p-64', 'v6e-32', 'v5p-32', 'v5p-16', 'v6e-8'],
              layouts_note=('Meshes are the PostTraining9.8k eval layouts (manifest v8 8fcdaccd, fork db29bf3a), all validated there: v5p-16/32/64 and v6e-8 '
                            'unguarded, v6e-32 (KV cache sharded on batch) validated by its same-hardware control on 2026-10-21. The fork commit added here '
                            '(ed523ada) changes only checkpoint loading. Validated KV loads per chip (batch x 8,192 / cache shards): v6e-8 8 x 8,192; v5p-16 8; '
                            'v5p-32 16; v5p-64 32; v6e-32 at 65,536 positions per chip. Here: v5p pdbs 1 = the validated loads; v6e-32 pdbs 2 = 64 x 8,192 / 16 = '
                            '32,768 per chip (half the validated); v6e-8 pdbs 2 = 16 x 8,192 = 2x its validated load, inside the corrected per-chip memory model '
                            '(params ~6.5 GB + ~105 KB/position -> ~20 GB of 31.25 GB). Each layout lists a fallback batch: a RESOURCE_EXHAUSTED failure disables '
                            'that accelerator/variant at that batch and the next listed batch is used. Decode batch is recorded with every job; greedy outputs do '
                            'not depend on batch composition up to TPU numerics. Per-question outputs can differ across hardware generations (PostTraining9.8k '
                            'eval: v6e-32 vs v5p-64 12/16 32-token prefix matches); every job records its accelerator.')),
  capacity=dict(pool_file='/home/rebecca/grpo-gsm8k-20260912/pt98k-rlvr-20261020/pool.json', pool_run='EVAL', pool_accelerators=['v5p-64', 'v6e-32', 'v5p-32'],
                pool_min_remaining_questions=200, zones=['us-east5-a', 'us-east5-b', 'us-east5-c'],
                rule=('top of the us-east5 pool priority (user 2026-10-23 "top priority"): the eval takes the next free pool slot before the other pool runs; '
                      'running work is never stopped for it; one pool placement at a time; plus non-pool us-east5 slots assigned to this experiment or unreserved. '
                      'A stream asks the pool for a slice only while it has at least pool_min_remaining_questions questions left.')),
  comparison=dict(kl_on_step233={
      'gsm8k-rlprompt': dict(experiment='gemma4-grpo-stopturn4096-fp32-eval-rlprompt-20261003', correct=1160, total=1319, truncated=14, extraction_failures=0,
                             complete=True, summary='/home/rebecca/gemma4-grpo-stopturn4096-fp32-eval-rlprompt-20261003/results/233/gsm8k/summary.json',
                             runtime='MaxText cc79eb8b runtime (gemma4-cot6144-eval-runtime), zhuangl-v5p-64, us-central1'),
      'gsm8k-standard': dict(experiment='gemma4-grpo-stopturn4096-fp32-eval-20261003', correct=114, total=209, truncated=75, extraction_failures=0, complete=False,
                             note='paused by the user at 209/1319 (2026-10-03); a partial result, not comparable as a full-set accuracy',
                             summary='/home/rebecca/gemma4-grpo-stopturn4096-fp32-eval-20261003/summary.json'),
      'math500-rlprompt': dict(experiment='gemma4-grpo-stopturn4096-fp32-math500-rlprompt-20261004', correct=269, total=500, truncated=70, extraction_failures=11, complete=True,
                               summary='/home/rebecca/gemma4-grpo-stopturn4096-fp32-math500-rlprompt-20261004/summary.json')},
      differences=('same protocol (template sha, prompts, budgets, stops, decoding, extraction); different code base (this repo\'s MaxText fork with the '
                   'sliding-window decode-cache fix ported as 3e8bd038, vs the cc79eb8b runtime with copied cache-fix files) and different hardware '
                   '(us-east5 v6e/v5p vs us-central1 zhuangl-v5p-64). The KL-on per-question outputs stay in us-central1 (no cross-region copy), so the '
                   'comparison is on counts, not paired.')),
  protocol_summary='GSM8K test 1,319 (variants rlprompt, standard; numeric exact match) + MATH-500 500 (RL prompt; strict Math-Verify on the last <answer>), zero-shot SFT chat template, greedy, 6,144 new tokens, 2,048 prefill, stops [<turn|>, <eos>], bf16',
  evaluator=dict(built_on='chenyenru/sft-rl-code branch gemma4-posttraining98k-sft-eval 813c96d', repo='chenyenru/sft-rl-code', branch='rlzero-beta0-gsm8k-eval',
                 worktree=str(W), maxtext_commit=git('rev-parse', 'HEAD', cwd=W / 'third_party/maxtext'), maxtext_branch='sft-rl/gemma4-eval-subtree',
                 maxtext_fork_commits=[git('log', '-1', '--format=%H %s', cwd=W / 'third_party/maxtext'),
                                       'db29bf3a4d274b28e6112a2a5560fad04e3db022 maxengine: no eager decode-batch cache on device 0; load the AR model under decode rules',
                                       'e1ffe26d420d5d351320d5b70171ad793dfc2959 maxengine: opt-in batch sharding of the decode-state KV cache',
                                       'b008867c54f1ca32c32807bddd743ea37bcefb5d offline_engine: opt-in synchronous detokenization for multi-host meshes',
                                       '3e8bd0381abe8c382b0458968f97653bced187ca attention: mask cached sliding-window decode entries by token age'],
                 tunix_commit=git('rev-parse', 'HEAD', cwd=W / 'third_party/tunix'),
                 maxtext_file_sha256={f: sha(W / 'third_party/maxtext/src/maxtext' / f) for f in mt_files},
                 files={f: sha(W / f) for f in files},
                 runtime=dict(recipe=f'{REL}/eval/runtime/host_setup.sh', note='the PostTraining9.8k eval host recipe (same pins; tensorflow 2.20.0 / tensorflow-text 2.20.1)')),
  wandb=dict(entity='yec01764', project='gsm8k-grpo-maxtext-tunix', run_prefix='gemma4-rlzero-beta0-gsm8k-eval',
             runs='one per checkpoint: gemma4-rlzero-beta0-gsm8k-eval-<label>-<manifest_sha256[:8]>, logged from the controller'),
  inspection=dict(unit='each prompt variant\'s questions 0-7 run alone as its first job; the rest runs only after the automatic checks pass',
                  automatic_checks=['the generated prompt equals the manifest rendering', 'no stop token inside the sliced completion',
                                    'finish_reason stop carries a stop token id; length means exactly 6,144 tokens', 'extraction flags consistent'],
                  report='results/<label>/inspection-<dataset>.json and .md'),
  inputs_sha256={str(protocol.GSM8K_TEST): sha(protocol.GSM8K_TEST), str(protocol.TOKENIZER_DIR / 'tokenizer.json'): sha(protocol.TOKENIZER_DIR / 'tokenizer.json'),
                 str(protocol.TOKENIZER_DIR / 'tokenizer_config.json'): sha(protocol.TOKENIZER_DIR / 'tokenizer_config.json'),
                 str(protocol.MATH500): sha(protocol.MATH500), str(score.MATHVERIFY_WORKER): sha(score.MATHVERIFY_WORKER)},
  outputs=dict(run_dir='/home/rebecca/gemma4-rlzero-beta0-gsm8k-eval-20261023', bucket_prefix='gs://rebecca_east5/afterpretraining/evaluations/gemma4-rlzero-beta0-gsm8k-eval-20261023',
               note='per job: results/<label>/jobs/<job>.{raw,scored}.jsonl + .meta.json (accelerator, decode batch); per variant: results/<label>/<dataset>/{generations.jsonl,summary.json}, uploaded create-once to the bucket prefix/<manifest_sha256[:12]>'),
  never=['publish to Hugging Face', 'copy across regions', 'stop running work of another run for capacity'])
out = EV / 'manifest-v2.json'
out.write_text(json.dumps(m, indent=2, ensure_ascii=False) + '\n')
(EV / 'manifest-v2.sha256').write_text(sha(out) + '  manifest-v2.json\n')
print(sha(out), m['prompts'], m['prompt']['max_prompt_tokens'], m['checkpoints'][0]['expected_metadata_sha256'][:12])
