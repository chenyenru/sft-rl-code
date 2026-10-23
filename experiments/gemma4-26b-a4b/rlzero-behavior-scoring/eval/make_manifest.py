"""Write eval/manifest-v1.json of the base-scorer KL run (run with the supervisor venv)."""
import hashlib, json, subprocess, sys
from pathlib import Path
EV = Path(__file__).resolve().parent
W = EV.parents[3]
REL = 'experiments/gemma4-26b-a4b/rlzero-behavior-scoring'
sys.path.insert(0, str(EV))
import protocol
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
git = lambda *a, cwd=W: subprocess.run(['git', *a], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()
cat = lambda uri: subprocess.run(['gcloud', 'storage', 'cat', uri], check=True, capture_output=True).stdout
BASE = 'gs://rebecca_east5/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0'
OLD = Path('/home/rebecca/gemma4-behavior-scoring-east5-20261016')
doc, body = protocol.build_prompts()
mt_files = ['layers/attention_op.py', 'layers/attentions.py', 'inference/offline_engine.py', 'inference/maxengine/maxengine.py', 'inference/kvcache.py',
            'inference/inference_utils.py', 'models/gemma4.py', 'common/checkpointing.py', 'configs/base.yml', 'configs/models/gemma4-26b.yml',
            'utils/maxtext_utils.py', 'configs/types.py']
files = [f'{REL}/eval/{n}' for n in ('protocol.py', 'runner.py', 'subset.json', 'runtime/host_setup.sh')] + [f'{REL}/worker/chat-template.jinja', f'{REL}/worker/tracked_entry.py']
lay = lambda hosts, ld, fsdp, pdbs: dict(hosts=hosts, local_devices=ld, ep=4, tp=2, fsdp=fsdp, pdbs={s: [pdbs] for s in protocol.SETS})
old_checks = json.loads((OLD / 'scoring-checks.json').read_text())
m = dict(
  manifest='gemma4-26b-a4b-rlzero-behavior-scoring', version=1, written_at='2026-10-23',
  status='PINNED: method, scorer, sets, buckets and evaluator files',
  purpose=('KL(generator || base) of the KL-off (beta=0) RL-Zero r1 s233 and the KL-on RL-Zero s233 on their own fork samples (rlzero-behavior-sampling), '
           'the last stage of the full KL-off evaluation (user 2026-10-23: "Greedy first, then sampling, then KL").'),
  jobman_experiment='gemma4-rlzero-behavior-scoring-20261023',
  method_base=dict(experiment='gemma4-behavior-scoring-east5-20261016', manifest='protocol-v3', note='tier-2 scoring: teacher-forced prefill with return_prompt_logp; KL = mean(log p_gen - log p_scorer) on the generator\'s own samples; self-check on the scorer\'s own samples (mean |diff| <= 0.05 nats/token, corr >= 0.99); base on its own samples as the numerical floor',
                   previous_base_self_check=old_checks.get('base')),
  checkpoints=[dict(label='base', optimizer_step=0, model='google/gemma-4-26B-A4B@24548b62aa021d562695c04aaf7758a1ea47990b', uri=BASE, item='items',
                    load_parameters_path=BASE + '/items', checkpoint_metadata=BASE + '/_CHECKPOINT_METADATA',
                    expected_metadata_sha256=hashlib.sha256(cat(BASE + '/_CHECKPOINT_METADATA')).hexdigest(), restore_overrides=[],
                    note='the base both RL-Zero runs start from (OCDBT + zarr3; loaded with MaxText defaults, as the PostTraining9.8k eval loaded it on this fork)')],
  checkpoint_commit_rule='_CHECKPOINT_METADATA equal to expected_metadata_sha256 and <uri>/items/_METADATA exists',
  sets=dict(order=list(protocol.SETS),
            fork=dict(source=str(protocol.SAMPLING_RUN), rule='scorable once the sampling stream is final (results/<generator>/<key>/summary.json); inputs are its collected job npz (sha256 checked against the job meta) and scored rows'),
            v6base=dict(source=str(protocol.V6_RUN / 'results/base'), v6_manifest=protocol.V6_MANIFEST,
                        rule='the base model\'s own v6 samples (old runtime cc79eb8b + behavior_sampling v6), read by exact object + generation from the us-east5 bucket, sha256 checked')),
  floor_note=('The numerical floor is the base scoring its OWN v6 samples. Those were generated on the old runtime (cc79eb8b + the v6 patch), so this '
              'floor also contains cross-code numerics (prefill on the fork vs incremental decode on the old runtime); it is an upper bound of the '
              'same-code floor. The KL-off and KL-on generators were both sampled on the fork.'),
  self_check=dict(set=protocol.SELF_CHECK_SET, question='first subset question (9), 8 samples', criteria='mean |scored - saved| <= 0.05 nats/token and corr >= 0.99',
                  gate='no other set is scored until it passes'),
  prompt=dict(template_sha256=sha(protocol.TEMPLATE), tokenizer_json_sha256=sha(protocol.TOKENIZER_DIR / 'tokenizer.json'),
              note='prompts are re-rendered with the sampling run\'s protocol (identical file); the runner asserts the v6 shards\' stored prompts equal them'),
  prompts=dict(sha256=hashlib.sha256(body).hexdigest(), bytes=len(body)),
  decoding=dict(stop_token_ids=[1, 106], note='prefill only; no generation'),
  engine=dict(kind="MaxText OfflineEngine (this repo's fork); MaxEngine.prefill(return_prompt_logp=True)", precision='bfloat16 weights/activations; log-probs fp32',
              max_prefill_predict_length=8192, buckets=[1024, 1536, 2048, 3072, 4096, 6144, 8192], pipeline=4,
              maxtext_overrides=['model_name=gemma4-26b', 'use_multimodal=false', 'scan_layers=false', 'tokenizer_path={tokenizer_dir}',
                                 'load_parameters_path={load_parameters_path}', 'attention=dot_product', 'sparse_matmul=true', 'megablox=true',
                                 'dtype=bfloat16', 'weight_dtype=bfloat16', 'ici_fsdp_parallelism={fsdp}', 'ici_expert_parallelism={ep}',
                                 'ici_tensor_parallelism={tp}', 'allow_split_physical_axes=true', 'num_vocab_tiling=16', 'per_device_batch_size={pdbs}',
                                 'skip_jax_distributed_system=true', 'max_prefill_predict_length={prefill}', 'max_target_length={target}',
                                 'decode_sampling_strategy=greedy', 'return_log_prob=true', 'async_checkpointing=false', 'quantize_kvcache=false'],
              layouts={'v5p-64': lay(8, 4, 4, 0.5), 'v6e-32': lay(8, 4, 4, 0.5), 'v5p-32': lay(4, 4, 2, 0.5), 'v5p-16': lay(2, 4, 1, 0.5), 'v6e-8': lay(1, 8, 1, 0.5)},
              accelerator_preference=['v5p-64', 'v6e-32', 'v5p-32', 'v5p-16', 'v6e-8'],
              layouts_note=('per-host parts (4 chips, ep2 x tp2, decode batch 2) on multi-host slices, canary first (the supervisor\'s PER_HOST); every '
                            'bucket is compiled at start so an out-of-memory fails before any job. Last time v6e was excluded for whole-slice scoring '
                            '(8,192-token prefill logits + log-softmax ~17 GB beside the weights on 32 GB chips); per host with tp2 the logits are split '
                            'over 2 chips, and the canary decides.')),
  capacity=dict(pool_file='/home/rebecca/grpo-gsm8k-20260912/pt98k-rlvr-20261020/pool.json', pool_run='KL', pool_accelerators=['v5p-64', 'v6e-32', 'v5p-32'],
                pool_min_remaining_questions=8, zones=['us-east5-a', 'us-east5-b', 'us-east5-c'],
                rule='after EVAL and SAMP in the us-east5 pool priority (user: "Greedy first, then sampling, then KL"); never stops running work; one pool slot at a time'),
  queue_order=[['base', s] for s in protocol.SETS],
  protocol_summary='base scorer, teacher-forced prefill log-probs of every completion token of the RL-Zero s233 fork samples (KL-off r1, KL-on; 4 keys x 200 x 8) and of the base\'s own v6 samples (self-check, floor)',
  evaluator=dict(repo='chenyenru/sft-rl-code', branch='rlzero-behavior-sampling', worktree=str(W), maxtext_commit=git('rev-parse', 'HEAD', cwd=W / 'third_party/maxtext'),
                 tunix_commit=git('rev-parse', 'HEAD', cwd=W / 'third_party/tunix'),
                 maxtext_file_sha256={f: sha(W / 'third_party/maxtext/src/maxtext' / f) for f in mt_files}, files={f: sha(W / f) for f in files}),
  wandb=dict(entity='yec01764', project='gemma4-behavior-scoring', run_prefix='gemma4-rlzero-scoring'),
  inputs_sha256={str(protocol.DATA['gsm8k'][0]): protocol.DATA['gsm8k'][1], str(protocol.DATA['math500'][0]): protocol.DATA['math500'][1],
                 str(protocol.TOKENIZER_DIR / 'tokenizer.json'): sha(protocol.TOKENIZER_DIR / 'tokenizer.json'),
                 str(protocol.TOKENIZER_DIR / 'tokenizer_config.json'): sha(protocol.TOKENIZER_DIR / 'tokenizer_config.json')},
  outputs=dict(run_dir='/home/rebecca/gemma4-rlzero-behavior-scoring-20261023',
               bucket_prefix='gs://rebecca_east5/afterpretraining/evaluations/gemma4-rlzero-behavior-scoring-20261023',
               note='per job: results/base/jobs/<job>.{raw,scored}.jsonl, .npz (logp, saved, offsets), .meta.json; per set: results/base/<set>/{scores.jsonl,summary.json}; npz + summaries uploaded create-once'),
  never=['publish to Hugging Face', 'copy across regions', 'stop running work of another run for capacity'])
out = EV / 'manifest-v1.json'
out.write_text(json.dumps(m, indent=2, ensure_ascii=False) + '\n')
(EV / 'manifest-v1.sha256').write_text(sha(out) + '  manifest-v1.json\n')
print(sha(out), m['prompts']['sha256'][:12], m['checkpoints'][0]['expected_metadata_sha256'][:12])
