"""AIME 2026 gap check: how much of the gap between the best E4B SFT checkpoint and gemma-4-E4B-it is protocol, how much model.

User 2026-11-29: "Build the gap check". The best SFT checkpoint of Gemma 4 E4B base (full-fp32w-lr6e-5 epoch 3, update 606)
scores 2.5% avg@16 on AIME 2026 under e4b-openr1-math-benchmarks-v1 @ c2eeacf (SFT prompt, temperature 0.6, top_p 0.95, 16,384
new tokens; 62% of its samples hit the limit). google/gemma-4-E4B-it @ ee0ef60 scored 48.54% avg@16 (233/480) in the 2026-10-25
reference run (native chat template with thinking, MathArena's boxed-integer instruction, temperature 1.0, top_p 0.95, top_k 64,
32,768 tokens; no sample hit the cap). The five runs of RUNS separate token limit, sampling and prompt from the model:

  #  run          model                                   prompt                         sampling                new tokens
  1  it-32k-t1    gemma-4-E4B-it @ ee0ef60 (no conversion) chat template, thinking, MathArena  t 1.0, top_p .95, top_k 64  32,768
  2  it-16k-t1    gemma-4-E4B-it                           as 1                           as 1                    16,384
  3  it-16k-t06   gemma-4-E4B-it                           as 1                           t 0.6, top_p .95        16,384
  4  sft-32k-t1   SFT ep3 (update 606, converted)          the pinned SFT prompt          t 1.0, top_p .95, top_k 64  32,768
  5  sft-32k-t06  SFT ep3                                  the pinned SFT prompt          t 0.6, top_p .95        32,768

Each run is the 30 AIME 2026 problems of the pinned benchmarks.jsonl x 16 samples. Order 1, 4, 5, 2, 3: run 1 reproduces the
reference first and validates the harness; the others start only when its score under the reference run's own scorer
(aggregate.py "strict": last boxed integer of the final answer) is within VALIDATION_TOLERANCE samples of 233/480 (else they are
HELD and the controller exits; `accept "<why>"` releases them). Every reported score is Math-Verify (eval/grade.py).

Protocols: each run has its own protocol.json (gap_check/protocols/<run>.json, written by `build` from the pinned files), whose
SHA-256 names its output prefix gs://rebecca_east5/gemma4-e4b-openr1-sftrl/eval/<sha12>/<run>. Against the pinned protocol only
these change: benchmarks (AIME 2026 only, built on the host by TRANSFORM from the pinned file), chunks (16), sampling
(temperature, top_k, max_tokens), engine.max_model_len (34,816 for 32,768 new tokens: the longest SFT prompt is 964 tokens, the
reference IT run used 34,816 on the same engine) and, for the IT runs, the model (the Hugging Face snapshot, files SHA-256 checked;
key "it"), prompt (gap_check/generate_it.py: the snapshot's chat template), stop tokens (<eos>, <turn|>) and the scoring text (the
final response after the thought channel). Runtime (vllm-torchtpu 0.29.0), other engine settings, conversion of the SFT
checkpoint and grading (eval/grade.py: Math-Verify) are the pinned protocol's. The SFT runs' generate.py is the pinned one (run 5)
or the pinned one with only top_k added (run 4, the decoding diagnostic's patch).

Placement and machinery: controller/eval_60k.py by import (claim, setup, per-chip vLLM engines, release, orphans), with this
experiment's clone (<pin>-gap-check), runtime and units (e4bgapchk-*), and its own host files staged with SHA-256 checks:
gap_check/engine.sh (one engine per chip: SFT conversion or IT snapshot, generate, grade), it_snapshot.py and aggregate.py, and
per run protocol.json, generate.py and benchmarks.jsonl. One us-east5-a v5p-32 or v5p-16 at a time (not v5p-64, not v6e), only
on slots that are unowned or this experiment's own, never as a pool member; released when nothing is ready.

  gap_check.py build        write gap_check/protocols/*.json and gap_check/suite.json from the pinned files (offline)
  gap_check.py register     Jobman experiment (run with ~/.venvs/jobman-v4/bin/python)
  gap_check.py labels       read-only: each run's protocol, output prefix, checkpoint, engine settings, status
  gap_check.py candidates   dry run of the capacity step (probes READY slots over SSH; claims nothing)
  gap_check.py run          the controller loop (systemd user unit gemma4-e4b-aime-gap-check.service)
  gap_check.py report       read-only: the table of the five runs, the 2.5% baseline and the 48.54% reference
  gap_check.py accept WHY   with the controller stopped: let the HELD runs start although run 1 missed the reference
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decoding_diag as diag  # noqa: E402  (file_command, pinned, expected_generate; imports eval_60k as diag.base)

base = diag.base
sweep = base.sweep
FILES = HERE / 'gap_check'
PROTOCOL_DIR = FILES / 'protocols'
SUITE_PATH = FILES / 'suite.json'
GENERATE_IT_PATH = FILES / 'generate_it.py'
HOST_FILES = ('engine.sh', 'it_snapshot.py', 'aggregate.py')   # staged into <clone>/<eval>/gap-check/
EXP = 'gemma4-e4b-aime-gap-check'
RUNS_DIR = sweep.HERE / 'runs'
RUN_DIR = RUNS_DIR / EXP
UNIT = 'e4bgapchk'
ACCELERATORS = ('v5p-32', 'v5p-16')   # us-east5-a only (base.ZONE); not v5p-64 (the 26K sweep's) and not v6e
PINNED_PROTOCOL_SHA = '062355133fcc9d3ac63f250a48308183733bc04fbb66601e060808e27bd47805'
PINNED_BENCHMARKS_SHA = '8da40158ce23e7ff85c1b4645c8d53480562f0139019bf5001c8c6842d196acc'
PROBLEMS, SAMPLES, CHUNKS = 30, 16, 16
RESCORE_CAP = 16384   # every 32,768-token run is also scored as if cut here (the pinned protocol's limit)
AGGREGATE_TIMEOUT = 900   # seconds for aggregate.py on host 0 (eval_60k's cap)
DEADLINE_FAILURE = 'eval attempt over 4 h'   # eval_60k's reason for an attempt past EVAL_DEADLINE (fail_eval below)
LOCKED_EXIT = 75   # another controller process holds run.lock (retryable for systemd)
INTERRUPTED_LAUNCH = 'controller restarted during eval launch'   # eval_60k's reason too
# TPU VM states in which nothing runs any more (final, not transitional: STOPPING and DELETING may still have running engines)
DEAD_STATES = ('PREEMPTED', 'TERMINATED', 'STOPPED')
# Longest AIME 2026 prompt in tokens (base tokenizer @ 11b8250e, measured offline 2026-11-29): SFT prompt (shared_format.prompt_ids)
# 964; IT user turn (instruction + problem) 364 before the chat template's few tokens. generate_it.py checks the IT prompts again.
MAX_PROMPT_TOKENS = dict(sft=964, it=364)

# The run table, in run order. model "it": google/gemma-4-E4B-it with its chat template and MathArena's instruction (IT below);
# model "sft": the SFT checkpoint (SFT below) with the pinned SFT prompt. top_k None: not set (the pinned generator has none).
# Engine settings other than max_model_len stay the pinned protocol's (max_num_seqs 64, max_num_batched_tokens 8192, HBM 0.85,
# prefix caching off); every run's protocol records them.
RUNS = (
    dict(no=1, run='it-32k-t1', model='it', temperature=1.0, top_p=0.95, top_k=64, max_tokens=32768, max_model_len=34816),
    dict(no=4, run='sft-32k-t1', model='sft', temperature=1.0, top_p=0.95, top_k=64, max_tokens=32768, max_model_len=34816),
    dict(no=5, run='sft-32k-t06', model='sft', temperature=0.6, top_p=0.95, top_k=None, max_tokens=32768, max_model_len=34816),
    dict(no=2, run='it-16k-t1', model='it', temperature=1.0, top_p=0.95, top_k=64, max_tokens=16384, max_model_len=18560),
    dict(no=3, run='it-16k-t06', model='it', temperature=0.6, top_p=0.95, top_k=None, max_tokens=16384, max_model_len=18560),
)
RUN_ORDER = tuple(spec['run'] for spec in RUNS)
RUN_BY_NAME = {spec['run']: spec for spec in RUNS}
VALIDATION_RUN = 'it-32k-t1'
# |strict correct - 233| in samples (10 points of 480): about 4 sampling SDs of a paired difference on these 30 problems.
# Counts, not float accuracies: 281/480 is exactly 10 points away and passes.
VALIDATION_TOLERANCE = 48

REFERENCE_MANIFEST = Path('/home/chenyenru/jobman-controller/experiments/gemma4-e4b-it-aime26-repro-20261025/code/manifest.json')
# The 2026-10-25 reference run (AGENTS.md "AIME 2026 instruction-tuned reference"; supervisor-status.json "final" of the run in
# the sibling jobman-controller checkout). Its scorer: the last boxed integer 0..999 of the final answer (strict parse, not
# Math-Verify); 24 samples had no parsable answer.
REFERENCE = dict(name='E4B-it reference (2026-10-25)', correct=233, samples=480, accuracy=233 / 480, pass_at_n=25 / 30,
                 truncated=0.0, mean_completion_tokens=5733.770833333333, extraction_failures=24, max_tokens=32768,
                 sampling='t 1.0, top_p 0.95, top_k 64', prompt='chat template, thinking, MathArena instruction',
                 source='jobman-controller/experiments/gemma4-e4b-it-aime26-repro-20261025/supervisor-status.json (final)')
IT_FILES = {   # the reference manifest's model.files without README.md
    'chat_template.jinja': '0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5',
    'config.json': '33b10c02df3c2e8536cf323d29d53262aaa2f4d11dbe19bc729373fbe90295d4',
    'generation_config.json': 'd4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de',
    'model.safetensors': 'cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503',
    'processor_config.json': '32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c',
    'tokenizer.json': 'cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f',
    'tokenizer_config.json': '9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633',
}
IT = dict(
    repo='google/gemma-4-E4B-it', revision='ee0ef6023621cff504d758262d4e04895a5af4a2', files=IT_FILES, bytes=16024822159,
    allow_patterns=['*.json', '*.safetensors', '*.model', '*.jinja', '*.txt'],   # eval/host_setup.sh's for the base snapshot
    download='on the TPU host, huggingface_hub.snapshot_download(token=False) as eval/host_setup.sh fetches the base snapshot; '
             'every file of files checked against its SHA-256 (controller/gap_check/it_snapshot.py)',
    chat_template_kwargs={'enable_thinking': True},
    instruction='Put your final answer within \\boxed{}.\nThe answer is an integer between 0 and 999 inclusive.',
    instruction_source='the reference run gemma4-e4b-it-aime26-repro-20261025 (code/manifest.json protocol.instruction: '
                       'eth-sri/matharena @ e921f1a configs/competitions/aime/aime_2026.yaml "instruction")',
    user_turn='instruction + "\\n\\n" + problem (MathArena runner default), the only message; no system text of our own (the '
              'template renders the <|think|> system line)',
    bos_token='<bos>', eos_token='<eos>', think_token='<|think|>', thought_open='<|channel>', thought_close='<channel|>',
    stop_tokens=['<eos>', '<turn|>'],
    final_response='the completion after the last <channel|> (the thought channel close), cut at any later <|channel>; with no '
                   '<channel|>, the completion before the first <|channel> (empty when the thought opened and never closed)')
IT_STOP_TOKEN_IDS = [1, 106]   # <eos>, <turn|> (Gemma 4 vocabulary)
IT_MODEL_ID = f'hf://{IT["repo"]}@{IT["revision"]}'
# The SFT checkpoint: the 26K sweep label full-fp32w-lr6e-5-ep3, resolved read-only from the sweep's state with
# supervisor.Supervisor.eval_checkpoint's own rule (configure); it must be update SFT_UPDATE and match the sweep eval's record.
SFT_LABEL, SFT_RUN, SFT_UPDATE = 'full-fp32w-lr6e-5-ep3', 'full-fp32w-lr6e-5', 606
SWEEP_STATE = RUNS_DIR / 'gemma4-e4b-openr1-sftrl-20261112' / 'supervisor-state.json'
BASELINE_RESULT = RUNS_DIR / 'gemma4-e4b-openr1-sftrl-20261112' / 'results' / f'eval-{SFT_LABEL}.json'

STAGED = {}      # set by configure(): HOST_FILES and each run's protocol.json / generate.py, the bytes checked at startup
PROTOCOLS = {}   # set by configure(): run -> dict(sha, protocol, generate_sha)
SFT = {}         # set by configure(): checkpoint

# argv: pinned benchmarks.jsonl, output path, samples. Keeps the aime26 rows in file order with idx renumbered 0..29 and n=samples.
# The same program builds the file locally (build, tests) and on the host (stage), so both give identical bytes.
TRANSFORM = r'''
import json, sys
src, dst, samples = sys.argv[1], sys.argv[2], int(sys.argv[3])
out = []
with open(src, encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        if row['source'] == 'aime26':
            out.append(dict(row, idx=len(out), n=samples))
assert len(out) == 30, len(out)
with open(dst, 'w', encoding='utf-8') as f:
    f.write(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in out))
'''


def sha256(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def encode(obj) -> bytes:
  return (json.dumps(obj, indent=1, ensure_ascii=False) + '\n').encode()


def runtime_key(protocol):
  return hashlib.sha256(json.dumps(protocol['runtime'], sort_keys=True).encode()).hexdigest()[:16]


def transformed_benchmarks(source: bytes) -> bytes:
  with tempfile.TemporaryDirectory() as tmp:
    src, dst = Path(tmp) / 'in.jsonl', Path(tmp) / 'out.jsonl'
    src.write_bytes(source)
    subprocess.run([sys.executable, '-I', '-c', TRANSFORM, str(src), str(dst), str(SAMPLES)], check=True)
    return dst.read_bytes()


def generator_bytes(spec) -> bytes:
  """The run's generate.py: generate_it.py for the IT model; the pinned one for SFT, with top_k added when the run sets it."""
  if spec['model'] == 'it':
    return GENERATE_IT_PATH.read_bytes()
  return diag.expected_generate() if spec['top_k'] is not None else diag.pinned('generate.py')


def out_prefix(run, protocol_sha):
  return f'{sweep.SWEEP["prefix"]}/eval/{protocol_sha[:12]}/{run}'


def build_protocol(spec, source: bytes, bench: bytes) -> bytes:
  """The run's protocol: the pinned protocol with only the run's intended fields changed (module docstring)."""
  p = json.loads(source)
  it = spec['model'] == 'it'
  generate = generator_bytes(spec)
  pinned_sampling = p['sampling']
  if spec['max_tokens'] + MAX_PROMPT_TOKENS[spec['model']] + 64 > spec['max_model_len']:
    raise ValueError(f'{spec["run"]}: max_model_len {spec["max_model_len"]} leaves no room for the prompt')
  sampling = dict(pinned_sampling, temperature=spec['temperature'], top_p=spec['top_p'], max_tokens=spec['max_tokens'])
  if spec['top_k'] is not None:
    sampling['top_k'] = spec['top_k']
  engine = dict(p['engine'], max_model_len=spec['max_model_len'])
  changes = ['benchmarks: AIME 2026 only (the 30 aime26 rows of the pinned benchmarks.jsonl, n=16, as pinned)', f'chunks: {CHUNKS}']
  changes += [f'sampling.{k}: {sampling[k]} (pinned {pinned_sampling.get(k, "unset")})' for k in ('temperature', 'top_p', 'top_k',
                                                                                                   'max_tokens')
              if sampling.get(k) != pinned_sampling.get(k)]
  if engine['max_model_len'] != p['engine']['max_model_len']:
    longest = (f'the longest SFT prompt ({MAX_PROMPT_TOKENS["sft"]} tokens)' if not it else
               f'the longest IT user turn ({MAX_PROMPT_TOKENS["it"]} tokens before the chat template)')
    changes.append(f'engine.max_model_len: {engine["max_model_len"]} (pinned {p["engine"]["max_model_len"]}): room for {longest} + '
                   f'{spec["max_tokens"]} new tokens; the reference IT run served 32,768 new tokens with 34,816 on the same engine')
  model = (f'SFT checkpoint {SFT_LABEL} (26K sweep run {SFT_RUN}, update {SFT_UPDATE}), resolved from the sweep state with '
           'supervisor.Supervisor.eval_checkpoint and converted as eval/convert.py (pinned)')
  if it:
    sampling['stop_token_ids'] = IT_STOP_TOKEN_IDS
    engine['generation_config'] = ('vllm (the snapshot generation_config.json sampling defaults are ignored); stop at '
                                   'sampling.stop_token_ids (<eos>, <turn|>) plus any eos_token_id of that file (generate_it.py)')
    model = f'{IT["repo"]} @ {IT["revision"]}: the Hugging Face snapshot as downloaded, no conversion'
    p['prompt'] = ('the snapshot\'s own chat template (tokenizer.apply_chat_template as text, add_generation_prompt=True, '
                   'it.chat_template_kwargs enable_thinking=True; tokenized without added special tokens) over one user turn = '
                   'it.instruction + "\\n\\n" + problem, as the 2026-10-25 reference run gemma4-e4b-it-aime26-repro-20261025 '
                   '(controller/gap_check/generate_it.py)')
    p['scoring'] = ('eval/grade.py (pinned, unchanged) on each sample\'s text, which generate_it.py sets to the final response '
                    '(it.final_response; full_text keeps the whole completion): correct = Math-Verify on its last \\boxed{} '
                    'against the AIME answer (shared_format.grade_math; its format-valid flag is the SFT format and does not '
                    'apply here); answer-extraction failure = no \\boxed{} in the final response (counted wrong); reported by '
                    'controller/gap_check/aggregate.py: avg@16 with its standard error over problems, pass@16, truncation rate, '
                    'completion tokens, extraction failures, thought-channel counts'
                    + (f', and avg@16 with every sample longer than {RESCORE_CAP} tokens counted wrong'
                       if spec['max_tokens'] > RESCORE_CAP else ''))
    p['conversion'] = (f'none: {IT["repo"]} @ {IT["revision"]} served as downloaded on the host, every file of it.files '
                       'SHA-256 checked (controller/gap_check/it_snapshot.py)')
    p['it'] = IT
    changes += ['model: ' + model, 'prompt: the chat template with thinking and MathArena\'s instruction',
                'sampling.stop_token_ids: [1, 106] (<eos>, <turn|>)', 'engine.generation_config text', 'scoring: final response',
                'conversion: none']
  derived = transformed_benchmarks(bench)
  p['schema'] = f'e4b-aime26-gap-check-{spec["run"]}-v1'
  p['decided'] = dict(
      date='2026-11-29',
      request='user 2026-11-29: "Build the gap check": how much of the AIME 2026 gap between the best SFT checkpoint (2.5% '
              'avg@16 under e4b-openr1-math-benchmarks-v1) and google/gemma-4-E4B-it (48.54% avg@16 in the 2026-10-25 '
              'reference run) is protocol (token limit, sampling, prompt) and how much is model',
      run=dict(no=spec['no'], name=spec['run'], order=RUN_ORDER.index(spec['run']) + 1, of=len(RUNS)),
      derived_from=f'e4b-openr1-math-benchmarks-v1 @ {base.PIN[:7]} (protocol.json sha256 {PINNED_PROTOCOL_SHA})',
      changes=changes, model=model,
      generate_py=('controller/gap_check/generate_it.py' if it else
                   'the pinned eval/generate.py' + (' with only top_k added to SamplingParams' if spec['top_k'] is not None else '')),
      generate_py_sha256=sha256(generate),
      placement='us-east5-a v5p-32 or v5p-16, one engine per chip (4 per host; controller/eval_60k.py launcher with '
                'controller/gap_check/engine.sh), not the one engine per host that engine.placement describes; chunk c goes to '
                'engine c % engines',
      reported='controller/gap_check/aggregate.py on host 0 from the graded chunks')
  p['benchmark_order'] = ['aime26']
  p['benchmarks'] = {'aime26': p['benchmarks']['aime26']}
  p['dataset'] = (f'gap-check/<run>/benchmarks.jsonl in the host clone\'s eval directory, built there from the pinned file (sha256 '
                  f'{PINNED_BENCHMARKS_SHA}, read from the clone\'s git objects) by controller/gap_check.py TRANSFORM: the 30 '
                  f'aime26 rows in file order, idx renumbered 0..29, n={SAMPLES}')
  p['benchmarks_sha256'] = sha256(derived)
  p['chunks'] = CHUNKS
  p['chunk_rule'] = (f'problem i (benchmarks.jsonl order) is in chunk i % {CHUNKS}; engine w = 4 * host + chip of a slice with E '
                     'engines (4 per host) takes chunks c with c % E == w; a chunk is done when <out>/chunk-NN.json exists '
                     '(create-once, uploaded after its .jsonl.gz)')
  p['sampling'] = sampling
  p['engine'] = engine
  return encode(p)


def build_files():
  """{path: bytes} of every file `build` writes: one protocol per run and the suite index."""
  source = diag.pinned('protocol.json')
  if sha256(source) != PINNED_PROTOCOL_SHA:
    raise ValueError('pinned protocol.json does not match its SHA-256')
  bench = diag.pinned('benchmarks.jsonl')
  if sha256(bench) != PINNED_BENCHMARKS_SHA:
    raise ValueError('pinned benchmarks.jsonl does not match its SHA-256')
  files, suite = {}, []
  for spec in RUNS:
    data = build_protocol(spec, source, bench)
    files[PROTOCOL_DIR / f'{spec["run"]}.json'] = data
    suite.append(dict(spec, protocol_sha256=sha256(data), out=out_prefix(spec['run'], sha256(data)),
                      generate_py_sha256=json.loads(data)['decided']['generate_py_sha256']))
  files[SUITE_PATH] = encode(dict(schema='e4b-aime26-gap-check-suite-v1', experiment=EXP, pin=base.PIN,
                                  pinned_protocol_sha256=PINNED_PROTOCOL_SHA, validation_run=VALIDATION_RUN,
                                  validation_tolerance=VALIDATION_TOLERANCE, runs=suite))
  return files


class SweepView:
  """Just enough of a sweep Supervisor for supervisor.Supervisor.eval_checkpoint, over a read-only copy of the sweep's state."""
  train_rows = sweep.Supervisor.train_rows

  def __init__(self, state):
    self.state = state


def resolve_checkpoint(path=None):
  """The SFT checkpoint URI by the sweep supervisor's own rule, read-only from its state; ValueError unless it is saved, is update
  SFT_UPDATE, and equals the checkpoint the sweep's own eval of SFT_LABEL recorded."""
  state = json.loads((SWEEP_STATE if path is None else path).read_text())
  run = state['runs'][SFT_RUN]
  if not all(type(run.get(k)) is int and run[k] > 0 for k in ('mpu', 'updates')):   # noqa: E721  ("4" * 606 is a str)
    raise ValueError(f'{SFT_RUN} has no positive integer mpu and updates')
  got = sweep.Supervisor.eval_checkpoint(SweepView(state), SFT_LABEL)
  if got is None:
    raise ValueError(f'{SFT_LABEL} is not saved in {SWEEP_STATE}')
  uri = got[0]
  if uri != f'{sweep.SWEEP["prefix"]}/{run["output"]}/{SFT_RUN}/checkpoints/{SFT_UPDATE * run["mpu"]}/model_params':
    raise ValueError(f'{SFT_LABEL} resolves to {uri}, not update {SFT_UPDATE}')
  recorded = ((state.get('evals') or {}).get(SFT_LABEL) or {}).get('checkpoint')
  if recorded != uri:
    raise ValueError(f'{SFT_LABEL} resolves to {uri} but the sweep eval recorded {recorded}')
  return uri


def configure():
  base.EXP = EXP
  base.LABELS = RUN_ORDER
  base.RUN_DIR = RUN_DIR
  base.ACCELERATORS = ACCELERATORS
  base.configure()   # reads the pinned protocol and points sweep's paths, labels and runtime at this experiment
  if sweep.EVAL_SHA != PINNED_PROTOCOL_SHA:
    raise ValueError('pinned protocol SHA-256 changed')
  files = build_files()
  for path, data in files.items():
    if not path.exists() or path.read_bytes() != data:
      raise ValueError(f'{path} differs from what `build` writes from the pinned files; rerun build')
  protocols, staged = {}, {name: (FILES / name).read_bytes() for name in HOST_FILES}
  for spec in RUNS:
    data = files[PROTOCOL_DIR / f'{spec["run"]}.json']
    protocol, generate = json.loads(data), generator_bytes(spec)
    if runtime_key(protocol) != sweep.EVAL_KEY:   # same eval venv as the pinned protocol
      raise ValueError(f'{spec["run"]}: runtime differs from the pinned protocol')
    if sha256(generate) != protocol['decided']['generate_py_sha256']:
      raise ValueError(f'{spec["run"]}: generate.py differs from the one its protocol records')
    protocols[spec['run']] = dict(sha=sha256(data), protocol=protocol, generate_sha=sha256(generate))
    staged[spec['run']] = {'protocol.json': data, 'generate.py': generate}
  checkpoint = resolve_checkpoint()
  STAGED.clear()
  STAGED.update(staged)
  PROTOCOLS.clear()
  PROTOCOLS.update(protocols)
  SFT.clear()
  SFT['checkpoint'] = checkpoint
  sweep.EVAL_SHA = sha256(files[SUITE_PATH])   # the state's identity: this run table (eval_60k refuses a state of another)
  sweep.UNIT = UNIT


def benchmarks_command(src: str, destination: str, want: str) -> str:
  """Shell code that makes `destination` the run's benchmarks.jsonl, built by TRANSFORM from the pinned file as stored in the
  clone's git objects."""
  q = shlex.quote
  pinned_copy, staging = destination + '.pinned', destination + '.staging'
  return (f'if ! echo {q(want + "  " + destination)} | sha256sum --check --status; then '
          f'git -C {q(src)} show {q(f"{base.PIN}:{base.REL_EVAL}/benchmarks.jsonl")} > {q(pinned_copy)}; '
          f'echo {q(PINNED_BENCHMARKS_SHA + "  " + pinned_copy)} | sha256sum --check --status; '
          f'python3 -I -c {q(TRANSFORM)} {q(pinned_copy)} {q(staging)} {SAMPLES}; '
          f'echo {q(want + "  " + staging)} | sha256sum --check --status; '
          f'mv {q(staging)} {q(destination)}; rm -f {q(pinned_copy)}; fi')


def summary_error(summary, label, checkpoint):
  """Why aggregate.py's summary is not a complete result of this run, or None."""
  spec, want_sha = RUN_BY_NAME[label], PROTOCOLS[label]['sha']
  cap = RESCORE_CAP if spec['max_tokens'] > RESCORE_CAP else 0
  if summary.get('label') != label or summary.get('kind') != spec['model'] or summary.get('protocol_sha256') != [want_sha]:
    return f'summary of {summary.get("label")} / {summary.get("kind")} / {summary.get("protocol_sha256")}, not this run'
  if (summary.get('problems'), summary.get('samples'), summary.get('samples_per_problem')) != (PROBLEMS, PROBLEMS * SAMPLES, SAMPLES):
    return f'summary covers {summary.get("problems")} problems / {summary.get("samples")} samples, not {PROBLEMS} x {SAMPLES}'
  if summary.get('length_short'):
    return f'{summary["length_short"]} samples stopped before {spec["max_tokens"]} tokens (max_model_len)'
  if not isinstance(summary.get('summary_sha256'), str):
    return 'summary.json was not read back'
  if bool(summary.get('rescore')) != bool(cap) or (cap and summary['rescore'].get('cap') != cap):
    return f'rescore {summary.get("rescore")!r} does not match the run (cap {cap})'
  if spec['model'] == 'sft' and summary.get('conversion_checkpoints') != [checkpoint]:
    return f'conversions of {summary.get("conversion_checkpoints")}, not {checkpoint}'
  if spec['model'] == 'it' and checkpoint != IT_MODEL_ID:
    return f'checkpoint {checkpoint}, not {IT_MODEL_ID}'
  if spec['model'] == 'it' and not isinstance((summary.get('strict') or {}).get('correct'), int):
    return 'no reference-scorer count (strict) for an IT run'
  if not 0 <= summary.get('accuracy', -1) <= 1:
    return f'accuracy {summary.get("accuracy")!r}'
  return None


class Supervisor(base.Supervisor):

  def __init__(self):
    super().__init__()
    recorded = self.state.setdefault('sft_checkpoint', SFT['checkpoint'])
    if recorded != SFT['checkpoint']:
      raise ValueError(f'state was started with SFT checkpoint {recorded}, not {SFT["checkpoint"]}')
    self.state.setdefault('validation', None)
    self.launching = None   # the run whose files stage() sends (set by start_eval)
    self.staged_hashes = None   # the host files the current launch staged on every host
    self.stranded = None    # unrecorded Jobman claims of this experiment; None until Jobman has answered (see wants_slot)

  def src(self):
    return f'{sweep.Supervisor.src(self)}-gap-check'

  def gap_dir(self):
    return f'{self.src()}/{base.REL_EVAL}/gap-check'

  def engine_script(self):
    return f'{self.gap_dir()}/engine.sh'

  def worker_script(self):
    return self.gap_dir()   # engine.sh's first argument: the directory holding <run>/ and the shared host files

  def eval_out(self, label):
    return out_prefix(label, PROTOCOLS[label]['sha'])

  def eval_checkpoint(self, label):
    spec = RUN_BY_NAME.get(label)
    if spec is None:
      return None
    return (IT_MODEL_ID if spec['model'] == 'it' else SFT['checkpoint']), False

  # ---------------------------------------------------------------- run order and the validation gate
  def validation_open(self):
    v = self.state.get('validation') or {}
    return v.get('status') == 'PASSED' or bool(v.get('accepted'))

  def eval_todo(self):
    """PENDING runs in run order; only the validation run until its result is within tolerance (or accepted)."""
    busy = {p.get('eval') for p in self.live()} | {p['eval'] for p in self.state.get('orphans', [])}
    evals, gate = self.state['evals'], self.validation_open()
    return [label for label in RUN_ORDER if label not in busy and evals[label]['status'] == 'PENDING'
            and (label == VALIDATION_RUN or gate) and self.eval_checkpoint(label)]

  def hold(self, why):
    for label in RUN_ORDER:
      entry = self.state['evals'][label]
      if label != VALIDATION_RUN and entry['status'] == 'PENDING':
        entry.update(status='HELD', held_reason=why)
    sweep.log(f'runs after {VALIDATION_RUN} HELD: {why}')

  def validate(self, record):
    """The gate: run 1's count under the reference run's own scorer against its 233/480. Deciding again on the same result
    (a finish repeated after a restart) changes nothing, so an `accept` stays."""
    strict = record['strict']
    previous = self.state.get('validation') or {}
    if previous.get('strict_correct') == strict['correct'] and previous.get('protocol_sha256') == record['protocol_sha256']:
      return
    difference = strict['correct'] - REFERENCE['correct']
    ok = abs(difference) <= VALIDATION_TOLERANCE
    self.state['validation'] = dict(
        status='PASSED' if ok else 'FAILED', protocol_sha256=record['protocol_sha256'], strict_correct=strict['correct'],
        strict_accuracy=strict['accuracy'], strict_parse_failures=strict['parse_failures'], reference_correct=REFERENCE['correct'],
        difference=difference, tolerance=VALIDATION_TOLERANCE, math_verify_accuracy=record['accuracy'], at=time.time())
    sweep.log(f'validation {"PASSED" if ok else "FAILED"}: {VALIDATION_RUN} {strict["correct"]}/{record["samples"]} under the '
              f'reference scorer vs {REFERENCE["correct"]}/{REFERENCE["samples"]} (difference {difference:+d}, tolerance '
              f'{VALIDATION_TOLERANCE}); Math-Verify avg@16 {record["accuracy"]:.4f}')
    if not ok:
      self.hold(f'{VALIDATION_RUN} scored {strict["correct"]}/{record["samples"]} under the reference scorer, {difference:+d} '
                f'from {REFERENCE["correct"]}; `gap_check.py accept "<why>"` releases them')

  def requeue_eval(self, p, label):
    if label and self.state['evals'][label]['status'] == 'DONE':
      p.pop('eval_failure', None)   # a stop or release after the result was committed: the result stands
      return
    super().requeue_eval(p, label)
    if label == VALIDATION_RUN and self.state['evals'][label]['status'] == 'FAILED' and not self.validation_open():
      self.hold(f'{VALIDATION_RUN} FAILED after {sweep.MAX_EVAL_FAILURES} attempts')

  def all_done(self):
    return all(entry['status'] in ('DONE', 'FAILED', 'HELD') for entry in self.state['evals'].values())

  # ---------------------------------------------------------------- launch
  def start_eval(self, p, label):
    self.launching = label
    try:
      super().start_eval(p, label)
    finally:
      self.launching = None

  def stage_commands(self, label):
    gap = self.gap_dir()
    run_dir = f'{gap}/{label}'
    files = STAGED[label]
    # benchmarks first: its git read and checks are the steps that can fail, and they leave every file as it was
    return (['set -e', f'mkdir -p {shlex.quote(run_dir)}',
             benchmarks_command(self.src(), f'{run_dir}/benchmarks.jsonl', PROTOCOLS[label]['protocol']['benchmarks_sha256'])]
            + [diag.file_command(STAGED[name], f'{gap}/{name}') for name in HOST_FILES]
            + [diag.file_command(files[name], f'{run_dir}/{name}') for name in ('protocol.json', 'generate.py')])

  def stage(self, p):
    """In a launch (start_eval): the shared host files and the run's own files. Called by the base on WAIT_PREPARE -> READY,
    before any run is chosen: the shared host files only."""
    if self.launching is None:
      command = '; '.join(['set -e', f'mkdir -p {shlex.quote(self.gap_dir())}']
                          + [diag.file_command(STAGED[name], f'{self.gap_dir()}/{name}') for name in HOST_FILES])
    else:
      command = '; '.join(self.stage_commands(self.launching))
    sweep.per_host(p, lambda host: sweep.ssh(p, command, host, timeout=120))
    if self.launching is not None:
      # Provenance: every version of the host scripts ever staged for this run (raw and graded chunks of any earlier attempt
      # can count toward its result). eval_60k.start_eval saves it with the attempt, before any engine is dispatched. These
      # bytes do not enter the protocol SHA-256: what is generated and graded is fixed by protocol.json, generate.py, the
      # pinned grade.py and the SHA-256-checked model.
      hashes = {name: sha256(STAGED[name]) for name in HOST_FILES}
      staged = self.state['evals'][self.launching].setdefault('host_files_staged', [])
      if hashes not in [item['host_files_sha256'] for item in staged]:
        staged.append(dict(host_files_sha256=hashes, first_staged_at=time.time()))

  def engine_env(self, p, label, target):
    env = super().engine_env(p, label, target)
    proto = PROTOCOLS[label]
    env.update(RUN=label, PROTOCOL_KEY=proto['sha'][:12], PROTOCOL_SHA=proto['sha'], GENERATE_SHA=proto['generate_sha'],
               BENCHMARKS_SHA=proto['protocol']['benchmarks_sha256'], CHUNKS=proto['protocol']['chunks'])
    return env

  def drive(self, p):
    if self.recover_result(p):
      return
    # eval_60k notices a launch interrupted by a restart (attempt saved, phase still READY) only when start_eval runs again,
    # which needs another ready run; without one the slice would be released and the launch never counted (screen_eval.py).
    if p['phase'] == 'READY' and p.get('attempt') and p.get('eval'):
      self.fail_eval(p, INTERRUPTED_LAUNCH)
      return
    super().drive(p)

  def recover_result(self, p):
    """A restart inside finish_eval (from check_eval in EVAL, or from fail_eval for an interrupted launch in READY), after the
    result file of this attempt was written or after DONE was saved: commit it, or finish committing it, before a deadline, a
    launch failure or a lifecycle release could count or requeue the finished run. True if it did."""
    if p['phase'] not in ('READY', 'EVAL') or not p.get('eval') or not p.get('attempt'):
      return False
    label = p['eval']
    record = load_result(RUN_DIR / 'results' / f'gap-{label}.json') or {}
    if not (self.state['evals'][label]['status'] == 'DONE'
            or (record.get('attempt') == p['attempt'].get('id') and record.get('protocol_sha256') == PROTOCOLS[label]['sha'])):
      return False
    sweep.log(f'{p["session"]} run {label}: result of attempt {p["attempt"].get("id")} already written; committing it')
    self.commit_result(p, label, record)
    return True

  def stop_units(self, p):
    """eval_60k.stop_units, once per attempt: a stop already confirmed is not sent again (a second SSH that failed would turn
    stopped engines into an orphan). Stopped units cannot come back: each engine checks the attempt's cancelled marker."""
    attempt = p.get('attempt')
    if attempt and attempt.get('units_stopped'):
      return True
    stopped = super().stop_units(p)
    if stopped and attempt:
      attempt['units_stopped'] = True
    return stopped

  def node_identity(self, p):
    """'same' when the TPU name still resolves to the claimed node and it runs (whatever its health), 'dead' when it is the
    claimed node in a state where nothing runs on it (preempted, stopped, being deleted: its engines died with it), 'other'
    when it is gone or another VM, 'unknown' when the describe call fails."""
    try:
      node = sweep.describe(p['tpu_name'], p['zone'])
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
      sweep.log(f'{p["session"]} node check failed: {exc}')
      return 'unknown'
    if node is None or str(node.get('id')) != p['node_id']:
      return 'other'
    return 'dead' if node.get('state') in DEAD_STATES else 'same'

  def lost(self, p, identity, why):
    """Release a slice found lost while its attempt is being failed or aggregated, without charging the run: 'other' as eval_60k
    releases a gone or replaced slice; 'dead' with its engines counted as stopped (no orphan); 'unknown' as an orphan, with no
    SSH by name until chase_orphans has checked the node (a confirmed stop stands)."""
    if identity == 'other':
      self.release(p, 'slice gone or replaced')
    elif identity == 'dead':
      self.finish_release(p, f'{why[:200]} (node no longer running)', stopped=True)
    else:
      sweep.log(f'{p["session"]} run {p.get("eval")}: {why[:200]}; node identity unknown, releasing without charging the run')
      self.finish_release(p, f'{why[:200]} (node identity unknown)', stopped=bool((p.get('attempt') or {}).get('units_stopped')))

  def chase_orphans(self):
    """eval_60k.chase_orphans with one describe per due orphan, plus: an orphan whose node is still the claimed one but no longer
    running (a spot TPU left PREEMPTED under its name) is dropped, since its engines died with it; SSH stops to it would fail
    until ORPHAN_DEADLINE, with no new slice meanwhile (wants_slot)."""
    now, keep = time.time(), []
    for orphan in self.state.get('orphans', []):
      if now - orphan['since'] >= base.ORPHAN_DEADLINE:
        sweep.log(f'{orphan["session"]} orphan stop deadline expired')
        continue
      if now - orphan.get('polled_at', 0) >= sweep.POLL_EVERY:
        orphan['polled_at'] = now
        try:
          node = sweep.describe(orphan['tpu_name'], orphan['zone'])
          if node is None or (node.get('id') is not None and str(node['id']) != orphan['node_id']):
            continue   # gone or replaced: nothing of ours runs under that name
          if str(node.get('id')) == orphan['node_id']:
            if node.get('state') in DEAD_STATES:
              sweep.log(f'{orphan["session"]} orphan dropped: its node {orphan["node_id"]} is {node.get("state")}')
              continue
            if self.stop_units(orphan):
              continue
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
          sweep.log(f'{orphan["session"]} orphan slice check: {exc}')
      keep.append(orphan)
    self.state['orphans'] = keep

  def fail_eval(self, p, why):
    """eval_60k fails an attempt without looking at the bucket: past its deadline (enforce_deadline, check_eval), when an engine
    stopped without finishing, and after a restart during a launch. Every chunk may be there already (engines done just before
    the deadline, a lost reply of the last upload, engines that finished while the controller was down).
      - Before stopping anything after an interrupted launch, or before a deadline failure or one that would be the run's last,
        the node ID is checked: a replaced node is released as lost, a node whose identity cannot be read now is released as an
        orphan (no SSH by name until chase_orphans has checked it); neither charges the run.
      - For a deadline failure or a last one, on the same node: the engines are stopped (confirmed, so no upload lands after the
        check), then finish_eval aggregates and commits the result, or fails the attempt with both reasons. If the stop is not
        confirmed, the slice drains (eval_60k retries the stop) and the run is requeued without a charge."""
    attempt, label = p.get('attempt') or {}, p.get('eval')
    if not (label and attempt) or why.startswith('aggregate') or 'aggregate_before_failing' in attempt:
      if attempt.get('aggregate_before_failing') and why.startswith('aggregate') and why != attempt['aggregate_before_failing']:
        why = f'{attempt["aggregate_before_failing"]}; then {why}'
      super().fail_eval(p, why)
      return
    terminal = self.state['evals'][label].get('failures', 0) + 1 >= sweep.MAX_EVAL_FAILURES
    final = why == DEADLINE_FAILURE or terminal
    if not final and why != INTERRUPTED_LAUNCH:
      super().fail_eval(p, why)
      return
    identity = self.node_identity(p)
    if identity != 'same':   # never SSH into a replacement VM under the old name, nor into a dead one
      self.lost(p, identity, why)
      return
    if not final:   # an interrupted launch on the claimed node, with retries left: eval_60k's handling
      super().fail_eval(p, why)
      return
    attempt['aggregate_before_failing'] = why
    if not self.stop_units(p):
      sweep.log(f'{p["session"]} run {label}: {why[:200]}; engines not confirmed stopped, draining without charging the run')
      self.release(p, f'{why[:200]} (engines not confirmed stopped)', stopped=False)
      return
    sweep.log(f'{p["session"]} run {label}: {why[:200]}; engines stopped, aggregating before failing the attempt')
    self.finish_eval(p, label, AGGREGATE_TIMEOUT)

  # ---------------------------------------------------------------- result
  def finish_eval(self, p, label, timeout):
    """aggregate.py on host 0 (one line back), its summary checked against the run, then results/gap-<run>.json. The aggregate
    always gets AGGREGATE_TIMEOUT: eval_60k.check_eval passes what is left of the attempt deadline, which can be seconds."""
    del timeout
    timeout = AGGREGATE_TIMEOUT
    spec, entry = RUN_BY_NAME[label], self.state['evals'][label]
    cap = RESCORE_CAP if spec['max_tokens'] > RESCORE_CAP else 0
    args = [self.eval_out(label), label, CHUNKS, PROBLEMS, SAMPLES, spec['max_tokens'], cap, spec['model'], PROTOCOLS[label]['sha']]
    try:
      result = sweep.ssh(p, f'python3 {shlex.quote(self.gap_dir() + "/aggregate.py")} {shlex.join(str(a) for a in args)}', 0,
                         timeout=timeout, check=False)
      stdout, problem = result.stdout or '', f'exit {result.returncode}: {(result.stderr or "")[-200:]}'
    except subprocess.TimeoutExpired as exc:   # the output that arrived before the hang can hold the whole verdict
      stdout, problem = exc.stdout or '', str(exc)
      stdout = stdout.decode(errors='replace') if isinstance(stdout, bytes) else stdout
    except RuntimeError as exc:
      stdout, problem = '', str(exc)
    lines = stdout.strip().splitlines()
    line = lines[-1] if lines else ''
    summary = None
    if line.startswith('SUMMARY '):
      # Printed only after summary.json was read back from the bucket, and checked below: it stands whatever the SSH exit
      # status was. A line cut off by a dropped connection does not parse and is a transport problem.
      try:
        summary = json.loads(line[len('SUMMARY '):])
      except ValueError:
        summary = None
    if summary is None and not line.startswith(('INCOMPLETE ', 'FAILED ')):
      # No verdict of aggregate.py: the transport failed (gcloud's node lookup, SSH). A slice lost while it aggregates is an
      # infrastructure loss (no charge), as a slice lost while its engines run is in eval_60k; only on the claimed node does it
      # count as a failed attempt.
      identity = self.node_identity(p)
      if identity == 'same':
        self.fail_eval(p, f'aggregate: {(line or problem)[:300]}')
      else:
        self.lost(p, identity, f'aggregate: {problem}')
      return
    if summary is None:   # INCOMPLETE or FAILED: aggregate.py's own verdict on the bucket
      self.fail_eval(p, f'aggregate: {line[:300]}')
      return
    try:
      why = summary_error(summary, label, entry['checkpoint'])
    except (ValueError, AttributeError, TypeError, KeyError) as exc:
      why = f'unreadable SUMMARY ({type(exc).__name__}: {exc}): {line[:200]}'
    if why:
      self.fail_eval(p, f'aggregate: {why}')
      return
    protocol = PROTOCOLS[label]['protocol']
    record = dict(   # the summary's fields, then the run's identity (protocol_sha256 as one string, not the chunks' list)
        summary, run=label, no=spec['no'], spec=spec, protocol_sha256=PROTOCOLS[label]['sha'], schema=protocol['schema'],
        out=self.eval_out(label), checkpoint=entry['checkpoint'], sampling=protocol['sampling'],
        engine={k: protocol['engine'][k] for k in ('backend', 'max_model_len', 'max_num_seqs', 'max_num_batched_tokens',
                                                   'hbm_utilization', 'prefix_caching')},
        placement=dict(accelerator=p.get('accelerator'), tpu_name=p.get('tpu_name'), engines=p['hosts'] * base.CHIPS_PER_HOST),
        host_files_staged=entry.get('host_files_staged') or [], attempt=p['attempt']['id'],
        generate_py_sha256=PROTOCOLS[label]['generate_sha'], finished_at=time.time())
    sweep.atomic(RUN_DIR / 'results' / f'gap-{label}.json', record)
    self.commit_result(p, label, record)

  def commit_result(self, p, label, record):
    """DONE, the gate decision (run 1) and a state save, then the attempt cleanup; repeating it after a restart is harmless."""
    entry = self.state['evals'][label]
    if entry['status'] != 'DONE':
      entry.update(status='DONE', session=None, finished_at=time.time(),
                   summary={k: record.get(k) for k in ('accuracy', 'accuracy_se', 'pass_at_n', 'truncated', 'mean_completion_tokens',
                                                       'extraction_failures')})
      rescore = record.get('rescore')
      sweep.log(f'run {label} DONE: avg@16 {record["accuracy"]:.4f} ± {record["accuracy_se"]:.4f}, pass@16 '
                f'{record["pass_at_n"]:.3f}, truncated {record["truncated"]:.3f}, tokens {record["mean_completion_tokens"]:.0f}, '
                f'extraction failures {record["extraction_failures"]}'
                + (f'; correct within {rescore["cap"]} tokens: {rescore["accuracy"]:.4f}' if rescore else ''))
    if label == VALIDATION_RUN and record.get('strict'):
      self.validate(record)
    self.save()   # DONE and the gate decision before any cleanup SSH
    self.clean_attempt(p, complete=True)
    p.update(eval=None, attempt=None)
    self.set_phase(p, 'READY')

  # ---------------------------------------------------------------- one slice, no stranded claims (as screen_eval.py)
  def unrecorded_claims(self):
    """Active Jobman claims of this experiment that no live placement holds (a crash between Jobman's claim and the state save);
    None when Jobman cannot be asked. While any exists this controller asks for no slice; a person releases it."""
    try:
      claims = sweep.jobman('active_claims')
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
      sweep.log(f'active claims unreadable: {exc}')
      return None
    held = {(p.get('claim') or {}).get('run_id') for p in self.live()}
    return [c for c in claims if c.get('experiment_id') == EXP and c.get('run_id') not in held]

  def wants_slot(self):
    # No new slice while engines of a released one may still run (an orphan: units not confirmed stopped). chase_orphans clears
    # it once they are stopped, the node is gone or replaced, or after eval_60k's ORPHAN_DEADLINE (each engine has a 4 h timeout).
    return self.stranded == [] and not self.state.get('orphans') and super().wants_slot()

  def claim(self, rid, ident, node_id, acc, pool_exps):
    if self.state.get('orphans'):
      raise RuntimeError('jobman claim failed: not claiming while engines of a released slice may still run (orphans)')
    stranded = self.unrecorded_claims()   # a claim committed earlier in this pass whose reply failed is not in the state
    if stranded != []:
      self.stranded = stranded
      raise RuntimeError(f'jobman claim failed: not claiming while this experiment has unrecorded claims ({stranded})')
    super().claim(rid, ident, node_id, acc, pool_exps)

  def tick(self):
    stranded = self.unrecorded_claims()
    if stranded and stranded != self.stranded:
      for claim in stranded:
        sweep.log(f'unrecorded active claim {claim.get("run_id")} on {claim.get("resource_id")} ({claim.get("state")}): '
                  'not asking for a slice until a person releases it')
    self.stranded = stranded
    for p in list(self.live()):   # before the base tick, whose lifecycle check may release a placement with a written result
      try:
        self.recover_result(p)
      except Exception as exc:  # pylint: disable=broad-except
        sweep.log(f'{p["session"]} result recovery: {type(exc).__name__}: {str(exc)[:300]}')
    super().tick()

  # ---------------------------------------------------------------- status
  def write_status(self, life):
    live, evals = self.live(), self.state['evals']
    queue = self.eval_todo()
    phase = ','.join(sorted({p['phase'] for p in live}))
    if not phase:
      phase = ('DONE' if all(e['status'] == 'DONE' for e in evals.values()) else 'STOPPED' if self.all_done()
               else 'PENDING_CAPACITY' if queue else 'WAITING')
    keys = sweep.PLACEMENT_KEYS
    sweep.atomic(sweep.STATUS_PATH, dict(
        at=time.time(), experiment=EXP, lifecycle=life, commit=base.PIN, suite_sha256=sweep.EVAL_SHA, phase=phase, runs={},
        pool=self.pool_note, prepare=self.state['prepare'], live_placements=len(live), queue=queue,
        validation=self.state.get('validation'), unrecorded_claims=self.stranded, sft_checkpoint=SFT['checkpoint'],
        progress=dict(completed=sum(e['status'] == 'DONE' for e in evals.values()), total=len(RUNS), unit='runs'),
        evals={label: dict({k: evals[label].get(k) for k in ('status', 'session', 'failures', 'summary', 'checkpoint',
                                                              'held_reason')},
                           no=RUN_BY_NAME[label]['no'], protocol_sha256=PROTOCOLS[label]['sha'], out=self.eval_out(label))
               for label in RUN_ORDER},
        placements=[{k: p.get(k) for k in keys} for p in live],
        recent_closed=[{k: p.get(k) for k in keys} for p in self.state['placements'].values()
                       if p.get('closed') and time.time() - p['closed'] < 6 * 3600]))

  def require_active(self):
    """eval_60k.require_active, but the status file shows the lifecycle before the controller exits (code 2, no restart)."""
    life = self.lifecycle()
    if life != 'ACTIVE' and not self.live() and not self.state.get('orphans'):
      self.write_status(life)
      sweep.log(f'Jobman lifecycle for {EXP} is {life}; register or set it ACTIVE before starting')
      raise SystemExit(2)
    return life


# ------------------------------------------------------------------------------------------------ report
def load_result(path):
  try:
    return json.loads(Path(path).read_text())
  except (OSError, ValueError):
    return None


def pct(x):
  return '-' if x is None else f'{100 * x:.1f}'


def report_table(results_dir=None, state_path=None):
  """Markdown: the 48.54% reference, runs 1-3, the 2.5% baseline, runs 4-5; then the validation verdict and each run's engine
  settings. Reads only local files: results/gap-<run>.json, the controller state (statuses), the sweep's baseline result."""
  results_dir = Path(results_dir or RUN_DIR / 'results')
  results = {spec['run']: load_result(results_dir / f'gap-{spec["run"]}.json') for spec in RUNS}
  state = load_result(state_path or RUN_DIR / 'supervisor-state.json') or {}
  status = {label: (entry or {}).get('status', 'PENDING') for label, entry in (state.get('evals') or {}).items()}
  baseline = ((load_result(BASELINE_RESULT) or {}).get('benchmarks') or {}).get('aime26')
  run1 = results.get(VALIDATION_RUN) or {}
  cross = (run1.get('rescore') or {}).get('accuracy')
  header = ('| # | run | model | prompt | sampling | new tokens | avg@16 ± SE (%) | pass@16 (%) | truncated (%) | mean tokens '
            f'| extraction failures | correct within {RESCORE_CAP:,} (%) |')
  lines = [header, '|' + '---|' * 12]

  def sampling_text(spec):
    return f't {spec["temperature"]}, top_p {spec["top_p"]}' + (f', top_k {spec["top_k"]}' if spec['top_k'] is not None else '')

  def run_row(spec):
    r = results[spec['run']]
    model, prompt = (('E4B-it', 'chat template, thinking, MathArena') if spec['model'] == 'it'
                     else (f'SFT ep3 (update {SFT_UPDATE})', 'SFT prompt'))
    cells = [str(spec['no']), spec['run'], model, prompt, sampling_text(spec), f'{spec["max_tokens"]:,}']
    if r is None:
      return '| ' + ' | '.join(cells + [f'not run ({status.get(spec["run"], "no state")})'] + ['-'] * 5) + ' |'
    rescore = (r.get('rescore') or {}).get('accuracy')
    if rescore is None and spec['model'] == 'it' and spec['max_tokens'] <= RESCORE_CAP:
      rescore_cell = f'run 1: {pct(cross)}' if cross is not None else 'run 1: -'
    else:
      rescore_cell = pct(rescore)
    return '| ' + ' | '.join(cells + [f'{pct(r["accuracy"])} ± {pct(r["accuracy_se"])}', pct(r['pass_at_n']), pct(r['truncated']),
                                      f'{r["mean_completion_tokens"]:.0f}', str(r['extraction_failures']), rescore_cell]) + ' |'

  ref = REFERENCE
  lines.append('| ref | E4B-it 2026-10-25 | E4B-it | ' + ref['prompt'] + ' | ' + ref['sampling'] + f' | {ref["max_tokens"]:,} | '
               f'{pct(ref["accuracy"])} ({ref["correct"]}/{ref["samples"]}) | {pct(ref["pass_at_n"])} | {pct(ref["truncated"])} | '
               f'{ref["mean_completion_tokens"]:.0f} | {ref["extraction_failures"]} (strict integer parse) | - |')
  by_no = {spec['no']: spec for spec in RUNS}
  for no in (1, 2, 3):
    lines.append(run_row(by_no[no]))
  if baseline:
    lines.append(f'| base | SFT pinned protocol | SFT ep3 (update {SFT_UPDATE}) | SFT prompt | t 0.6, top_p 0.95 | 16,384 | '
                 f'{pct(baseline["accuracy"])} ± {pct(baseline["accuracy_se"])} | {pct(baseline["pass_at_n"])} | '
                 f'{pct(baseline["truncated"])} | {baseline["mean_completion_tokens"]:.0f} | - | - |')
  else:
    lines.append(f'| base | SFT pinned protocol | SFT ep3 | SFT prompt | t 0.6, top_p 0.95 | 16,384 | {BASELINE_RESULT} unreadable '
                 '| - | - | - | - | - |')
  for no in (4, 5):
    lines.append(run_row(by_no[no]))
  notes = ['', f'Correct within {RESCORE_CAP:,}: avg@16 of the run\'s own samples with every sample that would not have finished '
           f'within {RESCORE_CAP:,} new tokens counted wrong (the cut prefix is not graded); rows 2-3 show run 1\'s samples scored '
           'that way (the cross-check). SE: over the 30 problems.',
           'Reference: 2026-10-25 run, strict last-boxed-integer scorer; gap-check runs: Math-Verify (eval/grade.py). '
           'Baseline: runs/gemma4-e4b-openr1-sftrl-20261112/results/eval-full-fp32w-lr6e-5-ep3.json.', '',
           f'Validation ({VALIDATION_RUN} under the reference scorer against {REFERENCE["correct"]}/{REFERENCE["samples"]}, '
           f'tolerance {VALIDATION_TOLERANCE} samples): ' + json.dumps(state.get('validation')), '', 'Engine settings:']
  for spec in RUNS:
    r = results[spec['run']]
    if r:
      e, pl = r['engine'], r.get('placement') or {}
      notes.append(f'- run {spec["no"]} {spec["run"]}: {e["backend"]}, max_model_len {e["max_model_len"]}, max_num_seqs '
                   f'{e["max_num_seqs"]}, max_num_batched_tokens {e["max_num_batched_tokens"]}, HBM {e["hbm_utilization"]}, prefix '
                   f'caching {e["prefix_caching"]}; {pl.get("accelerator")} ({pl.get("engines")} engines); protocol '
                   f'{r["protocol_sha256"][:12]}; out {r["out"]}'
                   + (f'; thought opened/closed/unclosed {r["think"]["opened"]}/{r["think"]["closed"]}/{r["think"]["unclosed"]}'
                      if r.get('think') else '')
                   + (f'; reference scorer {r["strict"]["correct"]}/{r["samples"]} ({pct(r["strict"]["accuracy"])}%, '
                      f'{r["strict"]["parse_failures"]} unparsed)' if r.get('strict') else '')
                   + (f'; format-valid {pct(r["format_valid"])}%' if r.get('format_valid') is not None else '')
                   + f'; grader timeouts {r.get("timeouts")}')
    else:
      notes.append(f'- run {spec["no"]} {spec["run"]}: not run (max_model_len {spec["max_model_len"]})')
  return '\n'.join(lines + notes)


# ------------------------------------------------------------------------------------------------ Jobman, CLI
def register():
  import yaml
  from jobman.board import BoardRegistry, default_registry_path
  from jobman.board_assignments import request_lock
  from jobman.database import Database

  db = Database()
  entry = dict(id=EXP, title='Gemma 4 E4B AIME 2026 gap check (E4B-it vs best SFT checkpoint; token limit, sampling, prompt)',
               task_kind='inference', portable_task=str(Path(__file__).resolve()), compatible_accelerators=list(ACCELERATORS),
               allowed_regions=[base.REGION], artifact_buckets={base.REGION: [base.BUCKET]}, assigned_resource_ids=[],
               checkpoint_id=f'google/gemma-4-E4B@{sweep.SWEEP["model_revision"]}')
  RUN_DIR.mkdir(parents=True, exist_ok=True)
  with request_lock(db.root):
    registry = default_registry_path(db)
    original = registry.read_text()
    data = yaml.safe_load(original)
    if not any(item['id'] == EXP for item in data['experiments']):
      data['experiments'].append(entry)
      BoardRegistry.model_validate(data)
      (RUN_DIR / 'control-board.before-register.yaml').write_text(original)
      staging = registry.with_suffix('.yaml.gap-check-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  before = db.experiment_states().get(EXP)
  db.register_experiment_shards(EXP, ['eval'])
  if before is None:
    db.set_experiment_lifecycle(EXP, 'ACTIVE', note=f'AIME 2026 gap check, suite {sweep.EVAL_SHA[:12]}; status: {sweep.STATUS_PATH}')
  row = db.experiment_states().get(EXP)
  print(f'Jobman: {EXP} registered; lifecycle {row["lifecycle"] if row is not None else None}')


def run_lock(parser):
  """One controller process at a time (two could each find no claim and claim different slices); `accept` needs it too."""
  RUN_DIR.mkdir(parents=True, exist_ok=True)
  lock = (RUN_DIR / 'run.lock').open('a')
  try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError:
    # 75 (EX_TEMPFAIL), not 2: the unit retries (an `accept` holds the lock only briefly); RestartPreventExitStatus=2 is for a
    # lifecycle that is not ACTIVE.
    print(f'{parser.prog}: another gap_check.py process holds {RUN_DIR / "run.lock"}', file=sys.stderr)
    raise SystemExit(LOCKED_EXIT)
  return lock


def accept(controller, note):
  """Let the HELD runs start: records why in state['validation'] and puts them back to PENDING."""
  held = [label for label in RUN_ORDER if controller.state['evals'][label]['status'] == 'HELD']
  if not held:
    raise ValueError('no run is HELD')
  v = controller.state.get('validation') or dict(status=controller.state['evals'][VALIDATION_RUN]['status'])
  controller.state['validation'] = dict(v, accepted=dict(note=note, at=time.time()))
  for label in held:
    controller.state['evals'][label].update(status='PENDING', held_reason=None)
  controller.save()
  return held


def main():
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('action', choices=('build', 'register', 'labels', 'candidates', 'run', 'report', 'accept'))
  parser.add_argument('note', nargs='?', help='accept: why the HELD runs may start')
  args = parser.parse_args()
  if args.action == 'build':
    for path, data in build_files().items():
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_bytes(data)
      print(f'wrote {path} sha256 {sha256(data)}')
    return
  if args.action == 'report':
    print(report_table())
    return
  if args.action == 'accept' and not args.note:
    parser.error('accept needs a note: why the HELD runs may start')
  try:
    configure()
  except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
    parser.error(str(exc))
  if args.action == 'register':
    register()
    return
  lock = run_lock(parser) if args.action in ('run', 'accept') else None
  try:
    controller = Supervisor()
  except ValueError as exc:
    parser.error(str(exc))
  if args.action == 'labels':
    queue = controller.eval_todo()
    print(json.dumps(dict(
        suite_sha256=sweep.EVAL_SHA, src=controller.src(), runtime=sweep.RUNTIME, unit=sweep.UNIT, queue=queue,
        validation=controller.state.get('validation'),
        runs={label: dict(RUN_BY_NAME[label], protocol_sha256=PROTOCOLS[label]['sha'], out=controller.eval_out(label),
                          checkpoint=controller.eval_checkpoint(label)[0], generate_py_sha256=PROTOCOLS[label]['generate_sha'],
                          engine=PROTOCOLS[label]['protocol']['engine'], sampling=PROTOCOLS[label]['protocol']['sampling'],
                          status=controller.state['evals'][label]['status'],
                          queue_position=queue.index(label) if label in queue else None)
              for label in RUN_ORDER}), indent=1))
  elif args.action == 'candidates':
    controller.stranded = controller.unrecorded_claims()
    controller.capacity(dry=True)
    print(json.dumps(dict(pool=controller.pool_note, verdicts=controller.verdicts), indent=1))
  elif args.action == 'accept':
    try:
      print(f'released {accept(controller, args.note)}')
    except ValueError as exc:
      parser.error(str(exc))
  else:
    controller.require_active()
    controller.save()
    controller.run()
  del lock


if __name__ == '__main__':
  main()
