"""Stage 0 rollout census for the Gemma 4 E4B RL arm: pass rates and lengths of the start policies on RL-pool problems.

User 2026-11-30: "Yes, plus IT census" (rl/RL-ARM-DESIGN.md "Stage 0: rollout census", and the same census on E4B-it). The
question: how often does a start checkpoint give a correct, finished answer on RL-pool problems under the RL rollout sampler,
and at what length. Two runs, in this order, on the 512 problems of rl/census/benchmarks.jsonl (rl/census/build_census.py: 128
integer-answer RL-half problems per quartile of DeepSeek-R1's median correct-trace length, decontaminated) x 8 samples:

  run         model                                         prompt
  census-sft  the gap check's SFT checkpoint (26K sweep      the pinned SFT prompt (shared_format.prompt_ids), pinned generate.py
              full-fp32w-lr6e-5, update 606, converted as
              eval/convert.py)
  census-it   google/gemma-4-E4B-it @ ee0ef60 (the HF        its chat template with thinking over IT_INSTRUCTION + "\\n\\n" +
              snapshot, SHA-256 checked, no conversion)       problem (controller/gap_check/generate_it.py, as the gap check)

Sampling for both (the RL rollout sampler): temperature 1.0, top_p 1.0, no top_k (full support), 16,384 new tokens, n = 8,
seed 0 (the engine's). The IT instruction keeps only the boxed-answer line of the gap check's MathArena instruction: its second
line ("The answer is an integer between 0 and 999 inclusive.") is false for census problems (negative and large answers).

Protocols: each run's protocol.json (census/protocols/<run>.json, written by `build`) is the pinned e4b-openr1-math-benchmarks-v1
@ c2eeacf (062355133fcc) with only these changed: benchmarks (the census file), chunks (CHUNKS), sampling (temperature,
top_p), and for census-it the gap check's IT changes (model, prompt, stop tokens <eos>/<turn|>, scoring text = the final
response, no conversion). Engine (max_model_len 18,560 = 16,384 + the longest prompt the builder admits + 64), runtime, conversion
and grading (eval/grade.py, Math-Verify) stay pinned. The protocol's SHA-256 names the output prefix
gs://rebecca_east5/gemma4-e4b-openr1-sftrl/eval/<sha12>/<run>.

Machinery: controller/gap_check.py's Supervisor (and through it eval_60k.py: Jobman claim, setup, per-chip vLLM engines, deadline
and orphan handling, release) by import, with this experiment's clone (<pin>-census), runtime, units (e4bcensus-*) and run
table; no validation gate. Staged host files (SHA-256 checked): census/engine.sh (gap_check/engine.sh, but each chunk is graded
and uploaded as soon as it is generated, so a preempted slice keeps its finished chunks), gap_check/it_snapshot.py unchanged,
census/aggregate.py, and per run protocol.json, generate.py and benchmarks.jsonl (gzipped and sent in parts: it is larger than
one inline SSH argument). Placement: one us-east5-a v5p-32 or v5p-16 at a time, only unowned slots or this experiment's own,
never as a pool member; released when nothing is ready. One attempt may run EVAL_DEADLINE = 6 h (eval_60k: 4 h; its failure text
still reads "eval attempt over 4 h", which gap_check matches to aggregate before failing; the text is kept so that match holds).

Result: census/aggregate.py on host 0 writes OUT/census.json (its own output, before this controller's checks; the checked
result is the local results file) and prints one line, CENSUS <base64 of gzipped JSON> (per problem: correct, finished,
truncated, correct-and-finished within 8,192 / 12,288 tokens, lengths), written to runs/gemma4-e4b-rl-census/results/<run>.json.

  census.py build        write census/protocols/*.json and census/suite.json from the pinned files (offline)
  census.py register     Jobman experiment (run with ~/.venvs/jobman-v4/bin/python)
  census.py labels       read-only: each run's protocol, output prefix, checkpoint, engine settings, status
  census.py candidates   dry run of the capacity step (probes READY slots over SSH; claims nothing)
  census.py run          the controller loop (systemd user unit gemma4-e4b-rl-census.service)
  census.py report       read-only: per stratum and overall pass-rate histograms, mixed fractions, lengths (local files only)
"""
import argparse
import base64
import fcntl
import gzip
import hashlib
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gap_check as gap  # noqa: E402  (its Supervisor; through it decoding_diag and eval_60k)

diag, base = gap.diag, gap.base
sweep = base.sweep
FILES = HERE / 'census'
PROTOCOL_DIR = FILES / 'protocols'
SUITE_PATH = FILES / 'suite.json'
CENSUS_DIR = sweep.HERE / 'rl' / 'census'
BENCHMARKS_PATH = CENSUS_DIR / 'benchmarks.jsonl'
SELECTION_PATH = CENSUS_DIR / 'selection.json'
HOST_FILE_SOURCES = {'engine.sh': FILES / 'engine.sh', 'it_snapshot.py': gap.FILES / 'it_snapshot.py',
                     'aggregate.py': FILES / 'aggregate.py'}
HOST_FILES = tuple(HOST_FILE_SOURCES)
EXP = 'gemma4-e4b-rl-census'
RUN_DIR = gap.RUNS_DIR / EXP
UNIT = 'e4bcensus'
ACCELERATORS = ('v5p-32', 'v5p-16')
PROBLEMS, SAMPLES, CHUNKS = 512, 8, 64   # a chunk = 8 problems x 8 = 64 sequences (max_num_seqs): ~one 16k decode
MAX_TOKENS = 16384
CAPS = (8192, 12288)
PART_BYTES = 24_000   # gzipped benchmarks.jsonl is staged in parts of this size (base64 ~32 KB per SSH argument)
LINE_LIMIT = 60_000   # census/aggregate.py's limit on the CENSUS line
PER_PROBLEM_FIELDS = ['correct', 'finished', 'truncated', 'correct_finished', 'correct_finished_le_8192',
                      'correct_finished_le_12288', 'mean_length', 'max_length', 'lengths', 'finished_bits', 'correct_bits',
                      'truncated_bits']
AGGREGATE_TIMEOUT = 900
# One attempt may run 6 h, not eval_60k's 4 h: each engine generates all its chunks before it grades and uploads any, and the
# SFT run is ~27 chip-hours of generation (~3.4 h on a v5p-16's 8 engines, plus setup and conversion). Orphans: 2x, as there.
EVAL_DEADLINE = 6 * 3600
ORPHAN_DEADLINE = 2 * EVAL_DEADLINE
# The SFT checkpoint the gap check resolves (26K sweep full-fp32w-lr6e-5, update 606 = step 2424 at 4 microbatches per update).
# It is written into the SFT protocol, so the output prefix names the checkpoint too; configure() refuses any other resolution.
CHECKPOINT = 'gs://rebecca_east5/gemma4-e4b-openr1-sftrl/sft-full/full-fp32w-lr6e-5/checkpoints/2424/model_params'
# IT stops that are neither finished nor truncated: <|tool_response> (50), an eos_token_id of the snapshot's generation_config.json
# that generate_it.py adds to the stop ids (a tool request). Any other unexpected stop fails the result (fail closed: a stop_reason
# format this code does not expect would otherwise count every sample unfinished).
OTHER_STOPS_IT = [50]   # token ids as vLLM reports them (int; a str would be a stop string)
IT_INSTRUCTION = 'Put your final answer within \\boxed{}.'
SAMPLING = dict(temperature=1.0, top_p=1.0, max_tokens=MAX_TOKENS)   # no top_k: full support
RUNS = (dict(run='census-sft', model='sft'), dict(run='census-it', model='it'))
RUN_ORDER = tuple(spec['run'] for spec in RUNS)
RUN_BY_NAME = {spec['run']: spec for spec in RUNS}
IT_MODEL_ID = gap.IT_MODEL_ID
REQUEST = 'user 2026-11-30: "Yes, plus IT census" (rl/RL-ARM-DESIGN.md "Stage 0: rollout census", for the SFT start checkpoint ' \
          'and for gemma-4-E4B-it)'

STAGED = {}      # set by configure(): HOST_FILES and each run's protocol.json / generate.py / benchmarks parts
PROTOCOLS = {}   # set by configure(): run -> dict(sha, protocol, generate_sha)
SFT = {}         # set by configure(): checkpoint


sha256 = gap.sha256
encode = gap.encode


def benchmarks_bytes():
  """rl/census/benchmarks.jsonl, checked against selection.json (the builder's record) and the census shape."""
  data = BENCHMARKS_PATH.read_bytes()
  selection = json.loads(SELECTION_PATH.read_text())
  if sha256(data) != selection['benchmarks_sha256']:
    raise ValueError(f'{BENCHMARKS_PATH} differs from the one selection.json records; rerun rl/census/build_census.py')
  rows = [json.loads(line) for line in data.decode().split('\n') if line.strip()]
  if len(rows) != PROBLEMS or [r['idx'] for r in rows] != list(range(PROBLEMS)) or any(r['n'] != SAMPLES for r in rows) \
      or len({r['problem_id'] for r in rows}) != PROBLEMS:
    raise ValueError(f'{BENCHMARKS_PATH}: not {PROBLEMS} unique problems with idx 0..{PROBLEMS - 1} and n = {SAMPLES}')
  if selection.get('it_instruction') != IT_INSTRUCTION:
    raise ValueError('selection.json was built for another IT instruction (prompt lengths)')
  if [c['problem_id'] for c in selection['chosen']] != [r['problem_id'] for r in rows]:
    raise ValueError('selection.json chosen list differs from benchmarks.jsonl')
  return data


def benchmark_parts(data):
  """The gzipped file in parts of at most PART_BYTES (deterministic: mtime 0)."""
  packed = gzip.compress(data, mtime=0)
  return [packed[i:i + PART_BYTES] for i in range(0, len(packed), PART_BYTES)]


PINNED_JSON_WRITE = b'prompt_tokens=len(x), samples=samples), ensure_ascii=False))'
ASCII_JSON_WRITE = b'prompt_tokens=len(x), samples=samples)))   # ASCII: grade.py splits at U+2028 (census.py)'


def sft_generate():
  """The pinned generate.py with only its raw-line JSON made ASCII: the pinned grade.py reads raw chunks with splitlines(), which
  also splits at a literal U+2028 / U+2029 in a completion (a t 1.0 full-support sampler can emit one) and would stop that chunk's
  grading on every retry. The text written is the same after json.loads."""
  pinned = diag.pinned('generate.py')
  if pinned.count(PINNED_JSON_WRITE) != 1:
    raise ValueError('pinned generate.py does not hold the expected raw-line write')
  return pinned.replace(PINNED_JSON_WRITE, ASCII_JSON_WRITE)


def generator_bytes(spec):
  return gap.GENERATE_IT_PATH.read_bytes() if spec['model'] == 'it' else sft_generate()


def out_prefix(run, protocol_sha):
  return gap.out_prefix(run, protocol_sha)


def build_protocol(spec, source: bytes, bench: bytes) -> bytes:
  p = json.loads(source)
  it = spec['model'] == 'it'
  generate = generator_bytes(spec)
  pinned_sampling = p['sampling']
  sampling = dict(pinned_sampling, **SAMPLING)
  sampling.pop('top_k', None)
  selection = json.loads(SELECTION_PATH.read_text())
  limit = selection['prompt_limit_tokens']
  if MAX_TOKENS + limit + 64 > p['engine']['max_model_len']:
    raise ValueError(f'max_model_len {p["engine"]["max_model_len"]} leaves no room for {limit}-token prompts')
  engine = dict(p['engine'])
  changes = [f'benchmarks: the stage 0 census sample rl/census/benchmarks.jsonl ({PROBLEMS} problems, n = {SAMPLES})',
             f'chunks: {CHUNKS}']
  changes += [f'sampling.{k}: {sampling[k]} (pinned {pinned_sampling.get(k, "unset")})' for k in ('temperature', 'top_p', 'max_tokens')
              if sampling.get(k) != pinned_sampling.get(k)]
  changes.append('sampling.top_k: unset (as pinned): full support, the RL rollout sampler')
  if not it:
    changes.append('generate.py: raw chunk lines written as ASCII JSON (U+2028 in a completion would break grade.py\'s splitlines)')
  model = (f'SFT checkpoint {gap.SFT_LABEL} (26K sweep run {gap.SFT_RUN}, update {gap.SFT_UPDATE}) = {CHECKPOINT}, resolved from '
           'the sweep state with supervisor.Supervisor.eval_checkpoint (controller/gap_check.py resolve_checkpoint) and converted '
           'as eval/convert.py (pinned); the gap check\'s SFT checkpoint')
  if it:
    sampling['stop_token_ids'] = gap.IT_STOP_TOKEN_IDS
    engine['generation_config'] = ('vllm (the snapshot generation_config.json sampling defaults are ignored); stop at '
                                   'sampling.stop_token_ids (<eos>, <turn|>) plus any eos_token_id of that file (generate_it.py)')
    model = f'{gap.IT["repo"]} @ {gap.IT["revision"]}: the Hugging Face snapshot as downloaded, no conversion'
    p['prompt'] = ('the snapshot\'s own chat template (tokenizer.apply_chat_template as text, add_generation_prompt=True, '
                   'it.chat_template_kwargs enable_thinking=True; tokenized without added special tokens) over one user turn = '
                   'it.instruction + "\\n\\n" + problem (controller/gap_check/generate_it.py, as the AIME gap check IT runs)')
    p['scoring'] = ('eval/grade.py (pinned, unchanged) on each sample\'s text, which generate_it.py sets to the final response '
                    '(it.final_response; full_text keeps the whole completion): correct = Math-Verify on its last \\boxed{} '
                    'against the integer answer; finished = finish_reason "stop" at <eos> or <turn|> (a stop at another '
                    'eos_token_id of generation_config.json, such as <|tool_response>, is neither finished nor truncated); '
                    'per-problem counts by '
                    'controller/census/aggregate.py')
    p['conversion'] = (f'none: {gap.IT["repo"]} @ {gap.IT["revision"]} served as downloaded on the host, every file of it.files '
                       'SHA-256 checked (controller/gap_check/it_snapshot.py)')
    p['it'] = dict(gap.IT, instruction=IT_INSTRUCTION,
                   instruction_source=('the boxed-answer line of the AIME gap check\'s MathArena instruction; its second line '
                                       '(an integer between 0 and 999) is left out: census answers are any integers'))
    changes += ['model: ' + model, 'prompt: the chat template with thinking and the boxed-answer instruction',
                'sampling.stop_token_ids: [1, 106] (<eos>, <turn|>)', 'engine.generation_config text', 'scoring: final response',
                'conversion: none']
  else:
    p['scoring'] = (p['scoring'] + '. Census: finished = finish_reason "stop" at <eos>; per-problem counts (correct, finished, '
                    'truncated, correct and finished within 8,192 / 12,288 tokens, lengths) by controller/census/aggregate.py; '
                    'the per-benchmark accuracy fields above do not apply')
  p['schema'] = f'e4b-rl-census-{spec["run"]}-v1'
  p['decided'] = dict(
      date='2026-11-30', request=REQUEST,
      run=dict(name=spec['run'], order=RUN_ORDER.index(spec['run']) + 1, of=len(RUNS)),
      derived_from=f'e4b-openr1-math-benchmarks-v1 @ {base.PIN[:7]} (protocol.json sha256 {gap.PINNED_PROTOCOL_SHA})',
      changes=changes, model=model,
      generate_py=('controller/gap_check/generate_it.py' if it else
                   'the pinned eval/generate.py with only its raw-line JSON made ASCII (controller/census.py sft_generate)'),
      checkpoint=IT_MODEL_ID if it else CHECKPOINT,
      generate_py_sha256=sha256(generate),
      selection=dict(file='rl/census/selection.json', schema=selection['schema'], rule=selection['rule'],
                     boundaries_r1_median_chars=selection['boundaries_r1_median_chars'],
                     problem_ids_sha256=selection['problem_ids_sha256'], strata_sha256=strata_sha256(selection)),
      placement='us-east5-a v5p-32 or v5p-16, one engine per chip (4 per host; controller/eval_60k.py launcher with '
                'controller/census/engine.sh), not the one engine per host that engine.placement describes; chunk c goes to '
                'engine c % engines',
      reported='controller/census/aggregate.py on host 0 from the graded chunks (one CENSUS line back)')
  p['benchmark_order'] = ['census']
  p['benchmarks'] = {'census': dict(
      name='stage 0 rollout census (OpenR1-Math RL half, integer answers, R1-length quartiles)',
      file='experiments/gemma4-e4b/openr1-sftrl/rl/census/benchmarks.jsonl', builder='rl/census/build_census.py',
      problems=PROBLEMS, n=SAMPLES, answer='integer as a string (OpenR1 answer, stripped)', source='openr1-rl')}
  p['dataset'] = ('census/<run>/benchmarks.jsonl in the host clone\'s eval directory: rl/census/benchmarks.jsonl of this working '
                  'tree, staged by controller/census.py (gzipped parts, SHA-256 checked on the host)')
  p['benchmarks_sha256'] = sha256(bench)
  p['chunks'] = CHUNKS
  p['chunk_rule'] = (f'problem i (benchmarks.jsonl order) is in chunk i % {CHUNKS}; engine w = 4 * host + chip of a slice with E '
                     'engines (4 per host) takes chunks c with c % E == w; a chunk is done when <out>/chunk-NN.json exists '
                     '(create-once, uploaded after its .jsonl.gz)')
  p['sampling'] = sampling
  p['engine'] = engine
  return encode(p)


def strata_sha256(selection):
  """SHA-256 of the problem -> stratum mapping (one "<problem_id>\\t<stratum>\\n" line per problem, selection order) and of the
  stratum ranges (selection.json "strata"), recorded in each protocol so a report cannot group or label a result by another
  selection.json."""
  return sha256((''.join(f'{c["problem_id"]}\t{c["stratum"]}\n' for c in selection['chosen'])
                 + json.dumps(selection['strata'], sort_keys=True)).encode())


def build_files():
  source = diag.pinned('protocol.json')
  if sha256(source) != gap.PINNED_PROTOCOL_SHA:
    raise ValueError('pinned protocol.json does not match its SHA-256')
  bench = benchmarks_bytes()
  files, suite = {}, []
  for spec in RUNS:
    data = build_protocol(spec, source, bench)
    files[PROTOCOL_DIR / f'{spec["run"]}.json'] = data
    suite.append(dict(spec, protocol_sha256=sha256(data), out=out_prefix(spec['run'], sha256(data)),
                      generate_py_sha256=json.loads(data)['decided']['generate_py_sha256']))
  files[SUITE_PATH] = encode(dict(schema='e4b-rl-census-suite-v1', experiment=EXP, pin=base.PIN,
                                  pinned_protocol_sha256=gap.PINNED_PROTOCOL_SHA, benchmarks_sha256=sha256(bench),
                                  sampling=SAMPLING, problems=PROBLEMS, samples=SAMPLES, chunks=CHUNKS, runs=suite))
  return files


def configure():
  base.EXP = EXP
  base.LABELS = RUN_ORDER
  base.RUN_DIR = RUN_DIR
  base.ACCELERATORS = ACCELERATORS
  base.EVAL_DEADLINE = EVAL_DEADLINE
  base.ORPHAN_DEADLINE = ORPHAN_DEADLINE
  base.configure()   # copies base.EVAL_DEADLINE into sweep.EVAL_DEADLINE
  if sweep.EVAL_SHA != gap.PINNED_PROTOCOL_SHA:
    raise ValueError('pinned protocol SHA-256 changed')
  files = build_files()
  for path, data in files.items():
    if not path.exists() or path.read_bytes() != data:
      raise ValueError(f'{path} differs from what `build` writes from the pinned files; rerun build')
  bench = benchmarks_bytes()
  protocols = {}
  staged = {name: path.read_bytes() for name, path in HOST_FILE_SOURCES.items()}
  for spec in RUNS:
    data = files[PROTOCOL_DIR / f'{spec["run"]}.json']
    protocol, generate = json.loads(data), generator_bytes(spec)
    if gap.runtime_key(protocol) != sweep.EVAL_KEY:
      raise ValueError(f'{spec["run"]}: runtime differs from the pinned protocol')
    if sha256(generate) != protocol['decided']['generate_py_sha256']:
      raise ValueError(f'{spec["run"]}: generate.py differs from the one its protocol records')
    if protocol['benchmarks_sha256'] != sha256(bench):
      raise ValueError(f'{spec["run"]}: benchmarks differ from the protocol')
    protocols[spec['run']] = dict(sha=sha256(data), protocol=protocol, generate_sha=sha256(generate))
    staged[spec['run']] = {'protocol.json': data, 'generate.py': generate, 'benchmarks.jsonl': bench}
  checkpoint = gap.resolve_checkpoint()
  if checkpoint != CHECKPOINT:
    raise ValueError(f'the sweep state resolves {gap.SFT_LABEL} to {checkpoint}, not the census checkpoint {CHECKPOINT}')
  STAGED.clear()
  STAGED.update(staged)
  PROTOCOLS.clear()
  PROTOCOLS.update(protocols)
  SFT.clear()
  SFT['checkpoint'] = checkpoint
  sweep.EVAL_SHA = sha256(files[SUITE_PATH])   # the state's identity: this run table
  sweep.UNIT = UNIT


def benchmarks_commands(run_dir, data):
  """Shell commands (one SSH each) that make run_dir/benchmarks.jsonl the census file: each writes one gzipped part unless the
  file is in place; the last joins the parts, checks the SHA-256 and moves it in. Every write is SHA-256 checked."""
  q = shlex.quote
  dest = f'{run_dir}/benchmarks.jsonl'
  have = f'echo {q(sha256(data) + "  " + dest)} | sha256sum --check --status'
  parts = benchmark_parts(data)
  names = [f'{dest}.gz.part{i:02d}' for i in range(len(parts))]
  commands = [f'set -e; mkdir -p {q(run_dir)}; if ! {have}; then {diag.file_command(part, name)}; fi'
              for part, name in zip(parts, names)]
  packed, staging = f'{dest}.gz.staging', f'{dest}.staging'
  commands.append(f'set -e; if ! {have}; then cat {" ".join(q(n) for n in names)} > {q(packed)}; '
                  f'echo {q(sha256(gzip.compress(data, mtime=0)) + "  " + packed)} | sha256sum --check --status; '
                  f'gzip -dc {q(packed)} > {q(staging)}; echo {q(sha256(data) + "  " + staging)} | sha256sum --check --status; '
                  f'mv {q(staging)} {q(dest)}; fi; rm -f {" ".join(q(n) for n in names)} {q(packed)}')
  return commands


def summary_error(summary, label, checkpoint):
  """Why the decoded census summary is not a complete result of this run, or None."""
  spec, want_sha = RUN_BY_NAME[label], PROTOCOLS[label]['sha']
  if summary.get('label') != label or summary.get('kind') != spec['model'] or summary.get('protocol_sha256') != [want_sha]:
    return f'summary of {summary.get("label")} / {summary.get("kind")} / {summary.get("protocol_sha256")}, not this run'
  if summary.get('benchmarks_sha256') != PROTOCOLS[label]['protocol']['benchmarks_sha256']:
    return 'summary of other benchmarks'
  if (summary.get('problems'), summary.get('samples'), summary.get('samples_per_problem')) != (PROBLEMS, PROBLEMS * SAMPLES, SAMPLES):
    return f'summary covers {summary.get("problems")} problems / {summary.get("samples")} samples, not {PROBLEMS} x {SAMPLES}'
  why = finish_error(summary, spec['model'])
  if why:
    return why
  per_problem = summary.get('per_problem')
  if not isinstance(per_problem, dict) or len(per_problem) != PROBLEMS:
    return 'per-problem counts missing'
  if set(per_problem) != set(problem_ids(STAGED[label]['benchmarks.jsonl'])):
    return 'per-problem ids differ from the census problems'
  if summary.get('per_problem_fields') != PER_PROBLEM_FIELDS:
    return f'per-problem fields {summary.get("per_problem_fields")}, not {PER_PROBLEM_FIELDS}'
  why = totals_error(summary, per_problem)
  if why:
    return why
  if spec['model'] == 'sft' and summary.get('conversion_checkpoints') != [checkpoint]:
    return f'conversions of {summary.get("conversion_checkpoints")}, not {checkpoint}'
  if spec['model'] == 'it' and checkpoint != IT_MODEL_ID:
    return f'checkpoint {checkpoint}, not {IT_MODEL_ID}'
  return None


def finish_error(summary, kind):
  """Why the summary's finish accounting is not acceptable (max_model_len cuts, unknown finish reasons, unexpected stops, counts
  that do not cover every sample), or None. Shared by the live check and the report."""
  counts = {k: summary.get(k) for k in ('length_short', 'other_finish', 'timeouts', 'extraction_failures', 'stopped_other')}
  if not all(type(v) is int and 0 <= v <= PROBLEMS * SAMPLES for v in counts.values()):   # noqa: E721
    return f'diagnostic counts missing or out of range: {counts}'
  if counts['length_short']:
    return f'{counts["length_short"]} samples stopped before {MAX_TOKENS} tokens (max_model_len)'
  if counts['other_finish']:
    return f'{counts["other_finish"]} samples ended neither by a stop token nor at the length limit'
  why = stops_error(summary, kind)
  if why:
    return why
  if summary.get('finished', -1) + summary.get('truncated', -1) + summary.get('stopped_other', -1) != PROBLEMS * SAMPLES:
    return 'finished + truncated + stopped at another token is not every sample'
  return None


def stops_error(summary, kind):
  """Why the summary's stops at other tokens are not acceptable for this model, or None (IT: only <|tool_response>)."""
  allowed = [] if kind == 'sft' else OTHER_STOPS_IT
  reasons = summary.get('stopped_other_reasons')
  if not isinstance(reasons, list) or bool(summary.get('stopped_other')) != bool(reasons) or \
      not all(type(r) is int and r in allowed for r in reasons):   # noqa: E721
    return f'{summary.get("stopped_other")} samples stopped at unexpected tokens {reasons}'
  return None


def totals_error(summary, per_problem):
  """Why the per-problem rows are not self-consistent or do not add up to the summary's totals, or None."""
  totals = dict.fromkeys(('correct', 'finished', 'truncated', 'correct_finished', 'correct_finished_le_8192',
                          'correct_finished_le_12288', 'stopped_other'), 0)
  lengths = []
  for pid, values in per_problem.items():
    why = row_error(values)
    if why:
      return f'per-problem counts of {pid}: {why}'
    row = dict(zip(PER_PROBLEM_FIELDS, values))
    row['stopped_other'] = SAMPLES - row['finished'] - row['truncated']
    for key in totals:
      totals[key] += row[key]
    lengths += row['lengths']
  if any(summary.get(key) != value for key, value in totals.items()):
    return f'totals {[summary.get(k) for k in totals]} differ from the per-problem sums {list(totals.values())}'
  if summary.get('max_length') != max(lengths) or not math.isclose(summary.get('mean_length', -1), sum(lengths) / len(lengths)):
    return 'length totals differ from the per-problem lengths'
  return None


def row_error(values):
  """Why one per-problem row of census/aggregate.py is not self-consistent (counts rebuilt from its bits and lengths), or None."""
  if not isinstance(values, list) or len(values) != len(PER_PROBLEM_FIELDS):
    return f'{values!r} does not have the fields {PER_PROBLEM_FIELDS}'
  row = dict(zip(PER_PROBLEM_FIELDS, values))
  lengths, fin, cor, cut = row['lengths'], row['finished_bits'], row['correct_bits'], row['truncated_bits']
  if not (isinstance(lengths, list) and len(lengths) == SAMPLES
          and all(type(n) is int and 0 <= n <= MAX_TOKENS for n in lengths)):   # noqa: E721  (bool is not a length)
    return f'lengths {lengths!r}'
  if not all(isinstance(bits, str) and len(bits) == SAMPLES and set(bits) <= {'0', '1'} for bits in (fin, cor, cut)):
    return f'bits {fin!r} / {cor!r} / {cut!r}'
  if any(t == '1' and (f == '1' or n != MAX_TOKENS) for t, f, n in zip(cut, fin, lengths)):
    return 'a truncated sample that finished or is not exactly the token limit long'
  cf = [c == f == '1' for c, f in zip(cor, fin)]
  want = dict(correct=cor.count('1'), finished=fin.count('1'), correct_finished=sum(cf),
              correct_finished_le_8192=sum(x and n <= 8192 for x, n in zip(cf, lengths)),
              correct_finished_le_12288=sum(x and n <= 12288 for x, n in zip(cf, lengths)), max_length=max(lengths),
              truncated=cut.count('1'))
  if any(row[key] != value for key, value in want.items()):
    return f'counts {[row[k] for k in want]} differ from the bits and lengths {list(want.values())}'
  if any(f == '1' and n == 0 for f, n in zip(fin, lengths)):
    return 'a finished sample of length 0'
  if not math.isclose(row['mean_length'], sum(lengths) / SAMPLES, abs_tol=0.051):
    return f'mean length {row["mean_length"]!r}'
  return None


def problem_ids(data):
  return [json.loads(line)['problem_id'] for line in data.decode().split('\n') if line.strip()]


def decode_line(line):
  """(summary, sha256 of the JSON body census.json holds) of a CENSUS line; ValueError when it does not decode."""
  payload = line[len('CENSUS '):].strip()
  if len(payload) > LINE_LIMIT:
    raise ValueError(f'CENSUS line of {len(payload)} characters > {LINE_LIMIT}')
  body = gzip.decompress(base64.b64decode(payload, validate=True))
  return json.loads(body), sha256(body)


class Supervisor(gap.Supervisor):

  def __init__(self):   # pylint: disable=super-init-not-called
    base.Supervisor.__init__(self)   # not gap_check's: its run table, checkpoint and validation gate are not this one's
    recorded = self.state.setdefault('sft_checkpoint', SFT['checkpoint'])
    if recorded != SFT['checkpoint']:
      raise ValueError(f'state was started with SFT checkpoint {recorded}, not {SFT["checkpoint"]}')
    self.launching = None
    self.staged_hashes = None
    self.stranded = None

  def src(self):
    return f'{sweep.Supervisor.src(self)}-census'

  def gap_dir(self):
    return f'{self.src()}/{base.REL_EVAL}/census'

  def eval_out(self, label):
    return out_prefix(label, PROTOCOLS[label]['sha'])

  def eval_checkpoint(self, label):
    spec = RUN_BY_NAME.get(label)
    if spec is None:
      return None
    return (IT_MODEL_ID if spec['model'] == 'it' else SFT['checkpoint']), False

  def validation_open(self):
    return True

  def eval_todo(self):
    busy = {p.get('eval') for p in self.live()} | {p['eval'] for p in self.state.get('orphans', [])}
    evals = self.state['evals']
    return [label for label in RUN_ORDER if label not in busy and evals[label]['status'] == 'PENDING' and self.eval_checkpoint(label)]

  def hold(self, why):
    raise AssertionError(f'the census has no validation gate ({why})')

  def requeue_eval(self, p, label):
    if label and self.state['evals'][label]['status'] == 'DONE':
      p.pop('eval_failure', None)
      return
    base.Supervisor.requeue_eval(self, p, label)

  # ---------------------------------------------------------------- launch
  def host_files_command(self):
    gap_dir = self.gap_dir()
    return ['set -e', f'mkdir -p {shlex.quote(gap_dir)}'] + [diag.file_command(STAGED[name], f'{gap_dir}/{name}') for name in HOST_FILES]

  def stage_commands(self, label):
    """The SSH commands of a launch, in order: the benchmarks parts and their join, then the host files and the run's files."""
    run_dir = f'{self.gap_dir()}/{label}'
    files = STAGED[label]
    return (benchmarks_commands(run_dir, files['benchmarks.jsonl'])
            + ['; '.join(self.host_files_command()
                         + [diag.file_command(files[name], f'{run_dir}/{name}') for name in ('protocol.json', 'generate.py')])])

  def stage(self, p):
    commands = ['; '.join(self.host_files_command())] if self.launching is None else self.stage_commands(self.launching)

    def host(worker):
      for command in commands:
        sweep.ssh(p, command, worker, timeout=120)

    sweep.per_host(p, host)
    if self.launching is not None:
      hashes = {name: sha256(STAGED[name]) for name in HOST_FILES}
      staged = self.state['evals'][self.launching].setdefault('host_files_staged', [])
      if hashes not in [item['host_files_sha256'] for item in staged]:
        staged.append(dict(host_files_sha256=hashes, first_staged_at=time.time()))

  def engine_env(self, p, label, target):
    env = base.Supervisor.engine_env(self, p, label, target)
    proto = PROTOCOLS[label]
    env.update(RUN=label, PROTOCOL_KEY=proto['sha'][:12], PROTOCOL_SHA=proto['sha'], GENERATE_SHA=proto['generate_sha'],
               BENCHMARKS_SHA=proto['protocol']['benchmarks_sha256'], CHUNKS=proto['protocol']['chunks'])
    return env

  def stop_units(self, p):
    """gap_check's stop, but an OS error while stopping (say the gcloud binary failing to start) counts as an unconfirmed stop,
    so the caller keeps an orphan (which blocks a new slice) instead of the exception skipping that bookkeeping."""
    try:
      return super().stop_units(p)
    except OSError as exc:
      sweep.log(f'{p.get("session")} stopping engines: {type(exc).__name__}: {str(exc)[:300]}')
      return False

  # ---------------------------------------------------------------- result
  def recover_result(self, p):
    if p['phase'] not in ('READY', 'EVAL') or not p.get('eval') or not p.get('attempt'):
      return False
    label = p['eval']
    record = gap.load_result(result_path(label)) or {}
    if not (self.state['evals'][label]['status'] == 'DONE'
            or (record.get('attempt') == p['attempt'].get('id') and record.get('protocol_sha256') == PROTOCOLS[label]['sha'])):
      return False
    sweep.log(f'{p["session"]} run {label}: result of attempt {p["attempt"].get("id")} already written; committing it')
    self.commit_result(p, label, record)
    return True

  def finish_eval(self, p, label, timeout):
    """census/aggregate.py on host 0 (one line back), decoded and checked against the run, then results/<run>.json."""
    del timeout
    timeout = AGGREGATE_TIMEOUT
    spec, entry = RUN_BY_NAME[label], self.state['evals'][label]
    run_dir = f'{self.gap_dir()}/{label}'
    args = [self.eval_out(label), label, CHUNKS, PROBLEMS, SAMPLES, MAX_TOKENS, spec['model'], PROTOCOLS[label]['sha'],
            f'{run_dir}/benchmarks.jsonl', PROTOCOLS[label]['protocol']['benchmarks_sha256']]
    try:
      result = sweep.ssh(p, f'python3 {shlex.quote(self.gap_dir() + "/aggregate.py")} {shlex.join(str(a) for a in args)}', 0,
                         timeout=timeout, check=False)
      stdout, problem = result.stdout or '', f'exit {result.returncode}: {(result.stderr or "")[-200:]}'
    except subprocess.TimeoutExpired as exc:
      stdout, problem = exc.stdout or '', str(exc)
      stdout = stdout.decode(errors='replace') if isinstance(stdout, bytes) else stdout
    except RuntimeError as exc:
      stdout, problem = '', str(exc)
    lines = stdout.strip().splitlines()
    line = lines[-1] if lines else ''
    summary, body_sha = None, None
    if line.startswith('CENSUS '):
      try:   # printed only after census.json was read back from the bucket; a line cut off in transit does not decode
        summary, body_sha = decode_line(line)
      except (ValueError, OSError, EOFError):
        summary = None
    if summary is None and not line.startswith(('INCOMPLETE ', 'FAILED ')):
      identity = self.node_identity(p)
      if identity == 'same':
        self.fail_eval(p, f'aggregate: {(line[:300] if not line.startswith("CENSUS ") else "undecodable CENSUS line") or problem}')
      else:
        self.lost(p, identity, f'aggregate: {problem}')
      return
    if summary is None:
      self.fail_eval(p, f'aggregate: {line[:300]}')
      return
    try:
      why = summary_error(summary, label, entry['checkpoint'])
    except (ValueError, AttributeError, TypeError, KeyError) as exc:
      why = f'unreadable CENSUS summary ({type(exc).__name__}: {exc})'
    if why:
      self.fail_eval(p, f'aggregate: {why}')
      return
    protocol = PROTOCOLS[label]['protocol']
    record = dict(
        summary, run=label, spec=spec, protocol_sha256=PROTOCOLS[label]['sha'], census_json_sha256=body_sha,
        schema=protocol['schema'], out=self.eval_out(label), checkpoint=entry['checkpoint'], sampling=protocol['sampling'],
        engine={k: protocol['engine'][k] for k in ('backend', 'max_model_len', 'max_num_seqs', 'max_num_batched_tokens',
                                                   'hbm_utilization', 'prefix_caching')},
        placement=dict(accelerator=p.get('accelerator'), tpu_name=p.get('tpu_name'), engines=p['hosts'] * base.CHIPS_PER_HOST),
        host_files_staged=entry.get('host_files_staged') or [], attempt=p['attempt']['id'],
        generate_py_sha256=PROTOCOLS[label]['generate_sha'], finished_at=time.time())
    sweep.atomic(result_path(label), record)
    self.commit_result(p, label, record)

  def commit_result(self, p, label, record):
    entry = self.state['evals'][label]
    if entry['status'] != 'DONE':
      n = record['samples']
      brief = dict(correct=record['correct'] / n, correct_finished=record['correct_finished'] / n, truncated=record['truncated'] / n,
                   mean_length=record['mean_length'], mixed=mixed_fraction([v[3] for v in record['per_problem'].values()]))
      entry.update(status='DONE', session=None, finished_at=time.time(), summary=brief)
      sweep.log(f'run {label} DONE: correct {brief["correct"]:.4f}, correct+finished {brief["correct_finished"]:.4f}, truncated '
                f'{brief["truncated"]:.3f}, mean length {brief["mean_length"]:.0f}, mixed (1-7 of 8 correct+finished) '
                f'{brief["mixed"]:.3f}')
    self.save()
    self.clean_attempt(p, complete=True)
    p.update(eval=None, attempt=None)
    self.set_phase(p, 'READY')

  # ---------------------------------------------------------------- one slice, status
  def unrecorded_claims(self):
    try:
      claims = sweep.jobman('active_claims')
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
      sweep.log(f'active claims unreadable: {exc}')
      return None
    held = {(p.get('claim') or {}).get('run_id') for p in self.live()}
    return [c for c in claims if c.get('experiment_id') == EXP and c.get('run_id') not in held]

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
        unrecorded_claims=self.stranded, sft_checkpoint=SFT['checkpoint'],
        progress=dict(completed=sum(e['status'] == 'DONE' for e in evals.values()), total=len(RUNS), unit='runs'),
        evals={label: dict({k: evals[label].get(k) for k in ('status', 'session', 'failures', 'summary', 'checkpoint')},
                           protocol_sha256=PROTOCOLS[label]['sha'], out=self.eval_out(label))
               for label in RUN_ORDER},
        placements=[{k: p.get(k) for k in keys} for p in live],
        recent_closed=[{k: p.get(k) for k in keys} for p in self.state['placements'].values()
                       if p.get('closed') and time.time() - p['closed'] < 6 * 3600]))

  def require_active(self):
    life = self.lifecycle()
    if life != 'ACTIVE' and not self.live() and not self.state.get('orphans'):
      self.write_status(life)
      sweep.log(f'Jobman lifecycle for {EXP} is {life}; register or set it ACTIVE before starting')
      raise SystemExit(2)
    return life


def result_path(label, results_dir=None):
  return Path(results_dir or RUN_DIR / 'results') / f'{label}.json'


# ------------------------------------------------------------------------------------------------ report
def mixed_probability(k, samples, group):
  """Plug-in probability that a group of `group` rollouts is mixed (0 < correct < group) at pass rate k / samples."""
  p = k / samples
  return 1 - p ** group - (1 - p) ** group


def mixed_fraction(counts, samples=SAMPLES):
  return sum(0 < k < samples for k in counts) / len(counts) if counts else 0.0


def nearest_rank(values, q):
  v = sorted(values)
  return v[max(math.ceil(q * len(v)) - 1, 0)] if v else None


def stats_block(rows, samples=SAMPLES):
  """Report numbers for a list of per-problem rows (dicts of aggregate.py's per_problem fields)."""
  n = len(rows)
  lengths = [x for r in rows for x in r['lengths']]
  out = dict(problems=n, samples=n * samples)
  reward = {16384: [r['correct_finished'] for r in rows], 12288: [r['correct_finished_le_12288'] for r in rows],
            8192: [r['correct_finished_le_8192'] for r in rows]}
  for cap, counts in list(reward.items()) + [('any', [r['correct'] for r in rows])]:   # 'any': Math-Verify correct, any finish
    out[f'cap_{cap}'] = dict(
        histogram=[sum(k == j for k in counts) for j in range(samples + 1)], mean_pass=sum(counts) / (n * samples) if n else 0.0,
        mixed=mixed_fraction(counts, samples),
        expected_mixed_g8=sum(mixed_probability(k, samples, 8) for k in counts) / n if n else 0.0,
        expected_mixed_g16=sum(mixed_probability(k, samples, 16) for k in counts) / n if n else 0.0)
  correct = [r['correct'] for r in rows]
  cf = sum(reward[16384])
  out.update(
      correct_any_finish=sum(correct) / (n * samples) if n else 0.0, mixed_correct_any_finish=mixed_fraction(correct, samples),
      mean_length=sum(lengths) / len(lengths) if lengths else None, p95_length=nearest_rank(lengths, 0.95),
      truncation=sum(r['truncated'] for r in rows) / (n * samples) if n else 0.0,
      correct_finished=cf, share_correct_finished_le_8192=sum(reward[8192]) / cf if cf else None,
      share_correct_finished_le_12288=sum(reward[12288]) / cf if cf else None)
  return out


def report_data(results_dir=None, selection_path=None):
  """({run: {stratum or 'all': stats_block}}, selection, {run: validated result record}) from the local results and
  rl/census/selection.json; None for a run not done."""
  selection = json.loads(Path(selection_path or SELECTION_PATH).read_text())
  stratum = {c['problem_id']: f'Q{c["stratum"]}' for c in selection['chosen']}
  out, records = {}, {}
  for spec in RUNS:
    r = gap.load_result(result_path(spec['run'], results_dir))
    records[spec['run']] = r
    if r is None:
      out[spec['run']] = None
      continue
    suite = {item['run']: item for item in json.loads(SUITE_PATH.read_text())['runs']}
    want = dict(protocol_sha256=suite[spec['run']]['protocol_sha256'], benchmarks_sha256=selection['benchmarks_sha256'],
                checkpoint=IT_MODEL_ID if spec['model'] == 'it' else CHECKPOINT, per_problem_fields=PER_PROBLEM_FIELDS)
    stale = {k: r.get(k) for k, v in want.items() if r.get(k) != v}
    if stale:
      raise ValueError(f'{spec["run"]}: result of another protocol, sample or checkpoint: {stale}')
    protocol_bytes = (PROTOCOL_DIR / f'{spec["run"]}.json').read_bytes()   # one read: the bytes hashed are the bytes parsed
    protocol = json.loads(protocol_bytes)
    if sha256(protocol_bytes) != r['protocol_sha256'] or \
        protocol['decided']['selection']['strata_sha256'] != strata_sha256(selection):
      raise ValueError(f'{spec["run"]}: selection.json strata differ from the ones its protocol records')
    why = finish_error(r, spec['model']) or totals_error(r, r['per_problem'])
    if why:
      raise ValueError(f'{spec["run"]}: {why}')
    rows = {pid: dict(zip(PER_PROBLEM_FIELDS, values)) for pid, values in r['per_problem'].items()}
    if set(rows) != set(stratum):
      raise ValueError(f'{spec["run"]}: result problems differ from selection.json')
    groups = {'all': list(rows.values())}
    for key in sorted(set(stratum.values())):
      groups[key] = [row for pid, row in rows.items() if stratum[pid] == key]
    out[spec['run']] = {key: stats_block(rows_) for key, rows_ in groups.items()}
  return out, selection, records


def pct(x):
  return '-' if x is None else f'{100 * x:.1f}'


def report_text(results_dir=None, selection_path=None):
  data, selection, records = report_data(results_dir, selection_path)
  bounds = selection['strata']
  lines = ['Stage 0 rollout census: 512 RL-pool problems x 8 samples, t 1.0, top_p 1.0, no top_k, 16,384 new tokens.',
           'Reward = Math-Verify correct AND finished (stop token); "cap" counts a correct finished sample only if its length '
           '(stop token included) is within the cap; cap "any" = Math-Verify correct whatever the finish (truncated included). Mixed = 1-7 of 8; E[mixed@G] = mean over problems of 1 - p^G - (1-p)^G '
           '(plug-in p = k/8). Strata: R1 median correct-trace chars ' +
           ', '.join(f'{k} {v["rule"]} = {v["r1_median_chars"][0]:g}..{v["r1_median_chars"][1]:g}' for k, v in bounds.items()) + '.',
           'Grader timeouts (pinned grade.py counts a sample still being graded at its chunk deadline as wrong) and extraction '
           'failures (no \\boxed{}) are listed per run; timeouts bias the pass rates down.']
  for spec in RUNS:
    run = spec['run']
    lines += ['', f'## {run}']
    if data[run] is None:
      lines.append(f'not done ({result_path(run)} missing)')
      continue
    r = records[run]   # the record report_data validated
    lines.append(f'grader timeouts {r.get("timeouts")}, extraction failures {r.get("extraction_failures")}, stopped at other '
                 f'tokens {r.get("stopped_other")} {r.get("stopped_other_reasons")}; {r.get("placement")}; protocol '
                 f'{r["protocol_sha256"][:12]}')
    lines.append('| stratum | cap | hist 0..8 | mean pass (%) | mixed (%) | E[mixed@8] (%) | E[mixed@16] (%) |')
    lines.append('|---|---|---|---|---|---|---|')
    for key, block in data[run].items():
      for cap in (16384, 12288, 8192, 'any'):
        c = block[f'cap_{cap}']
        lines.append(f'| {key} | {cap if cap == "any" else f"{cap:,}"} | {" ".join(map(str, c["histogram"]))} | {pct(c["mean_pass"])} | {pct(c["mixed"])} | '
                     f'{pct(c["expected_mixed_g8"])} | {pct(c["expected_mixed_g16"])} |')
    lines += ['', '| stratum | correct, any finish (%) | mixed, any finish (%) | mean length | p95 length | truncated (%) | '
              'correct+finished | share <= 8k (%) | share <= 12k (%) |', '|---|---|---|---|---|---|---|---|---|']
    for key, b in data[run].items():
      lines.append(f'| {key} | {pct(b["correct_any_finish"])} | {pct(b["mixed_correct_any_finish"])} | '
                   f'{b["mean_length"]:.0f} | {b["p95_length"]} | {pct(b["truncation"])} | {b["correct_finished"]} | '
                   f'{pct(b["share_correct_finished_le_8192"])} | {pct(b["share_correct_finished_le_12288"])} |')
  return '\n'.join(lines)


# ------------------------------------------------------------------------------------------------ Jobman, CLI
def register():
  import yaml
  from jobman.board import BoardRegistry, default_registry_path
  from jobman.board_assignments import request_lock
  from jobman.database import Database

  db = Database()
  entry = dict(id=EXP, title='Gemma 4 E4B RL arm stage 0 rollout census (SFT start checkpoint and E4B-it; 512 RL-pool problems x 8)',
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
      staging = registry.with_suffix('.yaml.census-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  before = db.experiment_states().get(EXP)
  db.register_experiment_shards(EXP, ['eval'])
  if before is None:
    db.set_experiment_lifecycle(EXP, 'ACTIVE', note=f'RL stage 0 rollout census, suite {sweep.EVAL_SHA[:12]}; status: {sweep.STATUS_PATH}')
  row = db.experiment_states().get(EXP)
  print(f'Jobman: {EXP} registered; lifecycle {row["lifecycle"] if row is not None else None}')


def run_lock(parser):
  RUN_DIR.mkdir(parents=True, exist_ok=True)
  lock = (RUN_DIR / 'run.lock').open('a')
  try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError:
    print(f'{parser.prog}: another census.py process holds {RUN_DIR / "run.lock"}', file=sys.stderr)
    raise SystemExit(gap.LOCKED_EXIT)
  return lock


def main():
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('action', choices=('build', 'register', 'labels', 'candidates', 'run', 'report'))
  args = parser.parse_args()
  if args.action == 'build':
    for path, data in build_files().items():
      path.parent.mkdir(parents=True, exist_ok=True)
      path.write_bytes(data)
      print(f'wrote {path} sha256 {sha256(data)}')
    return
  if args.action == 'report':
    print(report_text())
    return
  try:
    configure()
  except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
    parser.error(str(exc))
  if args.action == 'register':
    register()
    return
  lock = run_lock(parser) if args.action == 'run' else None
  try:
    controller = Supervisor()
  except ValueError as exc:
    parser.error(str(exc))
  if args.action == 'labels':
    queue = controller.eval_todo()
    print(json.dumps(dict(
        suite_sha256=sweep.EVAL_SHA, src=controller.src(), runtime=sweep.RUNTIME, unit=sweep.UNIT, queue=queue,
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
  else:
    controller.require_active()
    controller.save()
    controller.run()
  del lock


if __name__ == '__main__':
  main()
