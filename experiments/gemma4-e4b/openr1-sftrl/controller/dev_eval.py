"""Hard-math dev eval of Gemma 4 E4B math SFT checkpoints: protocol e4b-hardmath-dev-v1 (MATH-L5-dev + AIME-hist-dev).

Design: eval/DEV-SET-DESIGN.md (user 2026-11-29: "Yes, design it", then "OK to do the HF downloads, build it"). The dev set is
the metric for choosing recipes: frozen, decontaminated, disjoint from every test benchmark. Its files live in eval/devset/
(written by eval/devset/build_devset.py). This controller never rebuilds or edits them; it reads both at startup:
  protocol.json     the pinned protocol (e4b-openr1-math-benchmarks-v1 @ c2eeacf, protocol.json sha256 062355133fcc) with only
                    schema, decided, benchmark_order, benchmarks, dataset, benchmarks_sha256, chunks and chunk_rule changed.
                    The panel sizes, samples per problem (n) and chunks come from here (design: 400 + about 200 problems,
                    n = 4, 16 chunks).
  benchmarks.jsonl  rows in the pinned row schema: 'math500' rows (panel A, MATH Level 5 problems that are not in MATH-500, ids
                    math500-dva-<12 hex>) and 'aime26' rows (panel B, historical AIME, ids aime26-dvb-<12 hex>). Its SHA-256
                    must be protocol.json's benchmarks_sha256 and its ids must give the protocol's selection_sha256.
The protocol's SHA-256 is recorded in the state at the first start (a saved state of another protocol, or of none, is
refused), names the output prefix and is written into every result. The benchmark keys and id prefixes reuse the pinned names on purpose: the pinned
aggregate.py accepts only the id prefixes aime26, math500 and gsm8kp, so the pinned generate.py, grade.py and aggregate.py run
unchanged. Local result files rename the keys (PANELS): math500 -> math_l5_dev, aime26 -> aime_hist_dev. Outputs go to
gs://rebecca_east5/gemma4-e4b-openr1-sftrl/eval/<first 12 hex of the dev protocol.json SHA-256>/<label>, so they never mix with
MATH-500 or AIME 2026 results.

Labels, in queue order (edit BASELINES and MANIFEST_EXPERIMENTS):
  baselines    the design's validation checkpoints (constant 3e-5 epochs 1 and 4, cosine 6e-5 epoch 3), resolved read-only from
               the 26K sweep state with screen_eval's rule (supervisor.Supervisor.eval_checkpoint; a path that differs from the
               one the sweep's own eval recorded is refused);
  experiments  runs/<EXP>/checkpoints.json for every EXP in MANIFEST_EXPERIMENTS, validated as screen_eval does. A label is
               evaluated once its "saved" is true, under the name <EXP>--<label>.

The controller is screen_eval.Supervisor (an eval_60k.Supervisor) with this experiment's identity. Claim, setup, per-chip vLLM
engines, aggregate, release and orphans come from eval_60k. The label queue, launch provenance, the unrecorded-claim guard and
the per-problem fetch come from screen_eval. It has its own host clone (<pin>-hardmath-dev), runtime and units (e4bdev-*).
When setup finishes and before each attempt it stages protocol.json and benchmarks.jsonl: the bytes read and checked at
startup, gzip-compressed and base64-encoded, sent in parts so that no SSH command exceeds 64,000 characters (Linux caps one
argument at 128 KiB). The host checks the SHA-256 before a file replaces anything. There is no TRANSFORM step: the benchmarks
file is staged, not derived on the host. Staging that fails STAGE_TRIES times in a row releases the slice.
Accepted, as in eval_60k and screen_eval: finished chunks are reused by label and protocol (output prefix), and the pinned host
files record no checkpoint per chunk. A label stays bound to the checkpoint first recorded in this experiment's state, so never
delete the state and then reuse a label for another checkpoint.

Placement: one us-east5-a v5p-32 (preferred: 16 engines, so one chunk each with 16 chunks) or v5p-16 (8 engines) at a time.
Never v5p-64 or v6e, and only slots that are unowned or this experiment's.

Results: runs/gemma4-e4b-hardmath-dev/results/eval-<label>.json. A result is accepted only when the summary covers exactly the
protocol's problems x n samples per panel (400 x 4 = 1,600 for panel A as designed) and the chunks' per-problem counts agree
with it. Each file holds, per renamed benchmark: accuracy with its problem-level SE, pass@n, truncation, mean completion
tokens, format-valid rate, and per-problem counts for paired comparisons.

  dev_eval.py register    Jobman experiment (run with ~/.venvs/jobman-v4/bin/python)
  dev_eval.py labels      read-only: each label's checkpoint, status, queue position, output prefix; skipped entries
  dev_eval.py candidates  dry run of the capacity step (probes READY slots over SSH; claims nothing)
  dev_eval.py run         the controller loop (systemd user unit gemma4-e4b-hardmath-dev.service)
  dev_eval.py compare     read-only: per benchmark, evaluated labels with paired differences against the references (--ref)
"""
import argparse
import base64
import fcntl
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen_eval as screen  # noqa: E402  (imports eval_60k as screen.base and ../supervisor.py as screen.sweep)

base, sweep = screen.base, screen.sweep
EXP = 'gemma4-e4b-hardmath-dev'
RUNS_DIR = sweep.HERE / 'runs'
RUN_DIR = RUNS_DIR / EXP
FILES = sweep.HERE / 'eval' / 'devset'
PROTOCOL_PATH = FILES / 'protocol.json'
BENCHMARKS_PATH = FILES / 'benchmarks.jsonl'
SCHEMA = 'e4b-hardmath-dev-v1'
# Host benchmark key (the pinned name, which the pinned aggregate.py needs; also the rows' "source") -> the name in local result
# files and the problem-id pattern. The protocol's benchmark_order must be these keys in this order. How many problems each has
# and its samples per problem come from protocol.json (COUNTS).
PANELS = {
    'math500': dict(name='math_l5_dev', id=re.compile(r'math500-dva-[0-9a-f]{12}')),
    'aime26': dict(name='aime_hist_dev', id=re.compile(r'aime26-dvb-[0-9a-f]{12}')),
}
NAMES = tuple(panel['name'] for panel in PANELS.values())
MAX_SAMPLES = 64   # samples per problem: the engine's max_num_seqs, and the most screen_eval's per-problem checks accept
ROW_KEYS = ['idx', 'problem_id', 'source', 'problem', 'answer', 'n']   # the pinned benchmarks.jsonl row schema, in order
# The only protocol keys the dev protocol may change from the pinned one.
CHANGED = {'schema', 'decided', 'benchmark_order', 'benchmarks', 'dataset', 'benchmarks_sha256', 'chunks', 'chunk_rule'}
UNIT = 'e4bdev'
# us-east5-a only (base.ZONE). Not v5p-64 (the 26K sweep's) and not v6e. In this order of preference when both are free: with 16
# chunks a v5p-32 runs one chunk per engine, a v5p-16 two.
ACCELERATORS = ('v5p-32', 'v5p-16')
# The 26K sweep's state, read-only. Baseline checkpoints follow its supervisor's own rule.
SWEEP_STATE = RUNS_DIR / 'gemma4-e4b-openr1-sftrl-20261112' / 'supervisor-state.json'
# Queue order: these first (the design's validation checkpoints, which span the MATH-500 L5 band: 6.7%, 20.1%, 25.6%), then the
# experiment labels.
BASELINES = ('full-fp32w-const-lr3e-5-ep1', 'full-fp32w-const-lr3e-5-ep4', 'full-fp32w-lr6e-5-ep3')
# Experiments whose controllers write runs/<EXP>/checkpoints.json (format in screen_eval.py), in queue order. The same list as
# screen_eval's: the dev set is meant to replace the MATH-500 screen for choosing recipes.
MANIFEST_EXPERIMENTS = ('gemma4-e4b-sft26k-lencap', 'gemma4-e4b-sft26k-cooldown', 'gemma4-e4b-sft60k-packcmp',
                        'gemma4-e4b-it-sft26k',
                        'gemma4-e4b-bigsft-cooldown')   # big-packed-sft stage 3 decayed epoch 1 (user 2026-12-02)
# Untrained start checkpoints that one experiment's manifest may name although they are not tunix .../model_params items:
# MaxText base items written by a conversion, which eval/convert.py also accepts. Exact paths, and only for the named experiment
# (its manifest labels and its result files): gemma-4-E4B-it @ ee0ef60, converted in us-east5 by controller/itsft.py (its it-base
# label; that controller marks it saved only after prep_check.py's round trip passed).
BASE_ITEMS = {'gemma4-e4b-it-sft26k': frozenset({'gs://rebecca_east5/afterpretraining/gemma4-e4b/it-maxtext-ee0ef602/0/items'})}


def experiment_manifest_entries(experiment, path):
  """screen.manifest_entries, with the experiment's BASE_ITEMS also accepted as checkpoints while it reads this one manifest."""
  allowed = BASE_ITEMS.get(experiment, frozenset())
  original = screen.valid_checkpoint
  screen.valid_checkpoint = lambda uri: original(uri) or (isinstance(uri, str) and uri in allowed)
  try:
    return screen.manifest_entries(experiment, path)
  finally:
    screen.valid_checkpoint = original


def result_checkpoint_ok(label, checkpoint):
  """A result file's checkpoint: a .../model_params path, or a BASE_ITEMS path of the experiment the label belongs to."""
  if screen.valid_checkpoint(checkpoint):
    return True
  return isinstance(checkpoint, str) and any(isinstance(label, str) and label.startswith(f'{experiment}--') and checkpoint in paths
             for experiment, paths in BASE_ITEMS.items())
REFERENCES = BASELINES   # compare's default references
for _name in BASELINES + MANIFEST_EXPERIMENTS:
  if not screen.NAME.fullmatch(_name) or len(_name) > screen.MAX_NAME:
    raise ValueError(f'bad label or experiment name {_name!r}')
if not set(REFERENCES) <= set(BASELINES):
  raise ValueError('references must be baselines')
# One SSH command is one argument twice: gcloud's --command= locally and `bash -c` on the host. Linux caps one argument at
# 128 KiB (MAX_ARG_STRLEN), so a command stays under MAX_COMMAND characters. A part is a multiple of 4 base64 characters, so
# every part but the last decodes on its own.
PART_CHARS = 60_000
MAX_COMMAND = 64_000   # the size lencap.py's inline staging already sends (48,000 bytes, base64)
STAGE_TRIES = 3        # staging failures in a row on one slice before it is released and skipped for SETUP_DEADLINE
MAX_CHECKPOINT = 299   # characters: DEV_COUNTS cuts conversion checkpoints at 300, so a longer path could never be confirmed
STAGED = {}     # file name -> the bytes configure() checked; every attempt stages exactly these
PROBLEMS = {}   # host benchmark key -> its problem ids in file order, set by configure()
COUNTS = {}     # host benchmark key -> (problems, samples per problem) from protocol.json, checked against benchmarks.jsonl


def sha256(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def canonical(value):
  return json.dumps(value, sort_keys=True)


def positive_int(value, high):
  return type(value) is int and 0 < value <= high   # noqa: E721  (not True, not 4.0)


def check_files(protocol: bytes, benchmarks: bytes, pinned_protocol: dict):
  """(parsed protocol, {host key: problem ids in file order}, {host key: (problems, n)}) once the protocol is the pinned one
  outside CHANGED with this schema and PANELS as its benchmarks, and benchmarks.jsonl matches its benchmarks_sha256, panel sizes,
  n, selection_sha256 and the pinned row schema. Raises ValueError otherwise."""
  p = json.loads(protocol.decode('utf-8'))   # the host reads it as UTF-8 text
  if not isinstance(p, dict) or p.get('schema') != SCHEMA:
    raise ValueError(f'dev protocol schema is not {SCHEMA}')
  # As JSON text, so that 16384.0 or false cannot stand in for a pinned 16384 or 0.
  changed = {key for key in p if key in pinned_protocol and canonical(p[key]) != canonical(pinned_protocol[key])}
  if list(p) != list(pinned_protocol) or changed - CHANGED:
    raise ValueError(f'dev protocol may differ from the pinned one only in {sorted(CHANGED)}; it also differs in '
                     f'{sorted(changed - CHANGED) or "its keys"}')
  if sha256(benchmarks) != p['benchmarks_sha256']:
    raise ValueError(f'{BENCHMARKS_PATH} does not match protocol.json benchmarks_sha256 {str(p["benchmarks_sha256"])[:12]}')
  bench = p['benchmarks']
  if p['benchmark_order'] != list(PANELS) or not isinstance(bench, dict) or set(bench) != set(PANELS):
    raise ValueError(f'dev protocol benchmarks are not {list(PANELS)} in this order')
  if not all(isinstance(bench[key], dict) and positive_int(bench[key].get('problems'), 10**6)
             and positive_int(bench[key].get('n'), MAX_SAMPLES) for key in PANELS):
    raise ValueError(f'dev protocol benchmarks need a positive integer problems and n (at most {MAX_SAMPLES})')
  counts = {key: (bench[key]['problems'], bench[key]['n']) for key in PANELS}
  if not positive_int(p['chunks'], sum(problems for problems, _ in counts.values())):
    raise ValueError('dev protocol chunks must be a positive integer, at most the number of problems')
  text = benchmarks.decode('utf-8')
  if not text.endswith('\n'):
    raise ValueError('benchmarks.jsonl does not end with a newline')
  ids = {key: [] for key in PANELS}
  every = []
  for i, line in enumerate(text[:-1].split('\n')):
    row = json.loads(line)
    if not (isinstance(row, dict) and list(row) == ROW_KEYS and type(row['idx']) is int and row['idx'] == i   # noqa: E721
            and row['source'] in PANELS
            and type(row['n']) is int and row['n'] == counts[row['source']][1]   # noqa: E721
            and isinstance(row['problem_id'], str) and PANELS[row['source']]['id'].fullmatch(row['problem_id'])
            and all(isinstance(row[k], str) and row[k].strip() for k in ('problem', 'answer'))):
      raise ValueError(f'benchmarks.jsonl row {i} does not have idx {i}, a dev source, its panel\'s n and id pattern, and the '
                       'pinned schema')
    ids[row['source']].append(row['problem_id'])
    every.append(row['problem_id'])
  got = {key: len(ids[key]) for key in PANELS}
  if got != {key: problems for key, (problems, _) in counts.items()}:
    raise ValueError(f'benchmarks.jsonl has {got} problems, the protocol {counts} (problems, n)')
  if len(set(every)) != len(every):
    raise ValueError('benchmarks.jsonl repeats a problem id')
  if not isinstance(p['decided'], dict) or screen.ids_sha256(every) != p['decided'].get('selection_sha256'):
    raise ValueError('benchmarks.jsonl problem ids do not match the protocol selection_sha256')
  # DEV_COUNTS returns every problem's counts and the chunk list on one line of at most 65,536 characters: refuse a set it could
  # not report (counts are at most n <= MAX_SAMPLES; 4,096 characters cover its capped label, lists, numbers and hash).
  largest = (len(json.dumps({pid: [MAX_SAMPLES] * 3 for pid in every}, separators=(',', ':')))
             + len(json.dumps(list(range(p['chunks'])), separators=(',', ':'))))
  if largest + 4096 > 65536:
    raise ValueError(f'{len(every)} problems are too many for one DEV_COUNTS line ({largest} characters of counts and chunks)')
  return p, ids, counts


def configure():
  base.EXP = EXP
  base.LABELS = BASELINES   # eval_60k's static labels; experiment labels join the state as their manifests list them
  base.RUN_DIR = RUN_DIR
  base.ACCELERATORS = ACCELERATORS
  base.configure()   # reads the pinned protocol and points sweep's paths, labels and runtime at this experiment
  if sweep.EVAL_SHA != screen.PINNED_PROTOCOL_SHA:
    raise ValueError('pinned protocol SHA-256 changed')
  pinned_protocol, pinned_key = sweep.EVAL_PROTOCOL, sweep.EVAL_KEY
  engine = base.ENGINE_PATH.read_bytes()
  if len(engine) > 32_768 or sha256(engine) != base.ENGINE_SHA:   # as eval_60k.stage checks it
    raise ValueError(f'{base.ENGINE_PATH} does not match the approved engine wrapper SHA-256')
  protocol, benchmarks = PROTOCOL_PATH.read_bytes(), BENCHMARKS_PATH.read_bytes()
  p, ids, counts = check_files(protocol, benchmarks, pinned_protocol)
  key = hashlib.sha256(json.dumps(p['runtime'], sort_keys=True).encode()).hexdigest()[:16]
  if key != pinned_key:   # same eval venv as the pinned protocol
    raise ValueError('dev protocol runtime key differs from the pinned one')
  STAGED.clear()
  STAGED.update({base.SCRIPT.name: base.script_bytes(), base.ENGINE_PATH.name: engine,
                 'benchmarks.jsonl': benchmarks, 'protocol.json': protocol})
  PROBLEMS.clear()
  PROBLEMS.update(ids)
  COUNTS.clear()
  COUNTS.update(counts)
  sweep.EVAL_PROTOCOL = p
  sweep.EVAL_SHA = sha256(protocol)
  sweep.EVAL_KEY = key
  sweep.UNIT = UNIT
  # supervisor.capacity orders READY slots by PREFERENCE (sweep.json: fastest first): put this eval's order first.
  sweep.PREFERENCE = list(ACCELERATORS) + [a for a in sweep.PREFERENCE if a not in ACCELERATORS]


# ------------------------------------------------------------------------------------------------ label sources
def load_sources():
  """Every label in queue order (BASELINES, then experiment labels in MANIFEST_EXPERIMENTS and file order), and notes on what
  was skipped. One broken source never hides the others."""
  labels, notes = {}, []
  state, why = screen.read_json(SWEEP_STATE)
  if state is not None and not isinstance(state, dict):
    state, why = None, 'is not a JSON object'
  for label in BASELINES:
    try:
      entry, more = screen.baseline_entry(label, state, why)
    except Exception as exc:  # pylint: disable=broad-except
      entry, more = screen.baseline_entry(label, None, f'not usable ({type(exc).__name__}: {str(exc)[:160]})')
    notes += more
    labels[label] = entry
  for experiment in MANIFEST_EXPERIMENTS:
    try:
      entries, more = experiment_manifest_entries(experiment, RUNS_DIR / experiment / 'checkpoints.json')
    except Exception as exc:  # pylint: disable=broad-except
      entries, more = [], [f'{experiment}: manifest not usable ({type(exc).__name__}: {str(exc)[:160]})']
    notes += more
    labels.update((entry['label'], entry) for entry in entries)   # "<EXP>--<label>" never equals a baseline name
  for entry in labels.values():
    if entry['checkpoint'] and len(entry['checkpoint']) > MAX_CHECKPOINT:   # it could never pass finish_eval: never launch it
      notes.append(f'{entry["label"]}: checkpoint path longer than {MAX_CHECKPOINT} characters')
      entry.update(checkpoint=None, saved=False)
  return dict(labels=labels, notes=notes)


# ------------------------------------------------------------------------------------------------ results
# argv: <out>. Run on host 0 after aggregate.py: screen_eval.PER_PROBLEM (the per-problem counts of <out>/chunk-*.json, which
# <out>/summary.json must hold), plus the label of every chunk and the checkpoint of every <out>/conversion-*.json, so a chunk of
# another label or a conversion of another checkpoint left in the prefix is seen (aggregate.py keeps only the first conversion
# record). The label and those lists are capped: characters outside [A-Za-z0-9_./:-] become '?' (expected values have none, so
# this never makes a mismatch match), then 3 distinct values of at most 200, 100 and 300 characters. The line is therefore at most
# the per-problem counts, the chunk list and about 2.5 KB (check_files refuses a set that would not fit). About 25 KB.
DEV_COUNTS = r'''
import hashlib, json, re, subprocess, sys
out = sys.argv[1]
def clean(value, size):
    return re.sub(r'[^A-Za-z0-9_./:-]', '?', str(value))[:size]
def cat(pattern):
    r = subprocess.run(['gcloud', 'storage', 'cat', pattern], capture_output=True, text=True, timeout=600)
    if r.returncode:
        print('CAT_FAILED ' + pattern + ' ' + ' '.join(r.stderr.split())[-300:])
        sys.exit(1)
    dec, s, i, objs = json.JSONDecoder(), r.stdout, 0, []
    while i < len(s):
        while i < len(s) and s[i].isspace():
            i += 1
        if i < len(s):
            o, i = dec.raw_decode(s, i)
            objs.append(o)
    return objs
chunks = cat(out + '/chunk-*.json')
per_problem = {}
for c in chunks:
    for pid, v in c['per_problem'].items():
        if pid in per_problem:
            print('DUPLICATE_PROBLEM ' + pid[:100])
            sys.exit(1)
        per_problem[pid] = v
summaries = cat(out + '/summary.json')
if len(summaries) != 1 or summaries[0].get('per_problem') != per_problem:
    print('STALE_SUMMARY summary.json does not hold the per-problem counts of the chunks')
    sys.exit(1)
conversions = cat(out + '/conversion-*.json')
rest = json.dumps({k: v for k, v in summaries[0].items() if k != 'per_problem'})
line = 'DEV_COUNTS ' + json.dumps(dict(
    label=clean(summaries[0].get('label'), 200), chunks=sorted(c['chunk'] for c in chunks),
    chunk_labels=sorted({clean(c.get('label'), 200) for c in chunks})[:3],
    protocol_sha256=sorted({clean(c.get('protocol_sha256'), 100) for c in chunks})[:3],
    conversion_checkpoints=sorted({clean(c.get('checkpoint') if isinstance(c, dict) else c, 300) for c in conversions})[:3],
    conversions=len(conversions), summary_sha256=hashlib.sha256(rest.encode()).hexdigest(),
    per_problem=per_problem), separators=(',', ':'))
if len(line) > 65536:
    print('TOO_LARGE ' + str(len(line)))
    sys.exit(1)
print(line)
'''
NUMBERS = ('problems', 'samples', 'samples_per_problem', 'accuracy', 'accuracy_se', 'pass_at_n', 'all_n_correct', 'format_valid',
           'truncated', 'mean_completion_tokens')


def in_range(record, limits):
  """Every key of limits is an int or float in [0, limit] (which also rejects NaN, infinity and booleans)."""
  return all(type(record.get(k)) in (int, float) and 0 <= record[k] <= hi for k, hi in limits.items())   # noqa: E721


def ints(*values):
  return all(type(v) is int for v in values)   # noqa: E721  (not True, not 4.0)


def bench_numbers_ok(bench):
  return screen.numbers_ok(bench) and in_range(bench, dict(pass_at_n=1, all_n_correct=1))


def panel_stats(counts):
  """aggregate.py's per-benchmark numbers that follow from per-problem [correct, valid, samples] counts (its formulas)."""
  acc = [c[0] / c[2] for c in counts]
  mean = sum(acc) / len(acc)
  se = math.sqrt(sum((a - mean) ** 2 for a in acc) / (len(acc) - 1) / len(acc)) if len(acc) > 1 else 0.0
  samples = sum(c[2] for c in counts)
  return dict(accuracy=sum(c[0] for c in counts) / samples, accuracy_se=se, format_valid=sum(c[1] for c in counts) / samples,
              pass_at_n=sum(1 for c in counts if c[0]) / len(counts), all_n_correct=sum(1 for c in counts if c[0] == c[2]) / len(counts))


def counts_ok(counts, samples=None):
  """[correct, format_valid, samples] with integer counts in range (samples fixed when given)."""
  return (isinstance(counts, list) and len(counts) == 3 and all(type(x) is int for x in counts)   # noqa: E721
          and 0 < counts[2] <= MAX_SAMPLES and (samples is None or counts[2] == samples)
          and 0 <= counts[0] <= counts[2] and 0 <= counts[1] <= counts[2])


def summary_error(summary, checkpoint):
  """Why aggregate.py's SUMMARY object is not this dev eval of `checkpoint` over exactly each panel's problems x n samples
  (COUNTS, from protocol.json), or None."""
  if not isinstance(summary, dict) or not isinstance(summary.get('benchmarks'), dict):
    return 'SUMMARY is not a summary object'
  conversion = summary.get('conversion')
  if (summary.get('protocol_sha256') != [sweep.EVAL_SHA] or set(summary['benchmarks']) != set(PANELS)
      or set(COUNTS) != set(PANELS)
      or not isinstance(conversion, list) or [c.get('checkpoint') if isinstance(c, dict) else c for c in conversion] != [checkpoint]):
    return 'protocol, benchmarks or checkpoint differ from the requested eval'
  total = (sum(problems for problems, _ in COUNTS.values()), sum(problems * n for problems, n in COUNTS.values()))
  got = (summary.get('problems'), summary.get('samples'))
  if got != total or not ints(*got):
    return f'covers {got[0]} problems / {got[1]} samples, not {total}'
  if not in_range(summary, dict(format_valid=1, truncated=1, mean_completion_tokens=10**6)):
    return 'overall numbers missing or out of range'
  for key, (problems, n) in COUNTS.items():
    bench, want = summary['benchmarks'][key], (problems, problems * n, n)
    got = (bench.get('problems'), bench.get('samples'), bench.get('samples_per_problem')) if isinstance(bench, dict) else None
    if got != want or not ints(*got):
      return f'{key} covers {got} (problems, samples, samples per problem), not {want}'
    if not bench_numbers_ok(bench):
      return f'{key} numbers missing or out of range'
  return None


def per_problem_error(fetched, summary, label, checkpoint):
  """Why DEV_COUNTS's line does not match this label (summary.json and every chunk), protocol, checkpoint (every conversion
  record), every chunk, the dev problems with their n, and the SUMMARY line, or None."""
  if not isinstance(fetched, dict):
    return 'per-problem line is not a JSON object'
  pp = fetched.get('per_problem')
  if (fetched.get('label') != label or fetched.get('chunk_labels') != [label]
      or fetched.get('protocol_sha256') != [sweep.EVAL_SHA]):
    return 'summary.json or chunk label, or chunk protocol, differ from the requested eval'
  if len(checkpoint) > MAX_CHECKPOINT or fetched.get('conversion_checkpoints') != [checkpoint]:   # DEV_COUNTS cuts at 300
    return f'conversion records name {str(fetched.get("conversion_checkpoints"))[:300]}, not only {checkpoint}'
  chunks = fetched.get('chunks')
  if chunks != list(range(sweep.EVAL_PROTOCOL['chunks'])) or not ints(*chunks):
    return f'chunks {str(chunks)[:80]} are not 0..{sweep.EVAL_PROTOCOL["chunks"] - 1}'
  want = {pid for ids in PROBLEMS.values() for pid in ids}
  if not isinstance(pp, dict) or set(pp) != want:
    return f'summary.json covers {len(pp) if isinstance(pp, dict) else None} problems, not the {len(want)} dev problems'
  for key, ids in PROBLEMS.items():
    n = COUNTS[key][1]
    for pid in ids:
      if not counts_ok(pp[pid], n):
        return f'summary.json {key} per-problem counts {str(pp[pid])[:60]} are not [correct, valid, {n}]'
  for key, ids in PROBLEMS.items():
    bench, stats = summary['benchmarks'][key], panel_stats([pp[pid] for pid in ids])
    if not all(abs(v - bench[k]) <= 1e-9 for k, v in stats.items()):   # written so that NaN fails too
      return f'{key}: per-problem counts differ from the SUMMARY line ({", ".join(sorted(stats))})'
  return None


def result_record(label, summary, per_problem, checkpoint, origin, out):
  """The local result: host benchmark keys renamed (math500 -> math_l5_dev, aime26 -> aime_hist_dev), per-problem counts split
  by benchmark, and the protocol's SHA-256s."""
  return dict(
      label=label, schema=SCHEMA, protocol_sha256=sweep.EVAL_SHA, benchmarks_sha256=sweep.EVAL_PROTOCOL['benchmarks_sha256'],
      selection_sha256=sweep.EVAL_PROTOCOL['decided']['selection_sha256'],
      source=origin.get('source'), source_label=origin.get('source_label'), run=origin.get('run'), update=origin.get('update'),
      checkpoint=checkpoint, out=out, finished_at=time.time(),
      **{k: summary.get(k) for k in ('problems', 'samples', 'format_valid', 'truncated', 'mean_completion_tokens', 'timeouts',
                                     'eos_appended', 'invalid_reasons', 'conversion')},
      benchmark_order=list(NAMES),
      host_benchmark_keys={panel['name']: key for key, panel in PANELS.items()},
      benchmarks={panel['name']: {k: summary['benchmarks'][key].get(k) for k in NUMBERS} for key, panel in PANELS.items()},
      per_problem_fields=['correct', 'format_valid', 'samples'],
      per_problem={PANELS[key]['name']: {pid: per_problem[pid] for pid in ids} for key, ids in PROBLEMS.items()})


def panel_ok(key, bench, pp):
  """A result file's benchmark: numbers in range, per-problem counts for exactly its `problems` (ids of this panel, each with
  its n), and accuracy, SE, format-valid, pass@n and all-n-correct as those counts give them."""
  if not (isinstance(bench, dict) and bench_numbers_ok(bench) and isinstance(pp, dict) and pp
          and ints(bench.get('problems'), bench.get('samples_per_problem'), bench.get('samples')) and len(pp) == bench['problems']
          and bench['samples'] == bench['problems'] * bench['samples_per_problem']
          and all(isinstance(pid, str) and PANELS[key]['id'].fullmatch(pid) and counts_ok(c, bench['samples_per_problem'])
                  for pid, c in pp.items())):
    return False
  return all(abs(v - bench[k]) <= 1e-9 for k, v in panel_stats(list(pp.values())).items())


def load_results(directory):
  """results/eval-*.json by label. A file that is unreadable, of another schema, has no protocol SHA-256 or checkpoint path, or
  lacks a benchmark's numbers or complete per-problem counts that agree with them is left out."""
  out = {}
  for path in sorted(Path(directory).glob('eval-*.json')):
    data, _ = screen.read_json(path)
    if not (isinstance(data, dict) and data.get('schema') == SCHEMA and isinstance(data.get('label'), str)
            and result_checkpoint_ok(data['label'], data.get('checkpoint')) and isinstance(data.get('protocol_sha256'), str)
            and screen.SHA256.fullmatch(data['protocol_sha256']) and isinstance(data.get('benchmarks'), dict)
            and isinstance(data.get('per_problem'), dict)):
      continue
    if all(panel_ok(key, data['benchmarks'].get(panel['name']), data['per_problem'].get(panel['name']))
           for key, panel in PANELS.items()):
      out[data['label']] = data
  return out


def compare_text(results, references=REFERENCES):
  """One screen_eval.compare_table per benchmark: accuracy with its problem-level SE, truncation, tokens, format-valid rate and
  the paired difference (points, paired SE) against each reference."""
  if not results:
    return 'no dev results yet'
  blocks = []
  for name in NAMES:
    view = {label: dict(r['benchmarks'][name], label=label, protocol_sha256=r['protocol_sha256'], per_problem=r['per_problem'][name])
            for label, r in results.items()}
    blocks.append(f'{name}\n{screen.compare_table(view, references)}')
  return '\n\n'.join(blocks)


# ------------------------------------------------------------------------------------------------ host staging
def _verified(digest, path):
  return f'echo {shlex.quote(digest + "  " + path)} | sha256sum --check --status'


def file_commands(contents: bytes, destination: str, token: str) -> list:
  """Shell commands, run in order on one host, that make `destination` hold exactly `contents` unless it already does, then
  exit 1 unless it has their SHA-256. The bytes travel gzip-compressed and base64-encoded in parts of PART_CHARS characters.
  Parts and the staging file are named by `token` (new for every staging call), so a command left running by a timed-out
  earlier call never writes to them. The last command joins the parts into the staging file and checks its SHA-256 before it
  replaces `destination`: a wrong copy never replaces anything. After a success it also removes parts and staging files of
  earlier calls. Each command stands alone (no reliance on `set -e`), so commands can be joined with '; '."""
  if not re.fullmatch(r'[0-9a-f]{8,32}', token):
    raise ValueError(f'bad staging token {token!r}')
  digest = sha256(contents)
  payload = base64.b64encode(gzip.compress(contents, compresslevel=9, mtime=0)).decode()
  pieces = [payload[i:i + PART_CHARS] for i in range(0, len(payload), PART_CHARS)]
  if len(pieces) > 9999:
    raise ValueError(f'{destination}: {len(pieces)} parts')
  # Zero-padded, so the glob below lists this call's parts in order; a missing part fails the SHA-256 check.
  parts = f'{shlex.quote(f"{destination}.part-{token}-")}*'
  dest, staging = shlex.quote(destination), shlex.quote(f'{destination}.staging-{token}')
  check = _verified(digest, destination)
  commands = [f'if ! {check}; then printf %s {piece} > {shlex.quote(f"{destination}.part-{token}-{k:04d}")} || exit 1; fi'
              for k, piece in enumerate(pieces)]
  commands.append(f'if ! {check}; then rm -f {staging}; cat {parts} | base64 -d | gzip -dc > {staging} && '
                  f'{_verified(digest, f"{destination}.staging-{token}")} && mv {staging} {dest}; fi; '
                  f'rm -f {parts} {staging}; {check} || {{ echo STAGE_FAILED {dest}; exit 1; }}; '
                  f'rm -f -- {dest}.part-* {dest}.staging-*')
  return commands


def batch_commands(commands):
  """Consecutive commands joined with '; ' into as few SSH commands as fit in MAX_COMMAND characters each, in order."""
  batches = []
  for command in commands:
    if len(command) > MAX_COMMAND:
      raise ValueError(f'a staging command of {len(command)} characters exceeds {MAX_COMMAND}')
    if batches and len(batches[-1]) + 2 + len(command) <= MAX_COMMAND:
      batches[-1] += '; ' + command
    else:
      batches.append(command)
  return batches


# ------------------------------------------------------------------------------------------------ controller
class Supervisor(screen.Supervisor):
  """screen_eval.Supervisor with this experiment's identity, files, labels and results. Every screen_eval method that refers to a
  screen_eval experiment constant (EXP, RUN_DIR, load_sources, summary checks, staging) is overridden here; test_dev_eval.py
  checks that the inherited ones refer to none."""

  def __init__(self):
    # eval_60k refuses a state of another protocol, but adopts one that records none; this refuses both.
    saved, why = screen.read_json(sweep.STATE_PATH)
    if why != 'missing' and (not isinstance(saved, dict) or saved.get('protocol_sha256') != sweep.EVAL_SHA):
      raise ValueError(f'saved state {sweep.STATE_PATH} is not of protocol {sweep.EVAL_SHA[:12]} '
                       f'({why or (saved.get("protocol_sha256") if isinstance(saved, dict) else "not an object")})')
    super().__init__()

  def src(self):
    return f'{sweep.Supervisor.src(self)}-hardmath-dev'

  def refresh(self):
    """Re-read the manifests and the sweep state once per tick; labels seen for the first time join the state as PENDING.
    If reading fails unexpectedly, the previous sources stay, so the tick still polls engines and releases slices."""
    try:
      sources = load_sources()
    except Exception as exc:  # pylint: disable=broad-except
      sweep.log(f'label sources unreadable, keeping the previous ones: {type(exc).__name__}: {str(exc)[:300]}')
      return
    self.sources = sources
    for label in self.sources['labels']:
      self.state['evals'].setdefault(label, dict(status='PENDING', session=None, failures=0))

  def unrecorded_claims(self):
    """Active Jobman claims of this experiment that no live placement holds (see screen_eval): while one exists, or while
    Jobman cannot be asked (None), no slice is asked for."""
    try:
      claims = sweep.jobman('active_claims')
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
      sweep.log(f'active claims unreadable: {exc}')
      return None
    held = {(p.get('claim') or {}).get('run_id') for p in self.live()}
    return [c for c in claims if c.get('experiment_id') == EXP and c.get('run_id') not in held]

  def stage_commands(self, token=None):
    """SSH commands for one host, in order: the approved worker script and engine wrapper (as eval_60k.stage stages them, but
    with this module's per-call staging names), then benchmarks.jsonl, then protocol.json. Each file is checked before it
    replaces anything, and a failure stops the files after it."""
    eval_dir = f'{self.src()}/{base.REL_EVAL}'
    token = token or uuid.uuid4().hex[:12]
    targets = ((base.SCRIPT.name, self.worker_script()), (base.ENGINE_PATH.name, self.engine_script()),
               ('benchmarks.jsonl', f'{eval_dir}/benchmarks.jsonl'), ('protocol.json', f'{eval_dir}/protocol.json'))
    return batch_commands([command for name, destination in targets for command in file_commands(STAGED[name], destination, token)])

  def stage(self, p):
    """In place of eval_60k.stage (whose fixed .staging name a timed-out earlier command could still write) and screen_eval's
    TRANSFORM build: the four files of stage_commands, as configure() checked them. The base drive calls it when setup finishes,
    and eval_60k.start_eval before every attempt. After STAGE_TRIES failures in a row on this slice, the slice is released and
    skipped for SETUP_DEADLINE instead of being retried every tick until the 3 h setup deadline; the error still propagates."""
    commands = self.stage_commands()

    def run(host):
      for command in commands:
        sweep.ssh(p, command, host, timeout=120)

    try:
      sweep.per_host(p, run)
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
      p['stage_failures'] = p.get('stage_failures', 0) + 1
      if p['stage_failures'] >= STAGE_TRIES and p['phase'] in ('WAIT_PREPARE', 'READY') and not p.get('attempt'):
        self.state['pool_skip'][p['resource_id']] = time.time() + sweep.SETUP_DEADLINE
        self.release(p, f'staging failed {p["stage_failures"]} times in a row: {type(exc).__name__}: {str(exc)[-300:]}',
                     immediate=True)
      raise
    p['stage_failures'] = 0

  def finish_eval(self, p, label, timeout):
    """eval_60k.finish_eval, plus a check that the summary covers exactly each panel's problems x n samples, and the per-problem
    counts, chunk labels and conversion checkpoints of the prefix (DEV_COUNTS on host 0, one line back). Writes
    results/eval-<label>.json with the benchmarks renamed."""
    deadline = time.monotonic() + timeout
    try:
      result = sweep.ssh(p, f'python3 {self.src()}/{base.REL_EVAL}/aggregate.py {self.eval_out(label)} {label} '
                           f'{sweep.EVAL_PROTOCOL["chunks"]}', 0, timeout=timeout, check=False)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
      self.fail_eval(p, f'aggregate: {exc}')
      return
    line = sweep.last_line(result)
    if result.returncode or not line.startswith('SUMMARY '):
      self.fail_eval(p, f'aggregate: {line[:300] or (result.stderr or "")[-300:]}')
      return
    entry = self.state['evals'][label]
    summary_text = line[8:]
    try:
      summary = json.loads(summary_text)
      why = summary_error(summary, entry['checkpoint'])
    except (ValueError, AttributeError, TypeError, KeyError, OverflowError) as exc:
      why = f'unreadable SUMMARY line ({type(exc).__name__}: {exc}): {line[:200]}'
    if why:
      self.fail_eval(p, f'aggregate: {why}')
      return
    try:
      remaining = deadline - time.monotonic()
      if remaining <= 0:
        self.fail_eval(p, 'aggregate left no time to read the per-problem counts')
        return
      fetched = sweep.ssh(p, f'python3 -c {shlex.quote(DEV_COUNTS)} {shlex.quote(self.eval_out(label))}', 0,
                          timeout=remaining, check=False)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
      self.fail_eval(p, f'per-problem counts: {exc}')
      return
    line = sweep.last_line(fetched)
    try:
      if fetched.returncode or not line.startswith('DEV_COUNTS '):
        raise ValueError(line[:300] or (fetched.stderr or '')[-300:])
      per = json.loads(line[len('DEV_COUNTS '):])
      why = per_problem_error(per, summary, label, entry['checkpoint'])
      if not why and per.get('summary_sha256') != sha256(summary_text.encode()):
        why = 'summary.json is not the summary aggregate.py just printed (an older one; its upload failed?)'
    except (ValueError, AttributeError, TypeError, KeyError, OverflowError) as exc:
      why = f'per-problem counts: {type(exc).__name__}: {exc}'
    if why:
      self.fail_eval(p, why)
      return
    origin = entry.get('origin') or {}
    if origin.get('checkpoint') != entry['checkpoint']:
      origin = {}   # a launch of another checkpoint: leave provenance empty
    record = result_record(label, summary, per['per_problem'], entry['checkpoint'], origin, self.eval_out(label))
    sweep.atomic(RUN_DIR / 'results' / f'eval-{label}.json', record)
    self.clean_attempt(p, complete=True)
    entry.update(status='DONE', session=None, finished_at=time.time(),
                 summary={name: {k: bench[k] for k in ('accuracy', 'accuracy_se', 'truncated', 'mean_completion_tokens', 'format_valid')}
                          for name, bench in record['benchmarks'].items()})
    sweep.log(f'dev {label} DONE: ' + ', '.join(
        f'{name} acc {b["accuracy"]:.4f} ± {b["accuracy_se"]:.4f}, trunc {b["truncated"]:.3f}, tokens {b["mean_completion_tokens"]:.0f}'
        for name, b in record['benchmarks'].items()))
    p.update(eval=None, attempt=None)
    self.set_phase(p, 'READY')

  def write_status(self, life):
    live, evals = self.live(), self.state['evals']
    labels = self.sources['labels']
    queue = self.eval_todo()
    phase = ','.join(sorted({p['phase'] for p in live})) or ('PENDING_CAPACITY' if queue else 'WAITING_FOR_CHECKPOINTS')
    keys = sweep.PLACEMENT_KEYS
    sweep.atomic(sweep.STATUS_PATH, dict(
        at=time.time(), experiment=EXP, lifecycle=life, commit=base.PIN, protocol_sha256=sweep.EVAL_SHA,
        schema=sweep.EVAL_PROTOCOL['schema'], phase=phase, runs={}, pool=self.pool_note, prepare=self.state['prepare'],
        live_placements=len(live), queue=queue, notes=self.sources['notes'], unrecorded_claims=self.stranded,
        progress=dict(completed=sum((evals.get(label) or {}).get('status') == 'DONE' for label in labels), total=len(labels),
                      unit='labels'),
        evals={label: dict({k: item.get(k) for k in ('status', 'session', 'failures', 'summary', 'checkpoint')},
                           saved=(labels.get(label) or {}).get('saved', False), source=(labels.get(label) or {}).get('source'))
               for label, item in evals.items()},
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

  def run(self):
    """The loop never completes on its own: new checkpoints keep arriving. Set the Jobman lifecycle to stop it."""
    sweep.log(f'Starting {EXP}: protocol {sweep.EVAL_SHA[:12]} ({SCHEMA}), commit {base.PIN[:12]}, '
              f'baselines {BASELINES}, manifests {MANIFEST_EXPERIMENTS}')
    try:
      while True:
        try:
          self.require_active()
          self.tick()
        except Exception as exc:  # pylint: disable=broad-except
          sweep.log(f'Controller tick failed: {type(exc).__name__}: {exc}')
        time.sleep(sweep.TICK)
    finally:
      if self.agent:
        self.agent.close()


def register():
  import yaml
  from jobman.board import BoardRegistry, default_registry_path
  from jobman.board_assignments import request_lock
  from jobman.database import Database

  db = Database()
  entry = dict(id=EXP, title='Gemma 4 E4B hard-math dev eval (MATH-L5-dev + AIME-hist-dev)', task_kind='inference',
               portable_task=str(Path(__file__).resolve()), compatible_accelerators=list(ACCELERATORS),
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
      staging = registry.with_suffix('.yaml.hardmath-dev-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  before = db.experiment_states().get(EXP)
  db.register_experiment_shards(EXP, ['eval'])
  if before is None:
    db.set_experiment_lifecycle(EXP, 'ACTIVE', note=f'hard-math dev eval protocol {sweep.EVAL_SHA[:12]}; status: {sweep.STATUS_PATH}')
  row = db.experiment_states().get(EXP)
  print(f'Jobman: {EXP} registered; lifecycle {row["lifecycle"] if row is not None else None}')


def main():
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('action', choices=('register', 'labels', 'candidates', 'run', 'compare'))
  parser.add_argument('--ref', action='append', help=f'compare: a reference label (repeatable; default {", ".join(REFERENCES)})')
  args = parser.parse_args()
  if args.action == 'compare':
    print(compare_text(load_results(RUN_DIR / 'results'), tuple(args.ref or REFERENCES)))
    return
  try:
    configure()
    base.script_bytes()
  except (OSError, ValueError, subprocess.CalledProcessError) as exc:
    parser.error(str(exc))
  if args.action == 'register':
    register()
    return
  if args.action == 'run':
    # One controller process at a time, taken before the state is read: two could each find no claim of this experiment and
    # claim different slices, or a waiting one could save an older state over the other's.
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    lock = (RUN_DIR / 'run.lock').open('a')   # held until the process exits
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      # 75 (EX_TEMPFAIL), not 2: the unit does not restart on 2, but it should retry once the other process is gone
      print(f'another dev_eval.py run holds {RUN_DIR / "run.lock"}', file=sys.stderr)
      raise SystemExit(75) from None
  try:
    controller = Supervisor()
  except ValueError as exc:
    # A saved state of another protocol (the dev files changed after the first start): exit 2, which the unit does not restart.
    parser.error(f'{exc} (state {sweep.STATE_PATH}, protocol {sweep.EVAL_SHA[:12]})')
  if args.action == 'labels':
    queue = controller.eval_todo()
    print(json.dumps(dict(
        protocol_sha256=sweep.EVAL_SHA, schema=SCHEMA, src=controller.src(), runtime=sweep.RUNTIME, unit=sweep.UNIT, queue=queue,
        notes=controller.sources['notes'],
        labels={label: dict(entry, status=controller.state['evals'][label].get('status'),
                            failures=controller.state['evals'][label].get('failures'),
                            recorded_checkpoint=controller.state['evals'][label].get('checkpoint'),
                            queue_position=queue.index(label) if label in queue else None, out=controller.eval_out(label))
                for label, entry in controller.sources['labels'].items()}), indent=1))
  elif args.action == 'candidates':
    controller.stranded = controller.unrecorded_claims()
    controller.capacity(dry=True)
    print(json.dumps(dict(pool=controller.pool_note, verdicts=controller.verdicts), indent=1))
  else:
    controller.require_active()
    controller.save()
    controller.run()


if __name__ == '__main__':
  main()
