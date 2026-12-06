"""Screening eval of Gemma 4 E4B math SFT checkpoints: 200 MATH-500 problems x 2 samples per checkpoint.

User 2026-11-29, "Apply all three" (goal: debug experiments as quickly as possible). A full eval of one checkpoint under
e4b-openr1-math-benchmarks-v1 (AIME 2026 n=16 + MATH-500 n=4 + GSM8K-Platinum n=1, 3,689 samples) holds a v5p-32 for about an
hour. This screen gives a first read on accuracy and truncation from 400 samples, so a recipe change can be judged quickly.
Full evals still run separately.

Protocol e4b-math500-screen200-v1 (screen_eval/protocol.json, written by `build`): the pinned protocol
(e4b-openr1-math-benchmarks-v1 @ c2eeacf, protocol.json sha256 062355133fcc) with only these changes:
  benchmarks  MATH-500 only: the 200 math500 rows of the pinned benchmarks.jsonl with the smallest sha256(problem_id), kept in
              file order with idx renumbered 0..199 (the ids and their SHA-256 are in screen_eval/selection.json);
  samples     n = 2 per problem (400 per checkpoint);
  chunks      8 (25 problems, 50 sequences each, under the engine's max_num_seqs of 64), so a v5p-16's 8 engines generate
              everything in one round (the pinned 20 chunks would take 3 rounds there and 2 on a v5p-32).
Prompt, sampling (temperature 0.6, top_p 0.95, 16,384 new tokens, stop at <eos>), engine settings, runtime, conversion and
Math-Verify grading are the pinned protocol's. Outputs go to
gs://rebecca_east5/gemma4-e4b-openr1-sftrl/eval/<first 12 hex of the screen protocol's SHA-256>/<label>.

Labels, in queue order (saved experiment labels first; baselines fill the gaps):
  experiments  runs/<EXP>/checkpoints.json, written by each experiment's own controller, for every EXP in
               MANIFEST_EXPERIMENTS. A label is screened once its "saved" is true, under the name <EXP>--<label>. A missing,
               unreadable or malformed manifest is skipped, and so is a malformed label entry.
  baselines    BASELINES, resolved read-only from the 26K sweep state with supervisor.Supervisor.eval_checkpoint's own rule.

The controller reuses controller/eval_60k.py: claim, setup, staging, per-chip vLLM engines, aggregate, release and orphans. It
has its own host clone (<pin>-math-screen), runtime and units (e4bscreen-*). Before each attempt it stages protocol.json (the
bytes checked at startup, base64, SHA-256 checked on the host). It also builds benchmarks.jsonl on the host with TRANSFORM
from the pinned file (read from the clone's git objects, SHA-256 checked), then checks the result's SHA-256.

Placement: one us-east5-a v5p-16 (preferred when both are free) or v5p-32 at a time (not v5p-64, not v6e), only on slots
that are unowned or this experiment's. A slice with no ready label is released. Inherited from eval_60k and accepted there: a drain deadline can
release a slice whose engines are not confirmed stopped (each engine has its own 4 h timeout; the label stays blocked until
they are). Results go to runs/<EXP>/results/screen-<label>.json: accuracy with its problem-level SE, truncation rate, mean
completion tokens, format-valid rate, and per-problem counts for paired comparisons.

  screen_eval.py build       write screen_eval/protocol.json and selection.json from the pinned files (offline)
  screen_eval.py register    Jobman experiment (run with ~/.venvs/jobman-v4/bin/python)
  screen_eval.py labels      read-only: each label's checkpoint, status, queue position, output prefix; skipped entries
  screen_eval.py candidates  dry run of the capacity step (probes READY slots over SSH; claims nothing)
  screen_eval.py run         the controller loop (systemd user unit gemma4-e4b-math-screen.service)
  screen_eval.py compare     read-only: screened labels, with paired differences against the references (--ref to choose)
"""
import argparse
import base64
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_60k as base  # noqa: E402  (imports ../supervisor.py as base.sweep)

sweep = base.sweep
FILES = HERE / 'screen_eval'
PROTOCOL_PATH = FILES / 'protocol.json'
SELECTION_PATH = FILES / 'selection.json'
EXP = 'gemma4-e4b-math-screen'
RUNS_DIR = sweep.HERE / 'runs'
RUN_DIR = RUNS_DIR / EXP
SCHEMA = 'e4b-math500-screen200-v1'
PINNED_PROTOCOL_SHA = '062355133fcc9d3ac63f250a48308183733bc04fbb66601e060808e27bd47805'
PINNED_BENCHMARKS_SHA = '8da40158ce23e7ff85c1b4645c8d53480562f0139019bf5001c8c6842d196acc'
SOURCE_PROBLEMS, KEEP, SAMPLES = 500, 200, 2
# 8 chunks of 25 problems x 2 samples = 50 sequences, under the engine's max_num_seqs (64): one generation round per engine
# on a v5p-16 (8 engines). On a v5p-32, engines 8-15 find no chunk and finish at once.
CHUNKS = 8
# Protocol keys that must stay the pinned ones: everything but the benchmarks, the chunking, the dataset text and the
# decision record.
KEPT = ('prompt', 'sampling', 'scoring', 'engine', 'runtime', 'conversion')
UNIT = 'e4bscreen'
# us-east5-a only (base.ZONE); not v5p-64 (the 26K sweep's) and not v6e. In this order of preference when both are free:
# with 8 chunks a v5p-16 runs the screen in one round on 8 chips; a v5p-32 takes as long on 16.
ACCELERATORS = ('v5p-16', 'v5p-32')
# The 26K sweep's state, read-only. Baseline checkpoints follow its supervisor's own rule (supervisor.Supervisor.eval_checkpoint).
SWEEP_STATE = RUNS_DIR / 'gemma4-e4b-openr1-sftrl-20261112' / 'supervisor-state.json'
BASELINES = ('sweep-fp32w-lr3e-5', 'full-fp32w-lr6e-5-ep1', 'full-fp32w-lr6e-5-ep3', 'full-fp32w-const-lr3e-5-ep3',
             'full-fp32w-const-lr3e-5-ep6')
# Experiments whose controllers write runs/<EXP>/checkpoints.json:
#   {"experiment": EXP, "updated_at": unix, "labels": {label: {"run", "update", "checkpoint", "saved"}}}
# gemma4-e4b-sft60k-packcmp: a hand-written manifest (no controller) pairing the packed 60K trial's epoch-1 checkpoint with
# the unpacked 60K run's epoch-1 checkpoint, for plan item packed-60k-trial's quality check (2026-11-30)
MANIFEST_EXPERIMENTS = ('gemma4-e4b-sft26k-lencap', 'gemma4-e4b-sft26k-cooldown', 'gemma4-e4b-sft60k-packcmp')
REFERENCES = ('sweep-fp32w-lr3e-5', 'full-fp32w-lr6e-5-ep3')   # compare's default references
# Label and experiment names: lowercase words joined by single hyphens. "--" joins an experiment to its label, so screen names
# cannot collide. The names reach unit names, host paths and shell commands.
NAME = re.compile(r'[a-z0-9_]+(?:-[a-z0-9_]+)*')
MAX_NAME = 64
CHECKPOINT = re.compile(r'gs://rebecca_east5/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*/model_params')
for _name in BASELINES + MANIFEST_EXPERIMENTS:
  if not NAME.fullmatch(_name) or len(_name) > MAX_NAME:
    raise ValueError(f'bad label or experiment name {_name!r}')
if not set(REFERENCES) <= set(BASELINES):
  raise ValueError('references must be baselines')
STAGED = {}      # file name -> bytes checked by configure(); every attempt stages exactly these
SELECTION = []   # the 200 problem ids, set by configure()

# argv: pinned benchmarks.jsonl, output path, samples, rows to keep. Keeps the KEEP math500 rows with the smallest
# sha256(problem_id), in file order, with idx renumbered 0..KEEP-1 and n=samples. The same program builds the file locally
# (build, tests) and on the host (stage), so both give identical bytes.
TRANSFORM = r'''
import hashlib, json, sys
src, dst, samples, keep = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
with open(src, encoding='utf-8') as f:
    rows = [row for row in map(json.loads, f) if row['source'] == 'math500']
ids = [row['problem_id'] for row in rows]
assert len(rows) == 500 and len(set(ids)) == 500, len(rows)
chosen = set(sorted(ids, key=lambda i: hashlib.sha256(i.encode('utf-8')).hexdigest())[:keep])
out = [dict(row, idx=k, n=samples) for k, row in enumerate([row for row in rows if row['problem_id'] in chosen])]
assert len(out) == keep, len(out)
with open(dst, 'w', encoding='utf-8') as f:
    f.write(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in out))
'''

# argv: <out>. Run on host 0 after aggregate.py. Merges the per-problem counts of <out>/chunk-*.json (the files aggregate.py just
# read) and requires <out>/summary.json to hold the same counts: aggregate.py prints SUMMARY even when its upload fails, so an
# older summary.json could otherwise stand in. Prints the counts (about 6 KB) on one line.
PER_PROBLEM = r'''
import hashlib, json, subprocess, sys
out = sys.argv[1]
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
# aggregate.py printed json.dumps of the summary without per_problem; the same bytes here mean summary.json is that summary
rest = json.dumps({k: v for k, v in summaries[0].items() if k != 'per_problem'})
line = 'PER_PROBLEM ' + json.dumps(dict(label=summaries[0].get('label'), chunks=sorted(c['chunk'] for c in chunks),
                                        protocol_sha256=sorted({c['protocol_sha256'] for c in chunks}),
                                        summary_sha256=hashlib.sha256(rest.encode()).hexdigest(),
                                        per_problem=per_problem), separators=(',', ':'))
if len(line) > 65536:
    print('TOO_LARGE ' + str(len(line)))
    sys.exit(1)
print(line)
'''


def sha256(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def encode(obj) -> bytes:
  return (json.dumps(obj, indent=1, ensure_ascii=False) + '\n').encode()


def pinned(name):
  return subprocess.check_output(['git', 'show', f'{base.PIN}:{base.REL_EVAL}/{name}'], cwd=sweep.REPO)


def transformed_benchmarks(source: bytes) -> bytes:
  with tempfile.TemporaryDirectory() as tmp:
    src, dst = Path(tmp) / 'in.jsonl', Path(tmp) / 'out.jsonl'
    src.write_bytes(source)
    subprocess.run([sys.executable, '-I', '-c', TRANSFORM, str(src), str(dst), str(SAMPLES), str(KEEP)], check=True)
    return dst.read_bytes()


def ids_sha256(ids):
  return sha256(''.join(f'{i}\n' for i in ids).encode())


def build_files():
  """(protocol.json, selection.json) bytes: the pinned protocol with only the benchmarks and the samples per problem changed."""
  source = pinned('protocol.json')
  if sha256(source) != PINNED_PROTOCOL_SHA:
    raise ValueError('pinned protocol.json does not match its SHA-256')
  bench = pinned('benchmarks.jsonl')
  if sha256(bench) != PINNED_BENCHMARKS_SHA:
    raise ValueError('pinned benchmarks.jsonl does not match its SHA-256')
  derived = transformed_benchmarks(bench)
  ids = [json.loads(line)['problem_id'] for line in derived.decode().splitlines()]
  rule = (f'the {KEEP} math500 rows (of {SOURCE_PROBLEMS}) of the pinned benchmarks.jsonl with the smallest '
          'sha256(problem_id as UTF-8, hex digest), kept in file order')
  selection = dict(
      schema=SCHEMA, rule=rule,
      source=f'{base.REL_EVAL}/benchmarks.jsonl @ {base.PIN} (sha256 {PINNED_BENCHMARKS_SHA})',
      problems=len(ids), problem_ids_sha256=ids_sha256(ids),
      problem_ids_sha256_rule='sha256 of problem_ids in this order, each followed by a newline',
      benchmarks_sha256=sha256(derived), problem_ids=ids)
  p = json.loads(source)
  p['schema'] = SCHEMA
  p['decided'] = dict(
      date='2026-11-29',
      request='user: "Apply all three" (goal: debug experiments as quickly as possible): a fast screening eval of math SFT '
              'checkpoints; full evals still run separately under e4b-openr1-math-benchmarks-v1',
      derived_from=f'e4b-openr1-math-benchmarks-v1 @ {base.PIN[:7]} (protocol.json sha256 {PINNED_PROTOCOL_SHA})',
      changes=f'benchmarks: MATH-500 only, {KEEP} of {SOURCE_PROBLEMS} problems; samples per problem: n = {SAMPLES} '
              f'({KEEP * SAMPLES} per checkpoint); chunks: {CHUNKS} ({KEEP // CHUNKS} problems, {KEEP * SAMPLES // CHUNKS} '
              'sequences each, under engine.max_num_seqs, so one generation round per engine on a v5p-16). Prompt, '
              'sampling, stop rule, engine, runtime, conversion and grading unchanged',
      selection=rule, selection_sha256=ids_sha256(ids),
      placement='us-east5-a v5p-16 (preferred) or v5p-32, one engine per chip (4 per host; controller/eval_60k.py launcher), '
                'not the one engine per host that engine.placement describes')
  p['benchmark_order'] = ['math500']
  p['benchmarks'] = {'math500': dict(p['benchmarks']['math500'], problems=KEEP, n=SAMPLES, subset=rule,
                                     subset_sha256=ids_sha256(ids))}
  p['dataset'] = (f'eval/benchmarks.jsonl built on the host from the pinned file (sha256 {PINNED_BENCHMARKS_SHA}) by '
                  f'controller/screen_eval.py TRANSFORM: {rule}, idx renumbered 0..{KEEP - 1}, n={SAMPLES} '
                  '(ids in controller/screen_eval/selection.json)')
  p['benchmarks_sha256'] = sha256(derived)
  p['chunks'] = CHUNKS
  p['chunk_rule'] = (f'problem i (benchmarks.jsonl order) is in chunk i % {CHUNKS}; engine w = 4 * host + chip of a slice with '
                     'E engines (4 per host) takes chunks c with c % E == w; a chunk is done when <out>/chunk-NN.json exists '
                     '(create-once, uploaded after its .jsonl.gz)')
  return encode(p), encode(selection)


def configure():
  base.EXP = EXP
  base.LABELS = BASELINES   # eval_60k's static labels; experiment labels join the state as their manifests list them
  base.RUN_DIR = RUN_DIR
  base.ACCELERATORS = ACCELERATORS
  base.configure()   # reads the pinned protocol and points sweep's paths, labels and runtime at this experiment
  if sweep.EVAL_SHA != PINNED_PROTOCOL_SHA:
    raise ValueError('pinned protocol SHA-256 changed')
  pinned_protocol, pinned_key = sweep.EVAL_PROTOCOL, sweep.EVAL_KEY
  protocol, selection = build_files()
  if PROTOCOL_PATH.read_bytes() != protocol or SELECTION_PATH.read_bytes() != selection:
    raise ValueError(f'{PROTOCOL_PATH.name} or {SELECTION_PATH.name} differs from what `build` writes from the pinned files; '
                     'rerun build')
  p = json.loads(protocol)
  changed = [key for key in KEPT if p[key] != pinned_protocol[key]]
  if changed:
    raise ValueError(f'screen protocol must keep the pinned {changed}')
  STAGED.clear()
  STAGED['protocol.json'] = protocol
  SELECTION[:] = json.loads(selection)['problem_ids']
  sweep.EVAL_PROTOCOL = p
  sweep.EVAL_SHA = sha256(protocol)
  sweep.EVAL_KEY = hashlib.sha256(json.dumps(p['runtime'], sort_keys=True).encode()).hexdigest()[:16]
  if sweep.EVAL_KEY != pinned_key:   # same eval venv as the pinned protocol
    raise ValueError('screen protocol runtime key differs from the pinned one')
  sweep.UNIT = UNIT
  # supervisor.capacity orders READY slots by PREFERENCE (sweep.json: fastest first): put this screen's order first.
  sweep.PREFERENCE = list(ACCELERATORS) + [a for a in sweep.PREFERENCE if a not in ACCELERATORS]


# ------------------------------------------------------------------------------------------------ label sources
def read_json(path):
  """(value, None), or (None, why) without raising."""
  try:
    return json.loads(Path(path).read_text()), None
  except FileNotFoundError:
    return None, 'missing'
  except (OSError, ValueError, RecursionError) as exc:   # RecursionError: nesting too deep for the parser
    return None, f'unreadable ({type(exc).__name__}: {str(exc)[:160]})'


def valid_checkpoint(uri):
  return isinstance(uri, str) and bool(CHECKPOINT.fullmatch(uri)) and '..' not in uri


def manifest_entries(experiment, path):
  """Label entries of runs/<experiment>/checkpoints.json in file order, and notes on what was skipped. Never raises: a missing,
  unreadable or malformed manifest gives no entries; a malformed label entry is skipped on its own. Only an entry whose "saved"
  is true and whose checkpoint is a gs://rebecca_east5/.../model_params path is ready to screen."""
  data, why = read_json(path)
  if why:
    return [], [f'{experiment}: manifest {why}']
  if not isinstance(data, dict) or data.get('experiment') != experiment or not isinstance(data.get('labels'), dict):
    return [], [f'{experiment}: manifest is not for this experiment or has no labels object']
  entries, notes = [], []
  for label, item in data['labels'].items():
    if not NAME.fullmatch(label) or len(label) > MAX_NAME or not isinstance(item, dict):
      notes.append(f'{experiment}: skipped label {label[:80]!r} (bad name or entry)')
      continue
    checkpoint, saved = item.get('checkpoint'), item.get('saved') is True
    if checkpoint is not None and not valid_checkpoint(checkpoint):
      notes.append(f'{experiment}: {label}: checkpoint {str(checkpoint)[:160]!r} is not a gs://rebecca_east5/.../model_params path')
      checkpoint = None
    elif saved and checkpoint is None:
      notes.append(f'{experiment}: {label}: saved but no checkpoint path')
    run, update = item.get('run'), item.get('update')
    entries.append(dict(label=f'{experiment}--{label}', source=experiment, source_label=label,
                        run=run if isinstance(run, str) else None,
                        update=update if type(update) is int else None,   # noqa: E721  (bool is not an update)
                        checkpoint=checkpoint, saved=saved and checkpoint is not None))
  return entries, notes


class SweepView:
  """Just enough of a sweep Supervisor for supervisor.Supervisor.eval_checkpoint, over a read-only copy of the sweep's state."""
  train_rows = sweep.Supervisor.train_rows

  def __init__(self, state):
    self.state = state


def baseline_entry(label, state, why=None):
  """(entry, notes) for a 26K sweep label: saved by the sweep supervisor's own rule (DONE, or step >= update + 2), path
  <prefix>/<output>/<run>/checkpoints/<update * mpu>/model_params. A path that differs from the one the sweep's own eval
  recorded for that label is refused (a changed microbatch count would point at another step)."""
  entry = dict(label=label, source='baseline', source_label=label, run=label.partition('-ep')[0], update=None, checkpoint=None,
               saved=False)
  if state is None:
    return entry, [f'baseline {label}: 26K sweep state {why}']
  try:
    run = state['runs'][entry['run']]
    # The sweep rule multiplies these: a string ("4" * 808) would make a path of repeated digits that still looks valid.
    if not isinstance(run, dict) or not all(type(run.get(k)) is int and run[k] > 0 for k in ('mpu', 'updates')):   # noqa: E721
      return entry, [f'baseline {label}: run {entry["run"]} has no positive integer mpu and updates yet']
    got = sweep.Supervisor.eval_checkpoint(SweepView(state), label)
  except (AttributeError, KeyError, TypeError, ValueError) as exc:
    return entry, [f'baseline {label}: not resolvable from the 26K sweep state ({type(exc).__name__}: {exc})']
  if got is None:
    return entry, []   # not saved yet
  uri = got[0]
  evals = state.get('evals') if isinstance(state.get('evals'), dict) else {}
  recorded = (evals.get(label) or {}).get('checkpoint') if isinstance(evals.get(label), dict) else None
  if not valid_checkpoint(uri) or (recorded and recorded != uri):
    return entry, [f'baseline {label}: resolved {str(uri)[:200]} refused (sweep eval recorded {recorded})']
  entry.update(checkpoint=uri, saved=True, update=int(uri.rsplit('/checkpoints/', 1)[1].split('/', 1)[0]) // run['mpu'])
  return entry, []


def load_sources():
  """Every label in queue order (experiment labels in MANIFEST_EXPERIMENTS and file order, then BASELINES), and notes."""
  labels, notes = {}, []
  for experiment in MANIFEST_EXPERIMENTS:   # one broken source must not hide the others
    try:
      entries, more = manifest_entries(experiment, RUNS_DIR / experiment / 'checkpoints.json')
    except Exception as exc:  # pylint: disable=broad-except
      entries, more = [], [f'{experiment}: manifest not usable ({type(exc).__name__}: {str(exc)[:160]})']
    notes += more
    labels.update((entry['label'], entry) for entry in entries)
  state, why = read_json(SWEEP_STATE)
  if state is not None and not isinstance(state, dict):
    state, why = None, 'is not a JSON object'
  for label in BASELINES:
    try:
      entry, more = baseline_entry(label, state, why)
    except Exception as exc:  # pylint: disable=broad-except
      entry, more = baseline_entry(label, None, f'not usable ({type(exc).__name__}: {str(exc)[:160]})')
    notes += more
    labels[label] = entry
  return dict(labels=labels, notes=notes)


# ------------------------------------------------------------------------------------------------ results
def paired_difference(a, b):
  """accuracy(a) - accuracy(b) over the problems both screened (per-problem accuracy = correct / samples) and its standard
  error over problems, sd(d) / sqrt(problems), so the shared problems cancel out (None below two problems). Values are
  [correct, valid, samples]."""
  diffs = [a[k][0] / a[k][2] - b[k][0] / b[k][2] for k in sorted(set(a) & set(b))]
  if not diffs:
    return None
  mean = sum(diffs) / len(diffs)
  se = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1) / len(diffs)) if len(diffs) > 1 else None
  return mean, se, len(diffs)


# Upper bounds of the numbers a result reports. The range checks also reject NaN, infinity and huge integers (formatting
# 10**309 as a float overflows).
RESULT_LIMITS = dict(accuracy=1, accuracy_se=1, truncated=1, format_valid=1, mean_completion_tokens=10**6)
SHA256 = re.compile(r'[0-9a-f]{64}')


def numbers_ok(record):
  return all(type(record.get(k)) in (int, float) and 0 <= record[k] <= hi for k, hi in RESULT_LIMITS.items())   # noqa: E721


def load_results(directory):
  """results/screen-*.json by label; a file that is unreadable, has no protocol SHA-256 or lacks the numbers compare prints
  is left out."""
  out = {}
  for path in sorted(Path(directory).glob('screen-*.json')):
    data, _ = read_json(path)
    if not (isinstance(data, dict) and isinstance(data.get('label'), str) and isinstance(data.get('per_problem'), dict)
            and isinstance(data.get('protocol_sha256'), str) and SHA256.fullmatch(data['protocol_sha256'])):
      continue
    counts_ok = all(isinstance(c, list) and len(c) == 3 and all(type(x) is int for x in c)   # noqa: E721
                    and 0 < c[2] <= 64 and 0 <= c[0] <= c[2] and 0 <= c[1] <= c[2] for c in data['per_problem'].values())
    if counts_ok and numbers_ok(data):
      out[data['label']] = data
  return out


def compare_table(results, references=REFERENCES):
  """Text table of screened labels (references first): accuracy with its problem-level SE, truncation, mean completion tokens,
  format-valid rate, and for each reference the paired accuracy difference in points with its paired SE."""
  if not results:
    return 'no screen results yet'
  order = [r for r in references if r in results] + sorted(label for label in results if label not in references)
  head = ['label', 'acc % +- SE', 'trunc %', 'tokens', 'valid %'] + [f'vs {r} (pts +- SE)' for r in references]
  rows = []
  for label in order:
    r = results[label]
    row = [label, f'{100 * r["accuracy"]:.1f} +- {100 * r["accuracy_se"]:.1f}', f'{100 * r["truncated"]:.1f}',
           f'{r["mean_completion_tokens"]:.0f}', f'{100 * r["format_valid"]:.1f}']
    for ref in references:
      other = results.get(ref)
      if other is None or ref == label:
        row.append('-')
      elif other.get('protocol_sha256') != r.get('protocol_sha256'):
        row.append('other protocol')
      else:
        got = paired_difference(r['per_problem'], other['per_problem'])
        if got is None:
          row.append('no shared problems')
        else:
          mean, se, n = got
          shared = '' if n == len(r['per_problem']) == len(other['per_problem']) else f' (n={n})'
          row.append(f'{100 * mean:+.1f} +- {"?" if se is None else f"{100 * se:.1f}"}{shared}')
    rows.append(row)
  widths = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
  fmt = lambda row: '  '.join(str(x).ljust(w) for x, w in zip(row, widths)).rstrip()   # noqa: E731
  sha = sorted({str(r.get('protocol_sha256'))[:12] for r in results.values()})
  return '\n'.join([f'protocol {", ".join(sha)}; paired differences use the problems both labels screened', fmt(head),
                    fmt(['-' * w for w in widths])] + [fmt(row) for row in rows])


def summary_error(summary, checkpoint):
  """Why aggregate.py's SUMMARY object is not this screen's eval of `checkpoint` over all 200 problems x 2 samples, or None."""
  if not isinstance(summary, dict) or not isinstance(summary.get('benchmarks'), dict):
    return 'SUMMARY is not a summary object'
  conversion = summary.get('conversion')
  if (summary.get('protocol_sha256') != [sweep.EVAL_SHA] or set(summary['benchmarks']) != set(sweep.EVAL_PROTOCOL['benchmarks'])
      or not isinstance(conversion, list) or [c.get('checkpoint') if isinstance(c, dict) else c for c in conversion] != [checkpoint]):
    return 'protocol, benchmarks or checkpoint differ from the requested eval'
  bench, want = summary['benchmarks']['math500'], (KEEP, KEEP * SAMPLES)
  if not isinstance(bench, dict) or (summary.get('problems'), summary.get('samples')) != want or (
      bench.get('problems'), bench.get('samples')) != want:
    return f'covers {summary.get("problems")} problems / {summary.get("samples")} samples, not {want}'
  if not numbers_ok(bench):
    return 'math500 numbers missing or out of range'
  return None


def per_problem_error(fetched, summary, label):
  """Why the chunks' per-problem counts do not match this label, protocol, chunks, selection and the SUMMARY line, or None."""
  if not isinstance(fetched, dict):
    return 'per-problem line is not a JSON object'
  pp = fetched.get('per_problem')
  if fetched.get('label') != label or fetched.get('protocol_sha256') != [sweep.EVAL_SHA]:
    return 'summary.json label or chunk protocol differ from the requested eval'
  if fetched.get('chunks') != list(range(sweep.EVAL_PROTOCOL['chunks'])):
    return f'chunks {str(fetched.get("chunks"))[:80]} are not 0..{sweep.EVAL_PROTOCOL["chunks"] - 1}'
  if not isinstance(pp, dict) or set(pp) != set(SELECTION):
    return f'summary.json covers {len(pp) if isinstance(pp, dict) else None} problems, not the {KEEP} selected ones'
  for counts in pp.values():
    if not (isinstance(counts, list) and len(counts) == 3 and all(type(x) is int for x in counts)   # noqa: E721
            and counts[2] == SAMPLES and 0 <= counts[0] <= SAMPLES and 0 <= counts[1] <= SAMPLES):
      return f'summary.json per-problem counts {str(counts)[:60]} are not [correct, valid, {SAMPLES}]'
  bench, samples = summary['benchmarks']['math500'], KEEP * SAMPLES
  correct, valid = sum(c[0] for c in pp.values()), sum(c[1] for c in pp.values())
  if not (abs(correct / samples - bench['accuracy']) <= 1e-9 and abs(valid / samples - bench['format_valid']) <= 1e-9):
    return 'per-problem counts differ from the SUMMARY line'   # written so that NaN fails too
  return None


# ------------------------------------------------------------------------------------------------ host staging
def file_command(contents: bytes, destination: str) -> str:
  if len(contents) > 32_768:
    raise ValueError(f'{destination}: {len(contents)} bytes is too large to stage inline')
  digest = sha256(contents)
  payload = base64.b64encode(contents).decode()
  staging = destination + '.staging'
  verify = f'echo {shlex.quote(digest + "  " + destination)} | sha256sum --check --status'
  verify_staging = f'echo {shlex.quote(digest + "  " + staging)} | sha256sum --check --status'
  return (f'if ! {verify}; then echo {payload} | base64 -d > {shlex.quote(staging)}; '
          f'{verify_staging}; mv {shlex.quote(staging)} {shlex.quote(destination)}; fi')


def benchmarks_command(src: str, destination: str) -> str:
  """Shell code that makes `destination` the screen's benchmarks.jsonl, built by TRANSFORM from the pinned file as stored in
  the clone's git objects (not from the working file, which may hold an earlier build)."""
  pinned_copy, staging = destination + '.pinned', destination + '.staging'
  want = sweep.EVAL_PROTOCOL['benchmarks_sha256']
  return (f'if ! echo {shlex.quote(want + "  " + destination)} | sha256sum --check --status; then '
          f'git -C {shlex.quote(src)} show {shlex.quote(f"{base.PIN}:{base.REL_EVAL}/benchmarks.jsonl")} > {shlex.quote(pinned_copy)}; '
          f'echo {shlex.quote(PINNED_BENCHMARKS_SHA + "  " + pinned_copy)} | sha256sum --check --status; '
          f'python3 -I -c {shlex.quote(TRANSFORM)} {shlex.quote(pinned_copy)} {shlex.quote(staging)} {SAMPLES} {KEEP}; '
          f'echo {shlex.quote(want + "  " + staging)} | sha256sum --check --status; '
          f'mv {shlex.quote(staging)} {shlex.quote(destination)}; rm -f {shlex.quote(pinned_copy)}; fi')


# ------------------------------------------------------------------------------------------------ controller
class Supervisor(base.Supervisor):

  def __init__(self):
    super().__init__()
    self.sources = dict(labels={}, notes=[])
    self.stranded = None   # unrecorded Jobman claims of this experiment; None until Jobman has answered (see wants_slot)
    self.refresh()

  def src(self):
    return f'{sweep.Supervisor.src(self)}-math-screen'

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

  def start_eval(self, p, label):
    # The label's origin as it is when the checkpoint is chosen (same snapshot as eval_checkpoint), kept for the result file:
    # the manifest may change or vanish before the attempt finishes. eval_60k.start_eval saves the state before any SSH.
    # (With an interrupted launch pending, eval_60k.start_eval only fails that launch and starts nothing.)
    if not p.get('attempt'):
      source = self.sources['labels'].get(label) or {}
      self.state['evals'][label]['origin'] = {k: source.get(k) for k in ('source', 'source_label', 'run', 'update', 'checkpoint')}
    super().start_eval(p, label)

  def drive(self, p):
    # eval_60k notices a launch interrupted by a restart (attempt saved, phase still READY) only when start_eval runs again,
    # which needs another ready label; without one the slice would be released and the launch never counted as a failure.
    if p['phase'] == 'READY' and p.get('attempt') and p.get('eval'):
      self.fail_eval(p, 'controller restarted during eval launch')
      return
    # A slice whose only ready label vanishes during setup finishes setup and is released in READY (eval_60k's behaviour):
    # releasing mid-setup would race a late setup dispatch, which has no cancellation marker.
    super().drive(p)

  def unrecorded_claims(self):
    """Active Jobman claims of this experiment that no live placement holds: a crash between Jobman's claim and the state save
    leaves one in LAUNCHING with no lease, so it never expires. While one exists, or while Jobman cannot be asked (None), this
    controller asks for no slice (one slice at a time) and the status names it; a person releases it."""
    try:
      claims = sweep.jobman('active_claims')
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
      sweep.log(f'active claims unreadable: {exc}')
      return None
    held = {(p.get('claim') or {}).get('run_id') for p in self.live()}
    return [c for c in claims if c.get('experiment_id') == EXP and c.get('run_id') not in held]

  def wants_slot(self):
    return self.stranded == [] and super().wants_slot()

  def claim(self, rid, ident, node_id, acc, pool_exps):
    # Ask Jobman again right before claiming: a claim that Jobman committed but whose reply failed earlier in this same capacity
    # pass is not in the local state, and the base would go on to the next candidate. Only this process claims for EXP.
    stranded = self.unrecorded_claims()
    if stranded != []:
      self.stranded = stranded
      raise RuntimeError(f'jobman claim failed: not claiming while this experiment has unrecorded claims ({stranded})')
    super().claim(rid, ident, node_id, acc, pool_exps)

  def eval_checkpoint(self, label):
    entry = self.sources['labels'].get(label)
    if not entry or not entry['saved']:
      return None
    recorded = (self.state['evals'].get(label) or {}).get('checkpoint')
    if recorded and recorded != entry['checkpoint']:
      return None   # chunks of the old checkpoint may sit in the output prefix: `labels` shows it, a person decides
    return entry['checkpoint'], False

  def eval_todo(self):
    """Ready PENDING labels in queue order: saved experiment labels first, then baselines."""
    busy = {p.get('eval') for p in self.live()} | {p['eval'] for p in self.state.get('orphans', [])}
    evals = self.state['evals']
    return [label for label in self.sources['labels']
            if label not in busy and (evals.get(label) or {}).get('status') == 'PENDING' and self.eval_checkpoint(label)]

  def stage_commands(self):
    eval_dir = f'{self.src()}/{base.REL_EVAL}'
    # benchmarks first: its git read and checks are the steps that can fail, and they then leave both files as they were
    return ['set -e', benchmarks_command(self.src(), f'{eval_dir}/benchmarks.jsonl'),
            file_command(STAGED['protocol.json'], f'{eval_dir}/protocol.json')]

  def stage(self, p):
    super().stage(p)   # the approved worker script and engine wrapper
    command = '; '.join(self.stage_commands())
    sweep.per_host(p, lambda host: sweep.ssh(p, command, host, timeout=120))

  def finish_eval(self, p, label, timeout):
    """eval_60k.finish_eval, plus a check that the summary covers the 200 selected problems x 2 samples, and the per-problem
    counts of the chunks (merged on host 0, checked against summary.json, one line back) for paired comparisons. Writes
    results/screen-<label>.json."""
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
    bench = summary['benchmarks']['math500']
    try:
      remaining = deadline - time.monotonic()
      if remaining <= 0:
        self.fail_eval(p, 'aggregate left no time to read the per-problem counts')
        return
      fetched = sweep.ssh(p, f'python3 -c {shlex.quote(PER_PROBLEM)} {shlex.quote(self.eval_out(label))}', 0, timeout=remaining,
                          check=False)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
      self.fail_eval(p, f'per-problem counts: {exc}')
      return
    line = sweep.last_line(fetched)
    try:
      if fetched.returncode or not line.startswith('PER_PROBLEM '):
        raise ValueError(line[:300] or (fetched.stderr or '')[-300:])
      per = json.loads(line[len('PER_PROBLEM '):])
      why = per_problem_error(per, summary, label)
      if not why and per.get('summary_sha256') != sha256(summary_text.encode()):
        why = 'summary.json is not the summary aggregate.py just printed (an older one; its upload failed?)'
    except (ValueError, AttributeError, TypeError, KeyError, OverflowError) as exc:
      why = f'per-problem counts: {type(exc).__name__}: {exc}'
    if why:
      self.fail_eval(p, why)
      return
    origin = entry.get('origin') or {}
    if origin.get('checkpoint') != entry['checkpoint']:
      origin = {}   # a launch from before this field existed, or of another checkpoint: leave provenance empty
    record = dict(
        label=label, schema=SCHEMA, protocol_sha256=sweep.EVAL_SHA, selection_sha256=ids_sha256(SELECTION),
        source=origin.get('source'), source_label=origin.get('source_label'), run=origin.get('run'), update=origin.get('update'),
        checkpoint=entry['checkpoint'], out=self.eval_out(label), finished_at=time.time(),
        **{k: bench.get(k) for k in ('problems', 'samples', 'samples_per_problem', 'accuracy', 'accuracy_se', 'pass_at_n',
                                     'all_n_correct', 'format_valid', 'truncated', 'mean_completion_tokens')},
        **{k: summary.get(k) for k in ('timeouts', 'eos_appended', 'invalid_reasons', 'conversion')},
        per_problem_fields=['correct', 'format_valid', 'samples'], per_problem=per['per_problem'])
    sweep.atomic(RUN_DIR / 'results' / f'screen-{label}.json', record)
    self.clean_attempt(p, complete=True)
    entry.update(status='DONE', session=None, finished_at=time.time(),
                 summary={k: record[k] for k in ('accuracy', 'accuracy_se', 'truncated', 'mean_completion_tokens', 'format_valid')})
    sweep.log(f'screen {label} DONE: acc {bench["accuracy"]:.4f} ± {bench["accuracy_se"]:.4f}, trunc {bench["truncated"]:.3f}, '
              f'tokens {bench["mean_completion_tokens"]:.0f}, valid {bench["format_valid"]:.3f}')
    p.update(eval=None, attempt=None)
    self.set_phase(p, 'READY')

  def tick(self):
    self.refresh()
    stranded = self.unrecorded_claims()
    if stranded and stranded != self.stranded:
      for claim in stranded:
        sweep.log(f'unrecorded active claim {claim.get("run_id")} on {claim.get("resource_id")} ({claim.get("state")}): '
                  'not asking for a slice until a person releases it')
    self.stranded = stranded
    super().tick()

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
              f'manifests {MANIFEST_EXPERIMENTS}, baselines {BASELINES}')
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
  entry = dict(id=EXP, title='Gemma 4 E4B math SFT screening eval (MATH-500 200 problems x 2 samples)', task_kind='inference',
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
      staging = registry.with_suffix('.yaml.math-screen-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  before = db.experiment_states().get(EXP)
  db.register_experiment_shards(EXP, ['eval'])
  if before is None:
    db.set_experiment_lifecycle(EXP, 'ACTIVE', note=f'math screening eval protocol {sweep.EVAL_SHA[:12]}; status: {sweep.STATUS_PATH}')
  row = db.experiment_states().get(EXP)
  print(f'Jobman: {EXP} registered; lifecycle {row["lifecycle"] if row is not None else None}')


def main():
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('action', choices=('build', 'register', 'labels', 'candidates', 'run', 'compare'))
  parser.add_argument('--ref', action='append', help=f'compare: a reference label (repeatable; default {" and ".join(REFERENCES)})')
  args = parser.parse_args()
  if args.action == 'build':
    protocol, selection = build_files()
    FILES.mkdir(exist_ok=True)
    PROTOCOL_PATH.write_bytes(protocol)
    SELECTION_PATH.write_bytes(selection)
    print(f'wrote {PROTOCOL_PATH} sha256 {sha256(protocol)}\nwrote {SELECTION_PATH} '
          f'(problem_ids sha256 {json.loads(selection)["problem_ids_sha256"]})')
    return
  if args.action == 'compare':
    print(compare_table(load_results(RUN_DIR / 'results'), tuple(args.ref or REFERENCES)))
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
      print(f'another screen_eval.py run holds {RUN_DIR / "run.lock"}', file=sys.stderr)
      raise SystemExit(75) from None
  controller = Supervisor()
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
