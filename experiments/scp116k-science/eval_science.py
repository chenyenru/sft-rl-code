"""Science eval of Gemma 4 E4B (GPQA Diamond avg@8 + 1,000 MMLU-Pro physics/chemistry/biology) on one v6e-8: us-east5 SFT epochs, Europe base.

User 2026-12-05 chose "GPQA Diamond + MMLU-Pro sci 1K" for base E4B and epochs 2, 4, 6 of the SCP-116K science SFT.

Protocol e4b-science-gpqa-mmlupro-v1 (written by `build` to the git-ignored run folder, never committed: GPQA's authors ask
that its questions not be re-hosted): the pinned math protocol (e4b-openr1-math-benchmarks-v1 @ c2eeacf, protocol.json sha256
062355133fcc) with only the benchmark rows, samples per problem, chunking and the decision record changed. Prompt (the shared
SFT/RL prompt), sampling (temperature 0.6, top_p 0.95, 16,384 new tokens, stop at <eos>), engine settings, runtime, conversion
and Math-Verify grading (shared_format.grade_math) are the pinned protocol's; the engine settings are the ones the Codeforces
eval ran with on a v6e-8.
  gpqa_diamond  all 198 rows of Idavidrein/gpqa@83022cef gpqa_diamond.csv, n = 8. Options: the correct answer and the three
                incorrect ones, shuffled with random.Random(int(sha256(Record ID), 16)), labelled (A)-(D) on their own lines after
                the question, then a line asking for the letter in \\boxed{}. Answer: the letter.
  mmlu_pro_sci  the 1,000 MMLU-Pro test rows (TIGER-Lab/MMLU-Pro@b189ec76) of category physics, chemistry or biology with the
                smallest sha256(str(question_id)), in file order, n = 1; options (A)-(J) in dataset order. Answer: the letter.
Problem ids are gpqa-<Record ID> and mmlupro-<question_id>.

Placement and engines: controller/eval_60k.py's launcher (claim, host setup, the approved per-chip worker script and engine
wrapper staged by SHA-256, systemd units, release, orphans), with 8 engines on host 0 of one us-east5 v6e-8 (any us-east5 zone,
only unowned or this experiment's slots, one slice at a time). Hosts clone the pinned commit c2eeacf into <pin>-science-eval and
run its eval code (generate.py, grade.py, convert.py, host_setup.sh, shared_format.py). Before each attempt the controller stages
protocol.json (inline, SHA-256 checked) and benchmarks.jsonl (scp from this machine, upload only, SHA-256 checked on the host)
into that clone. The pinned aggregate.py only knows the math benchmarks' id prefixes, so aggregation is this file's AGGREGATE,
run inline on host 0: it merges the chunk files, writes <out>/summary.json and prints one SUMMARY line.

Two sites, each its own Jobman experiment, run folder, state, status and unit; both use the same protocol file (sha256
4a7228da5b2e...), so their numbers compare (user 2026-12-05: "i only want to evaluate base e4b and olmicro 2.7b base for science
test sets on europe v6e-8"; "Yes, us-east5 does epochs only"):
  --site east5 (default)  gemma4-e4b-scp116k-science-eval: science-ep2, science-ep4, science-ep6 of the run in
                          runs/gemma4-e4b-scp116k-science-sft (its recipe.json and supervisor-state.json; a label waits until its
                          epoch checkpoint is saved), any us-east5 zone, unowned or own v6e-8 slots only. Outputs
                          gs://rebecca_east5/gemma4-e4b-scp116k-science/eval/<sha12>/<label>. A base entry left in an older state
                          is dropped at startup.
  --site central1         gemma4-e4b-scp116k-science-eval-central1: science-c1-ep2/4/6 of the us-central1 run in
                          runs/gemma4-e4b-scp116k-science-sft-central1 (its checkpoints must be in rebecca_central1), on unowned
                          or own us-central1-b v6e-32 slots (8 hosts, one engine per chip: 32 engines; the protocol's 16 chunks
                          keep engines 16-31, i.e. hosts 4-7, idle). Outputs rebecca_central1/gemma4-e4b-scp116k-science/eval/
                          <sha12>/<label>. Nothing is read from or written to another region.
  --site euw4             gemma4-e4b-scp116k-science-eval-euw4: base only, evaluated from the Hugging Face snapshot
                          google/gemma-4-E4B @ 11b8250e that host_setup.sh downloads (CKPT=hf:..., science_engine.sh links it; no
                          MaxText checkpoint, no conversion, nothing read from us-east5), only on the Jobman slot the user
                          named, europe-west4-a-v6e8-seven-20261021:2 (europe-west4-a v6e-8), whatever TPU name the slot holds
                          now (the slice was deleted and comes back under a new name), even if it is assigned to another ACTIVE
                          experiment, and only when no other experiment holds a claim or a native job on it. Outputs
                          gs://rebecca_europe_west4/gemma4-e4b-scp116k-science/eval/<sha12>/base.
Results: runs/<experiment>/results/eval-<label>.json (per benchmark: accuracy with its problem-level SE, pass@n, format-valid
and truncation rates, mean completion tokens, the strict letter re-score; per-problem [correct, valid, samples]).

  python3 eval_science.py build        (a python with pyarrow) write protocol.json, benchmarks.jsonl, selection.json to the
                                       us-east5 run folder (offline; shared by both sites)
  ~/.venvs/jobman-v4/bin/python eval_science.py [--site S] register    Jobman experiment
  python3 eval_science.py [--site S] labels       read-only: label -> checkpoint, status, output prefix
  python3 eval_science.py [--site S] candidates   dry run of the capacity step (probes over SSH; claims nothing)
  python3 eval_science.py [--site S] run          the controller loop (units gemma4-e4b-scp116k-science-eval[-euw4|-central1].service)
"""
import argparse
import base64
from collections import Counter
import csv
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import shlex
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parent
MATH = CODE.parent / 'gemma4-e4b/openr1-sftrl'
sys.path.insert(0, str(MATH / 'controller'))
import eval_60k as base  # noqa: E402  pylint: disable=wrong-import-position  (imports ../supervisor.py as base.sweep)

sweep = base.sweep
# The built files (protocol, benchmarks, selection) live in the us-east5 run folder and are shared by both sites, so both
# evaluate under the same protocol SHA-256.
FILES_DIR = sweep.HERE / 'runs' / 'gemma4-e4b-scp116k-science-eval'
PROTOCOL_PATH = FILES_DIR / 'protocol.json'
BENCHMARKS_PATH = FILES_DIR / 'benchmarks.jsonl'
SELECTION_PATH = FILES_DIR / 'selection.json'
# Sites (user 2026-12-05: "i only want to evaluate base e4b and olmicro 2.7b base for science test sets on europe v6e-8";
# "Yes, us-east5 does epochs only"). Each site is its own Jobman experiment with its own run folder, state, status and unit.
SITES = {
    # 2026-12-06: base only. The us-east5 science SFT was stopped as a duplicate once the identical us-central1 run finished
    # (user: "Stop the us-east5 copy"), so its epochs will not exist; E4B base runs here from the HF snapshot (user: "add to
    # us-east5"), the same way as the Europe site, so the two base results are directly comparable.
    'east5': dict(exp='gemma4-e4b-scp116k-science-eval', out_root='gs://rebecca_east5/gemma4-e4b-scp116k-science',
                  labels=('base',), unit='e4bscience', region='us-east5',
                  bucket='rebecca_east5', zones=['us-east5-a', 'us-east5-b', 'us-east5-c'], named=None,
                  acc='v6e-8', chips=8, train_dir='gemma4-e4b-scp116k-science-sft'),
    # the epochs of the parallel us-central1 science SFT (user 2026-12-06: "Yes, build it"), on spot us-central1-b v6e-32s
    # (8 hosts x 4 chips, one engine per chip); checkpoints, outputs and everything else stay in us-central1
    'central1': dict(exp='gemma4-e4b-scp116k-science-eval-central1',
                     out_root='gs://rebecca_central1/gemma4-e4b-scp116k-science',
                     labels=('science-c1-ep2', 'science-c1-ep4', 'science-c1-ep6'), unit='e4bscic1', region='us-central1',
                     bucket='rebecca_central1', zones=['us-central1-b'], named=None,
                     acc='v6e-32', chips=4, train_dir='gemma4-e4b-scp116k-science-sft-central1'),
    # base only, from the Hugging Face snapshot (no MaxText checkpoint, no conversion, nothing read from us-east5), and only
    # on the Jobman slot the user named (it may be assigned to another ACTIVE experiment; nothing else in Europe is used). The
    # slot, not the TPU name: the slice (then rebecca-jobman-euw4a-v6e8-seven-2026102-rbb0b10781e3a91392f88) was deleted and
    # comes back under a new name (coordinator 2026-12-05).
    'euw4': dict(exp='gemma4-e4b-scp116k-science-eval-euw4', out_root='gs://rebecca_europe_west4/gemma4-e4b-scp116k-science',
                 labels=('base',), unit='e4bscieuw4', region='europe-west4', bucket='rebecca_europe_west4',
                 zones=['europe-west4-a'], named=dict(resource='europe-west4-a-v6e8-seven-20261021:2', zone='europe-west4-a'),
                 acc='v6e-8', chips=8, train_dir=None),
}
SITE_NAME = 'east5'
SITE = SITES[SITE_NAME]
EXP = SITE['exp']
RUN_DIR = sweep.HERE / 'runs' / EXP
OUT_ROOT = SITE['out_root']
TRAIN_DIR = sweep.HERE / 'runs' / SITE['train_dir']
SCHEMA = 'e4b-science-gpqa-mmlupro-v1'
PINNED_PROTOCOL_SHA = '062355133fcc9d3ac63f250a48308183733bc04fbb66601e060808e27bd47805'
KEPT = ('prompt', 'sampling', 'scoring', 'engine', 'runtime', 'conversion')
ACC = SITE['acc']       # the site's accelerator
CHIPS = SITE['chips']   # engines per host (one per chip)
# The protocol was built for (and records) the us-east5 v6e-8 layout; `build` always writes these, whatever the site, so the
# protocol bytes (sha256 4a7228da5b2e...) do not depend on --site.
BUILD_ACC, BUILD_CHIPS = 'v6e-8', 8
# 1,198 problems, 2,584 samples: about 161 sequences per chunk, 2 chunks per engine. Each generate call ends on its slowest
# sample (up to 16,384 tokens alone), so fewer, larger chunks waste less; 2 per engine keeps a lost slice's loss to half an engine.
CHUNKS = 16
LABELS = SITE['labels']
UNIT = SITE['unit']
# Engine wrapper for the hf label: a copy of controller/eval_engine.sh (which other controllers stage by its SHA-256, so it
# stays untouched) that links the base snapshot instead of converting when CKPT starts with "hf:".
SCIENCE_ENGINE_PATH = CODE / 'science_engine.sh'
SCIENCE_ENGINE_SHA = 'cb1cc0f52056fb3f5fb80ad9b9b06f0e69a14b1d3ab3d0473bf386c231d3b290'


def select_site(name):
  """Point the module at a site's experiment, run folder, outputs, labels and unit (call before configure)."""
  global SITE_NAME, SITE, EXP, RUN_DIR, OUT_ROOT, LABELS, UNIT, ACC, CHIPS, TRAIN_DIR  # pylint: disable=global-statement
  SITE_NAME, SITE = name, SITES[name]
  EXP, OUT_ROOT, LABELS, UNIT = SITE['exp'], SITE['out_root'], SITE['labels'], SITE['unit']
  ACC, CHIPS = SITE['acc'], SITE['chips']
  RUN_DIR = sweep.HERE / 'runs' / EXP
  TRAIN_DIR = sweep.HERE / 'runs' / SITE['train_dir'] if SITE['train_dir'] else None

HUB = Path.home() / '.cache/huggingface/hub'
GPQA = dict(repo='Idavidrein/gpqa', revision='83022cefff930aea54f654c0b282e74b9eeda5c6', file='gpqa_diamond.csv',
            problems=198, n=8)
MMLU = dict(repo='TIGER-Lab/MMLU-Pro', revision='b189ec765aa7ed75c8acfea42df31fdae71f97be',
            file='data/test-00000-of-00001.parquet', problems=1000, n=1, categories=('physics', 'chemistry', 'biology'))
SOURCES = {'gpqa': 'gpqa_diamond', 'mmlupro': 'mmlu_pro_sci'}   # problem_id prefix -> benchmark
INSTRUCTION = 'Answer with the letter of the correct option in \\boxed{}.'
STAGED = {}


def sha256(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def encode(obj) -> bytes:
  return (json.dumps(obj, indent=1, ensure_ascii=False) + '\n').encode()


def hub_file(spec) -> Path:
  return HUB / f'datasets--{spec["repo"].replace("/", "--")}' / 'snapshots' / spec['revision'] / spec['file']


def letters(k):
  return [chr(ord('A') + i) for i in range(k)]


def one_line(text):
  return ' '.join(text.split())


def mc_problem(question, options):
  body = question.strip() + '\n\n' + '\n'.join(f'({letter}) {text}' for letter, text in zip(letters(len(options)), options))
  return body + '\n\n' + INSTRUCTION


def gpqa_rows(data: bytes):
  rows = list(csv.DictReader(io.StringIO(data.decode('utf-8'), newline='')))
  assert len(rows) == GPQA['problems'], len(rows)
  ids = [row['Record ID'] for row in rows]
  assert len(set(ids)) == len(ids) and all(ids), 'GPQA Record IDs must be unique and present'
  out = []
  for row in rows:
    # each option on one line: internal whitespace (6 GPQA Diamond options span several lines) becomes single spaces
    options = [(one_line(row['Correct Answer']), True)] + [(one_line(row[f'Incorrect Answer {i}']), False) for i in (1, 2, 3)]
    assert all(text for text, _ in options), row['Record ID']
    random.Random(int(sha256(row['Record ID'].encode()), 16)).shuffle(options)
    answer = letters(4)[[good for _, good in options].index(True)]
    out.append(dict(problem_id=f'gpqa-{row["Record ID"]}', source='gpqa_diamond',
                    problem=mc_problem(row['Question'], [text for text, _ in options]), answer=answer, n=GPQA['n']))
  return out


def mmlu_rows(path: Path):
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  rows = [r for r in pq.read_table(path, columns=['question_id', 'question', 'options', 'answer', 'answer_index', 'category'])
          .to_pylist() if r['category'] in MMLU['categories']]
  ids = [str(r['question_id']) for r in rows]
  assert len(set(ids)) == len(ids), 'MMLU-Pro question ids must be unique'
  keep = set(sorted(ids, key=lambda i: sha256(i.encode()))[:MMLU['problems']])
  out = []
  for r in rows:
    if str(r['question_id']) not in keep:
      continue
    options = [one_line(str(o)) for o in r['options']]
    assert 2 <= len(options) <= 10 and all(options), r['question_id']
    answer = letters(len(options))[r['answer_index']]
    assert answer == r['answer'], (r['question_id'], answer, r['answer'])
    out.append(dict(problem_id=f'mmlupro-{r["question_id"]}', source='mmlu_pro_sci', problem=mc_problem(r['question'], options),
                    answer=answer, n=MMLU['n']))
  assert len(out) == MMLU['problems'], len(out)
  return out


def pinned_protocol() -> bytes:
  data = subprocess.check_output(['git', 'show', f'{base.PIN}:{base.REL_EVAL}/protocol.json'], cwd=sweep.REPO)
  if sha256(data) != PINNED_PROTOCOL_SHA:
    raise ValueError('pinned protocol.json does not match its SHA-256')
  return data


def build_files():
  """(protocol.json, benchmarks.jsonl, selection.json) bytes, from the local HF cache at the pinned revisions."""
  gpqa_bytes, mmlu_path = hub_file(GPQA).read_bytes(), hub_file(MMLU)
  rows = gpqa_rows(gpqa_bytes) + mmlu_rows(mmlu_path)
  rows = [dict(idx=i, **row) for i, row in enumerate(rows)]
  ids = [row['problem_id'] for row in rows]
  assert len(set(ids)) == len(ids) and all(i.split('-', 1)[0] in SOURCES for i in ids)
  bench = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows).encode()
  files = dict(gpqa=sha256(gpqa_bytes), mmlu=sha256(mmlu_path.read_bytes()))
  answers = {s: dict(sorted(Counter(r['answer'] for r in rows if r['source'] == s).items()))
             for s in SOURCES.values()}
  selection = dict(schema=SCHEMA, problems=len(rows), samples=sum(r['n'] for r in rows), benchmarks_sha256=sha256(bench),
                   problem_ids_sha256=sha256(''.join(f'{i}\n' for i in ids).encode()), answer_letters=answers,
                   problem_ids=ids)
  p = json.loads(pinned_protocol())
  p['schema'] = SCHEMA
  p['decided'] = dict(
      date='2026-12-05',
      request='user (choice in session): "GPQA Diamond + MMLU-Pro sci 1K" for base E4B and epochs 2, 4, 6 of the SCP-116K '
              'science SFT; my wording of the option: 198 questions x 8 samples plus 1,000 MMLU-Pro physics/chemistry/biology '
              'questions x 1 sample',
      derived_from=f'e4b-openr1-math-benchmarks-v1 @ {base.PIN[:7]} (protocol.json sha256 {PINNED_PROTOCOL_SHA})',
      changes=f'benchmarks: GPQA Diamond (n = {GPQA["n"]}) and MMLU-Pro sci (n = {MMLU["n"]}); chunks: {CHUNKS}; prompt, '
              'sampling, stop rule, engine, runtime, conversion and grading unchanged',
      placement=f'one us-east5 {BUILD_ACC}, one engine per chip ({BUILD_CHIPS} on host 0; controller/eval_60k.py launcher with '
                'experiments/scp116k-science/eval_science.py), not the one engine per host that engine.placement describes; '
                'engine settings as the Codeforces eval on a v6e-8',
      aggregation='experiments/scp116k-science/eval_science.py AGGREGATE (the pinned aggregate.py maps only the math id prefixes)',
      not_committed='this file and benchmarks.jsonl stay in the git-ignored run folder (GPQA asks not to be re-hosted)',
      conversion_note='the conversion key is the pinned text; here eval_60k\'s engine wrapper converts every label, base included, '
                      'without --compare, so no round-trip difference is reported. The same base checkpoint and conversion were '
                      'round-trip checked by the 26K sweep and the Codeforces eval',
      letter_check='AGGREGATE also re-scores every sample strictly (the extracted box must be one option letter equal to the '
                   'answer) and reports letter_accuracy and scorer_disagreements next to the Math-Verify accuracy')
  p['benchmark_order'] = ['gpqa_diamond', 'mmlu_pro_sci']
  p['benchmarks'] = {
      'gpqa_diamond': dict(repo=GPQA['repo'], revision=GPQA['revision'], file=GPQA['file'], file_sha256=files['gpqa'],
                           problems=GPQA['problems'], n=GPQA['n'],
                           answer='the letter (A-D) of the correct option after shuffling the correct and three incorrect '
                                  'answers with random.Random(int(sha256(Record ID), 16))'),
      'mmlu_pro_sci': dict(repo=MMLU['repo'], revision=MMLU['revision'], file=MMLU['file'], file_sha256=files['mmlu'],
                           problems=MMLU['problems'], n=MMLU['n'],
                           subset=f'test rows of category {"/".join(MMLU["categories"])} with the {MMLU["problems"]} smallest '
                                  'sha256(str(question_id)), in file order',
                           answer='the letter of the correct option (options (A)-(J) in dataset order)')}
  p['dataset'] = ('benchmarks.jsonl written by experiments/scp116k-science/eval_science.py build from the files above (local HF '
                  'cache), staged to the host clone by scp; problem text: question, a blank line, one "(X) option" line per '
                  f'option (whitespace inside an option collapsed to single spaces), a blank line, "{INSTRUCTION}"')
  p['benchmarks_sha256'] = sha256(bench)
  p['chunks'] = CHUNKS
  p['chunk_rule'] = (f'problem i (benchmarks.jsonl order) is in chunk i % {CHUNKS}; engine w (one per chip, {BUILD_CHIPS} on host 0) '
                     f'takes chunks c with c % {BUILD_CHIPS} == w; a chunk is done when <out>/chunk-NN.json exists (create-once, '
                     'uploaded after its .jsonl.gz)')
  return encode(p), bench, encode(selection)


# argv: <out> <chunks>. Run on host 0 after every engine finished. Merges <out>/chunk-*.json, writes <out>/summary.json and
# prints SUMMARY <json> (with per_problem) on one line, or one FAILED line.
AGGREGATE = r'''
import gzip, json, math, re, subprocess, sys
out, chunks = sys.argv[1], int(sys.argv[2])
SOURCES = %s
def cat(pattern):
    r = subprocess.run(['gcloud', 'storage', 'cat', pattern], capture_output=True, text=True, timeout=600)
    if r.returncode:
        print('FAILED cat ' + pattern + ' ' + ' '.join(r.stderr.split())[-300:]); sys.exit(1)
    dec, s, i, objs = json.JSONDecoder(), r.stdout, 0, []
    while i < len(s):
        while i < len(s) and s[i].isspace():
            i += 1
        if i < len(s):
            o, i = dec.raw_decode(s, i); objs.append(o)
    return objs
parts = {}
for o in cat(out + '/chunk-*.json'):
    if o['chunk'] in parts:
        print('FAILED duplicate chunk %%d' %% o['chunk']); sys.exit(1)
    parts[o['chunk']] = o
if sorted(parts) != list(range(chunks)):
    print('FAILED chunks ' + json.dumps(sorted(set(range(chunks)) - set(parts)))); sys.exit(1)
keys = ('samples', 'correct', 'valid', 'truncated', 'eos_appended', 'timeouts', 'grader_errors', 'completion_tokens')
tot = {k: sum(p.get(k, 0) for p in parts.values()) for k in keys}
if tot['grader_errors']:
    print('FAILED grader_errors %%d' %% tot['grader_errors']); sys.exit(1)
per_problem = {}
for p in parts.values():
    for pid, v in p['per_problem'].items():
        if pid in per_problem:
            print('FAILED duplicate problem ' + pid[:80]); sys.exit(1)
        per_problem[pid] = v
counts = {}
for p in parts.values():
    for src, c in p['per_source'].items():
        x = counts.setdefault(src, dict.fromkeys(c, 0))
        for k, v in c.items():
            x[k] += v
# Strict letter check: the pinned grader is Math-Verify, which can also credit an expression equal to a letter read as a
# symbol (e.g. \\sqrt{-1} for I). Re-score every graded sample by its extracted box: the box (after \\text/\\textbf/
# \\mathrm/\\mathbf, $, outer parentheses and a final period are removed) must be one option letter equal to the answer.
def letter(pred):
    t = (pred or '').strip()
    for _ in range(4):
        m = re.fullmatch(r'\\(?:text|textbf|mathrm|mathbf)\s*\{(.*)\}', t) or re.fullmatch(r'\$(.*)\$', t) or re.fullmatch(r'\((.*)\)', t)
        if m:
            t = m.group(1).strip()
    t = t.rstrip('.').strip()
    return t.upper() if re.fullmatch(r'[A-Ja-j]', t) else None
g = subprocess.run(['gcloud', 'storage', 'cat', out + '/chunk-*.jsonl.gz'], capture_output=True, timeout=1200)
if g.returncode:
    print('FAILED cat samples ' + ' '.join(g.stderr.decode(errors='replace').split())[-300:]); sys.exit(1)
letter_pp, disagree = {}, {}
for line in gzip.decompress(g.stdout).decode().splitlines():
    if not line.strip():
        continue
    rec = json.loads(line)
    if rec['problem_id'] in letter_pp:
        print('FAILED duplicate graded problem ' + rec['problem_id'][:80]); sys.exit(1)
    ok = [letter(x.get('predicted')) == rec['answer'] for x in rec['samples']]
    letter_pp[rec['problem_id']] = [sum(ok), len(ok)]
    src = SOURCES.get(rec['problem_id'].split('-', 1)[0])
    disagree[src] = disagree.get(src, 0) + sum(a != bool(x.get('correct')) for a, x in zip(ok, rec['samples']))
if set(letter_pp) != set(per_problem) or any(letter_pp[k][1] != per_problem[k][2] for k in per_problem):
    print('FAILED graded samples do not match the chunk counts'); sys.exit(1)
benchmarks = {}
for src, c in sorted(counts.items()):
    pp = [v for pid, v in per_problem.items() if SOURCES.get(pid.split('-', 1)[0]) == src]
    if not pp or len(pp) != c['problems'] or sum(v[2] for v in pp) != c['samples']:
        print('FAILED per-problem counts do not match per-source counts for ' + src); sys.exit(1)
    acc = [v[0] / v[2] for v in pp]
    mean = sum(acc) / len(acc)
    se = math.sqrt(sum((a - mean) ** 2 for a in acc) / (len(acc) - 1) / len(acc)) if len(acc) > 1 else 0.0
    benchmarks[src] = dict(problems=len(pp), samples=c['samples'], samples_per_problem=c['samples'] // len(pp),
                           correct=c['correct'], accuracy=c['correct'] / c['samples'], accuracy_se=se,
                           pass_at_n=sum(1 for v in pp if v[0]) / len(pp), all_n_correct=sum(1 for v in pp if v[0] == v[2]) / len(pp),
                           format_valid=c['valid'] / c['samples'], truncated=c['truncated'] / c['samples'],
                           mean_completion_tokens=c['completion_tokens'] / c['samples'])
    lp = [v for pid, v in letter_pp.items() if SOURCES.get(pid.split('-', 1)[0]) == src]
    lacc = [v[0] / v[1] for v in lp]
    lmean = sum(lacc) / len(lacc)
    lse = math.sqrt(sum((a - lmean) ** 2 for a in lacc) / (len(lacc) - 1) / len(lacc)) if len(lacc) > 1 else 0.0
    benchmarks[src].update(letter_correct=sum(v[0] for v in lp), letter_accuracy=sum(v[0] for v in lp) / c['samples'],
                           letter_accuracy_se=lse, scorer_disagreements=disagree.get(src, 0))
reasons = {}
for p in parts.values():
    for r, n in p['invalid_reasons'].items():
        reasons[r] = reasons.get(r, 0) + n
conv = cat(out + '/conversion-*.json')
s = tot['samples']
summary = dict(
    problems=len(per_problem), samples=s, protocol_sha256=sorted({p['protocol_sha256'] for p in parts.values()}),
    labels=sorted({p['label'] for p in parts.values()}), benchmarks=benchmarks, format_valid=tot['valid'] / s,
    truncated=tot['truncated'] / s, mean_completion_tokens=tot['completion_tokens'] / s, timeouts=tot['timeouts'],
    eos_appended=tot['eos_appended'], invalid_reasons=dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:8]),
    conversion=sorted({json.dumps({k: c.get(k) for k in ('checkpoint', 'checkpoint_metadata_sha256', 'converted', 'max_abs_diff',
                                                          'tensors_differing')}, sort_keys=True) for c in conv}),
    per_problem=per_problem, per_problem_letter=letter_pp)
text = json.dumps(summary, separators=(',', ':'))
r = subprocess.run(['gcloud', 'storage', 'cp', '-q', '-', out + '/summary.json'], input=text, text=True, capture_output=True,
                   timeout=300)
if r.returncode:
    print('FAILED summary upload ' + ' '.join(r.stderr.split())[-300:]); sys.exit(1)
print('SUMMARY ' + text)
''' % json.dumps(SOURCES)


def file_command(contents: bytes, destination: str) -> str:
  """Shell code that writes `contents` to `destination` (inline base64, SHA-256 checked; screen_eval.file_command)."""
  if len(contents) > 32_768:
    raise ValueError(f'{destination}: {len(contents)} bytes is too large to stage inline')
  digest, payload, staging = sha256(contents), base64.b64encode(contents).decode(), destination + '.staging'
  verify = f'echo {shlex.quote(digest + "  " + destination)} | sha256sum --check --status'
  verify_staging = f'echo {shlex.quote(digest + "  " + staging)} | sha256sum --check --status'
  return (f'if ! {verify}; then echo {payload} | base64 -d > {shlex.quote(staging)}; '
          f'{verify_staging}; mv {shlex.quote(staging)} {shlex.quote(destination)}; fi')


def train_recipe():
  return json.loads((TRAIN_DIR / 'recipe.json').read_text())


def hf_engine():
  """True for a site that evaluates the base from the HF snapshot (euw4, and east5 since 2026-12-06): it stages
  science_engine.sh, whose hf: branch links the snapshot instead of converting. Before, only the named (Europe) site did."""
  return 'base' in LABELS


def checkpoint(label):
  """(checkpoint, compare) once the label's checkpoint is saved, else None; None for a label this site does not evaluate.
  Europe's base is the Hugging Face snapshot itself ("hf:google/gemma-4-E4B@<revision>", linked by science_engine.sh, no
  conversion); the us-east5 epoch labels are MaxText checkpoint items (steps count microbatches)."""
  if label not in LABELS:
    return None
  if label == 'base':
    return f'hf:google/gemma-4-E4B@{sweep.SWEEP["model_revision"]}', False
  try:
    r = train_recipe()
    state = json.loads((TRAIN_DIR / 'supervisor-state.json').read_text())
  except (FileNotFoundError, ValueError):
    return None
  k = int(label.rsplit('-ep', 1)[1])
  if k > r['epochs']:
    raise KeyError(f'{label}: the science SFT has {r["epochs"]} epochs')
  run = (state.get('runs') or {}).get(r['experiment']) or {}
  update = r['updates_per_epoch'] * k
  if update not in r['epoch_checkpoint_updates']:
    raise ValueError(f'{label}: update {update} is not an epoch checkpoint of the recipe')
  # the math supervisor's rule: an epoch checkpoint is saved once training is 2 updates past it; the last one at DONE
  last = update == max(r['epoch_checkpoint_updates'])
  saved = run.get('status') == 'DONE' if last else run.get('status') == 'DONE' or (run.get('step') or 0) >= update + 2
  if not saved or not run.get('mpu') or str(update) not in str(run.get('save_steps') or '').split(','):
    return None
  uri = f'{r["output_prefix"]}/{r["experiment"]}/checkpoints/{update * run["mpu"]}/model_params'
  if not uri.startswith(f'gs://{SITE["bucket"]}/'):   # never read a checkpoint from another region's bucket
    raise ValueError(f'{label}: checkpoint {uri} is outside this site\'s bucket {SITE["bucket"]}')
  return uri, False


def configure():
  base.EXP = EXP
  base.LABELS = LABELS
  base.RUN_DIR = RUN_DIR
  base.ACCELERATORS = (ACC,)
  base.CHIPS_PER_HOST = CHIPS
  base.configure()   # pinned protocol, sweep paths, labels, runtime
  if sweep.EVAL_SHA != PINNED_PROTOCOL_SHA:
    raise ValueError('pinned protocol SHA-256 changed')
  pinned, pinned_key = sweep.EVAL_PROTOCOL, sweep.EVAL_KEY
  protocol, bench, selection = (path.read_bytes() for path in (PROTOCOL_PATH, BENCHMARKS_PATH, SELECTION_PATH))
  problems = consistency_error(protocol, bench, selection, pinned)
  if problems:
    raise ValueError(f'built files are not consistent ({problems}); rerun build')
  p = json.loads(protocol)
  STAGED.clear()
  STAGED.update({'protocol.json': protocol, 'benchmarks.jsonl': bench, 'ids': json.loads(selection)['problem_ids']})
  sweep.EVAL_PROTOCOL = p
  sweep.EVAL_SHA = sha256(protocol)
  sweep.EVAL_KEY = hashlib.sha256(json.dumps(p['runtime'], sort_keys=True).encode()).hexdigest()[:16]
  if sweep.EVAL_KEY != pinned_key:
    raise ValueError('science protocol runtime key differs from the pinned one')
  sweep.UNIT = UNIT
  sweep.REGION, sweep.BUCKET, sweep.ZONES = SITE['region'], SITE['bucket'], list(SITE['zones'])
  if SITE_NAME == 'central1':
    # supervisor.py's us-east5 defaults (data prefix, base checkpoint) are only read on paths this eval overrides; point them
    # at us-central1 anyway, so nothing can fall back to an us-east5 bucket path
    sweep.SWEEP = dict(sweep.SWEEP, bucket=SITE['bucket'], prefix=f'{OUT_ROOT}/eval-unused',
                       base_checkpoint=f'gs://{SITE["bucket"]}/afterpretraining/gemma4-e4b/base-maxtext-11b8250e')
  sweep.PREFERENCE = [ACC] + [a for a in sweep.PREFERENCE if a != ACC]
  if hf_engine():
    engine = SCIENCE_ENGINE_PATH.read_bytes()
    if len(engine) > 32_768 or sha256(engine) != SCIENCE_ENGINE_SHA:
      raise ValueError(f'{SCIENCE_ENGINE_PATH.name} does not match SCIENCE_ENGINE_SHA')


def trailing_options(problem):
  """The option letters of the "(X) ..." lines right before the instruction (the question itself may contain such lines)."""
  if not isinstance(problem, str) or not problem.endswith(INSTRUCTION):
    return []
  lines = problem[:-len(INSTRUCTION)].rstrip('\n').split('\n')
  found = []
  while lines and re.match(r'\(([A-J])\) ', lines[-1]):
    found.insert(0, lines.pop()[1])
  return found if lines and lines[-1] == '' else []


def consistency_error(protocol, bench, selection, pinned):
  """Why the built protocol.json / benchmarks.jsonl / selection.json do not belong together or to the pinned protocol, or None.
  (The rebuild from the HF cache needs pyarrow, which the unit's python lacks: `build` is run by hand.)"""
  p, sel = json.loads(protocol), json.loads(selection)
  rows = [json.loads(line) for line in bench.decode().splitlines()]
  if p.get('schema') != SCHEMA or p.get('chunks') != CHUNKS or p.get('benchmark_order') != ['gpqa_diamond', 'mmlu_pro_sci']:
    return 'schema, chunks or benchmark order'
  changed = [key for key in KEPT if p.get(key) != pinned[key]]
  if changed:
    return f'protocol must keep the pinned {changed}'
  if not (p.get('benchmarks_sha256') == sel.get('benchmarks_sha256') == sha256(bench)):
    return 'benchmarks_sha256'
  ids = [r['problem_id'] for r in rows]
  if ids != sel.get('problem_ids') or [r['idx'] for r in rows] != list(range(len(rows))) or len(set(ids)) != len(ids):
    return 'problem ids or idx'
  fixed = {'gpqa_diamond': (GPQA, 4), 'mmlu_pro_sci': (MMLU, 10)}
  if set(p.get('benchmarks') or {}) != set(fixed) or set(r.get('source') for r in rows) != set(fixed):
    return 'benchmark names or sources'
  for name, (spec, max_options) in fixed.items():
    b = p['benchmarks'][name]
    if any(b.get(k) != spec[k] for k in ('repo', 'revision', 'file', 'problems', 'n')):
      return f'{name}: repo, revision, file, problems or n differ from the fixed spec'
    mine = [r for r in rows if r['source'] == name]
    if len(mine) != spec['problems']:
      return f'{name}: {len(mine)} rows'
    for r in mine:
      opts = trailing_options(r.get('problem'))
      if (r.get('n') != spec['n'] or SOURCES.get(str(r.get('problem_id')).split('-', 1)[0]) != name
          or not opts or opts != letters(len(opts)) or len(opts) > max_options or r.get('answer') not in opts
          or not r['problem'].endswith(INSTRUCTION)):
        return f'{name}: row {r.get("idx")} is malformed'
  if (sel.get('problems') != len(rows) or sel.get('samples') != sum(r['n'] for r in rows)
      or sel.get('problem_ids_sha256') != sha256(''.join(f'{i}\n' for i in ids).encode())):
    return 'selection counts'
  return None


def summary_error(summary, checkpoint_uri, label):
  """Why AGGREGATE's SUMMARY is not this protocol's full eval of `checkpoint_uri`, or None."""
  if not isinstance(summary, dict) or not isinstance(summary.get('benchmarks'), dict):
    return 'SUMMARY is not a summary object'
  if summary.get('protocol_sha256') != [sweep.EVAL_SHA] or summary.get('labels') != [label]:
    return 'protocol or label differ from the requested eval'
  conversion = [json.loads(c) for c in summary.get('conversion') or []]
  if (not conversion or {c.get('checkpoint') for c in conversion} != {checkpoint_uri}
      or len({c.get('checkpoint_metadata_sha256') for c in conversion}) != 1
      or not re.fullmatch(r'[0-9a-f]{64}', str(conversion[0].get('checkpoint_metadata_sha256')))
      # the hf label: science_engine.sh's marker (no conversion; the hash is over the snapshot's linked files)
      or (checkpoint_uri.startswith('hf:') and any(c.get('converted') != 0 for c in conversion))):
    return f'conversion checkpoints {[c.get("checkpoint") for c in conversion]} are not [{checkpoint_uri}]'
  want = {name: (spec['problems'], spec['problems'] * spec['n']) for name, spec in sweep.EVAL_PROTOCOL['benchmarks'].items()}
  got = {name: (b.get('problems'), b.get('samples')) for name, b in summary['benchmarks'].items() if isinstance(b, dict)}
  if got != want:
    return f'benchmarks cover {got}, not {want}'
  pp = summary.get('per_problem')
  ids = STAGED['ids']
  if not isinstance(pp, dict) or set(pp) != set(ids):
    return 'per-problem counts do not cover the selected problems'
  n = {row['problem_id']: row['n'] for row in map(json.loads, STAGED['benchmarks.jsonl'].decode().splitlines())}
  for pid, c in pp.items():
    if not (isinstance(c, list) and len(c) == 3 and all(type(x) is int for x in c) and c[2] == n[pid]   # noqa: E721
            and 0 <= c[0] <= c[2] and 0 <= c[1] <= c[2]):
      return f'per-problem counts {str(c)[:60]} of {pid[:60]} are not [correct, valid, {n[pid]}]'
  for name, b in summary['benchmarks'].items():
    mine = [c for pid, c in pp.items() if SOURCES[pid.split('-', 1)[0]] == name]
    correct, valid = sum(c[0] for c in mine), sum(c[1] for c in mine)
    acc = [c[0] / c[2] for c in mine]
    mean = sum(acc) / len(acc)
    se = math.sqrt(sum((a - mean) ** 2 for a in acc) / (len(acc) - 1) / len(acc)) if len(acc) > 1 else 0.0
    if (correct != b.get('correct') or not math.isclose(correct / b['samples'], b.get('accuracy', -1), abs_tol=1e-12)
        or not math.isclose(valid / b['samples'], b.get('format_valid', -1), abs_tol=1e-12)
        or not math.isclose(se, b.get('accuracy_se', -1), abs_tol=1e-12)):
      return f'{name}: accuracy, format-valid rate or SE does not match the per-problem counts'
    lp = summary.get('per_problem_letter') or {}
    mine_letter = [lp.get(pid) for pid in pp if SOURCES[pid.split('-', 1)[0]] == name]
    if any(not (isinstance(v, list) and len(v) == 2 and type(v[0]) is int and 0 <= v[0] <= v[1]) for v in mine_letter):   # noqa: E721
      return f'{name}: letter re-score counts missing or malformed'
    if sum(v[0] for v in mine_letter) != b.get('letter_correct'):
      return f'{name}: letter accuracy does not match its per-problem counts'
  return None


class StageError(RuntimeError):
  pass


class Supervisor(base.Supervisor):

  def __init__(self):
    super().__init__()
    self.stranded = None
    self.staging_for_eval = False
    self.prune_retired()

  def prune_retired(self):
    """A label this site no longer evaluates (us-east5's base, dropped 2026-12-05) leaves the state once no placement or
    orphan holds it, so all_done() is not blocked by it. Runs at startup and every tick; only the in-memory state changes
    here, and the controller saves it with the rest."""
    busy = {p.get('eval') for p in self.live()} | {o.get('eval') for o in self.state.get('orphans', [])}
    for label in [k for k in self.state['evals'] if k not in LABELS]:
      if label in busy:
        if not self.state['evals'][label].get('retired_logged'):
          sweep.log(f'label {label} is not evaluated at site {SITE_NAME} but an attempt still holds it; dropped once it clears')
          self.state['evals'][label]['retired_logged'] = True
      else:
        sweep.log(f'dropping label {label} from the state: not evaluated at site {SITE_NAME}')
        del self.state['evals'][label]

  def src(self):
    return f'{sweep.Supervisor.src(self)}-science-eval'

  def engine_script(self):
    if hf_engine():
      return f'{self.src()}/{base.REL_EVAL}/{SCIENCE_ENGINE_PATH.name}'
    return super().engine_script()

  def eval_checkpoint(self, label):
    got = checkpoint(label)
    recorded = (self.state['evals'].get(label) or {}).get('checkpoint')
    if got and recorded and recorded != got[0]:
      return None   # chunks of another checkpoint may be in the output prefix: a person decides
    return got

  def eval_out(self, label):
    return f'{OUT_ROOT}/eval/{sweep.EVAL_SHA[:12]}/{label}'

  def probe_slot(self, rid, acc, central, allowed):
    if acc != ACC:
      return f'unsupported accelerator {acc}'
    named = SITE['named']
    if named and rid != named['resource']:
      return 'not the slice the user named'
    if named:   # the slot's identity first (zone, accelerator, a TPU name), before any SSH probe
      try:
        ident = sweep.jobman('identity', resource_id=rid)
      except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
        return f'identity unreadable: {str(exc)[-200:]}'
      if not ident or not ident.get('tpu_name') or ident.get('zone') != named['zone'] or ident.get('accelerator') != ACC:
        return f'slot {rid} identity is {ident}, not a {named["zone"]} {ACC} TPU'
    # allowed: this experiment, plus (named slot only) the experiment the slot is assigned to
    owners = {EXP} | (set(allowed) if named else set())
    result = sweep.Supervisor.probe_slot(self, rid, acc, central, owners)
    if not isinstance(result, str):
      ident, node_id = result
      if ident['zone'] not in SITE['zones']:
        return f'outside {SITE["zones"]} ({ident["zone"]})'
      if named and ident['zone'] != named['zone']:
        return f'slot {rid} is now in {ident["zone"]}, not {named["zone"]}'
      if any(o['node_id'] == node_id for o in self.state.get('orphans', [])):
        return 'previous units not confirmed stopped'
    return result

  def named_row(self, rid=None):
    """The board row of slot rid (default: the named Europe slot), read fresh: the cache can be 100 s old."""
    rid = rid or SITE['named']['resource']
    self.board_cache = (0, [])
    return next((r for r in self.board() if r.get('resource_id') == rid), None)

  @staticmethod
  def confirmed_hold(row):
    reservation = (row or {}).get('reservation') or {}
    return reservation.get('kind') == 'CAPACITY_HOLD' and reservation.get('confirmed') is True

  def named_busy_reason(self, row, own_claim=None, tpu_name=None, hold_job=None, rid=None):
    """Why the named slot is in use by someone else now, or None. External claims are in active_claims (own_claim: this
    placement's run id, not counted); a native Jobman job or task shows on the board row. Jobman's claim transaction fences
    only external claims, so a native dispatch is checked here, again right before the claim, and again before the engines
    start (start_eval); a confirmed CAPACITY_HOLD's job does not count, as in jobman.board._verified_idle. tpu_name: the TPU
    this placement holds (pre-launch check), which the slot must still hold. hold_job: the confirmed capacity hold's job id
    seen when this placement claimed the slot; after the claim Jobman shows the reservation as EXTERNAL_RUN but keeps that
    job id on the row, so exactly that job is still the hold, not new native work."""
    named = SITE['named'] or {}
    if not row or not row.get('tpu_name') or row.get('accelerator') not in (None, ACC):
      return f'slot not on the board with a {ACC} TPU: {(row or {}).get("tpu_name")} {(row or {}).get("accelerator")}'
    if tpu_name and row['tpu_name'] != tpu_name:
      return f'slot now holds {row["tpu_name"]}, not the claimed {tpu_name}'
    hold = self.confirmed_hold(row) or (hold_job is not None and row.get('job_id') == hold_job)
    if (row.get('job_id') or row.get('task_name') or row.get('job_status')) and not hold:
      return f'native Jobman job on it: job {row.get("job_id")} task {row.get("task_name")} status {row.get("job_status")}'
    claims = [c for c in sweep.jobman('active_claims')
              if c.get('resource_id') == (rid or named['resource']) and (own_claim is None or c.get('run_id') != own_claim)]
    if claims:
      return f'claimed by {claims[0].get("experiment_id")}'
    return None

  def capacity(self, dry=False):
    """us-east5: the supervisor's capacity step (unowned or own slots only). Europe: only the named slice, claimed when no
    other experiment holds an active claim on it; it may be assigned to another ACTIVE experiment (the user named it)."""
    named = SITE['named']
    if not named:
      return super().capacity(dry=dry)
    if not self.wants_slot():
      self.pool_note = f'holding {len(self.live())} slot(s); not asking for more'
      return
    named_row, busy_reason = self.named_row, self.named_busy_reason
    row = named_row()
    why = busy_reason(row)
    if why:
      self.pool_note = f'named slice {why}; waiting'
      return
    reservation = row.get('reservation') or {}
    owner = reservation.get('experiment_id') or row.get('assigned_experiment_id')
    allowed = [owner] if owner and owner != EXP else []
    probe = self.probe_slot(named['resource'], ACC, sweep.jobman('central_reservations'), allowed)
    if isinstance(probe, str):
      self.verdicts[named['resource']] = f'named slice: {probe}'
      self.pool_note = f'named slice not launchable: {probe}'
      return
    if dry:
      self.pool_note = f'would claim the named slot {named["resource"]} ({probe[0]["tpu_name"]}, assigned to {owner})'
      return
    # again right before the claim: the probe took a while, and the slot must still hold the TPU that was probed
    why = busy_reason(named_row(), tpu_name=probe[0]['tpu_name'])
    if why:
      self.pool_note = f'named slice {why}; waiting'
      return
    fresh = named_row()
    hold_job = fresh.get('job_id') if fresh and self.confirmed_hold(fresh) and fresh.get('job_id') else None
    # The capacity hold's job (if any) stays on the row after the claim; the pre-launch check exempts exactly that job. It
    # goes into the placement through save(), so the parent claim's own first save already carries it (a restart right
    # after the claim must not read the hold as native work).
    self.pending_hold = (named['resource'], probe[0]['tpu_name'], hold_job)
    try:
      self.claim(named['resource'], *probe, ACC, allowed)
    except RuntimeError as exc:
      if not str(exc).startswith('jobman claim failed'):
        raise
      self.verdicts[named['resource']] = f'named slice claim refused: {exc}'
    finally:
      self.pending_hold = None

  def save(self):
    pending = getattr(self, 'pending_hold', None)
    if pending:
      for p in self.live():
        if p.get('resource_id') == pending[0] and p.get('tpu_name') == pending[1] and 'hold_job_id' not in p:
          p['hold_job_id'] = pending[2]
    super().save()

  def unrecorded_claims(self):
    """Active Jobman claims of this experiment that no live placement holds (screen_eval's rule): while one exists, or
    Jobman cannot be asked (None), no slice is requested."""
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
    named = SITE['named']
    if acc != ACC or ident['zone'] not in SITE['zones'] or self.live():
      raise ValueError(f'Cannot claim {acc} in {ident["zone"]}: one {SITE["region"]} {ACC} at a time')
    if named and (rid != named['resource'] or ident['zone'] != named['zone']):
      raise ValueError(f'Cannot claim {rid} ({ident["tpu_name"]} in {ident["zone"]}): only the named slot {named["resource"]}')
    stranded = self.unrecorded_claims()
    if stranded != []:
      self.stranded = stranded
      raise RuntimeError(f'jobman claim failed: not claiming while this experiment has unrecorded claims ({stranded})')
    if SITE_NAME == 'central1':
      row = self.named_row(rid)
      if (not row or row.get('tpu_name') != ident['tpu_name']
          or ((row.get('job_id') or row.get('task_name') or row.get('job_status')) and not self.confirmed_hold(row))):
        raise RuntimeError(f'jobman claim failed: slot {rid} shows a native Jobman job or another TPU on the board '
                           f'({(row or {}).get("tpu_name")}, job {(row or {}).get("job_id")})')
      # the confirmed hold's job stays on the row after the claim; save() puts it into the placement (as for Europe)
      hold_job = row.get('job_id') if self.confirmed_hold(row) and row.get('job_id') else None
      self.pending_hold = (rid, ident['tpu_name'], hold_job)
      try:
        return sweep.Supervisor.claim(self, rid, ident, node_id, acc, [])
      finally:
        self.pending_hold = None
    return sweep.Supervisor.claim(self, rid, ident, node_id, acc, list(pool_exps) if named else [])

  def start_eval(self, p, label):
    """eval_60k.start_eval stages before it records the attempt, so a staging error would otherwise escape the tick and be
    retried forever without counting: count it against the label (FAILED after sweep.MAX_EVAL_FAILURES)."""
    if (SITE['named'] or SITE_NAME == 'central1') and not p.get('attempt'):
      # nothing else may have started on the slot since the claim (a native job is not fenced by the claim); us-east5 keeps
      # its earlier behaviour
      try:
        why = self.named_busy_reason(self.named_row(p['resource_id']), own_claim=(p.get('claim') or {}).get('run_id'),
                                     tpu_name=p['tpu_name'], hold_job=p.get('hold_job_id'), rid=p['resource_id'])
        if not why:
          idle = sweep.devices_idle(dict(tpu_name=p['tpu_name'], zone=p['zone'], hosts=p['hosts']))
          why = None if idle == ['IDLE'] * p['hosts'] else f'chips not idle before launch: {idle}'
      except Exception as exc:  # pylint: disable=broad-except
        why = f'pre-launch check failed: {str(exc)[-200:]}'
      if why:
        sweep.log(f'{p["session"]} slot not free before launch ({why}); releasing it')
        self.release(p, f'slot not free before launch: {why}', immediate=True)
        return
    self.staging_for_eval = True
    try:
      super().start_eval(p, label)
    except StageError as exc:
      try:
        gone = self.slice_ok(p) is False
      except Exception:  # pylint: disable=broad-except
        gone = False
      if gone:   # spot loss surfacing as a staging SSH/scp error: requeue without charging the label
        sweep.log(f'{p["session"]} eval {label} staging failed on a lost slice ({exc}); releasing it, not counted')
        self.release(p, 'slice gone or replaced')
        return
      entry = self.state['evals'][label]
      entry['failures'] = entry.get('failures', 0) + 1
      entry.setdefault('history', []).append(dict(at=time.time(), session=p['session'], why=f'staging: {exc}'[:600]))
      entry.update(status='FAILED' if entry['failures'] >= sweep.MAX_EVAL_FAILURES else 'PENDING', session=None)
      sweep.log(f'{p["session"]} eval {label} staging failed ({entry["failures"]}/{sweep.MAX_EVAL_FAILURES}): {exc}')
      self.save()
    finally:
      self.staging_for_eval = False

  def stage(self, p):
    if not self.staging_for_eval:
      return   # supervisor.drive's WAIT_PREPARE call: nothing to do, start_eval stages before every attempt
    try:
      self.stage_files(p)
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
      raise StageError(str(exc)[-500:]) from exc

  def stage_files(self, p):
    eval_dir = f'{self.src()}/{base.REL_EVAL}'
    if hf_engine():
      # the approved per-chip worker script (SHA-256 checked by base.script_bytes) and the science engine wrapper
      engine = SCIENCE_ENGINE_PATH.read_bytes()
      if sha256(engine) != SCIENCE_ENGINE_SHA:
        raise ValueError(f'{SCIENCE_ENGINE_PATH.name} changed since the controller started')
      command = 'set -e; ' + '; '.join((file_command(base.script_bytes(), self.worker_script()),
                                        file_command(engine, self.engine_script())))
      sweep.per_host(p, lambda host: sweep.ssh(p, command, host, timeout=120))
    else:
      super().stage(p)   # the approved per-chip worker script and engine wrapper (SHA-256 checked)
    bench, protocol = STAGED['benchmarks.jsonl'], STAGED['protocol.json']
    dest = f'{eval_dir}/benchmarks.jsonl'
    check = f'echo {shlex.quote(sha256(bench) + "  " + dest)} | sha256sum --check --status'
    staging = dest + '.staging'

    # one local copy, written before the per-host threads start (on a multi-host slice they upload it concurrently)
    local = RUN_DIR / '.benchmarks.upload'
    if not local.exists() or local.read_bytes() != bench:
      staged = local.with_suffix('.staging')
      staged.write_bytes(bench)
      staged.replace(local)

    def stage_host(host):
      present = sweep.ssh(p, check, host, timeout=60, check=False)
      if present.returncode:
        process = subprocess.run([
            'gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', str(local), f'{sweep.TPU_USER}@{p["tpu_name"]}:{staging}',
            f'--project={sweep.PROJECT}', f'--zone={p["zone"]}', f'--worker={host}', f'--ssh-key-file={sweep.SSH_KEY}',
            '--quiet'], timeout=600, capture_output=True, text=True)
        if process.returncode:
          raise RuntimeError(f'benchmarks scp failed: {process.stderr[-400:]}')
        verify = f'echo {shlex.quote(sha256(bench) + "  " + staging)} | sha256sum --check --status'
        sweep.ssh(p, f'set -e; {verify}; mv {shlex.quote(staging)} {shlex.quote(dest)}; {check}', host, timeout=60)
      sweep.ssh(p, 'set -e; ' + file_command(protocol, f'{eval_dir}/protocol.json'), host, timeout=120)

    sweep.per_host(p, stage_host)

  def finish_eval(self, p, label, timeout):
    """AGGREGATE on host 0 (one SUMMARY line back), checked against the protocol, checkpoint and selection; writes
    results/eval-<label>.json."""
    try:
      result = sweep.ssh(p, f'python3 -c {shlex.quote(AGGREGATE)} {shlex.quote(self.eval_out(label))} {CHUNKS}', 0,
                         timeout=timeout, check=False)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
      self.fail_eval(p, f'aggregate: {exc}')
      return
    line = sweep.last_line(result)
    if result.returncode or not line.startswith('SUMMARY '):
      self.fail_eval(p, f'aggregate: {line[:300] or (result.stderr or "")[-300:]}')
      return
    entry = self.state['evals'][label]
    try:
      summary = json.loads(line[len('SUMMARY '):])
      why = summary_error(summary, entry['checkpoint'], label)
    except (ValueError, AttributeError, TypeError, KeyError, OverflowError) as exc:
      why = f'unreadable SUMMARY ({type(exc).__name__}: {exc})'
    if why:
      self.fail_eval(p, f'aggregate: {why}')
      return
    rest = {k: v for k, v in summary.items() if k != 'protocol_sha256'}
    record = dict(label=label, schema=SCHEMA, protocol_sha256=sweep.EVAL_SHA, chunk_protocol_sha256=summary['protocol_sha256'],
                  checkpoint=entry['checkpoint'], out=self.eval_out(label), finished_at=time.time(), **rest,
                  per_problem_fields=['correct', 'format_valid', 'samples'],
                  placement=dict(site=SITE_NAME, accelerator=p.get('accelerator'), tpu_name=p.get('tpu_name'), zone=p.get('zone'),
                                 hosts=p.get('hosts'), engines=p.get('hosts', 0) * CHIPS, chunks=CHUNKS))
    sweep.atomic(RUN_DIR / 'results' / f'eval-{label}.json', record)
    self.clean_attempt(p, complete=True)
    entry.update(status='DONE', session=None, finished_at=time.time(),
                 summary={k: summary.get(k) for k in ('benchmarks', 'format_valid', 'truncated', 'mean_completion_tokens')})
    sweep.log(f'eval {label} DONE: ' + ', '.join(f'{b} acc {v["accuracy"]:.4f} ± {v["accuracy_se"]:.4f}, trunc {v["truncated"]:.3f}'
                                                for b, v in summary['benchmarks'].items()))
    p.update(eval=None, attempt=None)
    self.set_phase(p, 'READY')

  def tick(self):
    stranded = self.unrecorded_claims()
    if stranded and stranded != self.stranded:
      for c in stranded:
        sweep.log(f'unrecorded active claim {c.get("run_id")} on {c.get("resource_id")}: not asking for a slice until a '
                  'person releases it')
    self.stranded = stranded
    self.prune_retired()
    super().tick()


def register():
  import yaml  # pylint: disable=import-outside-toplevel
  from jobman.board import BoardRegistry, default_registry_path  # pylint: disable=import-outside-toplevel
  from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
  from jobman.database import Database  # pylint: disable=import-outside-toplevel

  db = Database()
  title = {'east5': 'Gemma 4 E4B science SFT eval (GPQA Diamond avg@8 + MMLU-Pro sci 1K): epochs 2/4/6',
           'euw4': 'Gemma 4 E4B base science eval (GPQA Diamond avg@8 + MMLU-Pro sci 1K) from the HF snapshot, europe-west4 '
                   'named v6e-8',
           'central1': 'Gemma 4 E4B us-central1 science SFT eval (GPQA Diamond avg@8 + MMLU-Pro sci 1K): epochs 2/4/6, '
                       'us-central1-b v6e-32'}[SITE_NAME]
  entry = dict(id=EXP, title=title, task_kind='inference',
               portable_task=str(Path(__file__).resolve()), compatible_accelerators=[ACC], allowed_regions=[SITE['region']],
               artifact_buckets={SITE['region']: [SITE['bucket']]}, assigned_resource_ids=[],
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
      staging = registry.with_suffix('.yaml.science-eval-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  before = db.experiment_states().get(EXP)
  db.register_experiment_shards(EXP, ['eval'])
  if before is None:
    db.set_experiment_lifecycle(EXP, 'ACTIVE', note=f'science eval protocol {sweep.EVAL_SHA[:12]}; status: {sweep.STATUS_PATH}')
  row = db.experiment_states().get(EXP)
  print(f'Jobman: {EXP} registered; lifecycle {row["lifecycle"] if row is not None else None}')


def main():
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('action', choices=('build', 'register', 'labels', 'candidates', 'run'))
  parser.add_argument('--site', choices=sorted(SITES), default='east5',
                      help='east5: epochs 2/4/6 (default); euw4: base from the HF snapshot on the named europe-west4 v6e-8')
  args = parser.parse_args()
  select_site(args.site)
  if args.action == 'build':
    protocol, bench, selection = build_files()
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    for path, data in ((PROTOCOL_PATH, protocol), (BENCHMARKS_PATH, bench), (SELECTION_PATH, selection)):
      path.write_bytes(data)
    print(f'wrote {PROTOCOL_PATH} sha256 {sha256(protocol)}\nwrote {BENCHMARKS_PATH} sha256 {sha256(bench)}\n'
          f'wrote {SELECTION_PATH}')
    return
  try:
    configure()
    base.script_bytes()
  except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.CalledProcessError) as exc:
    parser.error(f'{type(exc).__name__}: {exc}')
  if args.action == 'register':
    register()
    return
  if args.action == 'run':
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    lock = (RUN_DIR / 'run.lock').open('a')   # held until the process exits: one controller at a time
    try:
      fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      print(f'another eval_science.py run holds {RUN_DIR / "run.lock"}', file=sys.stderr)
      raise SystemExit(75) from None
  controller = Supervisor()
  if args.action == 'labels':
    print(json.dumps(dict(protocol_sha256=sweep.EVAL_SHA, src=controller.src(), queue=controller.eval_todo(),
                          labels={label: dict(checkpoint=(controller.eval_checkpoint(label) or [None])[0],
                                              status=(controller.state['evals'].get(label) or {}).get('status'),
                                              out=controller.eval_out(label)) for label in LABELS}), indent=1))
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
