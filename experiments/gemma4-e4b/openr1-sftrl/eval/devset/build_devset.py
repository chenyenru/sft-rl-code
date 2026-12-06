"""Build the hard-math dev set (protocol e4b-hardmath-dev-v1) for choosing recipes; design: eval/DEV-SET-DESIGN.md.

User 2026-11-29: "Yes, design it", then "OK to do the HF downloads, build it". AIME 2026 sits at the floor for every SFT
checkpoint and the math screen selects on MATH-500 test problems, so recipe choices need a frozen, decontaminated set at
MATH Level 5 difficulty, where SFT checkpoints score 6-26% (runs/.../analysis/per_problem_counts.py).

Panels (benchmark keys reuse the pinned names so the pinned host code, which knows only the id prefixes aime26/math500/
gsm8kp, runs unchanged; the dev runner relabels them):
  math500 = MATH-L5-dev   400 MATH test Level 5 problems not in MATH-500 (EleutherAI/hendrycks_math), answer = the last
                          \\boxed{} of the reference solution; stratified by subject; ids math500-dva-<12 hex>; n = 4
  aime26  = AIME-hist-dev 200 historical AIME problems 1983-2025 (di-zhang-fdu/AIME_1983_2024 + MathArena/aime_2025),
                          integer answers; stratified by problem number; ids aime26-dvb-<12 hex>; n = 4
Decontamination (eval/devset/overlap.py rule, plus any match with 4-gram coverage >= SOFT_COV4, or with the same answer
and coverage >= ANSWER_COV4) of every candidate against
  the 26K SFT set, the 60K SFT set, the four test benchmarks (eval/benchmarks.jsonl: AIME 2026, MATH-500,
  GSM8K-Platinum, OMEGA-500), and the whole OpenR1-Math default split (93,733 problems, which holds the 26K RL split and
  the 500 held-out problems). A candidate is dropped when it matches a training, RL, held-out or test problem. A match
  only with an unused OpenR1 default problem keeps the candidate and writes that OpenR1 problem id to
  openr1-exclusions.txt, which future data builds must pass to build_balanced_sft.py --exclude-problems. Candidates that
  match each other are reduced to one (panel A kept over panel B, else the smaller id).
Selection: seeded largest-remainder quotas; within a stratum, smallest sha256("e4b-hardmath-dev-v1:<panel>:<id>").
Writes eval/devset/: benchmarks.jsonl (pinned row schema), protocol.json (the pinned protocol @ c2eeacf with only the
benchmarks, dataset, chunks and decided fields changed), selection.json, decontam.json, openr1-exclusions.txt.

Usage: python3 eval/devset/build_devset.py [--check] [--control]
  --check    rebuild in memory and compare with the written files (exit 1 on any difference)
  --control  also plant a reformatted copy of every candidate among the references; every one must be flagged
"""
import argparse
import csv
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
REPO = EVAL.parents[3]
sys.path.insert(0, str(HERE))
from overlap import Matcher, flagged, norm_answer  # noqa: E402

SCHEMA = 'e4b-hardmath-dev-v1'
PIN = 'c2eeacf'
PINNED_PROTOCOL_SHA = '062355133fcc9d3ac63f250a48308183733bc04fbb66601e060808e27bd47805'
TARGET = {'A': 400, 'B': 155}   # B: 161 AIME problems survive
N = 4
CHUNKS = 16
SOFT_COV4 = 0.25   # dev-only: an unflagged match this close to a training/RL/held-out/test problem also blocks a candidate,
                   # links two candidates as duplicates, and puts an unused OpenR1 problem in the exclusions (2026-11-29
                   # reviews found same-problem rewordings with different answer forms at 0.25-0.36: sqrt(74) vs 74,
                   # 3/2 vs 1.5, 87.5 degrees vs 175/2, an AIME 1997 variant)
ANSWER_COV4 = 0.10  # dev-only: a match with the same answer and this much shared wording also counts (a Codex scan found
                    # same-answer rewordings at 0.08-0.19: \log vs \ln, \root 4\of5 vs \sqrt[4]{5}, ounces vs deciliters)
MANUAL_DROP = {   # problems whose gold answer is unreliable in the source (Codex review 2026-11-29)
    'math500-dva-32f470938fa4': 'the Asymptote line passes through (-10,-2.71) and (10,8.71), giving 574.57 at x=1001; gold 575',
    'math500-dva-9df604a42597': '"only when" leaves the quadratic underdetermined ((x+3)(x-4) gives b+c=-13); gold -7',
    # Codex round 3: semantic duplicates that word overlap cannot see, and golds that do not hold as written
    'math500-dva-7522cfcb05c4': 'same quartic as RL 314c1f7355f127cd (roots renamed)',
    'math500-dva-97a758433381': 'same cube colouring count as RL 1e05e6804703539c',
    'math500-dva-b4758b0db31f': 'same digit-count problem as 60K 2a69424c97b3c3ca (digits relabeled)',
    'math500-dva-d8f822c6e9e7': 'same square colouring count as 60K 1f77855e8e0af87c',
    'aime26-dvb-21d0cb595e3a': 'same sequence problem as RL 3573760ee007e2e0',
    'aime26-dvb-d4e106033c2f': 'same 27-card problem as 26K/60K c3442fad3bde2c80 (relabeled)',
    'aime26-dvb-f50827f800d1': 'same arrangement problem as RL b731779e5e9d3269',
    'math500-dva-3f380cbcb451': 'same concentric-circles setup as 26K/60K f12c20dae0dd96f5',
    'math500-dva-56eefa21b557': 'same triangle configuration as 26K/60K 9a106e4f511deb5a',
    'math500-dva-1a1117076de3': 'signed integers allowed: minimum is -1480, gold 8',
    'math500-dva-c0ec0645c6f3': 'integer domain permits sums 5 and 1, gold 5',
    'math500-dva-2abf845e6aa2': 'vertical line through the focus is degenerate; gold covers nondegenerate cases only'}
FIGURE = re.compile(r'\.(png|jpe?g|gif|svg)\b|!\[|<img|\[img\]|\b(shown|figure|diagram|pictured)\b', re.I)   # needs a picture
MATH = ('EleutherAI/hendrycks_math', '21a5633873b6a120296cce3e2df9d5550074f4a3', {
    'algebra': '0e04a850dac9cfc758eac0c80afd2d0cc65e29ea72f916c8ac1045b12af937f5',
    'counting_and_probability': 'c324818949c75a6227c0328a8499d58023cbbf6757cfc1736f5ab24cc8d87966',
    'geometry': '98720f3a8134ad9784fd8951195245264495df03ffc5c9485a9a54ff5ae2431a',
    'intermediate_algebra': 'e859f72486c951c2017da880541ca729940eaa986b0364eb23e238983df9bfeb',
    'number_theory': 'ba156c9c9fa2040836ba12135fd964e6e67d6bccd8c469ec4a3ad941f8f6fbe9',
    'prealgebra': '301e5d8ade5c7b5038032532e498bdc9dca799e7f1061a63f2e7d980803240cc',
    'precalculus': 'da37474ba3761ae5727af3844a7ba963a735bd6a14c65e6137593669a4fe3b9c'})
MATH500 = ('HuggingFaceH4/MATH-500', '6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be', 'test.jsonl',
           '35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132')
AIME_HIST = ('di-zhang-fdu/AIME_1983_2024', '3e2cc86390666c5c756622afc0eeb9e6194496bc', 'AIME_Dataset_1983_2024.csv',
             '959358884aa93b30b8d85ecb80fd8b577014498c08f7569faf88f675cc3fb9f4')
AIME_2025 = ('MathArena/aime_2025', 'c94da77eb22bbd6439e62a323bec18493a421302', 'data/train-00000-of-00001.parquet',
             '9f9066ff48ad2e31f9bf1b1ac6d5e80693195f987985f2859f89dd25ffa51c2d')
OPENR1 = ('open-r1/OpenR1-Math-220k', 'e4e141ec9dea9f8326f4d347be56105859b2bd68')
LOCAL = {   # path relative to the repo (or ~), sha256 of the file; openr1 is checked by its content digest instead
    'sft26k': ('~/e4b-sft-data/train-index.jsonl.gz', 'b5f698b6fa831427dd51c33c399a2e12805e510b45650121945938b8a3aba1ee'),
    'sft60k': ('data/openr1-math-sft-gemma-16384-seed0/selection.parquet',
               'bc2fce75a81f5baaa0c971d3be5c4abe88852ca713438f300f701d3465c18c91'),
    'rl_ids': ('data/openr1-math-sft-60k-exclusions/rl-problems.txt',
               'b77259300cbd7aaeac79357a33077e4e507d9e226707a8a7aa8de654ae1b233a'),
    'heldout_ids': ('data/openr1-math-sft-60k-exclusions/heldout-problems.txt',
                    '9d917660d881ff2313785a959f57dc7157c8c71ab2842403f634e7f40842f8e4'),
    'tests': ('experiments/gemma4-e4b/openr1-sftrl/eval/benchmarks.jsonl',
              '03ca57eaa4527c8d6a7fa6f39ba6c0f95bffd28347dac2b0f29fc6274cffaf9a')}
OPENR1_FILE = 'data/openr1-default-problems/default-problems.parquet'
OPENR1_DIGEST = 'b86d8c98a519bfd8db0c031d351e34be78447212843d20031d788cf58f01d297'   # sha256 of "<problem_id>\t<answer>\n" lines
OPENR1_ROWS = 93733


def sha256(data):
  return hashlib.sha256(data).hexdigest()


def fetch(repo, revision, file, want):
  path = Path(hf_hub_download(repo, file, repo_type='dataset', revision=revision))
  got = sha256(path.read_bytes())
  if got != want:
    raise SystemExit(f'{repo}/{file}@{revision[:12]}: sha256 {got} != pinned {want}')
  return path


def local(name):
  rel, want = LOCAL[name]
  path = Path(rel).expanduser() if rel.startswith('~') else REPO / rel
  got = sha256(path.read_bytes())
  if got != want:
    raise SystemExit(f'{path}: sha256 {got} != pinned {want}')
  return path


def openr1_default(create=True):
  """problem, answer, problem_id of the OpenR1-Math default split, from the local column copy (made once from the
  pinned Hugging Face shards when it is missing), checked by its content digest."""
  path = REPO / OPENR1_FILE
  if not path.exists() and not create:
    raise SystemExit(f'{path} is missing; run without --check once to create it')
  if not path.exists():
    import pyarrow as pa
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    shards = sorted(fs.glob(f'datasets/{OPENR1[0]}@{OPENR1[1]}/all/default-*.parquet'))
    if len(shards) != 10:
      raise SystemExit(f'expected 10 OpenR1 default shards, found {len(shards)}')
    tables = []
    for shard in shards:
      with fs.open(shard, 'rb') as handle:
        tables.append(pq.read_table(handle, columns=['problem', 'answer', 'source', 'uuid', 'question_type']))
    table = pa.concat_tables(tables)
    ids = pa.array([sha256(p.encode())[:16] for p in table.column('problem').to_pylist()])
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.append_column('problem_id', ids), path)
  rows = pq.read_table(path, columns=['problem', 'answer', 'problem_id']).to_pylist()
  ids = [sha256(r['problem'].encode())[:16] for r in rows]   # recomputed from the text, not trusted from the file
  if len(ids) != OPENR1_ROWS or ids != [r['problem_id'] for r in rows] or \
      sha256(''.join(f"{i}\t{r['answer']}\n" for i, r in zip(ids, rows)).encode()) != OPENR1_DIGEST:
    raise SystemExit(f'{path}: content differs from the pinned OpenR1 default problems')
  return rows


def boxed_all(solution):
  """Contents of every \\boxed{...} / \\fbox{...} in a MATH solution, in order; braces matched, escaped \\{ \\} skipped;
  an unclosed box yields None."""
  out = []
  for m in re.finditer(r'\\(?:boxed|fbox)\s*\{', solution):
    k, depth, j, got = m.end(), 1, m.end(), None
    while j < len(solution):
      if solution[j] == '\\':
        j += 2
        continue
      depth += {'{': 1, '}': -1}.get(solution[j], 0)
      if depth == 0:
        got = solution[k:j].strip()
        break
      j += 1
    out.append(got)
  return out


def last_boxed(solution):
  """Content of the last box of a MATH solution; None when there is none or it is unclosed."""
  boxes = boxed_all(solution)
  return boxes[-1] if boxes else None


def ws(text):
  return ' '.join(text.split())


def quotas(sizes, total):
  """Largest-remainder allocation of `total` proportional to `sizes` (ties: larger stratum, then key)."""
  pool = sum(sizes.values())
  if pool < total:
    raise SystemExit(f'only {pool} candidates survive for {total} slots')
  raw = {k: total * v / pool for k, v in sizes.items()}
  q = {k: int(x) for k, x in raw.items()}
  for k in sorted(raw, key=lambda k: (-(raw[k] - q[k]), -sizes[k], k))[:total - sum(q.values())]:
    q[k] += 1
  return q


def load_candidates():
  repo, rev, files = MATH
  math_rows = []
  for subject, digest in files.items():
    for i, r in enumerate(pq.read_table(fetch(repo, rev, f'{subject}/test-00000-of-00001.parquet', digest)).to_pylist()):
      math_rows.append(dict(r, origin=f'{subject}/{i}'))
  m500 = [json.loads(l) for l in fetch(*MATH500[:2], *MATH500[2:]).read_text().splitlines() if l.strip()]
  m500_text = {ws(r['problem']) for r in m500}
  # answer extraction check: on the MATH-500 problems, the last box must agree with MATH-500's own answer field
  by_text = {ws(r['problem']): r for r in math_rows}
  pairs = [(norm_answer(last_boxed(by_text[ws(r['problem'])]['solution']) or ''), norm_answer(r['answer']))
           for r in m500 if ws(r['problem']) in by_text]
  agree = sum(a == b for a, b in pairs)
  stats = dict(math_test=len(math_rows), math500_found_in_math_test=len(pairs), answer_agreement_on_math500=agree)
  if len(pairs) < 490 or agree / len(pairs) < 0.9:
    raise SystemExit(f'answer extraction check failed: {stats}')
  cands, dropped = [], Counter()
  for r in math_rows:
    if r['level'] != 'Level 5':
      continue
    if ws(r['problem']) in m500_text:
      dropped['in MATH-500'] += 1
      continue
    ans = last_boxed(r['solution'])
    if not ans or re.search(r'\\(text|mbox|textbf)\b', ans):
      dropped['no box or a text answer'] += 1
      continue
    if len({norm_answer(x) for x in boxed_all(r['solution'])}) > 1:   # e.g. -3 derived, then a note boxing 3
      dropped['several different boxed answers'] += 1
      continue
    if FIGURE.search(r['problem']) and '[asy]' not in r['problem']:
      dropped['refers to a figure that is not in the text'] += 1
      continue
    cands.append(dict(panel='A', id='math500-dva-' + sha256(r['problem'].encode())[:12], problem=r['problem'], answer=ans,
                      stratum=r['type'], origin=r['origin'], source_name='MATH test Level 5'))
  stats.update(math_level5=sum(r['level'] == 'Level 5' for r in math_rows), panel_a_pool=len(cands),
               panel_a_dropped=dict(dropped))
  hist = list(csv.DictReader(fetch(*AIME_HIST[:2], *AIME_HIST[2:]).read_text(encoding='utf-8').splitlines()))
  y25 = pq.read_table(fetch(*AIME_2025[:2], *AIME_2025[2:])).to_pylist()
  aime = [(f"{r['Year']}-{r['Part'] or 'I'}-{r['Problem Number']}", r['Question'], r['Answer'], int(r['Problem Number']))
          for r in hist]
  aime += [(f"2025-{'I' if r['problem_idx'] <= 15 else 'II'}-{(r['problem_idx'] - 1) % 15 + 1}", r['problem'],
            r['answer'], (r['problem_idx'] - 1) % 15 + 1) for r in y25]
  bad, figure = 0, 0
  for origin, problem, answer, number in aime:
    try:
      value = int(str(answer).strip())
    except ValueError:
      value = -1
    if not 0 <= value <= 999 or not str(problem).strip():
      bad += 1
      continue
    if FIGURE.search(problem) and '[asy]' not in problem:
      figure += 1
      continue
    cands.append(dict(panel='B', id='aime26-dvb-' + sha256(problem.encode())[:12], problem=problem, answer=str(value),
                      stratum=f'problem {number:02d}', origin=origin, source_name='AIME 1983-2025'))
  stats.update(aime=len(aime), panel_b_pool=sum(c['panel'] == 'B' for c in cands), panel_b_bad_answer=bad,
               panel_b_figure_not_in_text=figure)
  seen, unique = set(), []
  for c in cands:   # identical texts (e.g. one AIME problem in both sources) collapse to their first copy
    if c['id'] not in seen:
      seen.add(c['id'])
      unique.append(c)
  stats['identical_text_duplicates'] = len(cands) - len(unique)
  return unique, stats


def load_references(create=True):
  refs = []   # (group, role, ref_id, problem, answer)
  for line in gzip.open(local('sft26k'), 'rt'):
    r = json.loads(line)
    refs.append(('sft26k', 'train', r['problem_id'], r['problem'], r['answer']))
  for r in pq.read_table(local('sft60k'), columns=['problem', 'answer']).to_pylist():
    refs.append(('sft60k', 'train', sha256(r['problem'].encode())[:16], r['problem'], r['answer']))
  for line in local('tests').read_text().splitlines():
    if line.strip():
      r = json.loads(line)
      refs.append(('tests', r['source'], r['problem_id'], r['problem'], r['answer']))
  rl = set(local('rl_ids').read_text().split())
  held = set(local('heldout_ids').read_text().split())
  sft26k = {r[3] for r in refs if r[0] == 'sft26k'}
  roles = Counter()
  for r in openr1_default(create):
    role = 'rl' if r['problem_id'] in rl else 'heldout' if r['problem_id'] in held else \
        'sft26k' if r['problem'] in sft26k else 'unused'
    roles[role] += 1
    refs.append(('openr1-default', role, r['problem_id'], r['problem'], r['answer']))
  return refs, dict(openr1_default_roles=dict(roles), rl_ids=len(rl), heldout_ids=len(held))


def build(control=False, create=True):
  cands, stats = load_candidates()
  refs, ref_stats = load_references(create)
  stats.update(ref_stats, references=dict(Counter(r[0] for r in refs)))
  matcher = Matcher([c['problem'] for c in cands], [c['answer'] for c in cands])
  hits = defaultdict(list)   # candidate index -> flagged matches, plus unflagged ones with cov4 >= SOFT_COV4 (soft=True)
  near = {}                  # candidate index -> best remaining match with a training/RL/held-out/test problem, for review
  for group, role, ref_id, problem, answer in refs:
    for i, exact, cov8, cov4, am in matcher.scan(problem, answer):
      rec = dict(group=group, role=role, ref_id=ref_id, exact=exact, cov8=round(cov8, 4), cov4=round(cov4, 4),
                 answer_match=am, soft=not flagged(exact, cov8, cov4, am), ref_problem=problem[:300],
                 ref_answer=str(answer)[:80])
      if not rec['soft'] or cov4 >= SOFT_COV4 or (am and cov4 >= ANSWER_COV4):
        hits[i].append(rec)
      elif role != 'unused' and (i not in near or cov4 > near[i]['cov4']):
        near[i] = rec
  pool_pairs = defaultdict(set)   # candidates that match each other, either direction
  for j, c in enumerate(cands):
    for i, exact, cov8, cov4, am in matcher.scan(c['problem'], c['answer']):
      if i != j and (flagged(exact, cov8, cov4, am) or cov4 >= SOFT_COV4 or (am and cov4 >= ANSWER_COV4)):
        pool_pairs[i].add(j)
        pool_pairs[j].add(i)
  if control:   # every candidate's reformatted copy must be flagged against that candidate
    rnd = random.Random(0)
    missed = []
    for i, c in enumerate(cands):
      t = f'Example {rnd.randint(1, 30)} ' + re.sub(r'\s+', '  ', re.sub(r'\\(left|right)(?![a-z])', '', c['problem'].replace('$', ' $ ')))
      if not any(k == i and flagged(e, c8, c4, am) for k, e, c8, c4, am in matcher.scan(t, c['answer'])):
        missed.append(c['id'])
    stats['control'] = dict(planted=len(cands), missed=missed)
    if missed:
      raise SystemExit(f'control: {len(missed)} planted copies not flagged, e.g. {missed[:5]}')
  blocking = lambda h: h['group'] in ('sft26k', 'sft60k', 'tests') or h['role'] in ('rl', 'heldout', 'sft26k')
  survivors, reasons, exclusions, kept = [], Counter(), {}, set()
  order = sorted(range(len(cands)), key=lambda i: (cands[i]['panel'], cands[i]['id']))   # panel A first
  for i in order:
    if cands[i]['id'] in MANUAL_DROP:
      reasons[f"{cands[i]['panel']}: unreliable gold answer (manual)"] += 1
      continue
    block = [h for h in hits[i] if blocking(h)]
    if block:
      reasons[f"{cands[i]['panel']}: matches " + '/'.join(sorted({h['group'] if h['group'] != 'openr1-default' else
                                                                    'openr1-' + h['role'] for h in block}))] += 1
      continue
    if pool_pairs[i] & kept:
      reasons[f"{cands[i]['panel']}: duplicate of another candidate"] += 1
      continue
    kept.add(i)
    survivors.append(i)
    exclusions[cands[i]['id']] = sorted({h['ref_id'] for h in hits[i] if h['group'] == 'openr1-default'})
  stats.update(survivors=dict(Counter(cands[i]['panel'] for i in survivors)), dropped=dict(sorted(reasons.items())))
  chosen = []
  for panel in ('A', 'B'):
    by = defaultdict(list)
    for i in survivors:
      if cands[i]['panel'] == panel:
        by[cands[i]['stratum']].append(i)
    q = quotas({k: len(v) for k, v in by.items()}, TARGET[panel])
    for stratum in sorted(by):
      ranked = sorted(by[stratum], key=lambda i: sha256(f"{SCHEMA}:{panel}:{cands[i]['id']}".encode()))
      chosen += ranked[:q[stratum]]
    stats[f'panel_{panel}_quotas'] = dict(sorted(q.items()))
  chosen.sort(key=lambda i: (cands[i]['panel'], cands[i]['id']))
  rows = [dict(idx=k, problem_id=cands[i]['id'], source='math500' if cands[i]['panel'] == 'A' else 'aime26',
               problem=cands[i]['problem'], answer=cands[i]['answer'], n=N) for k, i in enumerate(chosen)]
  bench = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows).encode()
  ids = [r['problem_id'] for r in rows]
  ids_sha = sha256(''.join(f'{i}\n' for i in ids).encode())
  excl = sorted({x for i in chosen for x in exclusions[cands[i]['id']]})
  selection = dict(
      schema=SCHEMA, design='eval/DEV-SET-DESIGN.md', stats=stats,
      rule=(f'panel A {TARGET["A"]} / panel B {TARGET["B"]}: largest-remainder quotas over subjects (A) and AIME problem '
            f'numbers (B) of the surviving candidates; within a stratum the smallest sha256("{SCHEMA}:<panel>:<id>")'),
      problems=len(rows), problem_ids_sha256=ids_sha, benchmarks_sha256=sha256(bench),
      openr1_exclusions=len(excl),
      chosen=[dict(problem_id=cands[i]['id'], panel=cands[i]['panel'], stratum=cands[i]['stratum'],
                   origin=cands[i]['origin'], openr1_unused_matches=exclusions[cands[i]['id']]) for i in chosen])
  decontam = dict(
      schema=SCHEMA, rule=('eval/devset/overlap.py flagged(): exact, cov8 >= 0.5, cov4 >= 0.5, or cov4 >= 0.2 with equal '
                           f'answers; plus (soft) any other match with cov4 >= {SOFT_COV4} or with equal answers and '
                           f'cov4 >= {ANSWER_COV4}'),
      manual_drop=MANUAL_DROP,
      flagged={cands[i]['id']: hits[i] for i in range(len(cands)) if hits[i]},
      chosen_near_misses=sorted(({'problem_id': cands[i]['id'], 'problem': cands[i]['problem'][:300], 'answer': cands[i]['answer'],
                                  **near[i]} for i in chosen if i in near), key=lambda r: -r['cov4'])[:60])
  source = subprocess.run(['git', '-C', str(REPO), 'show', f'{PIN}:experiments/gemma4-e4b/openr1-sftrl/eval/protocol.json'],
                          capture_output=True, check=True).stdout
  if sha256(source) != PINNED_PROTOCOL_SHA:
    raise SystemExit('pinned protocol.json does not match its sha256')
  p = json.loads(source)
  p['schema'] = SCHEMA
  p['decided'] = dict(
      date='2026-11-29',
      request='user: "Yes, design it" (a hard-math dev set for choosing AIME-oriented recipes), then "OK to do the HF '
              'downloads, build it"',
      design='eval/DEV-SET-DESIGN.md',
      derived_from=f'e4b-openr1-math-benchmarks-v1 @ {PIN} (protocol.json sha256 {PINNED_PROTOCOL_SHA})',
      changes=f'benchmarks: the dev panels below in place of AIME 2026 / MATH-500 / GSM8K-Platinum (keys reused so the '
              f'pinned aggregate.py accepts the ids); n = {N} for both; chunks: {CHUNKS}. Prompt, sampling, stop rule, '
              'engine, runtime, conversion and grading unchanged (their texts are inherited verbatim, so the mentions of '
              'AIME 2026 avg@16 in scoring and of one engine per host in engine.placement do not apply here: every '
              f'problem has n = {N}, and placement is below)',
      selection=selection['rule'], selection_sha256=ids_sha,
      placement='us-east5-a v5p-16 or v5p-32, one engine per chip (4 per host; controller/eval_60k.py launcher)')
  p['benchmark_order'] = ['math500', 'aime26']
  p['benchmarks'] = {
      'math500': dict(name='MATH-L5-dev (panel A); not MATH-500', repo=MATH[0], revision=MATH[1],
                      files={f'{s}/test-00000-of-00001.parquet': d for s, d in MATH[2].items()},
                      problems=TARGET['A'], n=N, answer='the last \\boxed{} of the reference solution',
                      pool='MATH test Level 5 minus MATH-500, minus text answers, after decontamination'),
      'aime26': dict(name='AIME-hist-dev (panel B); not AIME 2026',
                     sources=[dict(repo=AIME_HIST[0], revision=AIME_HIST[1], file=AIME_HIST[2], file_sha256=AIME_HIST[3]),
                              dict(repo=AIME_2025[0], revision=AIME_2025[1], file=AIME_2025[2], file_sha256=AIME_2025[3])],
                     problems=TARGET['B'], n=N, answer='integer 0-999 as a string',
                     pool='AIME 1983-2025 after decontamination')}
  p['dataset'] = ('eval/devset/benchmarks.jsonl (written by eval/devset/build_devset.py; staged to hosts by the dev '
                  'runner, sha256 checked there)')
  p['benchmarks_sha256'] = sha256(bench)
  p['chunks'] = CHUNKS
  p['chunk_rule'] = (f'problem i (benchmarks.jsonl order) is in chunk i % {CHUNKS}; engine w = 4 * host + chip of a slice '
                     'with E engines (4 per host) takes chunks c with c % E == w; a chunk is done when <out>/chunk-NN.json '
                     'exists (create-once, uploaded after its .jsonl.gz)')
  enc = lambda o: (json.dumps(o, indent=1, ensure_ascii=False) + '\n').encode()
  return {'benchmarks.jsonl': bench, 'protocol.json': enc(p), 'selection.json': enc(selection),
          'decontam.json': enc(decontam), 'openr1-exclusions.txt': ''.join(f'{x}\n' for x in excl).encode()}


def main(argv):
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--check', action='store_true')
  ap.add_argument('--control', action='store_true')
  a = ap.parse_args(argv)
  files = build(control=a.control, create=not a.check)
  if a.check:
    def comparable(name, data):   # selection.json: the control result depends on --control, everything else must match
      if name != 'selection.json':
        return data
      sel = json.loads(data)
      sel['stats'].pop('control', None)
      return json.dumps(sel, sort_keys=True).encode()
    differ = [name for name, data in files.items()
              if not (HERE / name).exists() or comparable(name, (HERE / name).read_bytes()) != comparable(name, data)]
    print('identical' if not differ else f'differ: {differ}')
    return 1 if differ else 0
  for name, data in files.items():
    (HERE / name).write_bytes(data)
  sel = json.loads(files['selection.json'])
  print(json.dumps(sel['stats'], indent=1))
  print(f"wrote {len(files)} files; benchmarks sha256 {sel['benchmarks_sha256'][:12]}, protocol sha256 "
        f"{sha256(files['protocol.json'])[:12]}, {sel['openr1_exclusions']} OpenR1 exclusions")
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv[1:]))
