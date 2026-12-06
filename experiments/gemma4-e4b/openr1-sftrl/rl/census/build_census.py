"""Build the stage 0 rollout census problem sample (rl/RL-ARM-DESIGN.md "Stage 0: rollout census"); offline, deterministic.

User 2026-11-30: "Yes, plus IT census" (the census for the SFT start checkpoint and for gemma-4-E4B-it).

Pool: the RL half of OpenR1-Math default (data/openr1-math-sft-60k-exclusions/rl-problems.txt, 25,909 ids; id = first 16 hex
of sha256(problem text)), texts, answers and uuids from data/openr1-default-problems/default-problems.parquet (ids recomputed
from the text and checked; the file's content digest is the dev set builder's). Integer answers only (answer.strip()
fullmatch -?\\d+): 15,127.
Difficulty: DeepSeek-R1's median correct-trace length in characters from experiments/openr1-math-difficulty/cache/rows.parquet
(split == 'default'; a uuid that appears more than once there, or more than once among the default problems, cannot be joined
unambiguously and its problems are dropped). Quartile boundaries over the integer pool with a median (lower nearest-rank
quartiles of the sorted medians; stratum k holds medians in (b_{k-1}, b_k], Q1 from the minimum, Q4 to the maximum).
Filters (after the boundaries are fixed, before sampling; counts in selection.json stats):
  prompt length  the pinned engine (e4b-openr1-math-benchmarks-v1 @ c2eeacf: max_model_len 18,560) must hold the prompt plus
                 16,384 new tokens plus a 64-token margin: SFT prompt (data/prompts/shared_format.prompt_ids) and the IT user
                 turn (IT_INSTRUCTION + "\\n\\n" + problem, base tokenizer; the chat template's few tokens fit in the margin, and
                 controller/gap_check/generate_it.py checks the rendered prompt on the host again) <= 2,112 tokens each
  decontam       eval/devset/overlap.py flagged() plus the dev set's soft blocks (build_devset.py SOFT_COV4: any match with
                 4-gram coverage >= 0.25; ANSWER_COV4: equal answers and coverage >= 0.10) on the coverage of the pool
                 problem's grams by the reference (the design's direction: the pool problem is the query), plus flagged() alone
                 the other way (a reference copied inside a longer pool problem; soft blocks there flag common short
                 phrases of short MATH-500 problems in hundreds of unrelated pool problems), against every row of
                 eval/benchmarks.jsonl (AIME 2026, MATH-500, GSM8K-Platinum, and OMEGA-500 of the working tree) and of the
                 hard-math dev set eval/devset/benchmarks.jsonl
  whitespace     problems with leading or trailing whitespace (the IT chat template trims the user turn, and
                 controller/gap_check/generate_it.py requires it verbatim in the rendered prompt)
Sample: 128 problems per quartile (512), the smallest sha256("census:0:" + problem_id) within each stratum. Rows are written
in sha256 order across strata (so chunk i % C mixes strata), idx 0..511, n = 8, source "openr1-rl", problem_id = the 16-hex
OpenR1 id: the pinned row schema (idx, problem_id, source, problem, answer, n) that generate.py / generate_it.py / grade.py read.

Writes rl/census/benchmarks.jsonl, selection.json (stats, boundaries, per problem: stratum, R1 median, uuid, prompt tokens) and
decontam.json (every blocking match).

Usage (needs tokenizers >= 0.20 for the Gemma 4 tokenizer.json; the uv cache has it, no network):
  uv run --offline --no-project --with tokenizers==0.23.3 --with jinja2 --with pyarrow python rl/census/build_census.py [--check]
  --check   rebuild in memory and compare byte for byte with the written files (exit 1 on any difference)
"""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parents[1]                     # experiments/gemma4-e4b/openr1-sftrl
REPO = EXP_DIR.parents[2]
DEVSET = EXP_DIR / 'eval' / 'devset'
sys.path.insert(0, str(DEVSET))
from overlap import Matcher, flagged  # noqa: E402

SCHEMA = 'e4b-rl-census-v1'
SEED_KEY = 'census:0:'
PER_STRATUM, STRATA, N = 128, 4, 8
SOURCE = 'openr1-rl'
INTEGER = re.compile(r'-?\d+')
MAX_MODEL_LEN, MAX_TOKENS, MARGIN = 18560, 16384, 64   # the pinned engine's max_model_len; the census's new tokens
PROMPT_LIMIT = MAX_MODEL_LEN - MAX_TOKENS - MARGIN       # 2,112
IT_INSTRUCTION = 'Put your final answer within \\boxed{}.'   # controller/census.py IT_INSTRUCTION (checked there)
INPUTS = {   # path relative to the repo or ~, sha256 of the file
    'rl_ids': ('data/openr1-math-sft-60k-exclusions/rl-problems.txt',
               'b77259300cbd7aaeac79357a33077e4e507d9e226707a8a7aa8de654ae1b233a'),
    'difficulty': ('experiments/openr1-math-difficulty/cache/rows.parquet',
                   '29ca3568c9192c8317037d82a82a716929289d2b287f85b0b7da0277a263f2f7'),
    'tests': ('experiments/gemma4-e4b/openr1-sftrl/eval/benchmarks.jsonl',
              '03ca57eaa4527c8d6a7fa6f39ba6c0f95bffd28347dac2b0f29fc6274cffaf9a'),
    'devset': ('experiments/gemma4-e4b/openr1-sftrl/eval/devset/benchmarks.jsonl',
               '11d44121b1c2d44e48a00c003019e8b97a36aadc3f387ea734de3ab7ec4b79b5'),
    'tokenizer': ('~/.cache/huggingface/hub/models--google--gemma-4-E4B/snapshots/11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd/'
                  'tokenizer.json', '7b512484de7440c449024ae8686cb8dbab12f2cf59bb53aaa89760cd6d86320a'),
    'system_prompt': ('data/prompts/shared_system_prompt.txt', None),   # checked against the pinned commit below
    'chat_template': ('data/prompts/chat_template.jinja', None),
}
PIN = 'c2eeacf'
OPENR1_FILE = 'data/openr1-default-problems/default-problems.parquet'
OPENR1_DIGEST = 'b86d8c98a519bfd8db0c031d351e34be78447212843d20031d788cf58f01d297'   # build_devset.py's content digest
OPENR1_UUID_DIGEST = 'af94ab4e9627aa2e9743156a1f90e96241581b5e6cb91b60935055cd959dbb19'   # "<problem_id>\t<uuid>\n" lines
OPENR1_ROWS = 93733
POOL_RL, POOL_INTEGER = 25909, 15127


def sha256(data):
  return hashlib.sha256(data).hexdigest()


def devset_constants():
  """SOFT_COV4 and ANSWER_COV4 read from eval/devset/build_devset.py (one source; no import of its download code)."""
  tree = ast.parse((DEVSET / 'build_devset.py').read_text())
  got = {}
  for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
      if node.targets[0].id in ('SOFT_COV4', 'ANSWER_COV4'):
        got[node.targets[0].id] = ast.literal_eval(node.value)
  if set(got) != {'SOFT_COV4', 'ANSWER_COV4'}:
    raise SystemExit(f'build_devset.py soft-block constants not found: {got}')
  return got['SOFT_COV4'], got['ANSWER_COV4']


def path_of(name):
  rel, _ = INPUTS[name]
  return Path(rel).expanduser() if rel.startswith('~') else REPO / rel


def local(name):
  path = path_of(name)
  data = path.read_bytes()
  want = INPUTS[name][1]
  if want is None:
    import subprocess
    pinned = subprocess.run(['git', '-C', str(REPO), 'show', f'{PIN}:{INPUTS[name][0]}'], capture_output=True, check=True).stdout
    if pinned != data:
      raise SystemExit(f'{path} differs from its copy at {PIN} (the prompt the hosts render)')
  elif sha256(data) != want:
    raise SystemExit(f'{path}: sha256 {sha256(data)} != pinned {want}')
  return path


def openr1_default():
  path = REPO / OPENR1_FILE
  rows = pq.read_table(path, columns=['problem', 'answer', 'source', 'uuid', 'problem_id']).to_pylist()
  ids = [sha256(r['problem'].encode())[:16] for r in rows]
  if len(ids) != OPENR1_ROWS or ids != [r['problem_id'] for r in rows] or \
      sha256(''.join(f"{i}\t{r['answer']}\n" for i, r in zip(ids, rows)).encode()) != OPENR1_DIGEST or \
      sha256(''.join(f"{i}\t{r['uuid']}\n" for i, r in zip(ids, rows)).encode()) != OPENR1_UUID_DIGEST:
    raise SystemExit(f'{path}: content differs from the pinned OpenR1 default problems')
  return rows


def is_integer(answer):
  return answer is not None and INTEGER.fullmatch(str(answer).strip()) is not None


def median(values):
  v = sorted(values)
  n = len(v)
  return (v[(n - 1) // 2] + v[n // 2]) / 2


def r1_medians(difficulty_rows):
  """uuid -> median correct-trace length (chars) for split 'default' uuids that occur once and have a correct trace."""
  rows = [r for r in difficulty_rows if r['split'] == 'default']
  count = Counter(r['uuid'] for r in rows)
  return {r['uuid']: median(r['correct_chars']) for r in rows if count[r['uuid']] == 1 and r['correct_chars']}, \
      dict(default_rows=len(rows), duplicate_uuids=sum(v > 1 for v in count.values()))


def boundaries(values, strata=STRATA):
  """Lower nearest-rank quantiles k/strata (k = 1..strata-1) of the values: b_k = sorted[ceil(k n / strata) - 1]."""
  v = sorted(values)
  n = len(v)
  return [v[-(-k * n // strata) - 1] for k in range(1, strata)]


def stratum_of(value, bounds):
  """1-based quartile: the first k with value <= b_k, else the last."""
  for k, b in enumerate(bounds, 1):
    if value <= b:
      return k
  return len(bounds) + 1


def sample_key(problem_id):
  return sha256((SEED_KEY + problem_id).encode())


def contamination(pool, refs, soft_cov4, answer_cov4):
  """{pool index: [match records]} for pool problems blocked by a reference, both directions."""
  def blocks(exact, cov8, cov4, am):
    return flagged(exact, cov8, cov4, am) or cov4 >= soft_cov4 or (am and cov4 >= answer_cov4)

  hits = defaultdict(list)
  forward = Matcher([p['problem'] for p in pool], [p['answer'] for p in pool])   # coverage of the pool problem's grams
  for group, ref_id, problem, answer in refs:
    for i, exact, cov8, cov4, am in forward.scan(problem, answer):
      if blocks(exact, cov8, cov4, am):
        hits[i].append(dict(direction='pool-in-ref', group=group, ref_id=ref_id, exact=exact, cov8=round(cov8, 4),
                            cov4=round(cov4, 4), answer_match=am, hard=flagged(exact, cov8, cov4, am)))
  # The reverse direction (a short reference inside a long pool problem) with the hard rule only: its soft blocks flag
  # common short phrases ("what is the value of") of short MATH-500 problems in hundreds of unrelated pool problems.
  backward = Matcher([r[2] for r in refs], [r[3] for r in refs])   # coverage of the reference's grams
  for i, p in enumerate(pool):
    for j, exact, cov8, cov4, am in backward.scan(p['problem'], p['answer']):
      if flagged(exact, cov8, cov4, am):
        group, ref_id = refs[j][0], refs[j][1]
        hits[i].append(dict(direction='ref-in-pool', group=group, ref_id=ref_id, exact=exact, cov8=round(cov8, 4),
                            cov4=round(cov4, 4), answer_match=am, hard=flagged(exact, cov8, cov4, am)))
  for matches in hits.values():   # Matcher.scan's order follows set iteration (string hashing differs per process)
    matches.sort(key=lambda h: (h['direction'], h['group'], h['ref_id']))
  return hits


def references():
  refs = []
  for name in ('tests', 'devset'):
    for line in local(name).read_text(encoding='utf-8').splitlines():
      if line.strip():
        r = json.loads(line)
        refs.append((f'{name}:{r["source"]}', r['problem_id'], r['problem'], r['answer']))
  return refs


def prompt_lengths(problems):
  """(SFT prompt tokens, IT user-turn tokens) per problem, with the base tokenizer @ 11b8250e."""
  from tokenizers import Tokenizer
  local('system_prompt')
  local('chat_template')
  sys.path.insert(0, str(REPO / 'data' / 'prompts'))
  import shared_format as fmt
  tok = Tokenizer.from_file(str(local('tokenizer')))
  sft = [len(fmt.prompt_ids(p, tok)) for p in problems]
  it = [len(tok.encode(IT_INSTRUCTION + '\n\n' + p, add_special_tokens=False).ids) for p in problems]
  return sft, it


def build(lengths=prompt_lengths):
  soft_cov4, answer_cov4 = devset_constants()
  rl = set(local('rl_ids').read_text().split())
  rows = openr1_default()
  uuid_count = Counter(r['uuid'] for r in rows)
  pool = [r for r in rows if r['problem_id'] in rl]
  if len(rl) != POOL_RL or len(pool) != POOL_RL:
    raise SystemExit(f'RL ids {len(rl)}, matched {len(pool)}; expected {POOL_RL}')
  ints = [dict(r, answer=str(r['answer']).strip()) for r in pool if is_integer(r['answer'])]
  if len(ints) != POOL_INTEGER:
    raise SystemExit(f'{len(ints)} integer-answer RL problems, expected {POOL_INTEGER}')
  medians, dstats = r1_medians(pq.read_table(local('difficulty'),
                                             columns=['uuid', 'split', 'correct_chars']).to_pylist())
  stats = dict(rl_pool=len(pool), integer=len(ints), difficulty=dstats)
  joined, no_median = [], Counter()
  for r in ints:
    if uuid_count[r['uuid']] != 1:
      no_median['uuid shared by several default problems'] += 1
    elif r['uuid'] not in medians:
      no_median['no unique R1 row with a correct trace'] += 1
    else:
      joined.append(dict(r, r1_median_chars=medians[r['uuid']]))
  stats['dropped_no_r1_median'] = dict(no_median)
  stats['with_r1_median'] = len(joined)
  bounds = boundaries([r['r1_median_chars'] for r in joined])
  for r in joined:
    r['stratum'] = stratum_of(r['r1_median_chars'], bounds)
  stats['stratum_sizes_before_filters'] = {f'Q{k}': n for k, n in sorted(Counter(r['stratum'] for r in joined).items())}
  # prompt length
  sft_len, it_len = lengths([r['problem'] for r in joined])
  for r, s, i in zip(joined, sft_len, it_len):
    r['sft_prompt_tokens'], r['it_user_tokens'] = s, i
  too_long = [r for r in joined if r['sft_prompt_tokens'] > PROMPT_LIMIT or r['it_user_tokens'] > PROMPT_LIMIT]
  stats['dropped_prompt_too_long'] = len(too_long)
  stats['longest_prompt_tokens'] = dict(sft=max(sft_len), it_user=max(it_len))
  kept = [r for r in joined if r['sft_prompt_tokens'] <= PROMPT_LIMIT and r['it_user_tokens'] <= PROMPT_LIMIT]
  # The IT chat template trims the user turn, and generate_it.py requires the turn verbatim in the rendered prompt: a problem
  # with leading or trailing whitespace would stop every IT engine that gets it. Texts stay verbatim (problem_id = their hash).
  stats['dropped_edge_whitespace'] = sum(r['problem'] != r['problem'].strip() for r in kept)
  kept = [r for r in kept if r['problem'] == r['problem'].strip()]
  # decontamination
  refs = references()
  stats['references'] = dict(Counter(g for g, *_ in refs))
  hits = contamination(kept, refs, soft_cov4, answer_cov4)
  blocked = {i for i in hits}
  by_group = Counter()
  for i in blocked:
    for g in sorted({h['group'] for h in hits[i]}):
      by_group[g] += 1
  stats['decontam'] = dict(
      dropped=len(blocked), dropped_hard_rule=sum(any(h['hard'] for h in hits[i]) for i in blocked),
      dropped_soft_only=sum(not any(h['hard'] for h in hits[i]) for i in blocked),
      dropped_by_reference_group=dict(sorted(by_group.items())),
      dropped_by_stratum={f'Q{k}': n for k, n in sorted(Counter(kept[i]['stratum'] for i in blocked).items())})
  clean = [r for i, r in enumerate(kept) if i not in blocked]
  stats['eligible'] = len(clean)
  stats['eligible_by_stratum'] = {f'Q{k}': n for k, n in sorted(Counter(r['stratum'] for r in clean).items())}
  chosen = []
  for k in range(1, STRATA + 1):
    ranked = sorted((r for r in clean if r['stratum'] == k), key=lambda r: sample_key(r['problem_id']))
    if len(ranked) < PER_STRATUM:
      raise SystemExit(f'stratum Q{k}: {len(ranked)} eligible problems < {PER_STRATUM}')
    chosen += ranked[:PER_STRATUM]
  chosen.sort(key=lambda r: sample_key(r['problem_id']))
  bench_rows = [dict(idx=k, problem_id=r['problem_id'], source=SOURCE, problem=r['problem'], answer=r['answer'], n=N)
                for k, r in enumerate(chosen)]
  bench = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in bench_rows).encode()
  lo = min(r['r1_median_chars'] for r in joined)
  hi = max(r['r1_median_chars'] for r in joined)
  edges = [lo] + bounds + [hi]
  strata = {f'Q{k}': dict(r1_median_chars=[edges[k - 1], edges[k]], rule=('[min, b1]' if k == 1 else f'(b{k - 1}, b{k}]'
                                                                            if k < STRATA else f'(b{k - 1}, max]'))
            for k in range(1, STRATA + 1)}
  selection = dict(
      schema=SCHEMA, design='rl/RL-ARM-DESIGN.md "Stage 0: rollout census"',
      request='user 2026-11-30: "Yes, plus IT census"',
      rule=(f'{PER_STRATUM} per R1-median quartile; within a stratum the smallest sha256("{SEED_KEY}<problem_id>"); rows in '
            'that order across strata'),
      boundaries_r1_median_chars=bounds, strata=strata, prompt_limit_tokens=PROMPT_LIMIT,
      it_instruction=IT_INSTRUCTION, n=N, stats=stats, problems=len(bench_rows), benchmarks_sha256=sha256(bench),
      problem_ids_sha256=sha256(''.join(f'{r["problem_id"]}\n' for r in bench_rows).encode()),
      inputs={name: INPUTS[name][1] or f'= {PIN}' for name in INPUTS} | {'openr1_default_digest': OPENR1_DIGEST,
                                                                           'openr1_uuid_digest': OPENR1_UUID_DIGEST},
      chosen=[dict(idx=k, problem_id=r['problem_id'], stratum=r['stratum'], r1_median_chars=r['r1_median_chars'],
                   uuid=r['uuid'], openr1_source=r['source'], sft_prompt_tokens=r['sft_prompt_tokens'],
                   it_user_tokens=r['it_user_tokens']) for k, r in enumerate(chosen)])
  decontam = dict(
      schema=SCHEMA,
      rule=('eval/devset/overlap.py flagged() (exact, cov8 >= 0.5, cov4 >= 0.5, or cov4 >= 0.2 with equal answers) plus '
            f'soft blocks: cov4 >= {soft_cov4}, or equal answers and cov4 >= {answer_cov4}, on the pool problem\'s coverage '
            '(pool-in-ref); flagged() alone on the reference\'s coverage (ref-in-pool)'),
      dropped={kept[i]['problem_id']: hits[i] for i in sorted(blocked, key=lambda i: kept[i]['problem_id'])})
  enc = lambda o: (json.dumps(o, indent=1, ensure_ascii=False) + '\n').encode()
  return {'benchmarks.jsonl': bench, 'selection.json': enc(selection), 'decontam.json': enc(decontam)}


def main(argv):
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('--check', action='store_true')
  a = ap.parse_args(argv)
  files = build()
  if a.check:
    differ = [name for name, data in files.items() if not (HERE / name).exists() or (HERE / name).read_bytes() != data]
    print('identical' if not differ else f'differ: {differ}')
    return 1 if differ else 0
  for name, data in files.items():
    (HERE / name).write_bytes(data)
  sel = json.loads(files['selection.json'])
  print(json.dumps(sel['stats'], indent=1))
  print(f"boundaries {sel['boundaries_r1_median_chars']}; wrote {len(files)} files; benchmarks sha256 "
        f"{sel['benchmarks_sha256'][:12]}")
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv[1:]))
