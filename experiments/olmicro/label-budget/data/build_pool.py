#!/usr/bin/env python3
"""The OLMicro label-budget pool from the existing 60K OpenR1-Math SFT set (user 2026-12-03: "let it be the 60k we
were using cuz that's done already right"), on the controller from local files only (no network, no bucket).

Input: data/openr1-math-sft-gemma-16384-seed0/{sft/train.jsonl (sha256 6aaf5352...), selection.parquet} (same row
order; checked). Steps:
  1. drop rows longer than 17,408 OLMicro tokens (SFT max_target_length; MaxText would truncate the <|endoftext|>)
     and rows whose shared-format prompt exceeds 1,024 OLMicro tokens (train_rl's max_prefill drops them silently);
  2. drop rows matching a test benchmark (AIME 2026, MATH-500, GSM8K-Platinum, OMEGA-500), a hard-math dev panel or
     one of the 500 held-out problems, with the big-SFT build's conservative matcher (bigsft/build_set.py Index,
     conservative=True: overlap.flagged on coverage taken both ways plus the same-answer soft block; it caught all
     planted copies in that build); every flag is written to flags.jsonl;
  3. drop repeats: rows whose normalized problem text (build_set.tokens_ops, operators kept) and normalized answer equal an
     earlier row's (OpenR1 holds the same problem with LaTeX-only differences; 59 rows also share the uuid "NaN", so
     rows are keyed by problem_id = sha256(problem)[:16], as the E4B data builds do);
  4. order the pool for nested budgets: rows keyed by sha256(seed:problem_id) within each source, then interleaved
     by the largest deficit against share x prefix length, so every prefix keeps the pool's source mix to within about
     one row per source (exact quotas for all nested prefixes are impossible; manifest max_quota_error reports it);
     B = 2K, 5K, 10K, 20K are prefixes;
  5. write, per B: sft-b{B}-r1.jsonl (the messages rows, unchanged) and rl-b{B}.parquet (problem, answer, problem_id,
     uuid, source);
     plus pool.parquet (the whole ordered pool) and manifest.json (counts, drops by reason, sha256 of every file).
SFT share r < 1 is a later step: copy the first k = rB lines of sft-b{B}-r1.jsonl (k is an integer for every B and r
in the design; as a pool prefix it keeps the source mix to within about one row per source, see step 4), and RL draws
from all B rows (rl-b{B}.parquet as written) at every r. Only the disjoint ablation gives RL just the rows from index k on
(design doc, user 2026-12-13).

  uv run --no-project --with 'tokenizers>=0.22' --with jinja2 --with pyarrow python -I build_pool.py TOKENIZER_JSON OUT [--seed 0]
(the OLMicro tokenizer.json needs tokenizers >= 0.22)
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
E4B = REPO / 'experiments/gemma4-e4b/openr1-sftrl'
sys.path.insert(0, str(REPO / 'data/prompts'))
sys.path.insert(0, str(E4B / 'bigsft'))
sys.path.insert(0, str(E4B / 'eval/devset'))
import shared_format as fmt  # noqa: E402
import build_set  # noqa: E402  (Index, the conservative test/dev/held-out matcher)

SRC = REPO / 'data/openr1-math-sft-gemma-16384-seed0'
SRC_SHA = '6aaf53524caec734576e1584d66b927e686fe1d05ee618422354857b21842e25'
MAX_LEN, MAX_PROMPT = 17408, 1024
BUDGETS = (2000, 5000, 10000, 20000)


def sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 22), b''):
      h.update(chunk)
  return h.hexdigest()


def references():
  """[(label, problem, [answers])] for the tests, the dev panels and the held-out problems."""
  refs = []
  for path, kind in ((E4B / 'eval/benchmarks.jsonl', 'test'), (E4B / 'eval/devset/benchmarks.jsonl', 'dev')):
    for line in path.read_text().splitlines():
      r = json.loads(line)
      ans = r['answer'] if isinstance(r['answer'], list) else [r['answer']]
      refs.append((f"{kind}:{r['problem_id']}", r['problem'], [str(a) for a in ans]))
  held = set((REPO / 'data/openr1-math-sft-60k-exclusions/heldout-problems.txt').read_text().split())
  t = pq.read_table(REPO / 'data/openr1-default-problems/default-problems.parquet', columns=['problem', 'answer'])
  found = set()
  for p, a in zip(t.column('problem').to_pylist(), t.column('answer').to_pylist()):
    k = hashlib.sha256(p.encode()).hexdigest()[:16]
    if k in held and k not in found:
      found.add(k)
      refs.append((f'heldout:{k}', p, [str(a)]))
  if found != held:
    raise RuntimeError(f'{len(held - found)} held-out problems not found in default-problems.parquet')
  return refs


def nested_order(rows, seed):
  """Indices in an order whose every prefix keeps the source mix (largest deficit over sha256(seed:problem_id) queues)."""
  by = collections.defaultdict(list)
  for i, r in enumerate(rows):
    by[r['source']].append((hashlib.sha256(f"{seed}:{r['problem_id']}".encode()).hexdigest(), i))
  queues = {s: [i for _, i in sorted(v)] for s, v in sorted(by.items())}
  share = {s: len(q) / len(rows) for s, q in queues.items()}
  taken = collections.Counter()
  order = []
  for n in range(1, len(rows) + 1):
    s = max((s for s in queues if taken[s] < len(queues[s])), key=lambda s: (share[s] * n - taken[s], s))
    order.append(queues[s][taken[s]])
    taken[s] += 1
  return order


def max_quota_error(pool):
  share = collections.Counter(r['source'] for r in pool)
  taken, worst = collections.Counter(), 0.0
  for n, r in enumerate(pool, 1):
    taken[r['source']] += 1
    worst = max(worst, max(abs(taken[s] - share[s] / len(pool) * n) for s in share))
  return round(worst, 3)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('tokenizer')
  ap.add_argument('out')
  ap.add_argument('--seed', type=int, default=0)
  a = ap.parse_args()
  from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  jl = SRC / 'sft/train.jsonl'
  if sha256(jl) != SRC_SHA:
    raise RuntimeError('60K train.jsonl checksum differs')
  lines = jl.read_text().splitlines()
  sel = pq.read_table(SRC / 'selection.parquet', columns=['uuid', 'problem', 'answer', 'source']).to_pylist()
  if len(lines) != len(sel):
    raise RuntimeError(f'{len(lines)} jsonl rows vs {len(sel)} selection rows')
  tok = Tokenizer.from_file(a.tokenizer)
  if tok.token_to_id(fmt.OLMICRO.eos) != fmt.OLMICRO.eos_id:
    raise RuntimeError('not the OLMicro tokenizer')
  drops, rows = collections.Counter(), []
  for line, s in zip(lines, sel):
    m = json.loads(line)['messages']
    if m[1]['content'] != s['problem']:
      raise RuntimeError(f"row order differs from selection.parquet at {s['uuid']}")
    full = len(tok.encode(fmt.render(m[1]['content'], m[2]['content'], system=m[0]['content'], tokens=fmt.OLMICRO),
                          add_special_tokens=False).ids)
    prompt = len(fmt.prompt_ids(m[1]['content'], tok, system=m[0]['content'], tokens=fmt.OLMICRO))
    if full > MAX_LEN:
      drops['longer than 17,408 OLMicro tokens'] += 1
      continue
    if prompt > MAX_PROMPT:
      drops['prompt longer than 1,024 OLMicro tokens'] += 1
      continue
    rows.append(dict(s, line=line, tokens=full, prompt_tokens=prompt,
                     problem_id=hashlib.sha256(s['problem'].encode()).hexdigest()[:16]))
  index = build_set.Index(conservative=True)
  refs = references()
  for label, problem, answers in refs:
    index.add(label, problem, answers)
  kept, flags, seen = [], [], set()
  for r in rows:
    f, _ = index.match(r['problem'], [r['answer']])
    if f:
      drops['matches a test, dev or held-out problem'] += 1
      flags.append(dict(problem_id=r['problem_id'], uuid=r['uuid'], source=r['source'],
                        matches=[dict(ref=x[0], reason=x[1], cov4=round(x[2], 3), cov8=round(x[3], 3))
                                 for j, x in enumerate(f) if x[0] not in {y[0] for y in f[:j]}],   # one entry per reference
                        problem=r['problem'][:300]))
      continue
    key = (' '.join(build_set.tokens_ops(r['problem'])), build_set.norm_answer(r['answer']))   # operators kept
    if key in seen:
      drops['repeat of an earlier problem (normalized text and answer)'] += 1
      continue
    seen.add(key)
    kept.append(r)
  if len({r['problem_id'] for r in kept}) != len(kept):
    raise RuntimeError('problem_id collision after dedup')
  (out / 'flags.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in flags))
  pool = [kept[i] for i in nested_order(kept, a.seed)]
  files = {}
  pq.write_table(pa.table({k: [r[k] for r in pool] for k in ('problem_id', 'uuid', 'problem', 'answer', 'source', 'tokens',
                                                              'prompt_tokens')}),
                 out / 'pool.parquet')
  files['pool.parquet'] = sha256(out / 'pool.parquet')
  files['flags.jsonl'] = sha256(out / 'flags.jsonl')
  for b in BUDGETS:
    if b > len(pool):
      raise RuntimeError(f'budget {b} exceeds the pool ({len(pool)})')
    sub = pool[:b]
    (out / f'sft-b{b}-r1.jsonl').write_text(''.join(r['line'] + '\n' for r in sub))
    pq.write_table(pa.table({k: [r[k] for r in sub] for k in ('problem', 'answer', 'problem_id', 'uuid', 'source')}),
                   out / f'rl-b{b}.parquet')
    files[f'sft-b{b}-r1.jsonl'] = sha256(out / f'sft-b{b}-r1.jsonl')
    files[f'rl-b{b}.parquet'] = sha256(out / f'rl-b{b}.parquet')
  mix = lambda rs: dict(collections.Counter(r['source'] for r in rs).most_common())
  manifest = dict(source=str(jl.relative_to(REPO)), source_sha256=SRC_SHA, seed=a.seed, rows_in=len(lines),
                  dropped=dict(drops), max_quota_error=max_quota_error(pool),
                  flags_by_kind=dict(collections.Counter(k for f in flags for k in {m['ref'].split(':')[0] for m in f['matches']})),
                  pool=len(pool), budgets=list(BUDGETS), source_mix_pool=mix(pool),
                  source_mix=dict((str(b), mix(pool[:b])) for b in BUDGETS),
                  mean_tokens=dict((str(b), round(sum(r['tokens'] for r in pool[:b]) / b)) for b in BUDGETS),
                  references=dict(collections.Counter(l.split(':')[0] for l, _, _ in refs)), files=files)
  (out / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
  print('POOL ' + json.dumps(dict(pool=len(pool), dropped=dict(drops), flags=manifest['flags_by_kind'])))


if __name__ == '__main__':
  main()
