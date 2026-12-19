#!/usr/bin/env python3
"""Math data for the Qwen3.5-0.8B per-domain arms: olmicro-pool-v1 with its DeepSeek-R1 traces, in the common schema
(schema.py). Runs on the controller from local files only (the pool, the 60K OpenR1 SFT set it was built from, the
E4B benchmark file, the pinned Qwen3.5 tokenizer); its output (a few hundred MB) is uploaded to rebecca_east5 from a
us-east5 VM.

  uv run --no-project --with 'tokenizers>=0.22,<1' --with jinja2 --with pyarrow --with 'math-verify[antlr4_9_3]==0.9.0' \\
      python -I build_math.py --tokenizer TOKENIZER_JSON --out OUT

Steps:
  1. dev / train order exactly as stage 0 (common.split_groups('math', pool, splits.math_group, dev=500, train=None)):
     dev is the stage-0 dev (checked against runs/splits/math.json when it exists), train every other group in order.
  2. each train row's R1 output (the same row of data/openr1-math-sft-gemma-16384-seed0/sft/train.jsonl, matched by
     uuid and problem text) split into trace and final answer (schema.split_r1).
  3. filters, in this order, each counted: no closed \\boxed{} in the final answer; the final's boxed answer does not
     Math-Verify against the pool answer; prompt over 4,096 tokens; thinking target over 8,192 tokens (the response
     cap). Rows are taken in order until 4,000 pass; the drop rates are over the rows examined, and the cap's rate is
     also given over the whole train pool.
  4. tests: MATH-500 (n=4), GSM8K-Platinum (n=1), AIME 2026 (n=16) from the E4B eval/benchmarks.jsonl (same pins).
"""
import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import schema  # noqa: E402
import common  # noqa: E402  (stage0, via schema)
import prompts  # noqa: E402
import splits  # noqa: E402
import score  # noqa: E402

REPO = HERE.parents[3]
POOL = REPO / 'experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis/olmicro-pool-v1'
SRC = REPO / 'data/openr1-math-sft-gemma-16384-seed0'
BENCH = REPO / 'experiments/gemma4-e4b/openr1-sftrl/eval/benchmarks.jsonl'
STAGE0_SPLIT = HERE.parent / 'runs/splits/math.json'
N_SAMPLES = dict(math500=4, gsm8k_platinum=1, aime26=16)


def traces(pool_rows):
  """{problem_id: assistant text} for the pool's rows, from the source SFT file (row order = selection.parquet)."""
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  want = {(r['problem_id'], r['uuid']) for r in pool_rows}
  sel = pq.read_table(SRC / 'selection.parquet', columns=['uuid', 'problem']).to_pylist()
  out = {}
  with open(SRC / 'sft/train.jsonl', encoding='utf-8') as f:
    for i, line in enumerate(f):
      m = json.loads(line)['messages']
      s = sel[i]
      if m[1]['content'] != s['problem']:
        raise ValueError(f'row {i}: train.jsonl and selection.parquet differ')
      key = (common.sha256_bytes(s['problem'].encode())[:16], s['uuid'])
      if key in want and key[0] not in out:   # the pool kept the first row of a repeated problem
        out[key[0]] = m[2]['content']
  missing = {p for p, _ in want} - set(out)
  if missing:
    raise ValueError(f'{len(missing)} pool rows have no trace, e.g. {sorted(missing)[:3]}')
  return out


def verifies(final, gold):
  from math_verify import parse, verify  # pylint: disable=import-outside-toplevel
  pred = score.last_boxed(final)
  if pred is None:
    return None
  g, p = parse('\\boxed{' + gold + '}'), parse('\\boxed{' + pred + '}')
  return bool(g) and bool(p) and verify(g, p)


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--tokenizer', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--max-size', type=int, default=max(schema.SIZES))
  a = ap.parse_args(argv)
  tok = schema.Tok(a.tokenizer)
  pool_path = POOL / 'pool.parquet'
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  pool_rows = pq.read_table(pool_path, columns=['problem_id', 'uuid', 'problem', 'answer', 'source']).to_pylist()
  by_id = {r['problem_id']: r for r in pool_rows}
  items = splits.math_items(pool_path)
  split = common.split_groups('math', items, splits.math_group, schema.DEV, None, 200)
  if STAGE0_SPLIT.exists():
    s0 = json.loads(STAGE0_SPLIT.read_text())
    if s0['dev'] != split['dev'] or split['train'][:len(s0['train'])] != s0['train']:
      raise SystemExit('math: dev/train order differs from the stage-0 split')
  group = {it['id']: splits.math_group(it) for it in items}
  tr = traces(pool_rows)

  def mk(pid, split_name, order, half, trace, final, n_samples=0):
    r = by_id[pid]
    return schema.row(schema.stage0_item(prompts.math_content(r['problem'])), id=pid, domain='math', split=split_name,
                      order=order, group=group[pid], half=half, answer=r['answer'],
                      grade=dict(kind='math', answer=r['answer']), trace=trace, final=final, source=r['source'],
                      tok=tok, n_samples=n_samples, meta=dict(uuid=r['uuid']))

  # the response cap over the whole train pool (lengths only)
  all_train = split['train']
  think_len = {}
  bad_format = set()
  batch = []
  for pid in all_train:
    try:
      t, f = schema.split_r1(tr[pid])
    except ValueError:
      bad_format.add(pid)
      continue
    batch.append((pid, schema.targets(t, f)[0]))
  for k in range(0, len(batch), 2048):
    chunk = batch[k:k + 2048]
    for (pid, _), n in zip(chunk, tok.n_batch([s for _, s in chunk])):
      think_len[pid] = n
  over_cap_pool = sum(1 for n in think_len.values() if n > schema.RESPONSE_CAP)

  drops = collections.Counter()
  kept, examined = [], 0
  for pid in all_train:
    if len(kept) >= a.max_size:
      break
    examined += 1
    if pid in bad_format:
      drops['R1 output not "trace </think> <answer>final</answer>"'] += 1
      continue
    t, f = schema.split_r1(tr[pid])
    ok = verifies(f, by_id[pid]['answer'])
    if ok is None:
      drops['no closed \\boxed{} in the final answer'] += 1
      continue
    if not ok:
      drops['final boxed answer does not Math-Verify against the pool answer'] += 1
      continue
    r = mk(pid, 'train', len(kept), -1, t, f)
    if r['prompt_tokens'] > schema.PROMPT_CAP:
      drops[f'prompt over {schema.PROMPT_CAP} tokens'] += 1
      continue
    if r['target_tokens_think'] > schema.RESPONSE_CAP:
      drops[f'thinking target over {schema.RESPONSE_CAP} tokens (response cap)'] += 1
      continue
    kept.append(r)
  schema.assign_halves(kept)

  dev_rows = []
  for k, pid in enumerate(split['dev']):
    try:
      t, f = schema.split_r1(tr[pid])
    except ValueError:
      t, f = '', ''
    dev_rows.append(mk(pid, 'dev', k, -1, t, f or '', n_samples=4))

  bench = common.read_jsonl(BENCH)
  tests = {}
  for b, n in N_SAMPLES.items():
    rows = [x for x in bench if x['source'] == b]
    tests[b] = [schema.row(schema.stage0_item(prompts.math_content(x['problem'])), id=x['problem_id'], domain='math',
                           split='test', bench=b, order=k, group=x['problem_id'], half=-1, answer=x['answer'],
                           grade=dict(kind='math', answer=x['answer'], bench=b), trace='', final='', source=b, tok=tok,
                           n_samples=n) for k, x in enumerate(rows)]
  expect = dict(math500=500, gsm8k_platinum=1209, aime26=30)
  if {b: len(v) for b, v in tests.items()} != expect:
    raise SystemExit(f'math tests: {[(b, len(v)) for b, v in tests.items()]}')

  manifest = dict(
      sources=dict(
          pool=dict(path=str(pool_path.relative_to(REPO)), sha256=common.sha256_file(pool_path),
                    rows=len(pool_rows), note='olmicro-pool-v1 (experiments/olmicro/label-budget/data/build_pool.py); '
                                              'the same bytes as rebecca_east5 olmicro-pool-v1'),
          traces=dict(path=str((SRC / 'sft/train.jsonl').relative_to(REPO)),
                      sha256='6aaf53524caec734576e1584d66b927e686fe1d05ee618422354857b21842e25',
                      teacher='DeepSeek-R1 (OpenR1-Math-220k default split)'),
          benchmarks=dict(path=str(BENCH.relative_to(REPO)), sha256=common.sha256_file(BENCH),
                          pins='experiments/gemma4-e4b/openr1-sftrl/eval/protocol.json'),
          tokenizer=dict(sha256=tok.sha256, model='Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17')),
      train_pool=len(all_train), examined=examined, kept=len(kept), drops=dict(drops),
      drop_rate=round(sum(drops.values()) / max(examined, 1), 4),
      response_cap=dict(cap=schema.RESPONSE_CAP, over_cap_whole_train_pool=over_cap_pool,
                        rate_whole_train_pool=round(over_cap_pool / max(len(think_len), 1), 4),
                        unparsable_whole_train_pool=len(bad_format)),
      lengths=dict(target_think=schema.lengths(kept, 'target_tokens_think'),
                   target_nothink=schema.lengths(kept, 'target_tokens_nothink'),
                   target_nothink_trace=schema.lengths(kept, 'target_tokens_nothink_trace'),
                   prompt=schema.lengths(kept, 'prompt_tokens')),
      split_rule="common.split_groups('math', pool, splits.math_group, dev=500, train=None): dev = stage-0 dev; "
                 'train = the rest in order, filtered, then size N = the first N kept (order < N)',
      halves='half = parity of the group rank in train order (0 = A3 SFT, 1 = A3 RL)',
      prompt='stage0/prompts.math_content: problem + "\\n\\nPlease reason step by step, and put your final answer '
             'within \\\\boxed{}.", no system message')
  m = schema.write_domain(a.out, 'math', kept, dev_rows, tests, manifest)
  print('MATH ' + json.dumps(dict(kept=len(kept), examined=examined, drops=dict(drops), sizes=m['sizes'],
                                  over_cap_pool=over_cap_pool, pool=len(think_len)), sort_keys=True))


if __name__ == '__main__':
  main()
