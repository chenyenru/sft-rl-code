"""OLMicro science RL-Zero pool: the OLMicro science SFT problems (olmicro-science-v1, build_science.py) with their gold
answers, in the math pool's schema (user 2026-12-06 "Mirror the science SFT").

  1. olmicro-science-v1/sft-scp116k-r1.jsonl (3,968 rows) must be the E4B science set (scp116k-science/runs/sft-v1/
     train.jsonl) in file order with only the rows build_science.py dropped (its summary.json) left out; checked row by
     row, not assumed;
  2. the gold answer of each row comes from sft-v1/provenance.jsonl, which must align with train.jsonl line by line:
     its key is verify_rules.question_key of the row's question, and its graded box is the target's \\boxed{} (single-
     part keys; multi-part preds are re-joined parts, as build_sft.py notes);
  3. every row's shared-format prompt must fit the science RL prompt cap, MAX_PROMPT = 2,048 OLMicro tokens (train_rl's
     max_prefill_predict_length drops longer prompts silently; the science recipe sets it to 2,048, rl/science_recipe.py),
     measured as build_pool.py does; the build fails rather than drop a row, so the pool holds all 3,968 SFT questions
     in the SFT file's order (user 2026-12-06: "olmicro and e4b should be using the same number, as well as olmicro
     science sft and rl-zero"; the first build, olmicro-science-rl-v1, dropped 68 rows at 1,024). The SFT rows' system
     prompt must be the shared one, the prompt RL renders (rl/process_data.py);
  4. write OUT/pool.parquet with the math pool's columns (olmicro-pool-v1: problem_id, uuid, problem, answer, source,
     tokens, prompt_tokens): problem_id = sha256(problem)[:16], uuid = the SCP-116K question key, answer = the gold
     string (process_data.py sends it to the reward as a one-element JSON list; rl/reward_science.py grades it with
     verify_rules.py), source = the SCP-116K domain; file order kept (train_rl shuffles with data_shuffle_seed).
     OUT/summary.json holds the counts and the sha256 of every input and of the pool.

  uv run --no-project --with 'tokenizers>=0.22' --with jinja2 --with pyarrow python -I build_science_rl_pool.py TOKENIZER_JSON OUT
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / 'data/prompts'))
import shared_format as fmt  # noqa: E402

SCI = REPO / 'experiments/scp116k-science'
TRAIN = SCI / 'runs/sft-v1/train.jsonl'
PROV = SCI / 'runs/sft-v1/provenance.jsonl'
RULES = REPO / 'experiments/olmicro/label-budget/rl/verify_rules_v6.py'   # the frozen rules-v6 copy
SFT_DIR = REPO / 'experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis/olmicro-science-v1'
TRAIN_SHA256 = '1cde84e64e4913c3111b8f4ae12a372cb6904604d0b277295b8be8d94e9a26fd'   # build_science.py SRC_SHA256
MAX_PROMPT = 2048   # rl/science_recipe.py PREFILL
COLUMNS = ('problem_id', 'uuid', 'problem', 'answer', 'source', 'tokens', 'prompt_tokens')


def sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
      h.update(chunk)
  return h.hexdigest()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('tokenizer')
  ap.add_argument('out')
  a = ap.parse_args()
  import pyarrow as pa  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
  sys.path.insert(0, str(RULES.parent))
  from verify_rules_v6 import question_key  # pylint: disable=import-outside-toplevel

  if sha256(TRAIN) != TRAIN_SHA256:
    raise RuntimeError(f'{TRAIN} is not the E4B science set {TRAIN_SHA256[:12]}')
  sft_summary = json.loads((SFT_DIR / 'summary.json').read_text())
  sft = SFT_DIR / 'sft-scp116k-r1.jsonl'
  if sft_summary['source_sha256'] != TRAIN_SHA256 or sha256(sft) != sft_summary['train_jsonl_sha256']:
    raise RuntimeError('olmicro-science-v1 does not match its summary or the E4B science set')
  train = TRAIN.read_text().splitlines()
  prov = [json.loads(x) for x in PROV.read_text().splitlines()]
  sft_lines = sft.read_text().splitlines()
  if len(prov) != len(train) or len(sft_lines) != sft_summary['rows']:
    raise RuntimeError(f'{len(train)} train rows, {len(prov)} provenance rows, {len(sft_lines)} SFT rows')

  # 1. the SFT rows are train.jsonl in order minus build_science.py's dropped rows, cut at its row count
  dropped_src = {d['row'] for d in sft_summary['dropped']}
  src_rows = [i for i in range(len(train)) if i not in dropped_src][:len(sft_lines)]
  if len(src_rows) != len(sft_lines) or any(train[i] != line for i, line in zip(src_rows, sft_lines)):
    raise RuntimeError('olmicro-science-v1 rows are not train.jsonl in order minus the dropped rows')

  tok = Tokenizer.from_file(a.tokenizer)
  if tok.token_to_id(fmt.OLMICRO.eos) != fmt.OLMICRO.eos_id:
    raise RuntimeError('not the OLMicro tokenizer')
  rows, drops, over = [], collections.Counter(), []
  for i, line in zip(src_rows, sft_lines):
    m = json.loads(line)['messages']
    p = prov[i]
    if [x['role'] for x in m] != ['system', 'user', 'assistant']:
      raise RuntimeError(f'row {i}: roles {[x["role"] for x in m]}')
    if m[0]['content'] != fmt.SYSTEM:
      raise RuntimeError(f'row {i}: not the shared system prompt (RL renders the shared one)')
    problem, target = m[1]['content'], m[2]['content']
    # 2. provenance alignment, per line
    if question_key(problem) != p['key']:
      raise RuntimeError(f'row {i}: provenance key differs from the question\'s key')
    parsed = fmt.parse(target + fmt.EOS)
    if not parsed.valid:
      raise RuntimeError(f'row {i}: SFT target not in the shared format ({parsed.reason})')
    if p['kind'] != 'multi_part' and parsed.result != p['pred']:
      raise RuntimeError(f'row {i}: target box differs from the graded prediction')
    if not isinstance(p['gold'], str) or not p['gold'].strip() or p['kind'] == 'placeholder':
      raise RuntimeError(f'row {i}: unusable gold {p["gold"]!r}')
    full = len(tok.encode(fmt.render(problem, target, system=m[0]['content'], tokens=fmt.OLMICRO),
                          add_special_tokens=False).ids)
    prompt = len(fmt.prompt_ids(problem, tok, system=m[0]['content'], tokens=fmt.OLMICRO))
    if prompt > MAX_PROMPT:   # 3.
      drops[f'prompt longer than {MAX_PROMPT:,} OLMicro tokens'] += 1
      over.append(dict(source_row=i, key=p['key'], prompt_tokens=prompt))
      continue
    rows.append(dict(problem_id=hashlib.sha256(problem.encode()).hexdigest()[:16], uuid=p['key'], problem=problem,
                     answer=p['gold'], source=p['domain'], tokens=full, prompt_tokens=prompt, kind=p['kind'],
                     method=p['method']))
  if over:
    raise RuntimeError(f'{len(over)} prompts exceed {MAX_PROMPT} tokens (longest {max(x["prompt_tokens"] for x in over)}); '
                       'the pool must hold every SFT question')
  if len({r['problem_id'] for r in rows}) != len(rows) or len({r['uuid'] for r in rows}) != len(rows):
    raise RuntimeError('problem_id or question key repeats in the pool')

  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  dst, summ = out / 'pool.parquet', out / 'summary.json'
  if dst.exists():
    raise RuntimeError(f'{dst} exists; never overwrite a built pool')
  # write both under temporary names, then publish: the summary first (replacing one an interrupted build left without its
  # pool), the pool last with link(), which fails if a concurrent build published one meanwhile; so a pool.parquet always
  # has its summary (Codex c20261206-001728, -002708). The build is deterministic: concurrent builds write the same bytes.
  tmp_pool, tmp_summ = out / f'.pool.parquet.tmp{os.getpid()}', out / f'.summary.json.tmp{os.getpid()}'
  table = pa.table({k: [r[k] for r in rows] for k in COLUMNS},
                   schema=pa.schema([(k, pa.int64() if k in ('tokens', 'prompt_tokens') else pa.string()) for k in COLUMNS]))
  pq.write_table(table, tmp_pool)
  summary = dict(
      what='OLMicro science RL-Zero pool: the olmicro-science-v1 SFT problems with their SCP-116K gold answers '
           '(user 2026-12-06 "Mirror the science SFT")',
      inputs={str(TRAIN.relative_to(REPO)): TRAIN_SHA256, str(PROV.relative_to(REPO)): sha256(PROV),
              str(sft.relative_to(REPO)): sft_summary['train_jsonl_sha256'], str(RULES.relative_to(REPO)): sha256(RULES),
              'tokenizer.json': sha256(a.tokenizer)},
      sft_rows=len(sft_lines), sft_source_rows_dropped_by_build_science=sorted(dropped_src),
      max_prompt=MAX_PROMPT, dropped=dict(drops), pool=len(rows), columns=list(COLUMNS),
      prompt_tokens_max=max(r['prompt_tokens'] for r in rows), tokens_max=max(r['tokens'] for r in rows),
      gold_kind=dict(collections.Counter(r['kind'] for r in rows).most_common()),
      sft_selection_method=dict(collections.Counter(r['method'] for r in rows).most_common()),
      source_mix=dict(collections.Counter(r['source'] for r in rows).most_common(15)),
      batches_of_32=len(rows) // 32,
      files={'pool.parquet': sha256(tmp_pool)})
  tmp_summ.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n')
  try:
    os.replace(tmp_summ, summ)
    os.link(tmp_pool, dst)
  finally:
    tmp_pool.unlink(missing_ok=True)
    tmp_summ.unlink(missing_ok=True)
  print('POOL ' + json.dumps(dict(pool=len(rows), dropped=dict(drops), batches_of_32=len(rows) // 32)))


if __name__ == '__main__':
  main()
