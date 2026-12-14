#!/usr/bin/env python3
"""Science variant of the OLMicro eval protocol: olmicro-label-budget-math-v1 with only the benchmarks swapped.

User 2026-12-05: "i only want to evaluate base e4b and olmicro 2.7b base for science test sets on europe v6e-8";
decoding: OLMicro's own protocol (temperature 1.0, top-p 0.95, 32,768 new tokens, shared prompt with OLMICRO tokens, no
BOS, stop only at <|endoftext|>). Everything but `schema`, `decided`, `benchmark_file`, `benchmark_file_sha256`,
`benchmarks` and `max_prompt_tokens` is copied from label-budget/eval/protocol.json, and the script refuses if any copied
key differs. max_prompt_tokens is raised from 2,048 to 3,584 because one GPQA Diamond prompt is 3,336 OLMicro tokens (all
others <= 1,457); the engine's max_model_len follows (36,416 instead of 34,880), sampling is unchanged.

Benchmarks: the E4B science eval's benchmarks.jsonl (experiments/scp116k-science/eval_science.py build): GPQA Diamond
(198 problems, n=8) and MMLU-Pro physics/chemistry/biology (1,000 problems, n=1), letter answers in \\boxed{}. The file
holds GPQA text, so it is only copied into OUT_DIR, which must be inside a git-ignored run folder; it is never committed.

  python3 build_science_protocol.py BENCHMARKS_JSONL OUT_DIR [--tokenizer OLMICRO_TOKENIZER_JSON]
writes OUT_DIR/protocol.json and OUT_DIR/benchmarks.jsonl (the names remote.sh eval stages under OLMICRO_EVAL_DATA).
With --tokenizer (tokenizers>=0.22) every prompt is checked against max_prompt_tokens the way olmicro_eval.requests does.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
BASE_PROTOCOL = HERE / 'protocol.json'
COPIED = ('prompt', 'sampling', 'shards', 'scoring', 'grading')
MAX_PROMPT_TOKENS = 3584   # one GPQA Diamond prompt is 3,336 OLMicro tokens; the math protocol's 2,048 is too small
SPEC = {'gpqa_diamond': {'problems': 198, 'n': 8}, 'mmlu_pro_sci': {'problems': 1000, 'n': 1}}


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('benchmarks', type=Path)
  ap.add_argument('out', type=Path)
  ap.add_argument('--tokenizer', type=Path)
  a = ap.parse_args()

  ignored = subprocess.run(['git', '-C', str(REPO), 'check-ignore', '-q', str(a.out.resolve() / 'benchmarks.jsonl')])
  if ignored.returncode != 0:
    sys.exit(f'{a.out} is not git-ignored: GPQA text must not be committable')

  data = a.benchmarks.read_bytes()
  rows = [json.loads(line) for line in data.decode('utf-8').splitlines()]
  for name, spec in SPEC.items():
    mine = [r for r in rows if r['source'] == name]
    if len(mine) != spec['problems'] or any(int(r['n']) != spec['n'] for r in mine):
      sys.exit(f'{name}: {len(mine)} rows or n differs from {spec}')
  if len(rows) != sum(s['problems'] for s in SPEC.values()) or len({r['problem_id'] for r in rows}) != len(rows):
    sys.exit('unexpected rows, or duplicate problem ids')
  if sorted(int(r['idx']) for r in rows) != list(range(len(rows))):
    sys.exit('idx is not 0..N-1')
  for r in rows:
    if not (isinstance(r['answer'], str) and len(r['answer']) == 1 and r['answer'] in 'ABCDEFGHIJ'):
      sys.exit(f"{r['problem_id']}: answer is not one letter")

  base = json.loads(BASE_PROTOCOL.read_text())
  assert base['schema'] == 'olmicro-label-budget-math-v1', base['schema']
  proto = dict(
      schema='olmicro-science-gpqa-mmlupro-v1',
      decided=dict(
          date='2026-12-05',
          request="user: 'i only want to evaluate base e4b and olmicro 2.7b base for science test sets on europe v6e-8'; "
                  "decoding 'OLMicro's own (t 1.0, 32K)'",
          derived_from=f"label-budget/eval/protocol.json (olmicro-label-budget-math-v1, sha256 "
                       f"{hashlib.sha256(BASE_PROTOCOL.read_bytes()).hexdigest()[:12]}): {', '.join(COPIED)} unchanged; "
                       "only the benchmarks differ, and max_prompt_tokens is 3,584 instead of 2,048 (one GPQA Diamond "
                       "prompt is 3,336 OLMicro tokens; max_model_len 36,416 instead of 34,880; sampling unchanged)",
          benchmarks="the E4B science eval's set (protocol e4b-science-gpqa-mmlupro-v1): GPQA Diamond "
                     "(Idavidrein/gpqa@83022cef, options shuffled per record, letter A-D) and MMLU-Pro "
                     "(TIGER-Lab/MMLU-Pro@b189ec76) physics/chemistry/biology, the 1,000 smallest sha256(question_id), "
                     "letter A-J; Math-Verify grades the boxed letter as for the E4B eval",
      ),
      benchmark_file='staged from OLMICRO_EVAL_DATA (git-ignored; holds GPQA text)',
      benchmark_file_sha256=hashlib.sha256(data).hexdigest(),
      benchmarks=SPEC,
      max_prompt_tokens=MAX_PROMPT_TOKENS,
  )
  assert base['max_prompt_tokens'] == 2048, base['max_prompt_tokens']
  for k in COPIED:
    proto[k] = base[k]
  if any(proto[k] != base[k] for k in COPIED):
    sys.exit('copied keys differ')

  if a.tokenizer:
    from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
    sys.path.insert(0, str(REPO / 'data/prompts'))
    import shared_format as fmt  # pylint: disable=import-outside-toplevel
    tok = Tokenizer.from_file(str(a.tokenizer))
    longest = 0
    for r in rows:
      ids = fmt.prompt_ids(r['problem'], tok, tokens=fmt.OLMICRO)
      if len(ids) > proto['max_prompt_tokens'] or fmt.OLMICRO.eos_id in ids:
        sys.exit(f"{r['problem_id']}: {len(ids)} prompt tokens > {proto['max_prompt_tokens']}")
      longest = max(longest, len(ids))
    print(f'longest prompt {longest} tokens (limit {proto["max_prompt_tokens"]})')

  a.out.mkdir(parents=True, exist_ok=True)
  (a.out / 'benchmarks.jsonl').write_bytes(data)   # the bytes validated and hashed above
  (a.out / 'protocol.json').write_text(json.dumps(proto, indent=1) + '\n')
  sha = hashlib.sha256((a.out / 'protocol.json').read_bytes()).hexdigest()
  print(json.dumps(dict(protocol_sha256=sha, prefix_sha12=sha[:12], benchmark_file_sha256=proto['benchmark_file_sha256'],
                        samples=sum(s['problems'] * s['n'] for s in SPEC.values())), indent=1))


if __name__ == '__main__':
  main()
