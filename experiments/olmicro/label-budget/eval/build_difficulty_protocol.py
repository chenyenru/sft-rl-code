#!/usr/bin/env python3
"""Base-model difficulty of the B=20K SFT problems: OLMicro-2.7B base sampled 4 times per problem, per-problem pass rate
(user 2026-12-14 in the OLMicro SFT-vs-RL coordinator session: 'All 20K x 4', for data selection beside trace length).

Builds eval protocols for olmicro_eval.py / mh_eval.py (unchanged) from label-budget/eval/protocol.json
(olmicro-label-budget-math-v1). Copied unchanged: prompt (shared prompt, OLMICRO tokens, no BOS), max_prompt_tokens,
scoring, grading (shared_format.grade_math, Math-Verify; a truncated sample scores 0). Changed:
  - sampling: the RL-Zero rollout's (label-budget/rl/entry.py: temperature 1.0, top-p 1.0, 16,384 response tokens; stop
    only at <|endoftext|>) instead of the eval's top-p 0.95 / 32,768, since the label is meant to say how hard a problem
    is for the policy RL starts from;
  - benchmarks: the first PROBLEMS rows of olmicro-pool-v1 pool.parquet (B=20K: the same problems, answers and sources as
    rl-b20000.parquet and sft-b20000-r1.jsonl), n=4;
  - the problems are split round-robin by pool row (row i goes to partition i % PARTITIONS), so every partition has the
    pool's source mix and an early partition is an unbiased preview. Each partition is its own protocol (one benchmark
    named 'b20k'; the pool's source is kept as pool_source) and its own eval label, so several slices can work at once
    on disjoint prefixes;
  - shards: SHARDS per partition instead of 8, so a preempted single-host slice loses little (the v6e-32 eval also saves
    finished rows every ~2 min).

  python3 build_difficulty_protocol.py POOL_PARQUET OUT_DIR --ckpt ITEMS [--problems 20000 --partitions 8 --shards 20 --n 4]
writes OUT_DIR/p<k>/protocol.json and benchmarks.jsonl (the names remote.sh eval/evalmh stage from OLMICRO_EVAL_DATA),
OUT_DIR/labels.json (mh_auto_eval.py --labels-file: one label per partition, base-difficulty-b20k-p<k>) and
OUT_DIR/manifest.json (inputs, hashes, problem -> partition). OUT_DIR must be git-ignored (it holds the pool's text).
Refuses an OUT_DIR whose existing partition files differ from what it would write (a prefix keyed on them may exist).
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
BASE_PROTOCOL = HERE / 'protocol.json'
COPIED = ('prompt', 'max_prompt_tokens', 'scoring', 'grading')
SAMPLING = dict(temperature=1.0, top_p=1.0, top_k=-1, max_new_tokens=16384, stop_token_ids=[100257])
BENCH = 'b20k'
SOURCES = {'cn_k12', 'olympiads', 'cn_contest', 'aops_forum', 'amc_aime', 'inequalities', 'olympiads_ref',
           'number_theory'}


def sha(b):
  return hashlib.sha256(b).hexdigest()


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('pool', type=Path)
  ap.add_argument('out', type=Path)
  ap.add_argument('--ckpt', required=True, help='the base checkpoint items in the eval region\'s bucket')
  ap.add_argument('--problems', type=int, default=20000)
  ap.add_argument('--partitions', type=int, default=8)
  ap.add_argument('--shards', type=int, default=20)
  ap.add_argument('--n', type=int, default=4)
  a = ap.parse_args()
  if not (0 < a.partitions <= a.problems and 0 < a.shards <= 100 and a.n > 0):
    sys.exit('bad --problems/--partitions/--shards/--n')
  if not re.fullmatch(r'gs://rebecca_[a-z0-9_]+/[A-Za-z0-9_:/.=-]+', a.ckpt):
    sys.exit(f'bad --ckpt {a.ckpt}')

  out = a.out.resolve()
  if subprocess.run(['git', '-C', str(REPO), 'check-ignore', '-q', str(out / 'p0' / 'benchmarks.jsonl')]).returncode:
    sys.exit(f'{out} is not git-ignored: the pool text must not be committable')

  import pandas as pd  # pylint: disable=import-outside-toplevel
  pool_bytes = a.pool.read_bytes()
  df = pd.read_parquet(a.pool)
  if len(df) < a.problems:
    sys.exit(f'pool has {len(df)} rows < {a.problems}')
  df = df.iloc[:a.problems].reset_index(drop=True)
  if not df.problem_id.is_unique:
    sys.exit('duplicate problem ids')
  bad = df[~df.source.isin(SOURCES) | ~df.answer.map(lambda x: isinstance(x, str) and x.strip() != '')
           | ~df.problem.map(lambda x: isinstance(x, str) and x.strip() != '')]
  if len(bad):
    sys.exit(f'{len(bad)} rows with an unknown source or an empty problem/answer, e.g. {bad.iloc[0].problem_id}')

  base = json.loads(BASE_PROTOCOL.read_text())
  assert base['schema'] == 'olmicro-label-budget-math-v1', base['schema']
  base_sha = sha(BASE_PROTOCOL.read_bytes())
  if (a.problems // a.partitions) * a.n < a.shards:   # the smallest partition: every shard must get requests
    sys.exit('fewer requests in a partition than shards')
  files, labels, assign = {}, [], {}
  for k in range(a.partitions):
    part = df.iloc[k::a.partitions]
    rows = [dict(idx=j, problem_id=r.problem_id, problem=r.problem, answer=r.answer, source=BENCH, n=a.n,
                 pool_row=int(i), pool_source=r.source) for j, (i, r) in enumerate(part.iterrows())]
    for r in rows:
      assign[r['problem_id']] = k
    bench = ('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n').encode('utf-8')
    proto = dict(
        schema='olmicro-base-difficulty-b20k-v1',
        decided=dict(
            date='2026-12-14',
            request="user (OLMicro SFT-vs-RL coordinator session): base-model difficulty of the B=20K SFT problems for "
                    "data selection, 'All 20K x 4' (over '2K x 8')",
            derived_from=f"label-budget/eval/protocol.json (olmicro-label-budget-math-v1, sha256 {base_sha[:12]}): "
                         f"{', '.join(COPIED)} unchanged; sampling is the RL-Zero rollout's (temperature 1.0, top-p 1.0, "
                         "16,384 new tokens; label-budget/rl/entry.py) instead of top-p 0.95 / 32,768; "
                         f"{a.shards} shards instead of 8",
            benchmarks=f"olmicro-pool-v1 pool.parquet (sha256 {sha(pool_bytes)[:12]}) rows 0..{a.problems - 1} "
                       f"(B={a.problems}), partition {k} of {a.partitions}: pool rows i with i % {a.partitions} == {k}, "
                       f"n={a.n}; one benchmark '{BENCH}', the pool's source kept as pool_source",
        ),
        benchmark_file='staged from OLMICRO_EVAL_DATA (git-ignored; holds the pool text)',
        benchmark_file_sha256=sha(bench),
        benchmarks={BENCH: dict(problems=len(rows), n=a.n)},
        sampling=SAMPLING,
        shards=a.shards,
        partition=dict(index=k, of=a.partitions, problems=len(rows)),
    )
    for key in COPIED:
      proto[key] = base[key]
    pj = (json.dumps(proto, indent=1) + '\n').encode()
    d = out / f'p{k}'
    files[d / 'benchmarks.jsonl'] = bench
    files[d / 'protocol.json'] = pj
    labels.append(dict(label=f'base-difficulty-b{a.problems // 1000}k-p{k}', ckpt=a.ckpt, data=str(d),
                       protocol_sha12=sha(pj)[:12], problems=len(rows), samples=len(rows) * a.n))
  if sorted(assign) != sorted(df.problem_id) or sum(l['problems'] for l in labels) != a.problems:
    sys.exit('partitions do not cover the problems exactly once')

  files[out / 'labels.json'] = (json.dumps(dict(labels=labels), indent=1) + '\n').encode()
  files[out / 'manifest.json'] = (json.dumps(dict(
      pool=str(a.pool.resolve()), pool_sha256=sha(pool_bytes), problems=a.problems, partitions=a.partitions,
      shards=a.shards, n=a.n, ckpt=a.ckpt, base_protocol_sha256=base_sha, labels=labels, partition_of=assign)) +
                                 '\n').encode()
  # a watcher's ledger and the bucket prefixes are bound to these files (and the checkpoint in labels.json): a build
  # with other inputs goes to another OUT_DIR, never over this one
  # one build at a time per OUT_DIR; identical files are left untouched (a watcher may be reading them) and new ones
  # appear whole (rename) (Codex c20261213-232924)
  out.mkdir(parents=True, exist_ok=True)
  lock = open(out / '.build.lock', 'w')   # pylint: disable=consider-using-with  (held to exit)
  fcntl.flock(lock, fcntl.LOCK_EX)
  clash = [str(p) for p, b in files.items() if p.exists() and p.read_bytes() != b]
  if clash:
    sys.exit(f'refusing to overwrite files that differ (use a new OUT_DIR): {clash[:3]}')
  for p, b in files.items():
    if p.exists():
      continue
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_bytes(b)
    tmp.rename(p)
  print(json.dumps(dict(labels=[(l['label'], l['protocol_sha12'], l['problems']) for l in labels],
                        samples=a.problems * a.n), indent=1))


if __name__ == '__main__':
  main()
