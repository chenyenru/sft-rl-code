"""Write eval/benchmarks.jsonl: AIME 2026, MATH-500, GSM8K-Platinum and OMEGA-500 from pinned Hugging Face revisions (eval/protocol.json).

One row per problem: idx (0..N-1, the chunk key), problem_id (benchmark-prefixed), source (the benchmark), problem, answer
(the gold string Math-Verify compares against), n (samples per problem for this benchmark). Problems keep each dataset's own
order; benchmarks are concatenated in protocol order, so idx % chunks spreads every benchmark over all chunks.
  aime26          MathArena/aime_2026 (train, 30 problems: AIME I and II 2026); answer = the integer as a string
  math500         HuggingFaceH4/MATH-500 (test.jsonl, 500); answer = the dataset's `answer` (LaTeX)
  gsm8k_platinum  madrylab/gsm8k-platinum (main/test, 1,209: consensus + verified + revised); answer = the text after
                  "####", commas removed
  omega500        saumyamalik/omega-500 (train, 500): the OMEGA-500 sample OLMES evaluates (oe_eval omega_500), as in
                  TailSFT; problem = the user message without its "Present the answer in LaTex format: \\boxed{Your answer}"
                  line (removed as OLMES does; the shared prompt already asks for a boxed answer); answer = ground_truth
Usage: python eval/build_benchmarks.py [--check]   (--check: rebuild in memory and compare with the committed file)
"""
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / 'protocol.json').read_text())
B = P['benchmarks']


def fetch(b):
  return hf_hub_download(b['repo'], b['file'], repo_type='dataset', revision=b['revision'])


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows():
  out = []
  for name in P['benchmark_order']:
    b = B[name]
    f = fetch(b)
    assert sha(f) == b['file_sha256'], (name, sha(f))
    if name == 'aime26':
      src = sorted(pq.read_table(f).to_pylist(), key=lambda r: r['problem_idx'])
      items = [(f'aime26-{r["problem_idx"]:02d}', r['problem'], str(int(r['answer']))) for r in src]
    elif name == 'math500':
      src = [json.loads(line) for line in open(f)]
      items = [(f'math500-{hashlib.sha256(r["unique_id"].encode()).hexdigest()[:12]}', r['problem'], r['answer']) for r in src]
    elif name == 'gsm8k_platinum':
      src = pq.read_table(f).to_pylist()
      items = []
      for i, r in enumerate(src):
        gold = r['answer'].split('####')[-1].strip().replace(',', '')
        assert gold and '####' in r['answer'], (i, r['answer'][-60:])
        items.append((f'gsm8kp-{i:04d}', r['question'], gold))
    elif name == 'omega500':
      suffix = '\n\nPresent the answer in LaTex format: \\boxed{Your answer}'
      items = []
      for r in pq.read_table(f).to_pylist():
        (m,) = r['messages']
        assert m['role'] == 'user' and m['content'].endswith(suffix), r['id']
        items.append((f'omega500-{r["id"]}', m['content'][:-len(suffix)], r['ground_truth']))
    else:
      raise ValueError(name)
    assert len(items) == b['problems'], (name, len(items))
    assert len({x[0] for x in items}) == len(items), name
    out += [dict(problem_id=pid, source=name, problem=q, answer=a, n=b['n']) for pid, q, a in items]
  return [dict(idx=i, **r) for i, r in enumerate(out)]


if __name__ == '__main__':
  text = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows())
  path = HERE / 'benchmarks.jsonl'
  if '--check' in sys.argv:
    same = path.read_text() == text
    print('benchmarks.jsonl matches the pinned sources' if same else 'benchmarks.jsonl DIFFERS from the pinned sources')
    sys.exit(0 if same else 1)
  path.write_text(text)
  print(path, len(text.splitlines()), 'problems', hashlib.sha256(text.encode()).hexdigest())
