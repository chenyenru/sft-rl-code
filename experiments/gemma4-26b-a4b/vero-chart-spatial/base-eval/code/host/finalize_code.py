"""Final step of the 26B base Codeforces eval, run on a VM in europe-west4-a with plain python3; prints one line for the controller.

stdin (suite.finalize_input): {"chunks": {"NN": {"jsonl_gz", "gz_sha256", "json_sha256"}}}, the collected grading of each chunk.
1. A local snapshot: each chunk's create-once marker <out>/chunk-NN.json and the samples file it names, downloaded and checked
   against the collected sha256 (and the name), plus conversion-0.json (an hf: label's record: the Hugging Face snapshot, no
   conversion), which is also put create-once in <out>; aggregate_code.py requires one naming the checkpoint.
2. aggregate_code.py (the protocol's, unmodified) over that local snapshot: its SUMMARY line; its summary.json is then
   uploaded to <out>/summary.json. So the summary is computed from exactly the bytes that were checked.
3. Counts recomputed from the same samples files: passed, format-valid, truncated, per-status counts, answer-extraction
   failures (no_program) and per-problem [passed, valid, samples, truncated], which the controller compares with the summary.
Prints `FINAL {"aggregate": <first word of aggregate_code.py's line>, "summary": {...}, "counts": {...}, "chunks_read": N,
"chunk_gz_sha256": {...}, "marker_sha256": {...}, "per_problem": {...}}`, or FINAL_FAILED.
Usage: python3 finalize_code.py --src SRC --out-prefix gs://rebecca_europe_west4/... --label L --checkpoint CKPT --conversion JSON
         --manifest-sha256 SHA < collected    (the staged manifest, aggregate_code.py, protocol.json and problems.jsonl first)
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / 'science' / 'host'))
import code_kind as ck  # noqa: E402  (pure helpers; vllm is not imported)
import textgen as tg  # noqa: E402

EVAL = 'experiments/open-r1-codeforces-sftrl/eval'


def failed(msg):
  print('FINAL_FAILED ' + json.dumps(dict(error=str(msg)[-400:])))
  return 3


def main():
  ap = argparse.ArgumentParser()
  for k in ('src', 'out_prefix', 'label', 'checkpoint', 'conversion', 'manifest_sha256'):
    ap.add_argument('--' + k.replace('_', '-'), required=True)
  a = ap.parse_args()
  tg.CFG.update(src=a.src)   # the bucket guard refuses staged files
  proto = Path(a.src) / 'proto' / EVAL
  try:
    # this VM may still be in setup (its worker has not checked the staged files): check what finalize reads and runs here
    manifest = Path(a.src) / 'code' / 'manifest.json'
    if tg.sha256_file(manifest) != a.manifest_sha256:
      raise RuntimeError(f'staged manifest is not {a.manifest_sha256[:12]}')
    staged = json.loads(manifest.read_bytes())['staged']
    bad = [n for n in ('aggregate_code.py', 'protocol.json', 'problems.jsonl') if tg.sha256_file(proto / n) != staged[f'proto/{EVAL}/{n}']]
    if bad:
      raise RuntimeError(f'staged {bad} differ from the manifest')
    tg.region_check(a.out_prefix)
    chunks = json.loads((proto / 'protocol.json').read_bytes())['chunks']
    collected = json.loads(sys.stdin.read())['chunks']
    if sorted(collected) != [f'{c:02d}' for c in range(chunks)]:
      raise RuntimeError(f'collected gradings for chunks {sorted(collected)}')
  except (RuntimeError, OSError, ValueError, KeyError) as e:
    return failed(e)
  counts, shas, marker_shas, per_problem = {}, {}, {}, {}
  with tempfile.TemporaryDirectory() as tmp:
    snap = Path(tmp) / 'snapshot'
    snap.mkdir()
    try:
      for c in range(chunks):
        want = collected[f'{c:02d}']
        mark = snap / f'chunk-{c:02d}.json'
        tg.gs_get(f'{a.out_prefix}/chunk-{c:02d}.json', mark)
        m = json.loads(mark.read_bytes())
        if tg.sha256_file(mark) != want['json_sha256'] or m.get('jsonl_gz') != want['jsonl_gz'] or m.get('chunk') != c:
          return failed(f'chunk {c}: the marker in the bucket is not the collected one')
        dest = snap / want['jsonl_gz']
        tg.gs_get(f'{a.out_prefix}/{want["jsonl_gz"]}', dest)
        data = dest.read_bytes()
        if tg.sha256_bytes(data) != want['gz_sha256'] or m.get('jsonl_gz_sha256') != want['gz_sha256']:
          return failed(f'chunk {c}: the samples file is not the collected one')
        shas[str(c)], marker_shas[str(c)] = want['gz_sha256'], want['json_sha256']
        per_problem.update(ck.per_problem(data))
        for src, p in ck.graded_counts(data).items():
          x = counts.setdefault(src, dict({k: 0 for k in p if k != 'statuses'}, statuses=dict.fromkeys(ck.STATUSES, 0)))
          for k, v in p.items():
            if k == 'statuses':
              for s, n in v.items():
                x['statuses'][s] += n
            else:
              x[k] += v
      conv = snap / 'conversion-0.json'
      conv.write_text(json.dumps(json.loads(a.conversion)) + '\n')
      if not tg.gs_create(conv, f'{a.out_prefix}/conversion-0.json'):
        tg.gs_get(f'{a.out_prefix}/conversion-0.json', Path(tmp) / 'existing.json')
        if tg.sha256_file(Path(tmp) / 'existing.json') != tg.sha256_file(conv):
          return failed('conversion-0.json already exists with other contents')
    except tg.JobError as e:
      return failed(e)
    r = subprocess.run([sys.executable, str(proto / 'aggregate_code.py'), str(snap), a.label, str(proto / 'protocol.json'),
                        str(proto / 'problems.jsonl'), a.checkpoint], capture_output=True, text=True, timeout=1800)
    line = (r.stdout.strip().splitlines() or [''])[-1]
    word, _, rest = line.partition(' ')
    try:
      summary = json.loads(rest) if word == 'SUMMARY' else None
    except ValueError:
      summary = None
    if summary is not None:
      up = tg._gs(['cp', str(snap / 'summary.json'), f'{a.out_prefix}/summary.json'])  # pylint: disable=protected-access
      if up.returncode:
        return failed(f'summary.json upload: {up.stderr[-300:]}')
  print('FINAL ' + json.dumps(dict(aggregate=word, aggregate_rc=r.returncode, aggregate_line=None if summary else line[:300],
                                   summary=summary, counts=counts, chunks_read=len(shas), chunk_gz_sha256=shas, marker_sha256=marker_shas,
                                   per_problem=per_problem, stderr_tail=r.stderr[-300:] if r.returncode else '')))
  return 0


if __name__ == '__main__':
  sys.exit(main())
