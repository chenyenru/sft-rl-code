"""Final step of the 26B base science eval, run on a VM in europe-west4-a with plain python3; prints one line for the controller.

stdin (suite.finalize_input): {"chunks": {"NN": {"prefix", "json_sha256", "gz_sha256"}}}, the collected grade attempt of each
chunk.
1. Each collected attempt's chunk-NN.jsonl.gz and chunk-NN.json are downloaded, checked against those sha256, and uploaded
   create-once to <out>/final/ (an object already there must have the same sha256), so <out>/final holds exactly the counted
   gradings; a late or repeated attempt elsewhere under <out>/grade-attempts/ is never read.
2. <out>/final/conversion-0.json (create-once): the record the E4B science runner's engine wrapper wrote for an hf: label (the
   Hugging Face snapshot, no conversion).
3. aggregate_e4b.py (the E4B runner's AGGREGATE, byte for byte) over <out>/final: its SUMMARY line (it also writes
   <out>/final/summary.json). It holds problem ids and counts, no problem text.
4. Per-benchmark counts recomputed from the 16 final chunk-NN.jsonl.gz (correct, format-valid, truncated, answer-extraction
   failures, grader timeouts), which AGGREGATE does not report.
Prints `FINAL {"aggregate": <first word of AGGREGATE's line>, "summary": {...}, "counts": {...}, "chunks_read": N,
"chunk_gz_sha256": {...}, "final_prefix": ...}`, or FINAL_FAILED.
Usage: python3 finalize_science.py --src SRC --out-prefix gs://rebecca_europe_west4/... --chunks 16 --conversion JSON
         --manifest-sha256 SHA < attempts     (the staged manifest and aggregate_e4b.py are checked first)
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import science_kind as sk  # noqa: E402  (pure helpers; vllm is not imported)
import textgen as tg  # noqa: E402


def failed(msg):
  print('FINAL_FAILED ' + json.dumps(dict(error=str(msg)[-400:])))
  return 3


def place(local, uri, want, tmp):
  """Upload local to uri create-once; an object already there (an earlier finalize) must have sha256 `want`."""
  if not tg.gs_create(local, uri):
    probe = Path(tmp) / 'existing'
    tg.gs_get(uri, probe)
    if tg.sha256_file(probe) != want:
      raise tg.JobError(f'{uri} already exists with other contents')


def main():
  ap = argparse.ArgumentParser()
  for k in ('src', 'out_prefix', 'chunks', 'conversion', 'manifest_sha256'):
    ap.add_argument('--' + k.replace('_', '-'), required=True)
  a = ap.parse_args()
  tg.CFG.update(src=a.src)   # the bucket guard refuses staged files
  chunks = int(a.chunks)
  final = f'{a.out_prefix}/final'
  try:
    # this VM may still be in setup (its worker has not checked the staged files): check what finalize runs here
    manifest = Path(a.src) / 'science' / 'manifest.json'
    if tg.sha256_file(manifest) != a.manifest_sha256:
      return failed(f'staged manifest is not {a.manifest_sha256[:12]}')
    if tg.sha256_file(HERE / 'aggregate_e4b.py') != json.loads(manifest.read_bytes())['protocol']['aggregate']['sha256']:
      return failed('staged aggregate_e4b.py differs from the manifest')
    tg.region_check(a.out_prefix)
    attempts = json.loads(sys.stdin.read())['chunks']
    if sorted(attempts) != [f'{c:02d}' for c in range(chunks)]:
      return failed(f'attempts for chunks {sorted(attempts)}')
  except (RuntimeError, ValueError, KeyError) as e:
    return failed(e)
  counts, shas = {}, {}
  with tempfile.TemporaryDirectory() as tmp:
    try:
      for c in range(chunks):
        at = attempts[f'{c:02d}']
        if not at['prefix'].startswith(f'{a.out_prefix}/grade-attempts/c{c:02d}-'):
          return failed(f'chunk {c}: attempt prefix {at["prefix"]} is not under {a.out_prefix}/grade-attempts')
        files = ((f'chunk-{c:02d}.jsonl.gz', at['gz_sha256']), (f'chunk-{c:02d}.json', at['json_sha256']))   # samples before marker
        for name, want in files:
          local = Path(tmp) / name
          tg.gs_get(f'{at["prefix"]}/{name}', local)
          if tg.sha256_file(local) != want:
            return failed(f'{at["prefix"]}/{name} changed since it was collected')
        for name, want in files:
          place(Path(tmp) / name, f'{final}/{name}', want, tmp)
        data = (Path(tmp) / files[0][0]).read_bytes()
        shas[str(c)] = tg.sha256_bytes(data)
        for src, p in sk.graded_counts(data).items():
          x = counts.setdefault(src, dict.fromkeys(p, 0))
          for k, v in p.items():
            x[k] += v
      conv = Path(tmp) / 'conversion-0.json'
      conv.write_text(json.dumps(json.loads(a.conversion)) + '\n')
      place(conv, f'{final}/conversion-0.json', tg.sha256_file(conv), tmp)
    except tg.JobError as e:
      return failed(e)
  r = subprocess.run([sys.executable, str(HERE / 'aggregate_e4b.py'), final, str(chunks)], capture_output=True, text=True, timeout=1800)
  line = (r.stdout.strip().splitlines() or [''])[-1]
  word, _, rest = line.partition(' ')
  try:
    summary = json.loads(rest) if word == 'SUMMARY' else None
  except ValueError:
    summary = None
  print('FINAL ' + json.dumps(dict(aggregate=word, aggregate_rc=r.returncode, aggregate_line=None if summary else line[:300],
                                   summary=summary, counts=counts, chunks_read=len(shas), chunk_gz_sha256=shas, final_prefix=final,
                                   stderr_tail=r.stderr[-300:] if r.returncode else '')))
  return 0


if __name__ == '__main__':
  sys.exit(main())
