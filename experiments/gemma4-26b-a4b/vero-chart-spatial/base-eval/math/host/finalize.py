"""Final step of the 26B base math eval, run on a VM in europe-west4-a with plain python3; prints one line for the controller.

stdin: the controller's selection, {"chunks": {"NN": {"prefix": <grade attempt prefix>, "json_sha256": ..., "gz_sha256": ...}}},
one collected grade attempt per protocol chunk (math/suite.py finalize_input).
1. Each selected attempt's chunk-NN.json and chunk-NN.jsonl.gz are downloaded and checked against the collected sha256, then
   copied create-once to <out>/final/ (an object already there must have the same bytes). A stale or racing grade attempt
   writes only under its own prefix, so it cannot change what is aggregated.
2. <out>/final/conversion-0.json (create-once), as run_eval.sh writes for CKPT=hf: the Hugging Face snapshot, no conversion.
3. aggregate.py (the protocol's, unmodified) over <out>/final: its SUMMARY line (it also writes <out>/final/summary.json).
4. Per-benchmark counts recomputed from the verified chunk-NN.jsonl.gz files (correct, format-valid, truncated, answer-
   extraction failures), which aggregate.py does not report.
Prints `FINAL {"aggregate": ..., "summary": {...}, "counts": {...}, "chunks_read": N, "final_prefix": ...}` or `FINAL_FAILED {...}`.
Usage: python3 finalize.py --src SRC --out-prefix gs://rebecca_europe_west4/... --label L --checkpoint TEXT < selection.json
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import math_kind as mk  # noqa: E402  (pure helpers and the bucket guard; vllm is not imported)


def failed(msg):
  print('FINAL_FAILED ' + json.dumps(dict(error=str(msg)[-600:])))
  return 3


def place(local, uri, tmp):
  """Create-once copy; an existing object must hold the same bytes."""
  if mk.gs_create(local, uri):
    return
  back = Path(tmp) / 'existing'
  mk.gs_get(uri, back)
  if mk.sha256_file(back) != mk.sha256_file(local):
    raise mk.JobError(f'{uri} already exists with other bytes')


def main():
  ap = argparse.ArgumentParser()
  for k in ('src', 'out_prefix', 'label', 'checkpoint'):
    ap.add_argument('--' + k.replace('_', '-'), required=True)
  a = ap.parse_args()
  zone = mk.vm_zone()
  if zone != mk.ZONE or not a.out_prefix.startswith(f'gs://{mk.BUCKET}/'):
    return failed(f'region check: zone {zone}, prefix {a.out_prefix}')
  sel = json.loads(sys.stdin.read())['chunks']
  proto = json.loads((Path(a.src) / 'proto' / mk.EVAL / 'protocol.json').read_text())
  chunks = proto['chunks']
  if sorted(int(c) for c in sel) != list(range(chunks)):
    return failed(f'selection covers chunks {sorted(sel)}')
  final = f'{a.out_prefix}/final'
  counts = {}
  with tempfile.TemporaryDirectory() as tmp:
    try:
      for c in range(chunks):
        s = sel[f'{c:02d}']
        if not s['prefix'].startswith(f'{a.out_prefix}/graded/'):
          return failed(f'chunk {c}: attempt prefix {s["prefix"]} is outside this run')
        js, gz = Path(tmp) / f'chunk-{c:02d}.json', Path(tmp) / f'chunk-{c:02d}.jsonl.gz'
        mk.gs_get(f'{s["prefix"]}/chunk-{c:02d}.json', js)
        mk.gs_get(f'{s["prefix"]}/chunk-{c:02d}.jsonl.gz', gz)
        if mk.sha256_file(js) != s['json_sha256'] or mk.sha256_file(gz) != s['gz_sha256']:
          return failed(f'chunk {c}: the attempt under {s["prefix"]} changed since it was collected')
        place(gz, f'{final}/chunk-{c:02d}.jsonl.gz', tmp)
        place(js, f'{final}/chunk-{c:02d}.json', tmp)   # last: aggregate.py reads chunk-*.json
        for src, p in mk.graded_counts(gz.read_bytes()).items():
          x = counts.setdefault(src, dict.fromkeys(p, 0))
          for k, v in p.items():
            x[k] += v
      conv = Path(tmp) / 'conversion-0.json'
      conv.write_text(json.dumps(dict(checkpoint=a.checkpoint, converted=0)))
      mk.gs_create(conv, f'{final}/conversion-0.json')
    except mk.JobError as e:
      return failed(e)
    r = subprocess.run([sys.executable, str(Path(a.src) / 'proto' / mk.EVAL / 'aggregate.py'), final, a.label, str(chunks)],
                       capture_output=True, text=True, timeout=1200)
    line = (r.stdout.strip().splitlines() or [''])[-1]
    word, _, rest = line.partition(' ')
    try:
      summary = json.loads(rest) if rest else None
    except ValueError:
      summary = None
    if word == 'SUMMARY':   # aggregate.py prints SUMMARY even if its upload failed: the durable copy must be there and agree
      try:
        mk.gs_get(f'{final}/summary.json', Path(tmp) / 'summary.json')
        stored = json.loads((Path(tmp) / 'summary.json').read_text())
      except (mk.JobError, ValueError) as e:
        return failed(f'{final}/summary.json missing or unreadable after aggregate.py: {e}')
      if {k: v for k, v in stored.items() if k != 'per_problem'} != summary:
        return failed(f'{final}/summary.json differs from aggregate.py\'s SUMMARY line')
  print('FINAL ' + json.dumps(dict(aggregate=word, aggregate_rc=r.returncode, summary=summary, counts=counts, chunks_read=chunks,
                                   final_prefix=final, stderr_tail=r.stderr[-300:] if r.returncode else '')))
  return 0


if __name__ == '__main__':
  try:
    sys.exit(main())
  except Exception as e:  # pylint: disable=broad-except  (one parseable line whatever happens, so the controller counts the attempt)
    sys.exit(failed(f'{type(e).__name__}: {e}'))
