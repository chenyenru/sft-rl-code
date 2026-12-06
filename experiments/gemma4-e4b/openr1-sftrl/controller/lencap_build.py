"""Build the length-cap experiment's two train.jsonl files on a us-east5 TPU host (controller/lencap.py stages and starts it).

  python lencap_build.py JOB.json WORKDIR LAUNCH_ID

JOB.json (written by lencap.py build_job): the full file's URI, row count and SHA-256, the SHA-256 of its line table
("i<TAB>offset<TAB>size" per row, from the local row index), and per arm the row list (a bitmap), its SHA-256, the
SHA-256 of its rows' line table, the expected SHA-256 of the arm file and its create-once URI.

Every step checks its output before doing work, so a run on a new or restarted host (spot slices go away at any point)
redoes only what is missing:
  1. WORKDIR/full/train.jsonl: reused when its SHA-256 matches, else copied from the bucket and checked.
  2. Its line table must match the index's (row count, every row's byte offset and size).
  3. Per arm: rows decoded and checked against their SHA-256 and line-table SHA-256; WORKDIR/<arm>/train.jsonl reused
     when its SHA-256 matches, else written from the selected lines and checked; optional token recount; uploaded only
     when the object is absent (never overwritten); then the object is read back (in-region) and its SHA-256 compared.
  4. WORKDIR/result-<job sha256[:12]>.json (one line, with LAUNCH_ID and this script's SHA-256, so the controller can tell
     its own launch's result from an older one) marks success. Stdlib only, plus `tokenizers` for the recount.
"""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def log(msg):
  print(msg, flush=True)


def phase(name):
  log(f'BUILD_PHASE={name}')


def sha256_file(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 22), b''):
      h.update(chunk)
  return h.hexdigest()


def sha256_text(text):
  return hashlib.sha256(text.encode()).hexdigest()


def gcloud(*args, check=True):
  r = subprocess.run(['gcloud', 'storage', *args], capture_output=True, text=True, timeout=3600)
  if check and r.returncode:
    raise RuntimeError(f'gcloud storage {args[0]} failed (rc {r.returncode}): {r.stderr[-600:]}')
  return r


def object_exists(uri):
  r = gcloud('ls', uri, check=False)
  if r.returncode == 0:
    if r.stdout.split() == [uri]:
      return True
    raise RuntimeError(f'unexpected listing of {uri}: {r.stdout[-300:]}')
  if 'matched no objects' in (r.stderr + r.stdout).lower():
    return False
  raise RuntimeError(f'listing {uri} failed (rc {r.returncode}): {r.stderr[-600:]}')


def download(uri, dest, want):
  """Copy uri to dest through a temporary name; dest appears only with the wanted SHA-256."""
  tmp = dest.with_name(dest.name + '.download')
  if tmp.exists():
    tmp.unlink()
  gcloud('cp', uri, str(tmp))
  got = sha256_file(tmp)
  if got != want:
    tmp.unlink()
    raise RuntimeError(f'{uri}: SHA-256 {got}, expected {want}')
  os.replace(tmp, dest)


def line_table(path):
  """(offset, size) of every line of path, in order."""
  out, offset = [], 0
  with open(path, 'rb') as f:
    for line in f:
      out.append((offset, len(line)))
      offset += len(line)
  return out


def table_sha256(rows, table):
  return sha256_text(''.join(f'{i}\t{table[i][0]}\t{table[i][1]}\n' for i in rows))


def rows_from_bitmap(b64, n):
  bits = base64.b64decode(b64)
  if len(bits) != (n + 7) // 8:
    raise ValueError(f'bitmap has {len(bits)} bytes for {n} rows')
  return [i for i in range(n) if bits[i >> 3] >> (i & 7) & 1]


def ensure_full(job, work):
  path = work / 'full' / 'train.jsonl'
  path.parent.mkdir(parents=True, exist_ok=True)
  if path.exists() and sha256_file(path) == job['full_sha256']:
    log(f'BUILD_REUSE full {path}')
    return path
  phase('download_full')
  download(job['full_uri'], path, job['full_sha256'])
  return path


def build_arm(full, table, arm, rows, work):
  path = work / arm['id'] / 'train.jsonl'
  path.parent.mkdir(parents=True, exist_ok=True)
  if path.exists() and sha256_file(path) == arm['train_jsonl_sha256']:
    log(f'BUILD_REUSE {arm["id"]} {path}')
    return path
  phase(f'write_{arm["id"]}')
  tmp = path.with_name(path.name + '.tmp')
  with open(full, 'rb') as src, open(tmp, 'wb') as dst:
    for i in rows:
      offset, size = table[i]
      src.seek(offset)
      line = src.read(size)
      if len(line) != size or not line.endswith(b'\n'):
        raise RuntimeError(f'row {i}: short or unterminated line at offset {offset}')
      dst.write(line)
    dst.flush()
    os.fsync(dst.fileno())
  got = sha256_file(tmp)
  if got != arm['train_jsonl_sha256']:
    tmp.unlink()
    raise RuntimeError(f'{arm["id"]}: built file SHA-256 {got}, expected {arm["train_jsonl_sha256"]}')
  os.replace(tmp, path)
  return path


def recount(path, arm, job):
  """Response tokens (assistant text + <eos>, no special tokens added) with the runtime tokenizer, as build_index.py counts."""
  try:
    from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
    tok = Tokenizer.from_file(str(Path(job['tokenizer_dir']) / 'tokenizer.json'))
  except Exception as e:  # pylint: disable=broad-except
    return dict(status='unavailable', error=repr(e)[:300])
  phase(f'recount_{arm["id"]}')
  texts = []
  with open(path, 'rb') as f:
    for line in f:
      messages = json.loads(line)['messages']
      texts.append(next(m['content'] for m in messages if m['role'] == 'assistant') + '<eos>')
  counts = []
  for k in range(0, len(texts), 512):
    counts += [len(e.ids) for e in tok.encode_batch(texts[k:k + 512], add_special_tokens=False)]
  return dict(status='ok', rows=len(counts), max=max(counts), over_cap=sum(c > job['cap'] for c in counts),
              matches_index=sha256_text(''.join(f'{c}\n' for c in counts)) == arm['tokens_sha256'])


def publish(path, arm, work):
  """Create-once upload, then read the object back and compare SHA-256s: an object that differs fails the build and stays."""
  uri = arm['uri']
  if object_exists(uri):
    log(f'BUILD_OBJECT_EXISTS {uri}')
  else:
    phase(f'upload_{arm["id"]}')
    gcloud('cp', '--no-clobber', str(path), uri)
  phase(f'verify_{arm["id"]}')
  check = work / arm['id'] / 'bucket-check.jsonl'
  try:
    download(uri, check, arm['train_jsonl_sha256'])
  finally:
    if check.exists():
      check.unlink()


def main():
  job_path, work, launch_id = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
  raw = job_path.read_bytes()
  job, job_sha = json.loads(raw), hashlib.sha256(raw).hexdigest()
  result_path = work / f'result-{job_sha[:12]}.json'
  if result_path.exists():
    result_path.unlink()
  phase('start')
  full = ensure_full(job, work)
  phase('verify_index')
  table = line_table(full)
  if len(table) != job['full_rows']:
    raise RuntimeError(f'full file has {len(table)} rows, expected {job["full_rows"]}')
  if table_sha256(range(len(table)), table) != job['full_row_table_sha256']:
    raise RuntimeError('full file line offsets/sizes differ from the row index')
  out = {}
  for arm in job['arms']:
    rows = rows_from_bitmap(arm['bitmap'], job['full_rows'])
    if len(rows) != arm['rows'] or sha256_text(''.join(f'{i}\n' for i in rows)) != arm['rows_sha256']:
      raise RuntimeError(f'{arm["id"]}: decoded row list differs from its SHA-256 / count')
    if table_sha256(rows, table) != arm['row_table_sha256']:
      raise RuntimeError(f'{arm["id"]}: selected rows\' offsets/sizes differ from the row index')
    path = build_arm(full, table, arm, rows, work)
    rec = dict(rows=len(rows), sha256=sha256_file(path), bytes=path.stat().st_size, uri=arm['uri'])
    if arm.get('recount'):
      rec['recount'] = recount(path, arm, job)
      if rec['recount']['status'] == 'ok' and rec['recount']['over_cap']:
        raise RuntimeError(f'{arm["id"]}: {rec["recount"]["over_cap"]} rows over the {job["cap"]}-token cap on recount: {rec["recount"]}')
    publish(path, arm, work)
    out[arm['id']] = rec
    log(f'BUILD_ARM {arm["id"]} {json.dumps(rec, sort_keys=True)}')
  result = dict(job_sha256=job_sha, full_sha256=job['full_sha256'], arms=out, at=time.time(), launch_id=launch_id,
                script_sha256=sha256_file(__file__))
  tmp = result_path.with_name(result_path.name + '.tmp')
  tmp.write_text(json.dumps(result, sort_keys=True, separators=(',', ':')) + '\n')
  os.replace(tmp, result_path)
  log('LENCAP_BUILD_READY ' + json.dumps(result, sort_keys=True, separators=(',', ':')))


if __name__ == '__main__':
  main()
