"""Checks of the image SFT parquet (build_sft_parquet.py's output) and its bucket marker DATA.json.
System python3, standard library only.

    data_check.py report OUT_DIR ROWS_SHA256 MIN_ROWS MAX_PROMPT MAX_RESPONSE
        the builder's OUT_DIR/report.json against the shards beside it and the gate's limits;
        prints key=value tokens for the result line (rows_in rows_out max_*_tokens shards)
    data_check.py make-marker OUT_DIR DIR_URL HOST          -> DATA.json (the report plus where the shards are)
    data_check.py marker DATA.json ROWS_SHA256 DATA_ROOT_URL MIN_ROWS MAX_PROMPT MAX_RESPONSE   -> prints DIR_URL
    data_check.py local DATA.json LOCAL_DIR
        LOCAL_DIR/report.json is the marker's report and every shard has the SHA-256 report.json lists;
        prints the same key=value tokens as `report`

Each check exits 1 with the reason on stdout. A marker is refused when it was built from another rows file, with other
caps, kept fewer than MIN_ROWS rows, or points outside DATA_ROOT_URL.
"""
import hashlib
import json
from pathlib import Path
import re
import sys
import time


def sha256_file(path):
  digest = hashlib.sha256()
  with open(path, 'rb') as f:
    for block in iter(lambda: f.read(1 << 24), b''):
      digest.update(block)
  return digest.hexdigest()


def check_report(report, rows_sha, min_rows, max_prompt, max_response):
  if report.get('text_only'):
    raise ValueError('a --text-only report: no images and no parquet were written')
  if report.get('rows_sha256') != rows_sha:
    raise ValueError(f"built from rows file {str(report.get('rows_sha256'))[:12]}, not {rows_sha[:12]}")
  if report.get('caps') != {'prompt': max_prompt, 'response': max_response}:
    raise ValueError(f"caps {report.get('caps')} are not prompt {max_prompt}, response {max_response}")
  shards = report.get('shards')
  if not isinstance(shards, list) or not shards:
    raise ValueError('no shards listed')
  for s in shards:
    if not re.fullmatch(r'train-[0-9]{5}\.parquet', str(s.get('path'))) or not re.fullmatch(r'[0-9a-f]{64}', str(s.get('sha256'))):
      raise ValueError(f'bad shard entry {s}')
  rows_out = report.get('rows_out')
  if not isinstance(rows_out, int) or rows_out != sum(s['rows'] for s in shards):
    raise ValueError(f'rows_out {rows_out} is not the sum of the shard rows')
  if rows_out < min_rows:
    raise ValueError(f"{rows_out} rows survive, fewer than {min_rows} (dropped: {report.get('dropped')})")
  if report['max_prompt_tokens'] > max_prompt or report['max_response_tokens'] > max_response:
    raise ValueError(f"max tokens {report['max_prompt_tokens']} / {report['max_response_tokens']} exceed the caps")


def check_shards(report, local):
  for s in report['shards']:
    path = local / s['path']
    got = sha256_file(path) if path.is_file() else 'missing'
    if got != s['sha256']:
      raise ValueError(f"{s['path']} has sha256 {got[:16]}, report.json lists {s['sha256'][:16]}")
  # a train-*.parquet that report.json does not list would be read by anything that globs the directory
  listed = {s['path'] for s in report['shards']}
  extra = sorted(p.name for p in local.glob('train-*.parquet') if p.name not in listed)
  if extra:
    raise ValueError(f'shards not listed in report.json: {extra[:3]}')


def summary(report):
  return (f"rows_in={report['rows_in']} rows_out={report['rows_out']} max_prompt_tokens={report['max_prompt_tokens']} "
          f"max_response_tokens={report['max_response_tokens']} max_total_tokens={report['max_total_tokens']} "
          f"shards={len(report['shards'])}")


def check_marker(marker, rows_sha, root, min_rows, max_prompt, max_response):
  """The directory URL the shards are in, or raises ValueError."""
  if not isinstance(marker, dict) or not isinstance(marker.get('report'), dict):
    raise ValueError('no report in the marker')
  check_report(marker['report'], rows_sha, min_rows, max_prompt, max_response)
  d, root = marker.get('dir'), root.rstrip('/')
  if not isinstance(d, str) or '..' in d or not re.fullmatch(re.escape(root) + r'/[A-Za-z0-9._-]+', d):
    raise ValueError(f'dir {d!r} is not {root}/<attempt>')
  if not re.fullmatch(r'[0-9a-f]{64}', str(marker.get('report_sha256'))):
    raise ValueError('no report_sha256')
  return d


def main(argv):
  cmd = argv[1]
  try:
    if cmd == 'report':
      out = Path(argv[2])
      report = json.loads((out / 'report.json').read_text())
      check_report(report, argv[3], int(argv[4]), int(argv[5]), int(argv[6]))
      check_shards(report, out)
      print(summary(report))
    elif cmd == 'make-marker':
      out = Path(argv[2])
      report = json.loads((out / 'report.json').read_text())
      print(json.dumps(dict(dir=argv[3].rstrip('/'), report=report, report_sha256=sha256_file(out / 'report.json'),
                            host=argv[4], at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())), indent=1, sort_keys=True))
    elif cmd == 'marker':
      print(check_marker(json.loads(Path(argv[2]).read_text()), argv[3], argv[4], int(argv[5]), int(argv[6]), int(argv[7])))
    elif cmd == 'local':
      marker, local = json.loads(Path(argv[2]).read_text()), Path(argv[3])
      got = sha256_file(local / 'report.json') if (local / 'report.json').is_file() else 'missing'
      if got != marker['report_sha256']:
        raise ValueError(f"report.json has sha256 {got[:16]}, the marker lists {marker['report_sha256'][:16]}")
      report = json.loads((local / 'report.json').read_text())
      check_shards(report, local)
      print(summary(report))
    else:
      print(__doc__, file=sys.stderr)
      return 2
  except (ValueError, KeyError, TypeError, OSError) as e:
    print(f'{type(e).__name__}: {e}'[:400])
    return 1
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
