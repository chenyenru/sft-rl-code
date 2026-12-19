"""Step `pdata`: the checks a profile's data build adds to data_check.py's, its marker, and the build lease (system
python3, standard library only; host/pdata.sh runs it with `python3 -I`).

    pdata_check.py report OUT_DIR NUM_SHARDS EXCLUDE_SHA256|-
        the builder's report.json (data_check.py `report` has checked the rest): exactly NUM_SHARDS shards of equal
        rows (rows_per_shard), and, unless '-', a test set excluded whose parquet had that sha256. Prints key=value
        tokens: num_shards rows_per_shard trimmed test_rows_dropped test_by_image test_by_question
    pdata_check.py make-marker OUT_DIR DIR_URL HOST ATTEMPT LEASE_GENERATION   -> DATA.json on stdout: data_check.py's
        marker (dir, report, report_sha256, host, at) plus shard_bytes {shard: bytes}, the build's attempt and lease
    pdata_check.py marker DATA.json NUM_SHARDS EXCLUDE_SHA256|-          the same report checks on a marker's report
    pdata_check.py need-gb DATA.json                                     GB a local copy of the shards takes (rounded up)
    pdata_check.py top NAMES_FILE                                        the newest lease generation (0: none)
    pdata_check.py lease NOW STALE_S TOP_LEASE.json NAMES_FILE
        NAMES_FILE lists the objects in the data root's lease/ prefix, one name per line: LEASE-<n>.json (generation n of
        the build lease, created create-once, holding {attempt, host, t}), hb-<n>-<unix time> (its holder's heartbeats),
        end-<n> (its holder exited). TOP_LEASE.json is the newest LEASE's own content (a missing file when there is no
        lease). Prints "take <n+1>" when the newest generation n is absent (n = 0), ended, or stale (its latest start or
        heartbeat at least STALE_S old), else "live <n> <attempt> <age_s>". Names of another form are ignored.

Each check exits 1 with the reason on stdout.
"""
import json
import math
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))   # -I leaves this folder off sys.path
import data_check  # noqa: E402  pylint: disable=wrong-import-position

LEASE = re.compile(r'LEASE-([1-9][0-9]{0,8})\.json')
BEAT = re.compile(r'hb-([1-9][0-9]{0,8})-([0-9]{9,11})')
END = re.compile(r'end-([1-9][0-9]{0,8})')


def check_build(report, num_shards, exclude_sha):
  """Tokens for the result line, or ValueError: equal shards, the expected count, the test set excluded."""
  shards = report.get('shards') or []
  per = report.get('rows_per_shard')
  if report.get('num_shards') != num_shards or len(shards) != num_shards:
    raise ValueError(f"{len(shards)} shards (report num_shards {report.get('num_shards')}), the profile wants {num_shards}")
  if not isinstance(per, int) or per <= 0 or any(s.get('rows') != per for s in shards):
    raise ValueError(f'shards of unequal rows (rows_per_shard {per}): {sorted({s.get("rows") for s in shards})[:4]}')
  ex = report.get('exclude_test')
  if exclude_sha != '-':
    if not isinstance(ex, dict) or ex.get('sha256') != exclude_sha:
      raise ValueError(f"the build excluded {('a test parquet ' + str(ex.get('sha256'))[:12]) if isinstance(ex, dict) else 'no test set'}, "
                       f'not the pinned one {exclude_sha[:12]}')
  elif ex is not None:
    raise ValueError('the build excluded a test set the profile does not name')
  dropped = report.get('dropped') or {}
  tokens = [f'num_shards={len(shards)}', f'rows_per_shard={per}', f"trimmed={dropped.get('trimmed for equal shards', 0)}"]
  if isinstance(ex, dict):
    tokens += [f"test_rows_dropped={ex.get('rows_dropped')}", f"test_by_image={ex.get('matched_image')}",
               f"test_by_question={ex.get('matched_question')}"]
  return tokens


def names_of(lines):
  return [l.strip().rstrip('/').rsplit('/', 1)[-1] for l in lines if l.strip()]


def top_generation(names):
  """The newest lease generation among the names (0 when there is none)."""
  return max((int(m.group(1)) for m in (LEASE.fullmatch(n) for n in names) if m), default=0)


def lease_state(names, top, now, stale_s):
  """('take', n + 1) or ('live', n, attempt, age) for the newest generation n; top is LEASE-<n>.json's content."""
  n = top_generation(names)
  if n == 0 or any(END.fullmatch(x) and int(END.fullmatch(x).group(1)) == n for x in names):
    return ('take', n + 1)
  if not isinstance(top, dict) or not isinstance(top.get('t'), int):
    raise ValueError(f'LEASE-{n}.json does not hold its start time')
  latest = max([top['t']] + [int(m.group(2)) for m in (BEAT.fullmatch(x) for x in names) if m and int(m.group(1)) == n])
  if now - latest >= stale_s:
    return ('take', n + 1)
  return ('live', n, str(top.get('attempt', '?')), max(0, now - latest))


def main(argv):
  cmd = argv[1] if len(argv) > 1 else ''
  try:
    if cmd == 'report':
      report = json.loads((Path(argv[2]) / 'report.json').read_text())
      print(' '.join(check_build(report, int(argv[3]), argv[4])))
    elif cmd == 'make-marker':
      out = Path(argv[2])
      report = json.loads((out / 'report.json').read_text())
      marker = dict(dir=argv[3].rstrip('/'), report=report, report_sha256=data_check.sha256_file(out / 'report.json'), host=argv[4],
                    shard_bytes={s['path']: (out / s['path']).stat().st_size for s in report['shards']}, attempt=argv[5],
                    lease=int(argv[6]),
                    at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
      print(json.dumps(marker, indent=1, sort_keys=True))
    elif cmd == 'marker':
      marker = json.loads(Path(argv[2]).read_text())
      print(' '.join(check_build(marker.get('report') or {}, int(argv[3]), argv[4])))
    elif cmd == 'need-gb':
      marker = json.loads(Path(argv[2]).read_text())
      sizes = marker.get('shard_bytes')
      if not isinstance(sizes, dict) or set(sizes) != {s['path'] for s in marker['report']['shards']}:
        raise ValueError('the marker does not list the size of every shard')
      print(math.ceil((sum(int(v) for v in sizes.values()) + (1 << 20)) / 1e9))
    elif cmd == 'top':
      print(top_generation(names_of(Path(argv[2]).read_text().splitlines())))
    elif cmd == 'lease':
      names = names_of(Path(argv[5]).read_text().splitlines())
      top = json.loads(Path(argv[4]).read_text()) if Path(argv[4]).is_file() else None
      print(' '.join(map(str, lease_state(names, top, int(argv[2]), int(argv[3])))))
    else:
      print(__doc__, file=sys.stderr)
      return 2
  except (ValueError, KeyError, TypeError, OSError) as e:
    print(f'{type(e).__name__}: {e}'[:400])
    return 1
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
