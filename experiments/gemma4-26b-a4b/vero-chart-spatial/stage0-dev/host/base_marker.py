"""CONVERTED.json of the multimodal Gemma 4 26B-A4B base conversion (system python3, standard library only).

    base_marker.py make  PIN.json ITEMS_URL MAXTEXT_TARBALL_SHA256 MEASURE.json HOST SETTINGS CONVERT_ARG...  -> the marker JSON
    base_marker.py check MARKER.json PIN.json BASE_ROOT_URL SETTINGS              -> prints the checkpoint's items URL
    base_marker.py show  MARKER.json                                    -> key=value tokens for the step's result line

SETTINGS is common.sh's S0_BASE_SETTINGS: "key=value key=value ...", how the base is converted (model, multimodal,
scan_layers, save dtype, load method, checkpoint sharding and storage format).

The marker is written create-once after the conversion's commit record exists. It names the checkpoint
(<BASE_ROOT>/<attempt>/0/items) and records what made it: the snapshot's per-file SHA-256 (the pin), the conversion
settings, the MaxText tarball, the converter arguments, the host, the conversion's wall time and memory. `check`
refuses a marker of another revision, another file set, a text-only conversion, other conversion settings, or a
checkpoint outside BASE_ROOT (exit 1, reason on stdout).
"""
import json
import re
import sys
import time

MODEL = 'gemma4-26b'


def parse_settings(text):
  """{key: value} of "key=value key=value ..."."""
  out = {}
  for token in text.split():
    key, sep, value = token.partition('=')
    if not sep or not key or key in out:
      raise ValueError(f'bad conversion settings {text!r}')
    out[key] = value
  if out.get('model_name') != MODEL or out.get('use_multimodal') != 'true':
    raise ValueError(f'the settings are not a multimodal {MODEL} conversion: {text!r}')
  return out


def make(pin, items, maxtext_sha, measure, host, settings, args):
  return dict(repo=pin['repo'], revision=pin['revision'], model=MODEL, use_multimodal=True, settings=parse_settings(settings),
              items=items, snapshot_files=pin['files'], maxtext_tarball_sha256=maxtext_sha,
              converter='maxtext.checkpoint_conversion.to_maxtext', converter_args=list(args), host=host,
              at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), convert_s=measure['wall_s'],
              rss_peak_gb=measure['rss_peak_gb'], host_used_peak_gb=measure['host_used_peak_gb'],
              mem_total_gb=measure['mem_total_gb'])


def check(marker, pin, root, settings):
  """The items URL, or raises ValueError with the reason."""
  if not isinstance(marker, dict):
    raise ValueError('not a JSON object')
  for key in ('repo', 'revision'):
    if marker.get(key) != pin[key]:
      raise ValueError(f'{key} {marker.get(key)!r} is not {pin[key]!r}')
  if marker.get('model') != MODEL or marker.get('use_multimodal') is not True:
    raise ValueError(f'model {marker.get("model")!r} use_multimodal {marker.get("use_multimodal")!r}: not a multimodal {MODEL}')
  if marker.get('snapshot_files') != pin['files']:
    raise ValueError('snapshot file hashes differ from the pin')
  want, have = parse_settings(settings), marker.get('settings')
  if have != want:
    have = have if isinstance(have, dict) else {}
    diff = sorted(k for k in set(want) | set(have) if want.get(k) != have.get(k))
    raise ValueError('converted with other settings: ' + ', '.join(f'{k}={have.get(k)} (wanted {want.get(k)})' for k in diff))
  items = marker.get('items')
  root = root.rstrip('/')
  if (not isinstance(items, str) or not re.fullmatch(r'gs://[A-Za-z0-9_./-]+', items) or '..' in items
      or not re.fullmatch(re.escape(root) + r'/[A-Za-z0-9._-]+/0/items', items)):
    raise ValueError(f'items {items!r} is not {root}/<attempt>/0/items')
  return items


def main(argv):
  cmd = argv[1]
  if cmd == 'make':
    pin = json.load(open(argv[2]))
    print(json.dumps(make(pin, argv[3], argv[4], json.load(open(argv[5])), argv[6], argv[7], argv[8:]), indent=1, sort_keys=True))
    return 0
  if cmd == 'check':
    try:
      print(check(json.load(open(argv[2])), json.load(open(argv[3])), argv[4], argv[5]))
    except (ValueError, KeyError, OSError) as e:
      print(f'{type(e).__name__}: {e}'[:300])
      return 1
    return 0
  if cmd == 'show':
    m = json.load(open(argv[2]))
    print(' '.join(f'{k}={m.get(k)}' for k in ('items', 'convert_s', 'rss_peak_gb', 'host_used_peak_gb', 'mem_total_gb'))
          + f" maxtext={str(m.get('maxtext_tarball_sha256'))[:12]} converted_at={m.get('at')}")
    return 0
  print(__doc__, file=sys.stderr)
  return 2


if __name__ == '__main__':
  sys.exit(main(sys.argv))
