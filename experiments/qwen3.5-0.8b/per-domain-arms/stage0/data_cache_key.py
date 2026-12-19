"""The data cache key (run_stage0.sh build_pack; user 2026-12-18 'save the done one to bucket'): what fetch.py and
splits.py produce depends only on their code, the protocol's model/seed/sets/domains/external, and the staged splits and
items (fetch.py rows fetches the Vero images the staged chart items name). items.py is not in the key: it runs every time.

    python3 data_cache_key.py SRC_DIR     (SRC_DIR = per-domain-arms: stage0/ and runs/{splits,items})
"""
import hashlib
import json
import sys
from pathlib import Path


def key(src):
  src = Path(src)
  h = hashlib.sha256()
  for f in ('fetch.py', 'splits.py'):
    h.update((src / 'stage0' / f).read_bytes())
  p = json.loads((src / 'stage0' / 'protocol.json').read_text())
  h.update(json.dumps({k: p[k] for k in ('model', 'seed', 'sets', 'domains', 'external')}, sort_keys=True).encode())
  for f in sorted((src / 'runs' / 'splits').glob('*.json')):
    h.update(f'{f.parent.name}/{f.name}\0'.encode())
    h.update(f.read_bytes())
  for f in sorted((src / 'runs' / 'items').glob('*.jsonl')):   # the token caps change no download: left out
    h.update(f'{f.parent.name}/{f.name}\0'.encode())
    for line in f.read_text().splitlines():
      if line.strip():
        r = {k: v for k, v in json.loads(line).items() if k not in ('max_new_tokens', 'max_prompt_tokens')}
        h.update(json.dumps(r, sort_keys=True, ensure_ascii=False).encode() + b'\n')
  return h.hexdigest()[:12]


if __name__ == '__main__':
  print(key(sys.argv[1]))
