"""OLMicro science SFT data: the E4B science SFT set (experiments/scp116k-science/runs/sft-v1/train.jsonl, 4,096 SCP-116K
R1 rows in the shared format) made safe for OLMicro's 17,408-token SFT length (user 2026-12-06 'do the science run with
olmicro', answering 'Science SFT of OLMicro').

The rows already use data/prompts/SHARED_FORMAT.md (same system prompt as olmicro-pool-v1), so they are used unchanged:
  1. drop rows longer than 17,408 OLMicro tokens (SFT max_target_length; MaxText would truncate the <|endoftext|>),
     measured exactly as build_pool.py does (no 1,024-token prompt limit: that one is for RL's max_prefill only);
  2. keep the first multiple of 128 (the global batch) in file order, so epoch ends stay exact (MaxText repeats the
     data before batching, as experiments/scp116k-science/build_sft.py notes); the file order is the E4B build's.
Writes OUT/sft-scp116k-r1.jsonl and OUT/summary.json (counts, sha256 of input and output, dropped keys).

  uv run --no-project --with 'tokenizers>=0.22' --with jinja2 python -I build_science.py TOKENIZER_JSON OUT
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / 'data/prompts'))
import shared_format as fmt  # noqa: E402

SRC = REPO / 'experiments/scp116k-science/runs/sft-v1/train.jsonl'
SRC_SHA256 = '1cde84e64e4913c3111b8f4ae12a372cb6904604d0b277295b8be8d94e9a26fd'
MAX_LEN, BATCH = 17408, 128


def sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
      h.update(chunk)
  return h.hexdigest()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('tokenizer')
  ap.add_argument('out')
  a = ap.parse_args()
  from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
  if sha256(SRC) != SRC_SHA256:
    raise RuntimeError(f'{SRC} is not the E4B science set {SRC_SHA256[:12]}')
  tok = Tokenizer.from_file(a.tokenizer)
  if tok.token_to_id('<|endoftext|>') != 100257:
    raise RuntimeError('not the OLMicro tokenizer')
  kept, dropped = [], []
  lines = SRC.read_text().splitlines()
  for i, line in enumerate(lines):
    m = json.loads(line)['messages']
    if [x['role'] for x in m] != ['system', 'user', 'assistant']:
      raise RuntimeError(f'row {i}: roles {[x["role"] for x in m]}')
    full = len(tok.encode(fmt.render(m[1]['content'], m[2]['content'], system=m[0]['content'], tokens=fmt.OLMICRO),
                          add_special_tokens=False).ids)
    if full > MAX_LEN:
      dropped.append(dict(row=i, tokens=full, reason='longer than 17,408 OLMicro tokens'))
      continue
    kept.append(line)
  n = len(kept) - len(kept) % BATCH
  if n == 0:
    raise RuntimeError('no full batch left')
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  dst = out / 'sft-scp116k-r1.jsonl'
  with open(dst, 'x') as f:   # never overwrite a built file
    f.write('\n'.join(kept[:n]) + '\n')
  summary = dict(source=str(SRC.relative_to(REPO)), source_sha256=SRC_SHA256, source_rows=len(lines), dropped=dropped,
                 trimmed_to_batch_multiple=len(kept) - n, rows=n, updates_per_epoch=n // BATCH,
                 max_len=MAX_LEN, train_jsonl_sha256=sha256(dst))
  (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
  print(json.dumps({k: v for k, v in summary.items() if k != 'dropped'} | {'dropped': len(dropped)}))


if __name__ == '__main__':
  main()
