"""SFT files for the r sweep at one budget B, with a new full permutation of the rows every epoch (user 2026-12-13
"Reshuffle every epoch"; design doc "OLMicro SFT-then-RLVR under a label budget", Decision 2026-12-13).

For each SFT share r: the k = rB rows are the first k lines of POOL/sft-b{B}-r1.jsonl (a pool prefix, so the source mix
holds to within about one row per source). Epoch e (1-based) orders them by sha256(f"{seed + e - 1}:" + line) (ties by
position), a full permutation that anyone can recompute from the rows alone, and trains on its first n = 128 * (k // 128)
rows: each epoch drops the last partial batch of its own permutation (k - n rows, drawn anew each epoch, as a reshuffling
loader with drop_last does; summary.json counts the rows every epoch dropped, 0 in the 2026-12-13 build), so every epoch
ends exactly at its epoch save. The file holds the EPOCHS trained
blocks of n rows back to back, then the k - n rows the last epoch dropped: never trained (training stops after
EPOCHS * (k // 128) updates), they keep the stream from running dry at the cap and make the last block plus the tail a full
permutation. run_sft.py reads the file once (recipe "epochs_in_file": true, MaxText num_epoch=1 with shuffling off), so
its resume skip replays the same rows; MaxText's own enable_data_shuffling would only mix rows within a 1,000-row
buffer, since it streams the JSONL.

Writes OUT/sft-b{B}-r{100r:03d}-ep{EPOCHS}.jsonl for each r (refuses to overwrite) and OUT/summary.json.

  python3 -I build_reshuffled_sft.py POOL_DIR OUT_DIR [--budget 20000] [--shares 0.25 0.5 0.75 1] [--epochs 3] [--seed 42]
"""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

BATCH = 128


def sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
      h.update(chunk)
  return h.hexdigest()


def epoch_order(lines, seed):
  """Positions of lines sorted by sha256(f'{seed}:' + line), ties by position."""
  prefix = f'{seed}:'.encode()
  return sorted(range(len(lines)), key=lambda i: (hashlib.sha256(prefix + lines[i]).digest(), i))


def corr(order):
  """Pearson correlation between a row's pool position and its position in this epoch (about 0 for a full shuffle)."""
  n = len(order)
  pos = [0] * n
  for at, i in enumerate(order):
    pos[i] = at
  mean = (n - 1) / 2
  var = sum((i - mean) ** 2 for i in range(n))
  return sum((i - mean) * (pos[i] - mean) for i in range(n)) / var


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('pool')
  ap.add_argument('out')
  ap.add_argument('--budget', type=int, default=20000)
  ap.add_argument('--shares', nargs='+', default=['0.25', '0.5', '0.75', '1'])
  ap.add_argument('--epochs', type=int, default=3)
  ap.add_argument('--seed', type=int, default=42)
  a = ap.parse_args()
  if a.epochs < 1:
    raise SystemExit('--epochs must be at least 1')
  pool_dir = Path(a.pool)
  manifest = json.loads((pool_dir / 'manifest.json').read_text())
  src_name = f'sft-b{a.budget}-r1.jsonl'
  src = pool_dir / src_name
  if sha256(src) != manifest['files'][src_name]:
    raise RuntimeError(f'{src_name} differs from the pool manifest')
  data = src.read_bytes()
  if not data.endswith(b'\n'):
    raise RuntimeError(f'{src_name} does not end in a newline')
  lines = data[:-1].split(b'\n')
  if len(lines) != a.budget:
    raise RuntimeError(f'{src_name} has {len(lines)} lines, expected {a.budget}')
  if len(set(lines)) != len(lines):
    raise RuntimeError(f'{src_name} repeats a line')
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  seeds = [a.seed + e for e in range(a.epochs)]
  files = {}
  for share in a.shares:
    r = Fraction(share)
    if not 0 < r <= 1 or (r * a.budget).denominator != 1 or (r * 100).denominator != 1:
      raise SystemExit(f'share {share}: need 0 < r <= 1 with r * B and 100 r integers')
    k = int(r * a.budget)
    rows = lines[:k]
    orders = [epoch_order(rows, s) for s in seeds]
    for e, order in enumerate(orders):
      if sorted(order) != list(range(k)):
        raise RuntimeError(f'r={share} epoch {e + 1}: not a permutation')
    if a.epochs > 1 and any(orders[e] == orders[f] for e in range(a.epochs) for f in range(e)):
      raise RuntimeError(f'r={share}: two epochs share one order')
    per_epoch = k // BATCH
    n = per_epoch * BATCH
    if n == 0:
      raise SystemExit(f'share {share}: fewer than {BATCH} rows')
    blocks = [order[:n] for order in orders] + [orders[-1][n:]]   # trained blocks, then the last epoch's dropped rows
    dst = out / f'sft-b{a.budget}-r{int(r * 100):03d}-ep{a.epochs}.jsonl'
    with open(dst, 'xb') as f:   # never overwrite a built file
      for block in blocks:
        if block:
          f.write(b'\n'.join(rows[i] for i in block) + b'\n')
    check = dst.read_bytes()[:-1].split(b'\n')   # read back
    trained = [check[e * n:(e + 1) * n] for e in range(a.epochs)]
    if len(check) != a.epochs * n + k - n or any(t != [rows[i] for i in o[:n]] for t, o in zip(trained, orders)) \
        or sorted(trained[-1] + check[a.epochs * n:]) != sorted(rows):
      raise RuntimeError(f'{dst.name}: written blocks differ from the epoch orders of the first {k} rows')
    dropped = [set(o[n:]) for o in orders]
    files[dst.name] = dict(
        share=str(r), training_rows=k, epochs=a.epochs, rows_per_epoch=n, dropped_per_epoch=k - n,
        file_rows=a.epochs * n + k - n, untrained_tail_rows=k - n, seeds=seeds, updates_per_epoch=per_epoch,
        updates=per_epoch * a.epochs, rows_never_trained=len(set.intersection(*dropped)),
        corr_pool_position=[round(corr(o), 4) for o in orders], sha256=sha256(dst), bytes=dst.stat().st_size)
    print(json.dumps({dst.name: files[dst.name]}), flush=True)
  summary = dict(pool=str(pool_dir), source=src_name, source_sha256=manifest['files'][src_name], budget=a.budget,
                 order='epoch e (1-based): rows sorted by sha256(f"{seed + e - 1}:" + line bytes without newline), ties by '
                       'position; the file holds each epoch\'s first 128 * (k // 128) rows back to back, then the rows the '
                       'last epoch dropped (never trained)', files=files)
  with open(out / 'summary.json', 'x') as f:
    f.write(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
  main()
