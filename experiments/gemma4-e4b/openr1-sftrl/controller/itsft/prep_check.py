"""Checks of the converted google/gemma-4-E4B-it start checkpoint, on the TPU host (training runtime venv); writes the record.

controller/itsft/prep_it.sh runs it after the conversion. Every check must pass, else it prints PREP_FAILED <why> and exits 3:
  1. text architecture: config.json's text_config of the IT snapshot equals the base revision's (the training tokenizer directory
     holds the base config.json), except IGNORED keys. The eval converts every checkpoint into the base snapshot's shell
     (eval/convert.py replaces all model.language_model.* tensors; it keeps the vision and audio towers and the unused
     k/v weights of KV-shared layers), so the text model must be the same architecture.
  2. vocabulary: tokenizer.json of the IT snapshot equals the base's in its model (every field but merges: the same token
     ids), added_tokens, normalizer, pre_tokenizer and decoder (embedding rows are indexed by token id). Training and every
     eval tokenize with the base tokenizer, so model.merges and post_processor, which only IT's own tokenizer would use, may
     differ (E4B-it @ ee0ef60 has 253 more merges and its own post_processor; user 2026-11-30): the record lists them.
  3. round trip: eval/convert.py with the IT snapshot as the shell turns the MaxText checkpoint back into HF tensors. This
     script then compares every model.language_model.* tensor of the output with the snapshot's itself (NaN-aware; convert.py's
     own --compare reduces with Python max(), which can skip a NaN): all values finite, and within ROUND_TRIP_TOL (bf16 rounding
     of the conversion's fp32 arithmetic, e.g. norm scales, is allowed; anything larger is a conversion error). convert.py's
     report must have converted tensors and the checkpoint metadata's SHA-256.
The record (one JSON object, a few hundred bytes) carries the checks' results and is what the controller validates.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

# safetensors' flax reader imports JAX here; on worker 0 of a multi-host slice a TPU backend would wait for the other hosts
# (eval/convert.py sets the same for the same reason)
os.environ['JAX_PLATFORMS'] = 'cpu'
SCHEMA = 'itsft-prep-v1'
ROUND_TRIP_TOL = 1 / 64
MIN_FREE_GB = 45   # round trip: about 8 GB of converted text tensors plus a 16 GB copy of the snapshot, with margin
IGNORED = {'torch_dtype', 'dtype', 'use_cache', 'transformers_version'}
TOKENIZER_KEYS = ('added_tokens', 'normalizer', 'pre_tokenizer', 'decoder')   # must equal the base's, as must model (but merges)
TOKENIZER_UNUSED = ('model.merges', 'post_processor')   # only IT's own tokenizer would use these: recorded when they differ


class Failed(Exception):
  pass


def sha256_file(path):
  digest = hashlib.sha256()
  with open(path, 'rb') as f:
    for block in iter(lambda: f.read(1 << 24), b''):
      digest.update(block)
  return digest.hexdigest()


def text_config(path):
  cfg = json.loads(Path(path).read_text())
  return cfg.get('text_config', cfg), cfg.get('architectures')


def config_diff(it_path, base_path):
  """Keys of text_config that differ (IGNORED left out), and whether the architectures differ."""
  (it, it_arch), (base, base_arch) = text_config(it_path), text_config(base_path)
  keys = sorted(k for k in set(it) | set(base) if k not in IGNORED and it.get(k) != base.get(k))
  return keys, it_arch != base_arch


def vocab_problem(tok):
  """Why a parsed tokenizer.json has no usable vocabulary (a non-empty token -> id object, distinct non-negative int ids),
  or None."""
  model = tok.get('model') if isinstance(tok, dict) else None
  vocab = model.get('vocab') if isinstance(model, dict) else None
  if not isinstance(vocab, dict) or not vocab:
    return 'no token -> id vocabulary object'
  ids = list(vocab.values())
  if not all(type(i) is int and i >= 0 for i in ids):   # type(): True == 1 and 0.0 == 0 must not match int ids
    return 'vocabulary ids are not non-negative integers'
  if len(set(ids)) != len(ids):
    return 'vocabulary ids repeat'
  return None


def tokenizer_relation(it_path, base_path):
  """(relation, differing sections): ('identical', []) for the same bytes; ('vocabulary', d) when only TOKENIZER_UNUSED
  sections differ (d lists them, possibly empty); (None, d) when any other section differs or either side has no usable
  vocabulary."""
  it, base = json.loads(Path(it_path).read_text()), json.loads(Path(base_path).read_text())
  bad = [f'{name}: {vocab_problem(t)}' for name, t in (('IT', it), ('base', base)) if vocab_problem(t)]
  if bad:
    return None, bad
  if sha256_file(it_path) == sha256_file(base_path):
    return 'identical', []
  def same(a, b, key):   # an omitted field is not an explicit null; JSON text tells 3 from 3.0 and true from 1
    return (key in a) == (key in b) and (key not in a or json.dumps(a[key], sort_keys=True) == json.dumps(b[key], sort_keys=True))

  differs = [k for k in TOKENIZER_KEYS if not same(it, base, k)]
  it_model, base_model = it['model'], base['model']
  differs += [f'model.{k}' for k in sorted(set(it_model) | set(base_model)) if not same(it_model, base_model, k)]
  if not same(it, base, 'post_processor'):
    differs.append('post_processor')
  return ('vocabulary' if all(d in TOKENIZER_UNUSED for d in differs) else None), differs


def converted_line(stdout):
  lines = [line for line in stdout.splitlines() if line.startswith('CONVERTED ')]
  if not lines:
    raise Failed('round trip: convert.py printed no CONVERTED line')
  return json.loads(lines[-1][len('CONVERTED '):])


def round_trip_ok(report):
  diff = report.get('max_abs_diff')
  if not isinstance(report.get('converted'), int) or report['converted'] <= 0:
    return False, 'round trip converted no tensors'
  if report.get('nonfinite') != 0:
    return False, f'round trip has {report.get("nonfinite")} tensors with non-finite values or differences'
  if not isinstance(diff, (int, float)) or not 0 <= diff <= ROUND_TRIP_TOL:   # NaN fails both comparisons
    return False, f'round trip max_abs_diff {diff} exceeds {ROUND_TRIP_TOL} (worst {report.get("worst")})'
  if not isinstance(report.get('checkpoint_metadata_sha256'), str) or len(report['checkpoint_metadata_sha256']) != 64:
    return False, 'convert.py reported no checkpoint metadata sha256'
  return True, ''


def compare_text(out, snapshot, framework='flax'):
  """(tensors, nonfinite, max |diff|, worst 3) over model.language_model.* of out against the snapshot, NaN-aware. framework:
  safetensors' reader ('flax' reads bf16; tests pass 'numpy' with float32 files)."""
  import numpy as np  # pylint: disable=import-outside-toplevel
  from safetensors import safe_open  # pylint: disable=import-outside-toplevel

  def shards(d):
    index = Path(d) / 'model.safetensors.index.json'
    if index.exists():
      weight_map = json.loads(index.read_text())['weight_map']
    else:
      with safe_open(str(Path(d) / 'model.safetensors'), framework=framework) as s:
        weight_map = {name: 'model.safetensors' for name in s.keys()}
    return {n: f for n, f in weight_map.items() if n.startswith('model.language_model.')}

  new_map, ref_map = shards(out), shards(snapshot)
  if set(new_map) != set(ref_map):
    raise Failed(f'round trip text tensor names differ: {sorted(set(new_map) ^ set(ref_map))[:5]}')
  count = nonfinite = 0
  worst = []
  for shard in sorted(set(ref_map.values())):
    names = [n for n, f in ref_map.items() if f == shard]
    with safe_open(str(Path(snapshot) / shard), framework=framework) as ref_file:
      for name in names:
        with safe_open(str(Path(out) / new_map[name]), framework=framework) as new_file:
          new = np.asarray(new_file.get_tensor(name), dtype=np.float32)
        ref = np.asarray(ref_file.get_tensor(name), dtype=np.float32)
        if new.shape != ref.shape:
          raise Failed(f'round trip shape of {name}: {new.shape} vs {ref.shape}')
        count += 1
        d = np.abs(new - ref)
        if not (np.isfinite(new).all() and np.isfinite(d).all()):
          nonfinite += 1
          continue
        worst.append((float(d.max()) if d.size else 0.0, name))
  worst.sort(reverse=True)
  return count, nonfinite, (worst[0][0] if worst else 0.0), worst[:3]


def main(argv=None):
  ap = argparse.ArgumentParser()
  for name in ('--recipe', '--it', '--tokenizer', '--checkpoint', '--convert', '--maxtext', '--work', '--out'):
    ap.add_argument(name, required=True)
  args = ap.parse_args(argv)
  try:
    recipe = json.loads(Path(args.recipe).read_text())
    it, tok, work = Path(args.it), Path(args.tokenizer), Path(args.work)
    if args.checkpoint != f'{recipe["base_checkpoint"]}/0/items':
      raise Failed(f'checkpoint {args.checkpoint} is not the recipe base_checkpoint/0/items')
    keys, arch = config_diff(it / 'config.json', tok / 'config.json')
    if keys or arch:
      raise Failed(f'text config differs from the base: keys {keys[:12]}, architectures differ: {arch}')
    relation, tokenizer_differs = tokenizer_relation(it / 'tokenizer.json', tok / 'tokenizer.json')
    if relation is None:
      blocking = [d for d in tokenizer_differs if d not in TOKENIZER_UNUSED]
      raise Failed(f'tokenizer.json vocabulary differs from the base tokenizer in {blocking[:8]}')
    out = work / 'round-trip'
    leftovers = (out, Path(f'{out}.hf-tmp'), Path(f'{out}.staging'))
    for d in leftovers:   # an interrupted earlier attempt's output goes before the space check
      shutil.rmtree(d, ignore_errors=True)
    free_gb = shutil.disk_usage(work).free / 2**30
    if free_gb < MIN_FREE_GB:
      raise Failed(f'disk: {free_gb:.0f} GB free < {MIN_FREE_GB} GB for the round trip')
    try:
      r = subprocess.run([sys.executable, '-u', args.convert, '--checkpoint', args.checkpoint, '--base-model', str(it), '--out',
                          str(out), '--maxtext', args.maxtext], capture_output=True, text=True, timeout=3 * 3600)
      if r.returncode:
        raise Failed(f'round trip: convert.py exited {r.returncode}: {(r.stderr or r.stdout)[-300:]}')
      report = converted_line(r.stdout)
      tensors, nonfinite, diff, worst = compare_text(out, it)
      report.update(compared=tensors, nonfinite=nonfinite, max_abs_diff=diff, worst=worst)
    finally:
      for d in leftovers:
        shutil.rmtree(d, ignore_errors=True)
    ok, why = round_trip_ok(report)
    if not ok:
      raise Failed(why)
    record = dict(schema=SCHEMA, repo=recipe['it']['repo'], revision=recipe['it']['revision'], checkpoint=args.checkpoint,
                  config_sha256=sha256_file(it / 'config.json'), tokenizer=relation, tokenizer_differs=tokenizer_differs,
                  round_trip=dict(converted=report['converted'], compared=report['compared'], nonfinite=report['nonfinite'],
                                  max_abs_diff=report['max_abs_diff'],
                                  kept_from_snapshot=report.get('kept_from_snapshot'),
                                  kept_kv_shared_unused=report.get('kept_kv_shared_unused'),
                                  checkpoint_metadata_sha256=report.get('checkpoint_metadata_sha256')),
                  at=int(time.time()))
    Path(args.out).write_text(json.dumps(record, sort_keys=True))
    print('PREP_CHECK_OK', flush=True)
    return 0
  except Failed as e:
    print(f'PREP_FAILED {str(e)[:600]}', flush=True)
    return 3
  except Exception as e:  # pylint: disable=broad-except
    print(f'PREP_FAILED {type(e).__name__}: {str(e)[:500]}', flush=True)
    return 3


if __name__ == '__main__':
  sys.exit(main())
