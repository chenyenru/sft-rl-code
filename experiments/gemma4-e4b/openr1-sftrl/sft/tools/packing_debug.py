"""Debug the failed packing isolation test: where do packed and unpacked log-probs differ, and why?

packing_test.py (random init, float32) found per-token |delta log p| up to 4.5 between the packed and unpacked copy of
the same example, for examples that were first in their packed row as well as for later ones. This script separates
the explanations. It runs on a TPU host like packing_test.py, with the same positional arguments, and builds the
model once per mode (weights x attention kernel):

  --weights PATH          also run with the real base checkpoint (an Orbax items dir, read in-region by the host)
  --kernels flash,dot_product

Checks in every mode:
  determinism   the same unpacked batch twice (expect exactly 0)
  roll          unpacked rows rolled by one inside the batch: row order and device placement (expect float noise)
  grain         grain-packed vs unpacked, per example, split into first-in-row and later-in-row. Only examples whose
                trained offsets, target ids and positions agree are compared; the others are counted. Also: where
                each example's largest delta sits, its deltas over the first and last tenths of its trained tokens,
                missing and duplicate examples, non-finite values
  manual        hand-built rows from pairs of unpacked examples A, B (each keeps its own shifted targets):
                  vs_unpacked   [A | B | pad] with segments 1, 2 and positions restarting: A and B vs their unpacked
                                log-probs (isolation without grain's packer; the batch differs, so roll bounds noise)
                The rest change ONE row's content and hold shapes, positions, segments and the other rows fixed:
                  seg_future    [A | B] vs [A | B']: A must not move (B' = B's tokens shuffled)
                  seg_past      [A | B] vs [A' | B]: B must not move (segment isolation)
                  merged_future [A B] vs [A B'] in one segment, positions running on: A must not move (causality)
                  merged_past   [A B] vs [A' B] in one segment: B must move (leak control: the test can see a leak)

Each mode prints PACKING_DEBUG_MODE {json} when it ends, so a crash keeps the earlier modes. The last line is
PACKING_DEBUG {json} with every mode, kept under ~3.5 KB.

Usage (on the host): python packing_debug.py <src> <runtime> <sample.jsonl> [--len 4096] [--weights gs://.../0/items]
                     [--kernels flash,dot_product]
"""
import json, os, sys, time, traceback
from pathlib import Path

ARGS = sys.argv[1:]


def opt(name, default=None):
  return ARGS[ARGS.index(name) + 1] if name in ARGS else default


src, runtime, sample = (Path(x) for x in ARGS[:3])
L = int(opt('--len', 4096))
WEIGHTS = opt('--weights')
KERNELS = opt('--kernels', 'flash,dot_product').split(',')
exp = src / 'experiments/gemma4-e4b/openr1-sftrl'
sys.path[:0] = [str(src / 'data/prompts')]
RECIPE = json.loads((exp / 'sft/recipe.json').read_text())
SWEEP = json.loads((exp / 'sft/sweep.json').read_text())
tok_dir = runtime / f'tokenizer-{SWEEP["model_revision"]}'
out = Path(os.environ.get('HOME', '/tmp')) / 'e4b-dump/out-packing-debug'
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from flax import nnx  # noqa: E402
from flax import linen as nn  # noqa: E402
from maxtext.configs import pyconfig  # noqa: E402
from maxtext.utils import maxtext_utils, model_creation_utils  # noqa: E402
from maxtext.input_pipeline.input_pipeline_interface import create_data_iterator  # noqa: E402
from maxtext.common.data_loader import DataLoader  # noqa: E402


def config(packing, kernel='flash', weights=None):
  # Single host: no distributed init (jax is already initialized by jax.device_count() below). MaxText refuses to
  # load a checkpoint with checkpointing disabled; nothing is ever saved here.
  override = dict(learning_rate=3e-5, num_epoch=1, steps=100, learning_rate_schedule_steps=100, checkpoint_period=1000,
                  gradient_clipping_threshold=0.0, gradient_accumulation_steps=1, ici_fsdp_parallelism=jax.device_count(),
                  ici_tensor_parallelism=1, per_device_batch_size=1.0, tokenizer_path=str(tok_dir), tokenizer_type='huggingface',
                  chat_template_path=str(src / 'data/prompts/chat_template.jinja'), hf_train_files=str(sample),
                  base_output_directory=str(out), run_name=f'packing-debug-{packing}-{kernel}', async_checkpointing='false',
                  grain_worker_count=0, jax_cache_dir=str(out / 'jax-cache'), enable_checkpointing='true' if weights else 'false',
                  skip_jax_distributed_system='true', max_target_length=L, packing=str(packing).lower(), dtype='float32',
                  weight_dtype='float32', remat_policy='full', num_vocab_tiling=1, attention=kernel)
  if weights:
    override['load_parameters_path'] = weights
  base = [a for a in RECIPE['maxtext_args'] if a.split('=', 1)[0] not in override]
  argv = ['packing_debug', str(src / 'third_party/maxtext/src/maxtext/configs/post_train/sft.yml')] + base + \
         [f'{k}={v}' for k, v in override.items()]
  return pyconfig.initialize_pydantic(argv)


LOADER_STOP = {}


def batches(cfg, mesh, name):
  loader = DataLoader(cfg, mesh, create_data_iterator(cfg, mesh)[0], goodput_recorder=None)
  got = []
  while len(got) < 512:   # the whole sample on any host (400 examples = 100 unpacked batches on a 4-device host)
    try:
      with jax.set_mesh(mesh):
        b = loader.load_next_batch()
    except Exception as e:  # pylint: disable=broad-except   the iterator ends with an exception at the end of the data
      LOADER_STOP[name] = f'{type(e).__name__}: {str(e)[:100]}'
      print(f'{name} loader stopped:', LOADER_STOP[name])
      break
    b = {k: np.asarray(jax.device_get(v)) for k, v in b.items()}
    if not (b['targets_segmentation'] > 0).any():
      LOADER_STOP[name] = 'empty batch'
      break
    got.append(b)
  return got


def r3(x):
  """3 significant digits; a non-finite value becomes the string 'nonfinite' so the result stays strict JSON."""
  if x is None:
    return None
  return float(f'{x:.3g}') if np.isfinite(x) else 'nonfinite'


def st(xs):
  """n, max, median, min over finite values; non-finite ones are counted apart."""
  xs = [x for x in xs if x is not None]
  if not xs:
    return dict(n=0)
  a = np.asarray(xs, dtype=np.float64)
  fin = a[np.isfinite(a)]
  out = dict(n=len(xs), nonfinite=int(len(a) - len(fin)))
  if len(fin):
    out.update(max=r3(fin.max()), med=r3(np.median(fin)), min=r3(fin.min()))
  return out


def maxdiff(a, b):
  """Largest |a - b|; inf when either side has a non-finite value (so NaN never hides as 'small')."""
  if not (np.isfinite(a).all() and np.isfinite(b).all()):
    return float('inf')
  return float(np.abs(a - b).max()) if len(a) else None


cfg_data_u, cfg_data_p = config(False), config(True)
mesh = maxtext_utils.get_mesh_from_config(cfg_data_u)
ROWS = jax.device_count()   # per_device_batch_size 1
print('devices', jax.device_count(), jax.devices()[0].device_kind, 'max_target_length', L, 'weights', WEIGHTS, 'kernels', KERNELS)
unpacked, packed = batches(cfg_data_u, mesh, 'unpacked'), batches(cfg_data_p, mesh, 'packed')
print('microbatches: unpacked', len(unpacked), 'packed', len(packed), 'rows per batch', ROWS)


@nnx.jit
def target_logp(model, inputs, positions, segments, targets):
  logits = model(inputs, positions, decoder_segment_ids=segments, enable_dropout=False)
  if isinstance(logits, tuple):
    logits = logits[0]
  lp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
  return jnp.take_along_axis(lp, targets[..., None], axis=-1)[..., 0]


def segments_of(b, lp, res, dups):
  """Add {example tokens: info} for every segment of every row to res; order 0 is the first segment in its row.
  A token sequence seen twice is counted in dups[0] and its later copy dropped."""
  for r in range(b['inputs'].shape[0]):
    seg = b['inputs_segmentation'][r]
    for j, s in enumerate(sorted(set(seg[seg > 0].tolist()))):
      idx = np.nonzero(seg == s)[0]
      key = tuple(b['inputs'][r][idx].tolist())
      if key in res:
        dups[0] += 1
        continue
      w = b['targets_segmentation'][r][idx] > 0
      res[key] = dict(lp=lp[r][idx][w], tg=b['targets'][r][idx][w], pos=b['inputs_position'][r][idx], tw=np.nonzero(w)[0],
                      n=len(idx), order=j)


def unpacked_examples(bs):
  """Unpacked rows as examples (real tokens are a prefix of the row, padding after)."""
  exs = []
  for b in bs:
    for r in range(b['inputs'].shape[0]):
      n = int((b['inputs_segmentation'][r] > 0).sum())
      if n:
        exs.append(dict(inp=b['inputs'][r][:n], tg=b['targets'][r][:n], tseg=b['targets_segmentation'][r][:n]))
  return exs


def build_row(parts, merge):
  """One row from whole examples: segments 1, 2, ... with positions restarting, or (merge) one segment with positions
  running on. Each example keeps its own shifted targets, so no target crosses an example boundary."""
  row = {k: np.zeros(L, np.int32) for k in ('inputs', 'targets', 'targets_segmentation', 'inputs_segmentation', 'inputs_position')}
  o = 0
  for j, e in enumerate(parts):
    n, sid = len(e['inp']), 1 if merge else j + 1
    row['inputs'][o:o + n], row['targets'][o:o + n] = e['inp'], e['tg']
    row['inputs_segmentation'][o:o + n] = sid
    row['targets_segmentation'][o:o + n] = np.where(e['tseg'] > 0, sid, 0)
    row['inputs_position'][o:o + n] = np.arange(o, o + n) if merge else np.arange(n)
    o += n
  return row


def stack(rows):
  return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def run_mode(weights, kernel):
  t0 = time.time()
  cfg = config(False, kernel=kernel, weights=weights)
  if weights:
    model, mmesh = model_creation_utils.from_pretrained(cfg)   # as the SFT trainer builds it
  else:
    mmesh = mesh
    with jax.set_mesh(mesh), nn.logical_axis_rules(cfg.logical_axis_rules):
      model = model_creation_utils.create_nnx_sharded_model_hybrid(cfg, mesh)
  tag = f'[{kernel}/{"real" if weights else "random"}]'
  print(f'{tag} model ready in {time.time() - t0:.0f}s', flush=True)

  def run(b):
    with jax.set_mesh(mmesh), nn.logical_axis_rules(cfg.logical_axis_rules):
      lp = target_logp(model, jnp.asarray(b['inputs']), jnp.asarray(b['inputs_position']),
                       jnp.asarray(b['inputs_segmentation']), jnp.asarray(b['targets']))
    return np.asarray(jax.device_get(lp))

  res = dict(kernel=kernel, weights='real' if weights else 'random')
  # determinism, row order and device placement
  lp0 = run(unpacked[0])
  res['determinism'] = r3(maxdiff(lp0, run(unpacked[0])))
  roll = []
  for b in unpacked[:6]:
    lp = run(b)
    lpr = np.roll(run({k: np.roll(v, 1, axis=0) for k, v in b.items()}), -1, axis=0)
    w = b['targets_segmentation'] > 0
    roll += [maxdiff(lp[r][w[r]], lpr[r][w[r]]) for r in range(lp.shape[0]) if w[r].any()]
  res['roll'] = st(roll)
  print(f'{tag} determinism {res["determinism"]}, roll {res["roll"]}', flush=True)

  # grain-packed vs unpacked
  ref, pk, dups = {}, {}, [0]
  for b in unpacked:
    segments_of(b, run(b), ref, dups)
  for b in packed:
    segments_of(b, run(b), pk, dups)
  first, later, head, tail, frac, rel = [], [], [], [], [], []
  bad = dict(missing=0, trained_offsets_differ=0, targets_differ=0, positions_differ=0, nonfinite=0)
  at_first = at_last = 0
  for k, a in ref.items():
    p = pk.get(k)
    if p is None:
      bad['missing'] += 1
      continue
    if a['tw'].shape != p['tw'].shape or not np.array_equal(a['tw'], p['tw']):
      bad['trained_offsets_differ'] += 1
      continue
    if not np.array_equal(a['tg'], p['tg']):
      bad['targets_differ'] += 1
      continue
    if not np.array_equal(a['pos'], p['pos']):
      bad['positions_differ'] += 1
      continue
    if not len(a['lp']):
      continue
    if not (np.isfinite(a['lp']).all() and np.isfinite(p['lp']).all()):
      bad['nonfinite'] += 1
      continue
    d = np.abs(a['lp'] - p['lp'])
    (first if p['order'] == 0 else later).append(float(d.max()))
    tenth = max(1, len(d) // 10)
    head.append(float(d[:tenth].max()))
    tail.append(float(d[-tenth:].max()))
    frac.append(float((d > 1e-2).mean()))
    if d.max() > 0:   # all-zero deltas have no meaningful argmax
      i = int(d.argmax())
      rel.append(i / max(1, len(d) - 1))
      at_first += int(i == 0)
      at_last += int(i == len(d) - 1)
  res['grain'] = dict(compared=len(first) + len(later), first=st(first), later=st(later), head_tenth=st(head),
                      tail_tenth=st(tail), share_tokens_over_1e2=st(frac), argmax_rel_pos=st(rel),
                      argmax_at_first_trained=at_first, argmax_at_last_trained=at_last, duplicates=dups[0],
                      packed_only=len(set(pk) - set(ref)), **bad)
  print(f'{tag} grain {res["grain"]}', flush=True)

  # hand-built rows
  exs = unpacked_examples(unpacked)
  rng = np.random.default_rng(0)
  pairs = []
  for i in range(0, len(exs) - 1, 2):
    if len(exs[i]['inp']) + len(exs[i + 1]['inp']) <= L:
      pairs.append((exs[i], exs[i + 1]))
    if len(pairs) >= 2 * ROWS:
      break
  pairs = pairs[:len(pairs) // ROWS * ROWS]
  man = {k: [] for k in ('vs_unpacked_first', 'vs_unpacked_second', 'seg_future', 'seg_past', 'merged_future', 'merged_past')}
  for c in range(0, len(pairs), ROWS):
    chunk = pairs[c:c + ROWS]
    base = {m: [build_row(pr, m) for pr in chunk] for m in (False, True)}
    lp_base = {m: run(stack(base[m])) for m in (False, True)}
    for r, (A, B) in enumerate(chunk):
      na, nb = len(A['inp']), len(B['inp'])
      wa, wb = A['tseg'] > 0, B['tseg'] > 0
      a_of = lambda lp: lp[r][:na][wa]
      b_of = lambda lp: lp[r][na:na + nb][wb]
      for name, e, got in (('vs_unpacked_first', A, a_of(lp_base[False])), ('vs_unpacked_second', B, b_of(lp_base[False]))):
        rk = ref.get(tuple(e['inp'].tolist()))
        w = e['tseg'] > 0
        if (rk is not None and rk['lp'].shape == got.shape and np.array_equal(rk['tw'], np.nonzero(w)[0])
            and np.array_equal(rk['tg'], e['tg'][w])):
          man[name].append(maxdiff(got, rk['lp']))
      A2, B2 = dict(A, inp=rng.permutation(A['inp'])), dict(B, inp=rng.permutation(B['inp']))
      for m, label in ((False, 'seg'), (True, 'merged')):
        rows = list(base[m])
        rows[r] = build_row((A, B2), m)            # change what comes after A
        man[f'{label}_future'].append(maxdiff(a_of(run(stack(rows))), a_of(lp_base[m])))
        rows[r] = build_row((A2, B), m)            # change what comes before B
        man[f'{label}_past'].append(maxdiff(b_of(run(stack(rows))), b_of(lp_base[m])))
  res['manual'] = {k: st(v) for k, v in man.items()}
  res['seconds'] = round(time.time() - t0)
  del model
  return res


# real weights with each kernel, then random init with each kernel (the failed test used random init + flash)
modes = ([(WEIGHTS, k) for k in KERNELS] if WEIGHTS else []) + [(None, k) for k in KERNELS]
results = []
for weights, kernel in modes:
  try:
    r = run_mode(weights, kernel)
  except Exception as e:  # pylint: disable=broad-except   keep the other modes
    traceback.print_exc()
    r = dict(kernel=kernel, weights='real' if weights else 'random', error=f'{type(e).__name__}: {str(e)[:300]}')
  results.append(r)
  print('PACKING_DEBUG_MODE ' + json.dumps(r, sort_keys=True), flush=True)

print('PACKING_DEBUG_DONE')
print('PACKING_DEBUG ' + json.dumps(dict(modes=results, devices=jax.device_count(), test_len=L, unpacked_batches=len(unpacked),
                                         packed_batches=len(packed), loader_stop=LOADER_STOP,
                                         all_failed=all('error' in r for r in results)), sort_keys=True))
