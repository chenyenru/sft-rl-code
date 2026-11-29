"""Does MaxText's Gemma 4 E4B keep packed SFT examples isolated? Same examples, packed vs unpacked, per-token log-probs.

Runs on a TPU host in the runtime venv (runtime/host_setup.sh), from the pinned src clone. No checkpoint and no bucket:
the model is MaxText's gemma4-e4b with randomly initialized weights (isolation is a property of the attention masks,
positions and per-layer inputs, not of the weight values), float32 compute so numerical noise is small.

1. Build batches with MaxText's own SFT pipeline (create_data_iterator + DataLoader.load_next_batch) twice from the same
   sample: packing=false (one example per row) and packing=true (several examples per row, with inputs_segmentation and
   inputs_position from grain's packer).
2. Forward both through the model with the batch's positions and segment ids; log p(target) at every trained position.
3. Match each example by its token sequence and compare its trained-token log-probs packed vs unpacked.
Leak-free packing gives differences at the float noise level. A positive control re-runs the packed rows with every
segment id set to 1 and positions running on (so examples can attend to the ones before them): that must change the
log-probs of every example after the first in a row, showing the test can see a leak.

Additions in this copy (sft/tools, used by controller/packing_test_job.py):
  - the mesh uses every device on the host (v6e-8: 8, v5p-8: 4), not a fixed 8;
  - --count <full.jsonl> also counts the packed rows MaxText builds from the full data at the training length
    (--count-len, default 17408), which a packed recipe needs for its updates per epoch;
  - the last line is PACKING_RESULT {json} with a pass verdict: matched examples agree packed vs unpacked to
    float noise (max per-token |delta log p| <= --tol, default 1e-3), positions restart in every example, and the
    leak control moves later-in-row examples by more than 10x the tolerance (so the test can see a leak).

Usage (on the host): python packing_test.py <src> <runtime> <sample.jsonl> [--len 4096] [--count full.jsonl]
"""
import json, os, sys
from pathlib import Path

src, runtime, sample = (Path(x) for x in sys.argv[1:4])
L = int(sys.argv[sys.argv.index('--len') + 1]) if '--len' in sys.argv else 4096
exp = src / 'experiments/gemma4-e4b/openr1-sftrl'
sys.path[:0] = [str(src / 'data/prompts')]
RECIPE = json.loads((exp / 'sft/recipe.json').read_text())
SWEEP = json.loads((exp / 'sft/sweep.json').read_text())
tok_dir = runtime / f'tokenizer-{SWEEP["model_revision"]}'
out = Path(os.environ.get('HOME', '/tmp')) / 'e4b-dump/out-packing'
TOL = float(sys.argv[sys.argv.index('--tol') + 1]) if '--tol' in sys.argv else 1e-3
COUNT = Path(sys.argv[sys.argv.index('--count') + 1]) if '--count' in sys.argv else None
COUNT_LEN = int(sys.argv[sys.argv.index('--count-len') + 1]) if '--count-len' in sys.argv else 17408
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


def config(packing, files=None, length=None):
  override = dict(learning_rate=3e-5, num_epoch=1, steps=100, learning_rate_schedule_steps=100, checkpoint_period=1000,
                  gradient_clipping_threshold=0.0, gradient_accumulation_steps=1, ici_fsdp_parallelism=jax.device_count(),
                  ici_tensor_parallelism=1, per_device_batch_size=1.0, tokenizer_path=str(tok_dir), tokenizer_type='huggingface',
                  chat_template_path=str(src / 'data/prompts/chat_template.jinja'), hf_train_files=str(files or sample),
                  base_output_directory=str(out), run_name=f'packing-{packing}', async_checkpointing='false',
                  grain_worker_count=0, jax_cache_dir=str(out / 'jax-cache'), enable_checkpointing='false',
                  max_target_length=length or L, packing=str(packing).lower(), dtype='float32', weight_dtype='float32',
                  remat_policy='full', num_vocab_tiling=1)
  base = [a for a in RECIPE['maxtext_args'] if a.split('=', 1)[0] not in override]
  argv = ['packing_test', str(src / 'third_party/maxtext/src/maxtext/configs/post_train/sft.yml')] + base + \
         [f'{k}={v}' for k, v in override.items()]
  return pyconfig.initialize_pydantic(argv)


def batches(cfg, mesh):
  loader = DataLoader(cfg, mesh, create_data_iterator(cfg, mesh)[0], goodput_recorder=None)
  got = []
  while True:
    try:
      with jax.set_mesh(mesh):
        b = loader.load_next_batch()
    except Exception as e:  # pylint: disable=broad-except   the iterator ends with an exception at the end of the data
      print('loader stopped:', type(e).__name__, str(e)[:120])
      break
    b = {k: np.asarray(jax.device_get(v)) for k, v in b.items()}
    if not (b['targets_segmentation'] > 0).any():
      break
    got.append(b)
    if len(got) > 64:
      break
  return got


cfg_u, cfg_p = config(False), config(True)
mesh = maxtext_utils.get_mesh_from_config(cfg_u)
print('devices', jax.device_count(), jax.devices()[0].device_kind, 'max_target_length', L)
unpacked, packed = batches(cfg_u, mesh), batches(cfg_p, mesh)
print('microbatches: unpacked', len(unpacked), 'packed', len(packed))

with jax.set_mesh(mesh), nn.logical_axis_rules(cfg_u.logical_axis_rules):
  model = model_creation_utils.create_nnx_sharded_model_hybrid(cfg_u, mesh)


@nnx.jit
def target_logp(model, inputs, positions, segments, targets):
  logits = model(inputs, positions, decoder_segment_ids=segments, enable_dropout=False)
  if isinstance(logits, tuple):
    logits = logits[0]
  lp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
  return jnp.take_along_axis(lp, targets[..., None], axis=-1)[..., 0]


def run(b, segments=None, positions=None):
  with jax.set_mesh(mesh), nn.logical_axis_rules(cfg_u.logical_axis_rules):
    lp = target_logp(model, jnp.asarray(b['inputs']), jnp.asarray(b['inputs_position'] if positions is None else positions),
                     jnp.asarray(b['inputs_segmentation'] if segments is None else segments), jnp.asarray(b['targets']))
  return np.asarray(jax.device_get(lp))


def examples(b, lp):
  """{token tuple of the example: trained-target log-probs} for every segment of every row."""
  res = {}
  for r in range(b['inputs'].shape[0]):
    seg = b['inputs_segmentation'][r]
    for s in sorted(set(seg[seg > 0].tolist())):
      idx = np.nonzero(seg == s)[0]
      key = tuple(b['inputs'][r][idx].tolist())
      w = b['targets_segmentation'][r][idx] > 0
      res[key] = (lp[r][idx][w], b['inputs_position'][r][idx], r, s)
  return res


ref, pk, ctl = {}, {}, {}
for b in unpacked:
  ref.update(examples(b, run(b)))
segs_per_row = []
for b in packed:
  pk.update(examples(b, run(b)))
  # positive control: one segment per row, positions running on
  seg1 = (b['inputs_segmentation'] > 0).astype(np.int32)
  pos1 = np.where(seg1 > 0, np.cumsum(seg1, axis=1) - 1, 0).astype(np.int32)
  lpc = run(b, segments=seg1, positions=pos1)
  for r in range(b['inputs'].shape[0]):
    seg = b['inputs_segmentation'][r]
    ss = sorted(set(seg[seg > 0].tolist()))
    segs_per_row.append(len(ss))
    for s in ss:
      idx = np.nonzero(seg == s)[0]
      key = tuple(b['inputs'][r][idx].tolist())
      w = b['targets_segmentation'][r][idx] > 0
      ctl[key] = (lpc[r][idx][w], s)

print('examples: unpacked', len(ref), 'packed', len(pk), '| examples per packed row:', dict(sorted(
    {k: segs_per_row.count(k) for k in set(segs_per_row)}.items())))
pos_ok = all(p[1][0] == 0 and (np.diff(p[1]) == 1).all() for p in pk.values())
print('packed positions restart at 0 and count up within every example:', pos_ok)
common = [k for k in ref if k in pk]
diffs, ctl_first, ctl_later = [], [], []
for k in common:
  a, b = ref[k][0], pk[k][0]
  assert a.shape == b.shape, (a.shape, b.shape)
  diffs.append((float(np.abs(a - b).max()), abs(float(a.mean() - b.mean())), pk[k][3]))
  c = ctl[k][0]
  (ctl_first if ctl[k][1] == 1 else ctl_later).append(float(np.abs(a - c).max()))
d = np.array([x[0] for x in diffs])
m = np.array([x[1] for x in diffs])
print(f'matched examples {len(common)}; trained tokens compared {sum(len(ref[k][0]) for k in common)}')
print(f'packed vs unpacked, per-token |delta log p|: max {d.max():.2e}, median of per-example max {np.median(d):.2e}; '
      f'per-example |delta mean NLL| max {m.max():.2e}')
later = [x[0] for x in diffs if x[2] > 1]
print(f'  examples that were not first in their packed row: {len(later)}, their max per-token delta {max(later) if later else 0:.2e}')
print(f'positive control (segments merged): first-in-row max delta {max(ctl_first) if ctl_first else 0:.2e}; '
      f'later-in-row max delta median {np.median(ctl_later) if ctl_later else 0:.2e}, min {min(ctl_later) if ctl_later else 0:.2e}')

later_max = max(later) if later else 0.0
ctl_min = min(ctl_later) if ctl_later else 0.0
verdict = dict(matched=len(common), max_delta=float(d.max()) if len(d) else None, later_in_row=len(later),
               later_max_delta=float(later_max), control_later_min=float(ctl_min), positions_ok=bool(pos_ok), tol=TOL,
               devices=jax.device_count(), test_len=L)
verdict['pass'] = bool(len(common) >= 20 and len(later) >= 5 and pos_ok and verdict['max_delta'] is not None
                       and verdict['max_delta'] <= TOL and ctl_min > 10 * TOL)


def count_packed_rows(files, length):
  """Packed rows MaxText's own pipeline builds from the whole file at the training length (one epoch, this host)."""
  cfg = config(True, files=files, length=length)
  loader = DataLoader(cfg, mesh, create_data_iterator(cfg, mesh)[0], goodput_recorder=None)
  rows = examples_seen = 0
  while True:
    try:
      with jax.set_mesh(mesh):
        b = loader.load_next_batch()
    except Exception:  # pylint: disable=broad-except   end of the data
      break
    seg = np.asarray(jax.device_get(b['inputs_segmentation']))
    live = (seg > 0).any(axis=1)
    if not live.any():
      break
    rows += int(live.sum())
    examples_seen += int(sum(len(set(r[r > 0].tolist())) for r in seg))
  return rows, examples_seen


if COUNT is not None:
  n_rows, n_examples = count_packed_rows(COUNT, COUNT_LEN)
  verdict.update(packed_rows=n_rows, packed_examples=n_examples, count_len=COUNT_LEN, count_file=COUNT.name)
  print(f'packed rows at {COUNT_LEN}: {n_rows} holding {n_examples} examples ({n_examples / max(n_rows, 1):.2f} per row)')
print('PACKING_TEST_DONE')
print('PACKING_RESULT ' + json.dumps(verdict, sort_keys=True))
