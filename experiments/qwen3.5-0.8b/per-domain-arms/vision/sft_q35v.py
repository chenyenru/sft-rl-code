"""Qwen3.5-0.8B SFT worker for runs with images (TRACK-V.md): track T's sft_q35.py (the E4B / OLMicro run_sft.py with
the Qwen batch check and per-update measurement; staged next to this file) unchanged, with MaxText's data iterator
replaced by q35v_iter.create_data_iterator (slot-packed images, M-RoPE positions). Everything else, recipe checks,
accumulation, checkpoints, resume skip, is run_sft.py's.

With Q35V_IMAGE_CHECK=1 (the smokes), before the first update: on the run's first microbatch, through the trainer's
own loss function (train_sft's adapter, as the training step calls it) on the trainer's sharded model, the loss with the
real pixels must differ from the loss with zeroed pixels, and the gradient of the patch embedding, the last vision block
and the merger must be finite and non-zero. Prints Q35V_IMAGE_CHECK ok ... or raises.

Everything is imported and installed under the main guard: the image workers are spawned processes that re-import
this file as their main module.

  python sft_q35v.py MAXTEXT_SFT_YML key=value ...     (sft_q35.py's argv; the recipe is sft_data_q35v.py's)
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def image_check(mt_config, trainer, mesh):
  import jax  # pylint: disable=import-outside-toplevel
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  import numpy as np  # pylint: disable=import-outside-toplevel
  from flax import nnx  # pylint: disable=import-outside-toplevel
  from flax.linen import partitioning as nn_partitioning  # pylint: disable=import-outside-toplevel
  from flax.nnx import tracers  # pylint: disable=import-outside-toplevel
  import q35v_iter  # pylint: disable=import-outside-toplevel
  it, _ = q35v_iter.create_data_iterator(mt_config, mesh)   # a separate iterator: the training order is untouched
  batch = next(it)
  it.close()
  shard = trainer.data_hooks.train_data_loader.input_data_shardings
  graphdef, params, rest = nnx.split(trainer.model, nnx.Param, ...)
  loss_of = trainer.loss_fn   # train_sft.use_maxtext_loss_function's adapter: what the training step calls

  def f(params, rest, b):
    m = nnx.merge(graphdef, params, rest)
    for _, v in nnx.iter_graph(m):
      if isinstance(v, nnx.Variable) and hasattr(v, '_trace_state') and not v._trace_state.is_valid():  # pylint: disable=protected-access
        object.__setattr__(v, '_trace_state', tracers.TraceState())
    loss, _ = loss_of(m, **b)
    return loss

  last = f'blocks_{mt_config.num_hidden_layers_for_vit - 1}/'
  subs = ('patch_embed', last, 'Qwen3_5MoeVisionProjector_0')
  with jax.set_mesh(mesh), nn_partitioning.axis_rules(mt_config.logical_axis_rules):
    blank = jax.device_put(dict(batch, images=np.zeros_like(batch['images'])), shard)
    loss_blank = float(jax.jit(f)(params, rest, blank))
    del blank
    real = jax.device_put(batch, shard)
    loss_real, grads = jax.jit(jax.value_and_grad(f))(params, rest, real)
    flat = {'/'.join(map(str, k)): v for k, v in nnx.to_flat_state(grads)}
    norms = {}
    for sub in subs:
      vs = [jnp.asarray(v[...] if hasattr(v, 'get_value') else v) for k, v in flat.items() if sub in k]
      if not vs:
        raise RuntimeError(f'no parameters matching {sub}')
      norms[sub] = float(jnp.sqrt(sum(jnp.sum(jnp.square(x.astype(jnp.float32))) for x in vs)))
    del grads, flat
  lr = float(loss_real)
  ok = (np.isfinite(lr) and np.isfinite(loss_blank) and abs(lr - loss_blank) >= 1e-4
        and all(np.isfinite(v) and v > 0 for v in norms.values()))
  if not ok:
    raise RuntimeError(f'image check failed: loss real {lr} blank {loss_blank}, vision grad norms {norms}')
  print(f'Q35V_IMAGE_CHECK ok loss_real={lr:.4f} loss_blank={loss_blank:.4f} '
        + ' '.join(f'grad[{k.strip("/")}]={v:.3g}' for k, v in norms.items()), flush=True)


def main():
  sys.path.insert(0, str(HERE))
  sys.path.insert(0, os.environ.get('Q35V_TRAIN_DIR', str(HERE.parent / 'train')))
  import sft_q35  # pylint: disable=import-outside-toplevel  (imports run_sft: patches and recipe checks at import)
  import q35v_iter  # pylint: disable=import-outside-toplevel
  from maxtext.trainers.post_train import hooks as _hooks  # pylint: disable=import-outside-toplevel
  from absl import app  # pylint: disable=import-outside-toplevel
  if os.environ.get('SFT_MODEL_NAME') != 'qwen3.5-0.8b':
    raise SystemExit('SFT_MODEL_NAME must be qwen3.5-0.8b')
  if 'use_multimodal=true' not in sft_q35.run_sft.RECIPE['maxtext_args']:
    raise SystemExit('the recipe is not a run with images (vision/sft_data_q35v.py)')
  _hooks.create_data_iterator = q35v_iter.create_data_iterator   # BaseDataHooks.__init__ looks it up at call time
  train_sft = sft_q35.run_sft.train_sft
  original = train_sft.train_model

  def checked_train_model(mt_config, trainer, mesh):
    if os.environ.get('Q35V_IMAGE_CHECK') == '1':
      image_check(mt_config, trainer, mesh)
    return original(mt_config, trainer, mesh)

  train_sft.train_model = checked_train_model   # train() looks it up at call time
  app.run(train_sft.main)


if __name__ == '__main__':
  main()
