"""CPU tests of the Qwen3.5 vision path against Hugging Face transformers on a tiny random Qwen3.5 VL (TRACK-V.md).

  MAXTEXT=~/repo/maxtext-q35-08b-vision JAX_PLATFORMS=cpu DECOUPLE_GCLOUD=TRUE PYTHONPATH=$MAXTEXT/src:. \
    VENV/bin/python -I -m pytest -q test_q35v_cpu.py         (from this folder; -I needs PYTHONPATH set via env)

Covers: patch order and pixel values vs Qwen2VLImageProcessor; M-RoPE positions vs Qwen3_5Model.get_rope_index;
the slot-packed ViT + merger vs Qwen3_5VisionModel per image (several grids, padded slots); full-model logits with
two images per row vs Qwen3_5ForConditionalGeneration (fp32), through MaxText's own HF mapping (vision included);
the gradient reaches the vision tower; uint8 pixels give the float pixels' output.
"""
import os
import pathlib
import sys
import tempfile

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import q35v_data as D  # noqa: E402
import q35v_mt  # noqa: E402

MAXTEXT = pathlib.Path(os.environ.get('MAXTEXT', str(pathlib.Path.home() / 'repo/maxtext-q35-08b-vision')))

TXT = dict(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
           intermediate_size=128, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
           linear_num_value_heads=4, linear_conv_kernel_dim=4, vocab_size=248320, rms_norm_eps=1e-6,
           full_attention_interval=4, tie_word_embeddings=True, attn_output_gate=True,
           layer_types=['linear_attention'] * 3 + ['full_attention'], max_position_embeddings=4096,
           rope_parameters=dict(rope_type='default', rope_theta=10000000, partial_rotary_factor=0.25,
                                mrope_section=[3, 3, 2], mrope_interleaved=True))
VIS = dict(depth=2, hidden_size=64, num_heads=4, intermediate_size=128, out_hidden_size=64, num_position_embeddings=64,
           patch_size=16, temporal_patch_size=2, spatial_merge_size=2, in_channels=3, hidden_act='gelu_pytorch_tanh',
           deepstack_visual_indexes=[])
MT = dict(model_name='qwen3.5-0.8b', scan_layers='false', use_multimodal='true', use_mrope='true',
          freeze_vision_encoder_params='false', base_emb_dim=64, base_num_decoder_layers=4, base_num_query_heads=4,
          base_num_kv_heads=2, head_dim=64, base_mlp_dim=128, gdn_key_head_dim=16, gdn_value_head_dim=16,
          gdn_num_key_heads=2, gdn_num_value_heads=4, mrope_section='[3,3,2]', rope_max_timescale=10000000,
          hidden_size_for_vit=64, intermediate_size_for_vit=128, num_attention_heads_for_vit=4,
          num_hidden_layers_for_vit=2, out_hidden_size_for_vit=64, num_position_embeddings_for_vit=64,
          dtype='float32', dtype_mm='float32', weight_dtype='float32', matmul_precision='highest',
          float32_logits='true', float32_qk_product='true', attention='dot_product', per_device_batch_size=1,
          activations_in_float32='true', logits_dot_in_fp32='true',
          skip_jax_distributed_system='true', enable_checkpointing='true', async_checkpointing='false',
          checkpoint_storage_use_ocdbt='false', checkpoint_storage_use_zarr3='false', ici_fsdp_parallelism=1,
          remat_policy_for_vit='none', vision_attention_query_chunk=0, override_model_config='true')
GRIDS = [(4, 6), (8, 4), (2, 2), (6, 10)]   # (h, w) in patches


def rand_image(rng, h, w):
  return rng.integers(0, 256, size=(h * 16, w * 16, 3), dtype=np.uint8)


def hf_config():
  import transformers  # pylint: disable=import-outside-toplevel
  d = dict(text_config=dict(TXT), vision_config=dict(VIS), image_token_id=D.IMAGE_PAD_ID, video_token_id=248057,
           vision_start_token_id=D.VISION_START_ID, vision_end_token_id=D.VISION_END_ID, tie_word_embeddings=True)
  cfg = transformers.Qwen3_5Config(**d)
  cfg._attn_implementation = 'eager'  # pylint: disable=protected-access
  cfg.text_config._attn_implementation = 'eager'  # pylint: disable=protected-access
  cfg.vision_config._attn_implementation = 'eager'  # pylint: disable=protected-access
  return cfg, d


@pytest.fixture(scope='module', autouse=True)
def fp32_tied_logits():
  """MaxText's tied-embedding logits always round the embedding table to bf16 (layers/embeddings.attend_on_embedding,
  upstream since the NNX migration): ~1% logit noise even in fp32, which hides real mismatches. The tests use an fp32
  table; nothing else changes."""
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  from maxtext.layers import decoders, nnx_decoders  # pylint: disable=import-outside-toplevel
  saved = (decoders.attend_on_embedding, nnx_decoders.attend_on_embedding)

  def attend_fp32(query, table, attend_dtype, config, out_sharding=None):
    del config, out_sharding
    return jnp.dot(query, jnp.asarray(table, jnp.float32).T, preferred_element_type=attend_dtype)

  decoders.attend_on_embedding = nnx_decoders.attend_on_embedding = attend_fp32
  yield
  decoders.attend_on_embedding, nnx_decoders.attend_on_embedding = saved


@pytest.fixture(scope='module')
def hf_model():
  import torch  # pylint: disable=import-outside-toplevel
  import transformers  # pylint: disable=import-outside-toplevel
  torch.manual_seed(0)
  cfg, d = hf_config()
  m = transformers.Qwen3_5ForConditionalGeneration(cfg).eval().float()
  with torch.no_grad():  # move every parameter off its init value so a wrong mapping cannot hide behind 0 / 1
    for _, p in m.named_parameters():
      p.add_(torch.randn_like(p) * 0.05)
  return m, d


def mt_config(run_dir, ckpt=None, **extra):
  from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
  o = dict(MT, run_name='q35v-test', base_output_directory=str(run_dir), max_target_length=256,
           max_prefill_predict_length=128, **extra)
  if ckpt:
    o['load_parameters_path'] = ckpt
  return pyconfig.initialize(['t', str(MAXTEXT / 'src/maxtext/configs/base.yml')] + [f'{k}={v}' for k, v in o.items()])


@pytest.fixture(scope='module')
def converted(hf_model, tmp_path_factory):
  import jax  # pylint: disable=import-outside-toplevel
  from maxtext.checkpoint_conversion.utils.utils import save_weights_to_checkpoint  # pylint: disable=import-outside-toplevel
  m, d = hf_model
  run = tmp_path_factory.mktemp('mt')
  cfg = mt_config(run, enable_checkpointing='false')
  state = {k: v.detach().float().numpy() for k, v in m.state_dict().items()}
  if 'lm_head.weight' in state and np.array_equal(state['lm_head.weight'], state['model.language_model.embed_tokens.weight']):
    del state['lm_head.weight']   # tied
  weights, n = q35v_mt.convert_state(state, d, cfg)
  out = str(run / 'ckpt')
  save_weights_to_checkpoint(out, weights, 1, False, False, config=cfg)
  return f'{out}/0/items', run


def test_patchify_matches_hf_processor():
  import torch  # pylint: disable=import-outside-toplevel
  from transformers import Qwen2VLImageProcessor  # pylint: disable=import-outside-toplevel
  from PIL import Image  # pylint: disable=import-outside-toplevel
  rng = np.random.default_rng(1)
  proc = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2, image_mean=[0.5] * 3,
                               image_std=[0.5] * 3, min_pixels=32 * 32, max_pixels=4096 * 4096)
  for h, w in GRIDS:
    img = rand_image(rng, h, w)
    out = proc(images=[Image.fromarray(img)], return_tensors='np')
    assert tuple(out['image_grid_thw'][0]) == (1, h, w)
    np.testing.assert_allclose(D.hf_pixel_values(img), out['pixel_values'], atol=1e-6)
  del torch


def test_mrope_positions_match_hf(hf_model):
  import torch  # pylint: disable=import-outside-toplevel
  m, _ = hf_model
  grids = [(1, 4, 6), (1, 6, 10)]
  ids = [11, 12, D.VISION_START_ID, D.IMAGE_PAD_ID, D.VISION_END_ID, 13, 14, 15, D.VISION_START_ID, D.IMAGE_PAD_ID,
         D.VISION_END_ID, 16, 17]
  ids = D.expand_image_pads(ids, grids)
  t = torch.tensor([ids])
  ref, _ = m.model.get_rope_index(t, (t == D.IMAGE_PAD_ID).int(), image_grid_thw=torch.tensor(grids))
  np.testing.assert_array_equal(D.mrope_positions(ids, grids), ref[:, 0].T.numpy())


def _slots(images, n_slots, slot_patches):
  pix = np.zeros((1, n_slots, slot_patches, 3, 16, 16), np.uint8)
  grid = np.zeros((1, n_slots, 3), np.int32)
  for k, im in enumerate(images):
    p = D.patchify(im)
    pix[0, k, :len(p)] = p
    grid[0, k] = D.image_grid(*im.shape[:2])
  return pix, grid


def test_vision_tower_matches_hf(hf_model, converted):
  import jax  # pylint: disable=import-outside-toplevel
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  import torch  # pylint: disable=import-outside-toplevel
  m, _ = hf_model
  ckpt, run = converted
  cfg = mt_config(run / 'vt', ckpt)
  mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape([1] * len(cfg.mesh_axes)), cfg.mesh_axes)
  from maxtext.common.common_types import MODEL_MODE_TRAIN  # pylint: disable=import-outside-toplevel
  from maxtext.utils import model_creation_utils  # pylint: disable=import-outside-toplevel
  model = model_creation_utils.from_pretrained(cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN)
  rng = np.random.default_rng(2)
  images = [rand_image(rng, h, w) for h, w in GRIDS]
  slot_patches = max(h * w for h, w in GRIDS) + 8   # padded slots
  pix, grid = _slots(images, len(images) + 1, slot_patches)  # one empty slot
  with mesh:
    soft, _ = model.vision_encoder(input_images=jnp.asarray(pix), input_masks=jnp.asarray(grid), deterministic=True)
  soft = np.asarray(soft)[0]
  with torch.no_grad():
    pv = torch.tensor(np.concatenate([D.hf_pixel_values(im) for im in images]))
    thw = torch.tensor([D.image_grid(*im.shape[:2]) for im in images])
    ref = m.model.visual(pv, grid_thw=thw).pooler_output.numpy()
  n = ref.shape[0]
  np.testing.assert_allclose(soft[:n], ref, atol=2e-4, rtol=2e-4)
  # float pixels (already normalized) give the uint8 path's output
  with mesh:
    soft_f, _ = model.vision_encoder(input_images=(jnp.asarray(pix, jnp.float32) - 127.5) / 127.5,
                                     input_masks=jnp.asarray(grid), deterministic=True)
  np.testing.assert_allclose(np.asarray(soft_f)[0][:n], soft[:n], atol=1e-6)


def _full_row(images, text_ids_before, text_ids_between, text_after):
  ids = (text_ids_before + [D.VISION_START_ID, D.IMAGE_PAD_ID, D.VISION_END_ID] + text_ids_between +
         [D.VISION_START_ID, D.IMAGE_PAD_ID, D.VISION_END_ID] + text_after)
  return D.expand_image_pads(ids, [D.image_grid(*im.shape[:2]) for im in images])


@pytest.mark.parametrize('chunk', [0, 16, 24])
def test_full_model_logits_match_hf(hf_model, converted, chunk):
  import jax  # pylint: disable=import-outside-toplevel
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  import torch  # pylint: disable=import-outside-toplevel
  m, _ = hf_model
  ckpt, run = converted
  cfg = mt_config(run / f'full{chunk}', ckpt, vision_attention_query_chunk=chunk)
  mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape([1] * len(cfg.mesh_axes)), cfg.mesh_axes)
  fwd, state = q35v_mt.make_forward(cfg, mesh)
  rng = np.random.default_rng(3)
  rows = [[rand_image(rng, 4, 6), rand_image(rng, 6, 10)], [rand_image(rng, 8, 4), rand_image(rng, 2, 2)]]
  S, N, P = 256, 3, 64
  batch = {k: [] for k in ('ids', 'pos', 'seg', 'pix', 'grid')}
  refs, lens = [], []
  for r, images in enumerate(rows):
    txt = list(rng.integers(100, 5000, size=40))
    ids = _full_row(images, txt[:7], txt[7:20], txt[20:])
    grids = [D.image_grid(*im.shape[:2]) for im in images]
    with torch.no_grad():
      t = torch.tensor([ids])
      ref = m(input_ids=t, pixel_values=torch.tensor(np.concatenate([D.hf_pixel_values(im) for im in images])),
              image_grid_thw=torch.tensor(grids), mm_token_type_ids=(t == D.IMAGE_PAD_ID).int(),
              use_cache=False).logits[0].numpy()
    refs.append(ref)
    lens.append(len(ids))
    a = np.zeros(S, np.int32)
    a[:len(ids)] = ids
    pos = np.zeros((S, 3), np.int32)
    pos[:len(ids)] = D.mrope_positions(ids, grids)
    seg = np.zeros(S, np.int32)
    seg[:len(ids)] = 1
    pix, grid = _slots(images, N, P)
    for k, v in (('ids', a), ('pos', pos), ('seg', seg), ('pix', pix[0]), ('grid', grid[0])):
      batch[k].append(v)
  b = {k: jnp.asarray(np.stack(v)) for k, v in batch.items()}
  with mesh:
    out = np.asarray(fwd(state, b['ids'], b['pos'], b['seg'], b['pix'], b['grid']), np.float32)
  for r, (ref, n) in enumerate(zip(refs, lens)):
    got = out[r, :n]
    assert np.abs(got - ref).max() < 5e-4, (r, float(np.abs(got - ref).max()))
    assert (got.argmax(-1) == ref.argmax(-1)).mean() == 1.0
  # the image changes the logits after it (it is really merged)
  b2 = dict(b, pix=jnp.zeros_like(b['pix']))
  with mesh:
    out2 = np.asarray(fwd(state, b2['ids'], b2['pos'], b2['seg'], b2['pix'], b2['grid']), np.float32)
  assert np.abs(out2[0, :lens[0]] - out[0, :lens[0]]).max() > 1e-2


def test_gradient_reaches_vision_tower(converted):
  import jax  # pylint: disable=import-outside-toplevel
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  from flax import nnx  # pylint: disable=import-outside-toplevel
  ckpt, run = converted
  cfg = mt_config(run / 'grad', ckpt, remat_policy_for_vit='minimal', vision_attention_query_chunk=16)
  mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape([1] * len(cfg.mesh_axes)), cfg.mesh_axes)
  from maxtext.common.common_types import MODEL_MODE_TRAIN  # pylint: disable=import-outside-toplevel
  from maxtext.utils import model_creation_utils  # pylint: disable=import-outside-toplevel
  model = model_creation_utils.from_pretrained(cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN)
  graphdef, params, rest = nnx.split(model, nnx.Param, ...)
  rng = np.random.default_rng(4)
  images = [rand_image(rng, 4, 6), rand_image(rng, 2, 2)]
  ids = _full_row(images, [11, 12], [13], [14, 15, 16])
  row, n = D.build_row(ids[:0] + [11, 12, D.VISION_START_ID, D.IMAGE_PAD_ID, D.VISION_END_ID, 13, D.VISION_START_ID,
                                  D.IMAGE_PAD_ID, D.VISION_END_ID], [14, 15, 16, 17], images, 256, 2, 32, pad_id=0)
  b = {k: jnp.asarray(v[None]) for k, v in row.items()}

  def loss(params, rest):
    mm = nnx.merge(graphdef, params, rest)
    from flax.nnx import tracers  # pylint: disable=import-outside-toplevel
    for _, v in nnx.iter_graph(mm):  # train_sft's fix: non-differentiable variables take the AD trace
      if isinstance(v, nnx.Variable) and hasattr(v, '_trace_state') and not v._trace_state.is_valid():  # pylint: disable=protected-access
        object.__setattr__(v, '_trace_state', tracers.TraceState())
    logits = mm(decoder_input_tokens=b['inputs'], decoder_positions=b['inputs_position'],
                decoder_segment_ids=b['inputs_segmentation'], encoder_images=b['images'],
                encoder_image_masks=b['image_grid'], enable_dropout=False)
    lp = jax.nn.log_softmax(logits.astype(jnp.float32), -1)
    tok = jnp.take_along_axis(lp, b['targets'][..., None], -1)[..., 0]
    return -(tok * b['targets_segmentation']).sum()

  with mesh:  # as train_sft's step: params and the rest are jit arguments, merged inside the trace
    g = jax.jit(jax.grad(loss))(params, rest)
  flat = {'/'.join(map(str, k)): v for k, v in nnx.to_flat_state(g)}
  enc = [k for k in flat if 'Qwen3_5MoeVisionEncoder_0' in k]
  proj = [k for k in flat if 'Qwen3_5MoeVisionProjector_0' in k]
  assert enc and proj
  for k in ('patch_embed', 'blocks_0', 'blocks_1', 'pos_embed'):
    ks = [x for x in enc if k in x]
    assert ks and any(float(jnp.abs(flat[x].value if hasattr(flat[x], 'value') else flat[x]).max()) > 0 for x in ks), k
  assert any(float(jnp.abs(flat[x].value if hasattr(flat[x], 'value') else flat[x]).max()) > 0 for x in proj)


def test_build_row_layout():
  rng = np.random.default_rng(5)
  images = [rand_image(rng, 4, 6), rand_image(rng, 2, 4)]
  prompt = [1, 2, D.VISION_START_ID, D.IMAGE_PAD_ID, D.VISION_END_ID, 3, D.VISION_START_ID, D.IMAGE_PAD_ID,
            D.VISION_END_ID, 4]
  completion = [7, 8, 248046]
  row, n = D.build_row(prompt, completion, images, 64, 3, 32, pad_id=9)
  npr = len(prompt) - 2 + 6 + 2
  assert n == npr + 3
  seq = row['inputs'][:n]
  assert list(seq[-3:]) == completion and (seq == D.IMAGE_PAD_ID).sum() == 8
  # the loss covers exactly the completion: targets[i] = seq[i + 1] for i = npr - 1 .. n - 2
  w = row['targets_segmentation']
  assert list(np.nonzero(w)[0]) == list(range(npr - 1, n - 1))
  assert list(row['targets'][w > 0]) == completion
  assert row['inputs_segmentation'].sum() == n and (row['inputs'][n:] == 9).all()
  assert tuple(row['image_grid'][0]) == (1, 4, 6) and tuple(row['image_grid'][1]) == (1, 2, 4)
  assert (row['image_grid'][2] == 0).all()
  np.testing.assert_array_equal(row['images'][0, :24], D.patchify(images[0]))
  assert (row['images'][0, 24:] == 0).all()
  with pytest.raises(ValueError):
    D.build_row(prompt, completion, images, 10, 3, 32, pad_id=9)   # too long
  with pytest.raises(ValueError):
    D.build_row(prompt, completion, images, 64, 1, 32, pad_id=9)   # too many images


def test_sft_loss_fn_with_images(converted):
  """MaxText's own loss_fn (trainers/pre_train/train.py) on a batch from build_row: the image_grid key reaches the
  encoder, and the loss equals a hand-computed masked cross-entropy over the same logits."""
  import jax  # pylint: disable=import-outside-toplevel
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  from maxtext.common.common_types import MODEL_MODE_TRAIN  # pylint: disable=import-outside-toplevel
  from maxtext.trainers.pre_train.train import loss_fn  # pylint: disable=import-outside-toplevel
  from maxtext.utils import model_creation_utils  # pylint: disable=import-outside-toplevel
  ckpt, run = converted
  cfg = mt_config(run / 'loss', ckpt, use_sft='true', sft_train_on_completion_only='true', packing='false',
                  per_device_batch_size=2)   # loss_fn trains on the first micro_batch_size_to_train_on rows
  mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape([1] * len(cfg.mesh_axes)), cfg.mesh_axes)
  model = model_creation_utils.from_pretrained(cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN)
  rng = np.random.default_rng(6)
  rows = []
  for imgs in ([rand_image(rng, 4, 6), rand_image(rng, 2, 2)], [rand_image(rng, 6, 10)]):
    prompt = [11, 12] + sum(([D.VISION_START_ID, D.IMAGE_PAD_ID, D.VISION_END_ID, 13] for _ in imgs), [])
    rows.append(D.build_row(prompt, [21, 22, 23, 248046], imgs, 256, 2, 64, pad_id=0)[0])
  b = {k: jnp.asarray(v) for k, v in D.collate(rows).items()}
  with mesh:
    loss, aux = loss_fn(model, cfg, dict(b), dropout_rng=None, params=None, is_train=True)
    logits = model(decoder_input_tokens=b['inputs'], decoder_positions=b['inputs_position'],
                   decoder_segment_ids=b['inputs_segmentation'], encoder_images=b['images'],
                   encoder_image_masks=b['image_grid'], enable_dropout=False)
  lp = jax.nn.log_softmax(np.asarray(logits, np.float32), -1)
  tok = np.take_along_axis(np.asarray(lp), np.asarray(b['targets'])[..., None], -1)[..., 0]
  w = np.asarray(b['targets_segmentation'])
  ref = -(tok * w).sum() / w.sum()
  assert abs(float(loss) - ref) < 1e-3 * max(1.0, abs(ref)), (float(loss), ref)


def test_iterator_end_to_end(tmp_path):
  """sft_data_q35v.py-style rows through VisionSFTIterator (spawned image workers, sha check, protocol fit) with a toy
  tokenizer whose special ids are Qwen's."""
  import hashlib  # pylint: disable=import-outside-toplevel
  import json  # pylint: disable=import-outside-toplevel
  from PIL import Image  # pylint: disable=import-outside-toplevel
  from tokenizers import Tokenizer, models, pre_tokenizers  # pylint: disable=import-outside-toplevel
  import q35v_iter  # pylint: disable=import-outside-toplevel
  vocab = {'<unk>': 0, 'hello': 1, 'world': 2, 'answer': 3, '<|image_pad|>': D.IMAGE_PAD_ID, '<|im_end|>': 248046,
           '<|fim_pad|>': 248061}
  tk = Tokenizer(models.WordLevel(vocab, unk_token='<unk>'))
  tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
  tok_json = tmp_path / 'tokenizer.json'
  tk.save(str(tok_json))
  rule = D.load_protocol_image_rule()
  rng = np.random.default_rng(7)
  lines = []
  for i, (w, h) in enumerate([(900, 600), (300, 1000), (640, 480)]):
    f = tmp_path / f'{i}.png'
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(f)
    lines.append(json.dumps({'id': str(i), 'prompt': 'hello <|image_pad|> world', 'completion': 'answer <|im_end|>',
                             'images': [str(f)], 'image_sha256': [hashlib.sha256(f.read_bytes()).hexdigest()]}))
  (tmp_path / 'train.jsonl').write_text('\n'.join(lines) + '\n')
  patches = max(D.image_tokens_of_size(w, h, rule)[1] for w, h in [(900, 600), (300, 1000), (640, 480)])
  recipe = {'max_length': 1536, 'images': {'slots': 1, 'slot_patches': -(-patches // 128) * 128, 'rule_values': rule}}
  it = q35v_iter.VisionSFTIterator(tmp_path / 'train.jsonl', recipe, tok_json, 2, 248061, workers=2)
  b1, b2 = next(it), next(it)
  with pytest.raises(StopIteration):
    next(it)
  it.close()
  assert b1['images'].shape == (2, 1, recipe['images']['slot_patches'], 3, 16, 16) and b1['images'].dtype == np.uint8
  assert b2['inputs_segmentation'][1].sum() == 0   # the tail padding row
  for b, k in ((b1, 0), (b1, 1), (b2, 0)):
    g = b['image_grid'][k][0]   # the row's only slot
    n_img = int((b['inputs'][k] == D.IMAGE_PAD_ID).sum())
    assert n_img == g[1] * g[2] // 4 and n_img == D.image_tokens_of_size(*[(900, 600), (300, 1000), (640, 480)][
        {(0, 0): 0, (0, 1): 1, (1, 0): 2}[(0 if b is b1 else 1, k)]], rule)[0]
    assert list(b['targets'][k][b['targets_segmentation'][k] > 0]) == [3, 248046]
  # a changed image file is refused
  Image.fromarray(np.zeros((600, 900, 3), np.uint8)).save(tmp_path / '0.png')
  it = q35v_iter.VisionSFTIterator(tmp_path / 'train.jsonl', recipe, tok_json, 2, 248061, workers=1)
  with pytest.raises(SystemExit, match='Q35V_DATA_ERROR'):   # not an Exception: MaxText's hook must not swallow it
    next(it)
  it.close()


def test_device_mrope_positions_match_host():
  """multimodal/qwen3_5_mrope (the learner's on-device rule) = q35v_data.mrope_positions (= HF get_rope_index), with
  left padding, right padding and padding inside a row (DAPO re-pads prompts)."""
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  from maxtext.multimodal import qwen3_5_mrope  # pylint: disable=import-outside-toplevel
  rng = np.random.default_rng(8)
  cases = [([(1, 4, 6), (1, 6, 10)], 3), ([(1, 8, 4)], 2), ([], 2), ([(1, 2, 2), (1, 2, 2), (1, 10, 4)], 3)]
  S = 160
  toks, vals, grids, refs = [], [], [], []
  for c, (gs, nslot) in enumerate(cases):
    ids = [int(x) for x in rng.integers(100, 5000, size=5)]
    for g in gs:
      ids += [D.VISION_START_ID, D.IMAGE_PAD_ID, D.VISION_END_ID] + [int(x) for x in rng.integers(100, 5000, size=3)]
    ids = D.expand_image_pads(ids, gs)
    ref = D.mrope_positions(ids, gs)
    pad_left = [7, 0, 3, 11][c]
    mid = len(ids) // 2 if c == 3 else None   # a padding gap inside the row (prompt | pad | completion)
    t = np.zeros(S, np.int64); v = np.zeros(S, np.int64); r = np.zeros((S, 3), np.int64)
    seq = list(range(len(ids)))
    slots = list(range(pad_left, pad_left + len(ids)))
    if mid is not None:
      slots = slots[:mid] + [s + 4 for s in slots[mid:]]
    for i, s in zip(seq, slots):
      t[s], v[s], r[s] = ids[i], 1, ref[i]
    g = np.zeros((3, 3), np.int64)
    if gs:
      g[:len(gs)] = gs
    toks.append(t); vals.append(v); grids.append(g); refs.append(r)
  got = np.asarray(qwen3_5_mrope.mrope_positions(jnp.asarray(np.stack(toks)), jnp.asarray(np.stack(vals)),
                                                 jnp.asarray(np.stack(grids))))
  np.testing.assert_array_equal(got, np.stack(refs))


def test_sampler_mrope_positions_and_decode_delta():
  """The vLLM side (qwen3_5_mrope.mrope_positions_host, in the RL branch): the same positions as HF's rule, and
  vLLM's decode rule (context length + delta on all axes) continues them exactly as the learner's rule does."""
  import importlib.util  # pylint: disable=import-outside-toplevel
  rl = pathlib.Path.home() / 'repo/maxtext-q35-08b-vrl/src/maxtext/multimodal/qwen3_5_mrope.py'
  if not rl.exists():
    pytest.skip('RL worktree not present')
  spec = importlib.util.spec_from_file_location('q35_mrope_rl', rl)
  m = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(m)
  grids = [(1, 4, 6), (1, 10, 4)]
  prompt = D.expand_image_pads([5, 6, D.VISION_START_ID, D.IMAGE_PAD_ID, D.VISION_END_ID, 7, D.VISION_START_ID,
                                D.IMAGE_PAD_ID, D.VISION_END_ID, 8], grids)
  pos, delta = m.mrope_positions_host(prompt, grids)
  np.testing.assert_array_equal(pos.T, D.mrope_positions(prompt, grids))
  full = prompt + [9, 10, 11]
  ref = D.mrope_positions(full, grids)
  for c in range(len(prompt), len(full)):
    assert (ref[c] == c + delta).all()
  with pytest.raises(ValueError):
    m.mrope_positions_host(prompt, grids[:1])


def test_left_padding_does_not_change_gdn_outputs(converted):
  """A left-padded row (Tunix's learner layout) gives the unpadded row's logits on its real tokens: the Gated
  DeltaNet convolution must not read the pads (Codex c20261218-131043)."""
  import jax  # pylint: disable=import-outside-toplevel
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  ckpt, run = converted
  cfg = mt_config(run / 'leftpad', ckpt)
  mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape([1] * len(cfg.mesh_axes)), cfg.mesh_axes)
  fwd, state = q35v_mt.make_forward(cfg, mesh)
  rng = np.random.default_rng(9)
  ids = [int(x) for x in rng.integers(100, 5000, size=40)]
  S, L = 256, 13

  def row(pad):
    a = np.full((1, S), 77, np.int32)            # a real token id as the pad value: it must still not matter
    a[0, pad:pad + len(ids)] = ids
    seg = np.zeros((1, S), np.int32)
    seg[0, pad:pad + len(ids)] = 1
    pos = np.zeros((1, S, 3), np.int32)
    pos[0, pad:pad + len(ids)] = np.arange(len(ids))[:, None]
    return a, pos, seg

  pix, grid = np.zeros((1, 1, 4, 3, 16, 16), np.uint8), np.array([[[1, 2, 2]]], np.int32)
  outs = []
  for pad in (0, L):
    a, pos, seg = row(pad)
    with mesh:
      o = np.asarray(fwd(state, jnp.asarray(a), jnp.asarray(pos), jnp.asarray(seg), jnp.asarray(pix), jnp.asarray(grid)))
    outs.append(o[0, pad:pad + len(ids)])
  assert np.abs(outs[0] - outs[1]).max() < 1e-4, float(np.abs(outs[0] - outs[1]).max())


@pytest.mark.parametrize('variant', ['final', 'trace'])
def test_sft_data_variant_selects_target_column(tmp_path, variant):
  """sft_data_q35v.py --variant reads sft_target_nothink (final) or sft_target_nothink_trace (trace, track D schema
  v2), as track T's sft_data_q35.py does; only the trace recipe records the variant; thinking + trace is refused."""
  import json  # pylint: disable=import-outside-toplevel
  import subprocess  # pylint: disable=import-outside-toplevel
  import pyarrow as pa  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  from PIL import Image  # pylint: disable=import-outside-toplevel
  from tokenizers import Tokenizer, models, pre_tokenizers  # pylint: disable=import-outside-toplevel
  vocab = {'<unk>': 0, 'q': 1, 'because': 2, 'answer': 3, '<|image_pad|>': D.IMAGE_PAD_ID, '<|im_end|>': 248046}
  tk = Tokenizer(models.WordLevel(vocab, unk_token='<unk>'))
  tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
  tk.save(str(tmp_path / 'tokenizer.json'))
  imgdir = tmp_path / 'imgs'
  (imgdir / 'x').mkdir(parents=True)
  rows = []
  for i in range(4):
    Image.fromarray(np.full((300, 400, 3), i * 40, np.uint8)).save(imgdir / 'x' / f'{i}.png')
    rows.append(dict(id=str(i), order=i, images=[f'gs://rebecca_east5/x/{i}.png'], prompt_think='q <|image_pad|>',
                     prompt_nothink='q <|image_pad|>', sft_target_think='because answer <|im_end|>',
                     sft_target_nothink='answer <|im_end|>', sft_target_nothink_trace='because because answer <|im_end|>'))
  pq.write_table(pa.Table.from_pylist(rows), tmp_path / 'd.parquet')
  env = dict(os.environ, PYTHONPATH=str(HERE))

  def run(mode, var, out):
    return subprocess.run([sys.executable, str(HERE / 'sft_data_q35v.py'), str(tmp_path / 'd.parquet'),
                           str(tmp_path / 'tokenizer.json'), str(imgdir), str(out), '--mode', mode, '--epochs', '1',
                           '--global-batch', '2', '--lr', '1e-5', '--max-length', 'auto', '--variant', var],
                          capture_output=True, text=True, env=env, check=False)

  r = run('nonthinking', variant, tmp_path / 'out')
  assert r.returncode == 0, r.stderr[-500:]
  want = 'because because answer <|im_end|>' if variant == 'trace' else 'answer <|im_end|>'
  comps = {json.loads(l)['completion'] for l in (tmp_path / 'out' / 'train.jsonl').read_text().split('\n') if l}
  assert comps == {want}
  # the row length counts the selected target (and the image tokens in place of the one <|image_pad|>)
  img_tok = D.image_tokens_of_size(400, 300, D.load_protocol_image_rule())[0]
  line = [l for l in r.stdout.splitlines() if l.startswith('SFT_DATA ')][-1]
  assert f'tokens_max={1 + img_tok + len(want.split())} ' in line, line
  recipe = json.loads((tmp_path / 'out' / 'recipe.json').read_text())
  if variant == 'trace':
    assert recipe['sft_variant'] == 'trace' and recipe['target_column'] == 'sft_target_nothink_trace'
  else:
    assert 'sft_variant' not in recipe and 'target_column' not in recipe
  if variant == 'trace':
    assert run('thinking', 'trace', tmp_path / 'out2').returncode != 0
