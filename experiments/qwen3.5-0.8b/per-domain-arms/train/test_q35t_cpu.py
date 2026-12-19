"""CPU tests of the qwen3.5-0.8b text path in the MaxText fork branch qwen35-08b (TRACK-T.md), on a tiny random
Qwen3.5 (same architecture, small widths) against Hugging Face transformers 5.15.1:

  - convert_q35.convert (the real converter, text decoder only, vision tower skipped) then MaxText logits in fp32 equal
    HF's (Qwen3_5ForConditionalGeneration, text-only input) on every position;
  - a left-padded row (Tunix's RL learner layout) gives the unpadded row's logits on its real tokens (the Gated DeltaNet
    convolution must not read the pads: fork commit 40cd82ab, cherry-picked from track V's 2249b2ff).
MaxText's tied-embedding logits round the table to bf16 (layers/embeddings.attend_on_embedding); the tests patch that
to fp32 (as track V's tests do) so the comparison sees the rest exactly.

  MAXTEXT=~/repo/maxtext-q35-08b JAX_PLATFORMS=cpu DECOUPLE_GCLOUD=TRUE PYTHONPATH=$MAXTEXT/src:. \\
    VENV/bin/python -m pytest -q test_q35t_cpu.py        (from this folder)
"""
import json
import os
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import convert_q35  # noqa: E402

MAXTEXT = pathlib.Path(os.environ.get('MAXTEXT', str(pathlib.Path.home() / 'repo/maxtext-q35-08b')))
TXT = dict(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
           intermediate_size=128, linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
           linear_num_value_heads=4, linear_conv_kernel_dim=4, vocab_size=248320, rms_norm_eps=1e-6,
           full_attention_interval=4, tie_word_embeddings=True, attn_output_gate=True,
           layer_types=['linear_attention'] * 3 + ['full_attention'], max_position_embeddings=4096,
           rope_parameters=dict(rope_type='default', rope_theta=10000000, partial_rotary_factor=0.25,
                                mrope_section=[3, 3, 2], mrope_interleaved=True))
VIS = dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64, num_position_embeddings=16,
           patch_size=16, temporal_patch_size=2, spatial_merge_size=2, in_channels=3, hidden_act='gelu_pytorch_tanh',
           deepstack_visual_indexes=[])
MT = dict(override_model_config='true', base_emb_dim=64, base_num_decoder_layers=4, base_num_query_heads=4,
          base_num_kv_heads=2, head_dim=64, base_mlp_dim=128, gdn_key_head_dim=16, gdn_value_head_dim=16,
          gdn_num_key_heads=2, gdn_num_value_heads=4, rope_max_timescale=10000000)
FP32 = dict(dtype='float32', weight_dtype='float32', matmul_precision='highest', float32_logits='true',
            float32_qk_product='true', activations_in_float32='true', logits_dot_in_fp32='true', attention='dot_product')


@pytest.fixture(scope='module', autouse=True)
def fp32_tied_logits():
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
def tiny(tmp_path_factory):
  """(HF model, MaxText items path, run dir): a random tiny Qwen3.5 saved as safetensors and converted."""
  import torch  # pylint: disable=import-outside-toplevel
  import transformers  # pylint: disable=import-outside-toplevel
  torch.manual_seed(0)
  d = dict(text_config=dict(TXT), vision_config=dict(VIS), image_token_id=248056, video_token_id=248057,
           vision_start_token_id=248053, vision_end_token_id=248054, tie_word_embeddings=True)
  cfg = transformers.Qwen3_5Config(**d)
  cfg._attn_implementation = cfg.text_config._attn_implementation = 'eager'  # pylint: disable=protected-access
  cfg.vision_config._attn_implementation = 'eager'  # pylint: disable=protected-access
  m = transformers.Qwen3_5ForConditionalGeneration(cfg).eval().float()
  with torch.no_grad():   # off the init values, so a wrong mapping cannot hide behind 0 / 1
    for _, p in m.named_parameters():
      p.add_(torch.randn_like(p) * 0.05)
  root = tmp_path_factory.mktemp('q35t')
  hf_dir = root / 'hf'
  m.save_pretrained(hf_dir, safe_serialization=True)
  json.loads((hf_dir / 'config.json').read_text())
  items, _, used = convert_q35.convert(str(hf_dir), str(root / 'ckpt'), str(MAXTEXT), overrides=MT, check_config=False)
  assert used > 0
  return m, items, root


def forward(items, run_dir, length):
  import jax  # pylint: disable=import-outside-toplevel
  import jax.numpy as jnp  # pylint: disable=import-outside-toplevel
  from flax import nnx  # pylint: disable=import-outside-toplevel
  from maxtext.configs import pyconfig  # pylint: disable=import-outside-toplevel
  from maxtext.common.common_types import MODEL_MODE_TRAIN  # pylint: disable=import-outside-toplevel
  from maxtext.utils import model_creation_utils  # pylint: disable=import-outside-toplevel
  o = dict(MT, model_name='qwen3.5-0.8b', scan_layers='false', use_multimodal='false', per_device_batch_size=1,
           max_target_length=length, max_prefill_predict_length=min(64, length), skip_jax_distributed_system='true',
           enable_checkpointing='true', async_checkpointing='false', checkpoint_storage_use_ocdbt='false',
           checkpoint_storage_use_zarr3='false', run_name='q35t-test', base_output_directory=str(run_dir),
           ici_fsdp_parallelism=1, load_parameters_path=items, **FP32)
  cfg = pyconfig.initialize(['t', str(MAXTEXT / 'src/maxtext/configs/base.yml')] + [f'{k}={v}' for k, v in o.items()])
  mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]).reshape([1] * len(cfg.mesh_axes)), cfg.mesh_axes)
  model = model_creation_utils.from_pretrained(cfg, mesh=mesh, model_mode=MODEL_MODE_TRAIN)
  graphdef, state = nnx.split(model)

  @jax.jit
  def fwd(state, ids, pos, seg):
    return nnx.merge(graphdef, state)(decoder_input_tokens=ids, decoder_positions=pos, decoder_segment_ids=seg,
                                      enable_dropout=False)

  def run(ids, pos, seg):
    with mesh:
      return np.asarray(fwd(state, jnp.asarray(ids), jnp.asarray(pos), jnp.asarray(seg)), dtype=np.float32)
  return run


def test_converted_logits_match_hf(tiny):
  import torch  # pylint: disable=import-outside-toplevel
  m, items, root = tiny
  rng = np.random.default_rng(3)
  ids = [int(x) for x in rng.integers(100, 5000, size=150)]   # several 64-token GDN chunks
  with torch.no_grad():
    ref = m(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float().numpy()
  S = 256
  a = np.zeros((1, S), np.int32)
  a[0, :len(ids)] = ids
  seg = np.zeros((1, S), np.int32)
  seg[0, :len(ids)] = 1
  pos = np.arange(S, dtype=np.int32)[None]
  got = forward(items, root / 'fwd', S)(a, pos, seg)[0, :len(ids)]
  err = np.abs(got - ref).max()
  assert (got.argmax(-1) == ref.argmax(-1)).mean() == 1.0, err
  assert err < 2e-3 * max(1.0, np.abs(ref).max()), err


def test_left_padding_does_not_change_gdn_outputs(tiny):
  _, items, root = tiny
  rng = np.random.default_rng(9)
  ids = [int(x) for x in rng.integers(100, 5000, size=40)]
  S = 256
  run = forward(items, root / 'leftpad', S)

  def row(pad):
    a = np.full((1, S), 77, np.int32)            # a real token id as the pad value: it must still not matter
    a[0, pad:pad + len(ids)] = ids
    seg = np.zeros((1, S), np.int32)
    seg[0, pad:pad + len(ids)] = 1
    pos = np.zeros((1, S), np.int32)
    pos[0, pad:pad + len(ids)] = np.arange(len(ids))
    return a, pos, seg

  base = run(*row(0))[0, :len(ids)]
  for pad in (1, 3, 13):
    got = run(*row(pad))[0, pad:pad + len(ids)]
    np.testing.assert_allclose(got, base, atol=1e-4, rtol=1e-4, err_msg=f'left pad {pad}')
