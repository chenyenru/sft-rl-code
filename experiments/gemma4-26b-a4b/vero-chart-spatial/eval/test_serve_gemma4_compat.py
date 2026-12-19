"""Tests of stage0-dev/host/serve_gemma4_compat.py (staged as host/serve_gemma4_compat.py), the transformers 5.15.1 fix
every Gemma 4 26B-A4B engine of the eval uses: the model view's config, the view itself, the restored full-attention
sizes and the K projection width check.

The config tests run under the real transformers 5.15.1 when it is importable (the serving runtime's version), e.g.
    uv run --offline --no-project --with 'transformers==5.15.1' python -m unittest test_serve_gemma4_compat
and are skipped otherwise (no stand-in for transformers). The base snapshot's config.json is read from the local
model-assets copy of the 24548b62 snapshot when it is there; otherwise it is rebuilt from rl/hf-config-24548b62.json by
taking the two flags back out (its bytes are then checked against the snapshot pin's sha256 either way).
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
RL_VIEW = EXP / 'rl' / 'hf-config-24548b62.json'
ASSETS = Path(os.path.expanduser('~/jobman-controller/experiments/gemma4-26b-gsm8k-20260911/model-assets'))
PIN = json.loads((EXP / 'stage0-dev' / 'snapshot-24548b62.json').read_text())


def load_compat():
  spec = importlib.util.spec_from_file_location('serve_gemma4_compat_t', EXP / 'stage0-dev' / 'host' / 'serve_gemma4_compat.py')
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


c = load_compat()
try:
  import transformers
  TF = transformers.__version__
except ImportError:
  TF = None
needs_tf = unittest.skipUnless(TF == '5.15.1', f'needs transformers 5.15.1 (found {TF})')


def base_config_bytes():
  """The 24548b62 snapshot's config.json: the local model-assets copy, else the RL view config without its flags."""
  if (ASSETS / 'config.json').is_file():
    return (ASSETS / 'config.json').read_bytes()
  cfg = json.loads(RL_VIEW.read_text())
  del cfg[c.FLAG]
  del cfg['text_config'][c.FLAG]
  return (json.dumps(cfg, indent=2) + '\n').encode()


def sha(b):
  return hashlib.sha256(b).hexdigest()


def header_file(path, tensors):
  """A safetensors file holding only a header ({name: shape}); the check reads nothing else."""
  h = json.dumps({n: dict(dtype='BF16', shape=s, data_offsets=[0, 0]) for n, s in tensors.items()}).encode()
  Path(path).write_bytes(struct.pack('<Q', len(h)) + h)


def layer_tensors(kinds, k_rows=None, v_full=False):
  """{name: shape} of every layer's K and V projection as the 26B holds them (K = V on full-attention layers)."""
  out = {}
  for i, kind in enumerate(kinds):
    rows = (k_rows or {}).get(i, 1024 if kind == 'full_attention' else 2048)
    out[c.K_PROJ.format(i)] = [rows, 2816]
    if kind != 'full_attention' or v_full:
      out[c.V_PROJ.format(i)] = [rows, 2816]
  return out


def model_dir(root, config_bytes, index=True, **tensor_kw):
  """A stand-in served dir: the given config.json, stand-ins of the other small files, a hidden marker, a pin of those
  five files (written as root/snapshot.json) and safetensors headers with every layer's K/V projection (two shards)."""
  d = Path(root) / 'model'
  d.mkdir()
  (d / 'config.json').write_bytes(config_bytes)
  for n in c.SMALL[1:]:
    (d / n).write_text('{}')
  (d / '.vero-visual-verified.json').write_text('{}')
  kinds = json.loads(base_config_bytes())['text_config']['layer_types']
  tensors = layer_tensors(kinds, **tensor_kw)
  first = {n: v for n, v in tensors.items() if int(n.split('.')[3]) < 15}
  first['other'] = [1]
  second = {n: v for n, v in tensors.items() if n not in first}
  header_file(d / 'model-00001-of-00002.safetensors', first)
  header_file(d / 'model-00002-of-00002.safetensors', second)
  if index:
    wm = dict({n: 'model-00001-of-00002.safetensors' for n in first}, **{n: 'model-00002-of-00002.safetensors' for n in second})
    (d / 'model.safetensors.index.json').write_text(json.dumps(dict(weight_map=wm)))
  pin = dict(files={n: sha((d / n).read_bytes()) for n in c.SMALL})
  (Path(root) / 'snapshot.json').write_text(json.dumps(pin))
  return d


class ViewConfig(unittest.TestCase):
  def test_base_view_is_the_rl_runtimes_config(self):
    raw = base_config_bytes()
    self.assertEqual(sha(raw), PIN['files']['config.json'])                 # the snapshot pin's config.json
    self.assertEqual(sha(raw), c.BASE_CONFIG_SHA256)
    view = c.view_config(raw)
    self.assertEqual(view, RL_VIEW.read_bytes())                            # byte for byte
    self.assertEqual(sha(view), c.BASE_VIEW_CONFIG_SHA256)
    self.assertEqual(c.view_config(view), view)                             # the rule is idempotent

  def test_exported_checkpoint_configs_get_the_same_treatment(self):
    base = json.loads(base_config_bytes())
    # an export may write the same config with another layout or key order, or carry the flag already (even false)
    for raw in (json.dumps(base, indent=1, sort_keys=True).encode(), json.dumps(base).encode(),
                json.dumps(dict(base, **{c.FLAG: False}, text_config=dict(base['text_config'], **{c.FLAG: False}))).encode()):
      view = json.loads(c.view_config(raw))
      self.assertIs(view[c.FLAG], True)
      self.assertIs(view['text_config'][c.FLAG], True)
      self.assertEqual({k: v for k, v in view.items() if k != c.FLAG and k != 'text_config'},
                       {k: v for k, v in base.items() if k != 'text_config'})
      self.assertEqual({k: v for k, v in view['text_config'].items() if k != c.FLAG}, base['text_config'])
    with self.assertRaises(ValueError):
      c.view_config(b'{"architectures": ["X"]}')                             # not a multimodal Gemma 4 config


class ModelView(unittest.TestCase):
  def test_view_links_every_model_file_and_rebuilds_when_stale(self):
    with tempfile.TemporaryDirectory() as d:
      m = model_dir(d, base_config_bytes())
      out = Path(d) / 'out'
      view, cfg = c.model_view(m, out)
      self.assertEqual(view, out / 'model-view')
      self.assertEqual(cfg, RL_VIEW.read_bytes())
      names = sorted(p.name for p in view.iterdir())
      self.assertEqual(names, sorted(p.name for p in m.iterdir() if not p.name.startswith('.')))   # no hidden marker
      for n in names:
        if n != 'config.json':
          self.assertEqual(os.readlink(view / n), str(m.resolve() / n))
      self.assertFalse((view / 'config.json').is_symlink())
      self.assertEqual(c.view_problems(view, m, cfg), [])
      ino = os.stat(view).st_ino
      self.assertEqual(c.model_view(m, out)[0], view)
      self.assertEqual(os.stat(view).st_ino, ino)                             # a view that checks is kept
      (m / 'extra.safetensors').write_bytes(b'')                            # the model dir changed: the view is rebuilt
      self.assertTrue(c.view_problems(view, m, cfg))
      view, _ = c.model_view(m, out)
      self.assertTrue((view / 'extra.safetensors').is_symlink())
      self.assertEqual(c.view_problems(view, m, cfg), [])
      (view / 'config.json').write_bytes(base_config_bytes())               # a view whose config lost the flag
      self.assertTrue(c.view_problems(view, m, cfg))
      view, _ = c.model_view(m, out)
      self.assertEqual((view / 'config.json').read_bytes(), cfg)
      os.unlink(view / 'tokenizer.json')                                     # a link replaced by a dangling one
      os.symlink(str(Path(d) / 'gone'), str(view / 'tokenizer.json'))
      self.assertTrue(c.view_problems(view, m, cfg))
      view, _ = c.model_view(m, out)
      self.assertEqual(c.view_problems(view, m, cfg), [])
      self.assertEqual([p.name for p in out.iterdir() if p.name.startswith('.')], [])   # no temporary or old dir left

  def test_tensor_shapes_and_weight_checks(self):
    found = dict(c.GEMMA4_26B_TEXT)
    kinds = json.loads(base_config_bytes())['text_config']['layer_types']
    for index in (True, False):                                             # through the index, or every *.safetensors
      with tempfile.TemporaryDirectory() as d:
        shapes = c.tensor_shapes(model_dir(d, base_config_bytes(), index=index))
        self.assertEqual(c.weight_problems(shapes, found, kinds), [])
        self.assertEqual((shapes[c.K_PROJ.format(0)][0][0], shapes[c.K_PROJ.format(5)][0][0]), (2048, 1024))
    for kw, why in ((dict(k_rows={11: 512}), 'layer 11 (full_attention): K projection [512, 2816]'),   # a later full layer too
                    (dict(k_rows={3: 1024}), 'layer 3 (sliding_attention): K projection [1024, 2816]'),
                    (dict(v_full=True), 'a V projection on a K = V layer')):
      with tempfile.TemporaryDirectory() as d:
        bad = c.weight_problems(c.tensor_shapes(model_dir(d, base_config_bytes(), **kw)), found, kinds)
        self.assertTrue(any(why in b for b in bad), (kw, bad))
    with tempfile.TemporaryDirectory() as d:
      m = model_dir(d, base_config_bytes())
      shard = m / 'model-00001-of-00002.safetensors'
      first = c.safetensors_shapes(shard)
      header_file(m / 'model-00002-of-00002.safetensors', dict(c.safetensors_shapes(m / 'model-00002-of-00002.safetensors'),
                                                              **{c.K_PROJ.format(0): [2048, 2816]}))   # a tensor in two shards
      with self.assertRaisesRegex(ValueError, 'is in'):
        c.tensor_shapes(m)
      header_file(m / 'model-00002-of-00002.safetensors', {n: v for n, v in first.items() if n.startswith(c.K_PROJ.format(5)[:-20])})
      with self.assertRaisesRegex(ValueError, 'is in|places'):              # the index names a shard that lacks a tensor
        c.tensor_shapes(m)
      shard.write_bytes(b'')                                                # an empty shard: ValueError, not struct.error
      with self.assertRaisesRegex(ValueError, 'not a safetensors file'):
        c.tensor_shapes(m)
    for body, why in ((b'{"a": {"shape": [1]}, "a": {"shape": [2]}}', 'duplicate keys'),
                      (b'{"a": {"shape": ["1024", 2816]}}', 'shape'), (b'{"a": {"shape": [1024.0, 2816]}}', 'shape')):
      with tempfile.TemporaryDirectory() as d:
        (Path(d) / 'x.safetensors').write_bytes(struct.pack('<Q', len(body)) + body)
        with self.assertRaisesRegex(ValueError, why):
          c.safetensors_shapes(Path(d) / 'x.safetensors')
    with tempfile.TemporaryDirectory() as d:                                # a header shorter than it says
      (Path(d) / 'x.safetensors').write_bytes(struct.pack('<Q', 100) + b'{"a": {"shape": [1]}}')
      with self.assertRaisesRegex(ValueError, 'header with'):
        c.safetensors_shapes(Path(d) / 'x.safetensors')
    with tempfile.TemporaryDirectory() as d:                                # a tensor the index does not name
      m = model_dir(d, base_config_bytes())
      idx = json.loads((m / 'model.safetensors.index.json').read_text())
      del idx['weight_map']['other']
      (m / 'model.safetensors.index.json').write_text(json.dumps(idx))
      with self.assertRaisesRegex(ValueError, 'does not name'):
        c.tensor_shapes(m)
      idx['weight_map']['other'] = 'sub/model-00001-of-00002.safetensors'  # a shard the loader's glob would not select
      (m / 'model.safetensors.index.json').write_text(json.dumps(idx))
      with self.assertRaisesRegex(ValueError, 'not top-level'):
        c.tensor_shapes(m)
    with tempfile.TemporaryDirectory() as d:                                # vLLM would load consolidated*.safetensors instead
      m = model_dir(d, base_config_bytes())
      header_file(m / 'consolidated.safetensors', {'x': [1]})
      with self.assertRaisesRegex(ValueError, 'consolidated'):
        c.tensor_shapes(m)
    shapes = {c.K_PROJ.format(0): ([], 'f')}                                # an empty K shape: a problem, not IndexError
    self.assertTrue(c.weight_problems(shapes, dict(found, hidden_size=2816), ['sliding_attention']))
    good = {c.K_PROJ.format(0): ([2048, 2816], 'f'), c.V_PROJ.format(0): ([2048, 2815], 'f')}
    self.assertTrue(any('V projection' in b for b in c.weight_problems(good, dict(found, hidden_size=2816), ['sliding_attention'])))

  def test_small_files_are_the_pins(self):
    with tempfile.TemporaryDirectory() as d:
      m = model_dir(d, base_config_bytes())
      pin = json.loads((Path(d) / 'snapshot.json').read_text())
      self.assertEqual(c.file_problems(m, pin), [])
      self.assertEqual(pin['files']['config.json'], PIN['files']['config.json'])   # the fixture's config is the snapshot's
      (m / 'tokenizer.json').write_text('{"changed": 1}')
      self.assertEqual(c.file_problems(m, pin), ["tokenizer.json is not the snapshot pin's"])
      self.assertEqual(len(c.file_problems(m, PIN)), 4)                     # stand-in tokenizer and processor files


class FakeLLM:
  def __init__(self, text):
    self.llm_engine = type('E', (), {})()
    if text is not None:
      self.llm_engine.vllm_config = type('V', (), {'model_config': type('M', (), {'hf_text_config': text})()})()


@needs_tf
class ConfigFix(unittest.TestCase):
  """Under transformers 5.15.1 itself. The patch is process-wide (as on the VM), so the unpatched behaviour is shown
  first, in the first test."""

  def setUp(self):
    self.env = mock.patch.dict(os.environ, {'VLLM_ENABLE_V1_MULTIPROCESSING': '0'})
    self.env.start()
    self.addCleanup(self.env.stop)
    os.environ.pop('TPU_MULTIHOST_BACKEND', None)

  def test_1_head_dim_and_global_sizes(self):
    from transformers import AutoConfig  # pylint: disable=import-outside-toplevel
    from transformers.models.gemma4 import configuration_gemma4  # pylint: disable=import-outside-toplevel
    with tempfile.TemporaryDirectory() as d:
      m = model_dir(d, base_config_bytes())
      if not getattr(configuration_gemma4.Gemma4TextConfig.__init__, '_serve_restores_global_attributes', False):
        text = AutoConfig.from_pretrained(str(m)).get_text_config()        # the failure the engines hit on 12-07
        with self.assertRaisesRegex(Exception, 'per-layer attribute'):
          _ = text.head_dim
        self.assertNotIn('global_head_dim', text.__dict__)
      view, record = c.prepare(m, Path(d) / 'out', Path(d) / 'snapshot.json')
      self.assertEqual(record['text'], c.GEMMA4_26B_TEXT)
      self.assertEqual((record['layers'], record['full_attention_layers']), (30, [5, 11, 17, 23, 29]))
      self.assertEqual(record['k_proj_rows'], {'0': 2048, '5': 1024})
      self.assertEqual((record['source_config_sha256'], record['view_config_sha256']), (c.BASE_CONFIG_SHA256, c.BASE_VIEW_CONFIG_SHA256))
      text = AutoConfig.from_pretrained(str(view)).get_text_config()
      self.assertEqual((text.head_dim, text.num_key_value_heads, text.global_head_dim, text.num_global_key_value_heads), (256, 8, 512, 2))
      self.assertEqual(c.probe(view)[0], c.GEMMA4_26B_TEXT)                 # head_dim (vLLM's read) no longer raises
      self.assertEqual(c.engine_check(FakeLLM(text)), c.GEMMA4_26B_TEXT)     # the engine's own config, read back
      with self.assertRaisesRegex(RuntimeError, 'cannot be reached'):       # not reachable: not known to hold
        c.engine_check(FakeLLM(None))
      plain = AutoConfig.from_pretrained(str(view)).get_text_config()
      plain.__dict__['global_head_dim'] = 256                                # a config the fix did not reach
      with self.assertRaisesRegex(RuntimeError, 'did not reach the engine'):
        c.engine_check(FakeLLM(plain))

  def test_2_checks_fail_closed(self):
    base = base_config_bytes()
    with tempfile.TemporaryDirectory() as d:                                # 256-wide full-attention K: caches and weights disagree
      m = model_dir(d, base, k_rows={5: 512})
      with self.assertRaisesRegex(RuntimeError, 'KV caches would not match'):
        c.prepare(m, Path(d) / 'out', Path(d) / 'snapshot.json')
    with tempfile.TemporaryDirectory() as d:                                # the real snapshot pin: stand-in tokenizer files differ
      m = model_dir(d, base)
      with self.assertRaisesRegex(RuntimeError, "not the snapshot pin's"):
        c.prepare(m, Path(d) / 'out', EXP / 'stage0-dev' / 'snapshot-24548b62.json')
    with tempfile.TemporaryDirectory() as d:                                # the same config re-serialized: the same view
      m = model_dir(d, json.dumps(json.loads(base), indent=1, sort_keys=True).encode())
      self.assertEqual(c.prepare(m, Path(d) / 'out', Path(d) / 'snapshot.json')[1]['view_config_sha256'], c.BASE_VIEW_CONFIG_SHA256)
    with tempfile.TemporaryDirectory() as d:                                # another config with the same sizes (its own pin)
      m = model_dir(d, json.dumps(dict(json.loads(base), initializer_range=0.03), indent=2).encode())
      with self.assertRaisesRegex(RuntimeError, 'the view config is'):
        c.prepare(m, Path(d) / 'out', Path(d) / 'snapshot.json')
    for env, why in (({'VLLM_ENABLE_V1_MULTIPROCESSING': '1'}, 'VLLM_ENABLE_V1_MULTIPROCESSING'), ({'TPU_MULTIHOST_BACKEND': 'ray'}, 'ray')):
      with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, env):
        m = model_dir(d, base)
        with self.assertRaisesRegex(RuntimeError, why):
          c.prepare(m, Path(d) / 'out', Path(d) / 'snapshot.json')

  def test_3_text_config_layouts(self):
    from transformers import AutoConfig  # pylint: disable=import-outside-toplevel
    c.restore_global_attributes()
    base = json.loads(base_config_bytes())
    for change, why in ((dict(global_head_dim=256), 'sizes'), (dict(num_global_key_value_heads=8), 'sizes'),
                        (dict(attention_k_eq_v=False), 'attention_k_eq_v')):
      with tempfile.TemporaryDirectory() as d:
        cfg = dict(base, text_config=dict(base['text_config'], **change))
        (Path(d) / 'config.json').write_bytes(c.view_config(json.dumps(cfg).encode()))
        _, _, bad = c.text_problems(AutoConfig.from_pretrained(d).get_text_config())
        self.assertTrue(any(why in b for b in bad), (change, bad))
    with tempfile.TemporaryDirectory() as d:
      (Path(d) / 'config.json').write_bytes(c.view_config(json.dumps(base).encode()))
      self.assertEqual(c.text_problems(AutoConfig.from_pretrained(d).get_text_config())[2], [])


if __name__ == '__main__':
  unittest.main()
