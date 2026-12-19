"""Gemma 4 26B-A4B on the serving runtime (transformers 5.15.1, vLLM 0ba2aa35, tpu-inference 0.0.0.post2), for every
engine that serves it: stage 0's serve step (host/serve_run.py), the chart SFT checkpoint auto-eval and the base eval's
chart path (chart/ceval_run.py), and the base eval's other benchmarks (visual/vrun.py). Staged as
host/serve_gemma4_compat.py next to serve_run.py. The same fix as the RL runtimes (rl/entry.py
restore_gemma4_global_attributes and probe_text_config, rl/hf-config-24548b62.json, smoke 2026-12-04).

transformers 5.15.1 keeps Gemma 4's per-layer sizes (256-wide local, 512-wide global heads) only in per_layer_config:
  1. reading config.head_dim raises AmbiguousGlobalPerLayerAttributeError, and vLLM reads it. The engine loads a model
     view instead of the model dir (model_view): a directory holding a symlink to every entry of the model dir, except
     config.json, which is the model's config with allow_global_per_layer_attribute_access = true at the top level
     and in text_config (view_config). For the base snapshot this is rl/hf-config-24548b62.json byte for byte;
  2. global_head_dim (512) and num_global_key_value_heads (2) are no longer attributes. tpu-inference sizes the
     full-attention layers' KV caches from global_head_dim and silently falls back to head_dim (256), which would build
     256-wide caches against 512-wide K/V and serve wrong outputs. restore_global_attributes() wraps
     Gemma4TextConfig.__init__ to put both back from the first full-attention layer's config, for every config this
     process builds (vLLM's included); it must run before the engine is built, in the engine's process.
prepare() does both and checks, fail closed (RuntimeError or ValueError; the callers exit 4 before the engine is built):
  runtime   transformers is 5.15.1; the engine is built in this process (VLLM_ENABLE_V1_MULTIPROCESSING=0, no Ray);
  files     the model dir's config, generation config, processor and tokenizer files are the snapshot pin's (every
            served directory holds the snapshot's own: the base snapshot, and exports, which copy them), so its view
            config is always BASE_VIEW_CONFIG_SHA256;
  config    the text config AutoConfig loads from the view (as vLLM does): the sizes GEMMA4_26B_TEXT, K = V on the
            full-attention layers (attention_k_eq_v), and every layer's own sizes those of its kind (LAYOUT);
  weights   every layer's K (and V) projection, from the safetensors headers the engine will load (each tensor in the
            shard the index names, no tensor twice): rows = that layer kind's KV heads x head dim, no V on K = V layers.
engine_check(llm) then reads the sizes back from the built engine's own text config.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import uuid

TRANSFORMERS = '5.15.1'
FLAG = 'allow_global_per_layer_attribute_access'
GEMMA4_26B_TEXT = dict(global_head_dim=512, num_global_key_value_heads=2, head_dim=256, num_key_value_heads=8)
LAYOUT = {'full_attention': (512, 2), 'sliding_attention': (256, 8)}   # layer kind -> (head dim, KV heads)
SMALL = ('config.json', 'generation_config.json', 'processor_config.json', 'tokenizer.json', 'tokenizer_config.json')
# the base snapshot's config.json (snapshot.json, 24548b62) and its view config (= rl/hf-config-24548b62.json)
BASE_CONFIG_SHA256 = '0364256c5de7863a22b5dd666043d542d42b681c02fd83eb67dc7b483d859e96'
BASE_VIEW_CONFIG_SHA256 = 'e5ed3b1c148262475e721161d20a709f06b5252fe03d56b8b7fac95d76efdeef'
VIEW_NAME = 'model-view'
K_PROJ = 'model.language_model.layers.{}.self_attn.k_proj.weight'
V_PROJ = 'model.language_model.layers.{}.self_attn.v_proj.weight'
RULE = ('view config = json.loads(model config.json); config["allow_global_per_layer_attribute_access"] = True; '
        'config["text_config"]["allow_global_per_layer_attribute_access"] = True; json.dumps(config, indent=2) + "\\n" '
        '(keys in the model config\'s order, a new key last); every other entry of the model dir: a symlink to it')


def sha256_bytes(b):
  return hashlib.sha256(b).hexdigest()


def sha256_file(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for b in iter(lambda: f.read(1 << 22), b''):
      h.update(b)
  return h.hexdigest()


def view_config(raw):
  """The view's config.json bytes from the model's config.json bytes (RULE)."""
  config = json.loads(raw)
  if not isinstance(config, dict) or not isinstance(config.get('text_config'), dict):
    raise ValueError('config.json has no text_config: not a Gemma 4 multimodal config')
  config[FLAG] = True
  config['text_config'][FLAG] = True
  return (json.dumps(config, indent=2) + '\n').encode()


def _entries(model_dir):
  """Names of the model dir that the view links (every entry but config.json and hidden ones: .cache, markers)."""
  return sorted(p.name for p in Path(model_dir).iterdir() if p.name != 'config.json' and not p.name.startswith('.'))


def view_problems(view, model_dir, config_bytes):
  """[problem] of an existing view against the model dir: exactly its entries, each a symlink to the model dir's
  entry that resolves, and config.json a regular file with config_bytes."""
  view, src = Path(view), Path(model_dir).resolve()
  want = _entries(src)
  have = sorted(p.name for p in view.iterdir() if p.name != 'config.json')
  out = [] if have == want else [f'entries {sorted(set(have) ^ set(want))[:5]} differ from the model dir']
  out += [f'{n} does not link to the model dir' for n in want if n in have
          and not ((view / n).is_symlink() and os.readlink(view / n) == str(src / n) and (view / n).exists())]
  cfg = view / 'config.json'
  if cfg.is_symlink() or not cfg.is_file() or cfg.read_bytes() != config_bytes:
    out.append('config.json is not the view config of the model\'s config.json')
  return out


def model_view(model_dir, where):
  """(view dir, its config bytes): <where>/model-view for model_dir (RULE). Built under a temporary name and renamed
  into place; an existing view is kept only when view_problems finds nothing, otherwise moved aside and replaced. The
  view is the engine's own: <where> is that engine's output dir (one engine per output dir)."""
  src = Path(model_dir).resolve()
  cfg = view_config((src / 'config.json').read_bytes())
  view = Path(where) / VIEW_NAME
  if view.is_dir() and not view.is_symlink() and not view_problems(view, src, cfg):
    return view, cfg
  Path(where).mkdir(parents=True, exist_ok=True)
  tag = uuid.uuid4().hex[:8]
  tmp, old = Path(where) / f'.{VIEW_NAME}.tmp-{tag}', Path(where) / f'.{VIEW_NAME}.old-{tag}'
  try:
    tmp.mkdir()
    for n in _entries(src):
      os.symlink(str(src / n), str(tmp / n))
    (tmp / 'config.json').write_bytes(cfg)
    bad = view_problems(tmp, src, cfg)   # checked before it replaces anything
    if bad:
      raise RuntimeError(f'a model view of {src} does not check: {bad[:3]}')
    if view.is_symlink() or view.exists():
      os.rename(view, old)
    try:
      os.rename(tmp, view)
    except OSError:
      if old.exists() and not view.exists():
        os.rename(old, view)   # the previous view back
      raise
  finally:
    for p in (tmp, old):
      if p.is_symlink() or p.is_file():
        p.unlink()
      elif p.exists():
        shutil.rmtree(p)
  return view, cfg


def runtime_problems():
  """[problem] with the process the engine will be built in: transformers 5.15.1, the engine in this process."""
  import transformers  # pylint: disable=import-outside-toplevel
  out = [] if transformers.__version__ == TRANSFORMERS else [f'transformers {transformers.__version__}, the fix is for {TRANSFORMERS}']
  if os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING') != '0':
    out.append('VLLM_ENABLE_V1_MULTIPROCESSING is not 0: the engine core would build its config in another process, unpatched')
  if os.environ.get('TPU_MULTIHOST_BACKEND', '').lower() == 'ray':
    out.append('TPU_MULTIHOST_BACKEND=ray: another executor, in other processes')
  return out


def file_problems(model_dir, pin):
  """[problem] of the model dir's small files (SMALL) against the snapshot pin ({'files': {name: sha256}})."""
  d = Path(model_dir)
  return [f'{n} is not the snapshot pin\'s' for n in SMALL if not (d / n).is_file() or sha256_file(d / n) != pin['files'].get(n)]


def restore_global_attributes():
  """Wraps Gemma4TextConfig.__init__ (once per process): global_head_dim and num_global_key_value_heads, when the
  config does not set them itself, from the first full-attention layer's per-layer config (rl/entry.py's rule)."""
  import functools  # pylint: disable=import-outside-toplevel
  from transformers.models.gemma4 import configuration_gemma4  # pylint: disable=import-outside-toplevel
  text_init = configuration_gemma4.Gemma4TextConfig.__init__
  if getattr(text_init, '_serve_restores_global_attributes', False):
    return

  @functools.wraps(text_init)
  def gemma4_text_init(self, *args, **kwargs):
    text_init(self, *args, **kwargs)
    per_layer = getattr(self, 'per_layer_config', None)
    kinds = self.__dict__.get('layer_types') or []
    full = [i for i, k in enumerate(kinds) if k == 'full_attention']
    if per_layer and full:
      for name, source in (('global_head_dim', 'head_dim'), ('num_global_key_value_heads', 'num_key_value_heads')):
        if name not in self.__dict__:
          self.__dict__[name] = getattr(per_layer[full[0]], source)
  gemma4_text_init._serve_restores_global_attributes = True   # pylint: disable=protected-access
  configuration_gemma4.Gemma4TextConfig.__init__ = gemma4_text_init


def text_problems(text):
  """({size: value}, layer kinds, [problem]) of a Gemma 4 text config: the GEMMA4_26B_TEXT sizes, K = V on the
  full-attention layers, and every layer's own (head dim, KV heads) those of its kind (LAYOUT)."""
  try:
    found = {name: getattr(text, name, None) for name in GEMMA4_26B_TEXT}
    k_eq_v = getattr(text, 'attention_k_eq_v', None)
    kinds = list(text.__dict__.get('layer_types') or [])
    per_layer = getattr(text, 'per_layer_config', None)
    layers = [(per_layer[i].head_dim, per_layer[i].num_key_value_heads) for i in range(len(kinds))] if per_layer else None
  except Exception as e:  # pylint: disable=broad-except   (AmbiguousGlobalPerLayerAttributeError: the flag is not in effect)
    return {}, [], [f'the Gemma 4 text config cannot be read: {type(e).__name__}: {str(e)[:200]}']
  out = [] if found == GEMMA4_26B_TEXT else [f'sizes {found}, expected {GEMMA4_26B_TEXT}']
  if k_eq_v is not True:
    out.append(f'attention_k_eq_v is {k_eq_v!r}: the full-attention layers would not share K and V')
  if not kinds or set(kinds) - set(LAYOUT) or 'full_attention' not in kinds or 'sliding_attention' not in kinds:
    out.append(f'layer types {sorted(set(kinds))}')
  elif layers is None:
    out.append('no per_layer_config')
  else:
    out += [f'layer {i} ({k}): head dim and KV heads {layers[i]}, its kind has {LAYOUT[k]}' for i, k in enumerate(kinds) if layers[i] != LAYOUT[k]][:3]
  return found, kinds, out


def probe(view):
  """({size: value}, layer kinds) as AutoConfig loads the view's text config; RuntimeError when text_problems finds any."""
  from transformers import AutoConfig  # pylint: disable=import-outside-toplevel
  found, kinds, bad = text_problems(AutoConfig.from_pretrained(str(view)).get_text_config())
  if bad:
    raise RuntimeError(f'Gemma 4 26B text config: {"; ".join(bad)}')
  return found, kinds


def _no_duplicates(pairs):
  keys = [k for k, _ in pairs]
  if len(set(keys)) != len(keys):
    raise ValueError(f'duplicate keys {sorted({k for k in keys if keys.count(k) > 1})[:2]}')
  return dict(pairs)


def safetensors_shapes(path):
  """{tensor name: shape} from a safetensors file's header (its first 8 + N bytes; no tensor data is read): the whole
  N-byte header, a JSON object without duplicate keys, every shape a list of non-negative ints. ValueError otherwise."""
  try:
    with open(path, 'rb') as f:
      head = f.read(8)
      n = struct.unpack('<Q', head)[0] if len(head) == 8 else 0
      if not 0 < n < 1 << 27:
        raise ValueError(f'{n}-byte header')
      raw = f.read(n)
      if len(raw) != n:
        raise ValueError(f'a {n}-byte header with {len(raw)} bytes')
      header = json.loads(raw, object_pairs_hook=_no_duplicates)
    out = {}
    for k, v in header.items():
      if k == '__metadata__':
        continue
      shape = v['shape']
      if not isinstance(shape, list) or not all(type(x) is int and x >= 0 for x in shape):   # pylint: disable=unidiomatic-typecheck
        raise ValueError(f'{k}: shape {shape!r}')
      out[k] = shape
    return out
  except (ValueError, KeyError, TypeError, AttributeError) as e:
    raise ValueError(f'{path}: not a safetensors file ({type(e).__name__}: {str(e)[:120]})') from e


def tensor_shapes(model_dir):
  """{name: (shape, file)} of every tensor of the safetensors files the engine loads: the files the index names (each
  tensor must be in the shard the index gives), or every *.safetensors without an index. ValueError for a tensor in
  two files or an index entry its shard does not hold."""
  d = Path(model_dir)
  index = d / 'model.safetensors.index.json'
  weight_map = None
  visible = sorted(p.name for p in d.glob('*.safetensors'))
  if any(n.startswith('consolidated') for n in visible):
    raise ValueError(f'{visible[:3]}: a consolidated*.safetensors file would switch vLLM\'s loader to another format')
  if index.is_file():
    try:
      weight_map = json.loads(index.read_text(), object_pairs_hook=_no_duplicates)['weight_map']
      if not isinstance(weight_map, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in weight_map.items()):
        raise TypeError('weight_map is not {tensor: file}')
    except (ValueError, KeyError, TypeError) as e:
      raise ValueError(f'{index}: unreadable ({type(e).__name__}: {str(e)[:120]})') from e
    files = sorted(set(weight_map.values()))
    odd = [f for f in files if f not in visible]   # flat names the loader's glob selects
    if odd:
      raise ValueError(f'the index names shards {odd[:2]} that are not top-level *.safetensors files of {d}')
  else:
    files = visible
  out = {}
  for f in files:
    for name, shape in safetensors_shapes(d / f).items():
      if name in out:
        raise ValueError(f'{name} is in {out[name][1]} and in {f}')
      out[name] = (shape, f)
  if weight_map is not None:
    bad = sorted(n for n, f in weight_map.items() if out.get(n, (None, None))[1] != f)
    if bad:
      raise ValueError(f'the index places {bad[:2]} in shards that do not hold them')
    extra = sorted(set(out) - set(weight_map))
    if extra:
      raise ValueError(f'the shards hold {extra[:2]} that the index does not name')
  return out


def weight_problems(shapes, found, kinds):
  """[problem] of every layer's K and V projection against its kind: rows = KV heads x head dim; the full-attention
  layers (K = V) without a V projection, the sliding ones with one as wide as K."""
  want = {'full_attention': found['num_global_key_value_heads'] * found['global_head_dim'],
          'sliding_attention': found['num_key_value_heads'] * found['head_dim']}
  hidden = found.get('hidden_size')
  ok = lambda t, rows: t is not None and len(t[0]) == 2 and t[0][0] == rows and (hidden is None or t[0][1] == hidden)  # noqa: E731
  out = []
  for i, kind in enumerate(kinds):
    k, v = shapes.get(K_PROJ.format(i)), shapes.get(V_PROJ.format(i))
    if not ok(k, want[kind]):
      out.append(f'layer {i} ({kind}): K projection {k[0] if k else None}, the config gives [{want[kind]}, {hidden}]')
    if kind == 'full_attention' and v is not None:
      out.append(f'layer {i}: a V projection on a K = V layer')
    if kind != 'full_attention' and not ok(v, want[kind]):
      out.append(f'layer {i} ({kind}): V projection {v[0] if v else None}, the config gives [{want[kind]}, {hidden}]')
  return out


def prepare(model_dir, where, pin_path):
  """The engine's model: the checks above, the view for model_dir under `where`, the config fix in this process.
  Returns (view dir, record for meta.json); RuntimeError or ValueError when anything does not hold."""
  bad = runtime_problems() + file_problems(model_dir, json.loads(Path(pin_path).read_text()))
  if bad:
    raise RuntimeError('; '.join(bad[:4]))
  view, cfg = model_view(model_dir, where)
  if sha256_bytes(cfg) != BASE_VIEW_CONFIG_SHA256:
    raise RuntimeError(f'the view config is {sha256_bytes(cfg)[:12]}, not {BASE_VIEW_CONFIG_SHA256[:12]} (rl/hf-config-24548b62.json)')
  restore_global_attributes()
  found, kinds = probe(view)
  shapes = tensor_shapes(view)
  from transformers import AutoConfig  # pylint: disable=import-outside-toplevel
  hidden = AutoConfig.from_pretrained(str(view)).get_text_config().hidden_size
  bad = weight_problems(shapes, dict(found, hidden_size=hidden), kinds)
  if bad:
    raise RuntimeError(f'the weights do not match the config, the KV caches would not match them: {"; ".join(bad[:3])}')
  rows = {str(i): shapes[K_PROJ.format(i)][0][0] for i in sorted({kinds.index('sliding_attention'), kinds.index('full_attention')})}
  return view, dict(view=str(view), source_config_sha256=sha256_file(Path(model_dir) / 'config.json'), view_config_sha256=sha256_bytes(cfg),
                    text=found, layers=len(kinds), full_attention_layers=[i for i, k in enumerate(kinds) if k == 'full_attention'],
                    k_proj_rows=rows, rule=RULE)


def engine_text_config(llm):
  """The text config the built engine holds (vLLM's model config), or None when this vLLM's objects do not lead there."""
  for path in (('llm_engine', 'vllm_config', 'model_config', 'hf_text_config'), ('llm_engine', 'model_config', 'hf_text_config')):
    obj = llm
    try:
      for name in path:
        obj = getattr(obj, name)
      return obj
    except AttributeError:
      continue
  return None


def engine_check(llm):
  """{size: value} read back from the built engine's own text config (vLLM 0ba2aa35: llm.llm_engine.vllm_config.
  model_config.hf_text_config) with text_problems' checks; RuntimeError when it cannot be reached or does not hold."""
  text = engine_text_config(llm)
  if text is None:
    raise RuntimeError('the engine\'s text config cannot be reached through llm.llm_engine, so the fix is not known to have reached it')
  found, _kinds, bad = text_problems(text)
  if bad:
    raise RuntimeError(f'the engine\'s text config: {"; ".join(bad)}: the config fix did not reach the engine')
  return found
