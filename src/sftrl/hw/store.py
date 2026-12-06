"""Layout files: one JSON per (model, kind) in src/sftrl/hw/layouts/, e.g. gemma4-e4b-rl.json.

A file holds the recipe it was sized for and, per accelerator, an ordered fallback list of layouts. Every hardware
setting is written out (no hidden defaults), so what the file says is what the run gets. The loader is strict: an
unknown or missing key is an error, so a typo cannot silently fall back to a default.

{
  "schema_version": 1,
  "model": "gemma4-e4b",                 # a key of models.MODELS
  "kind": "rl",                          # "sft" or "rl"
  "sized_for": {...},                    # sft: global_batch, max_length, weight_dtype; rl: prompts_per_update, generations,
                                         # extra_prompts, max_target_length
  "notes": "...", "source": "...",
  "layouts": {"v6e-32": [{"name": ..., ...}, ...]}   # first entry first; later ones are fallbacks
}

Each layout entry may carry "zones" (a placement restriction) and "verified": a list of runs it trained or sampled in, each with "run", "evidence" (a path or
journal reference) and "differs" (how that run's recipe differed from sized_for, or "").
"""
import json
import math
from pathlib import Path

from . import accelerators
from .layout import Layout, RlRecipe, SftRecipe
from .models import MODELS

DIR = Path(__file__).resolve().parent / 'layouts'
SCHEMA_VERSION = 1


BOUND = 10 ** 6   # every count and share in a layout file is far below this; larger values are typos or garbage


def _int(v):
  return isinstance(v, int) and not isinstance(v, bool) and abs(v) <= BOUND


def _num(v):
  if isinstance(v, bool) or not isinstance(v, (int, float)):
    return False
  return (isinstance(v, int) or math.isfinite(v)) and abs(v) <= BOUND


def _strs(v):
  return isinstance(v, list) and all(isinstance(x, str) for x in v)


# key: type check (a value of None is never accepted; leave an optional key out instead)
FILE_KEYS = {'schema_version': _int, 'model': lambda v: isinstance(v, str), 'kind': lambda v: isinstance(v, str),
             'sized_for': lambda v: isinstance(v, dict), 'notes': lambda v: isinstance(v, str),
             'source': lambda v: isinstance(v, str), 'layouts': lambda v: isinstance(v, dict) and bool(v)}
SIZED_FOR = {'sft': {'global_batch': _int, 'max_length': _int, 'weight_dtype': lambda v: v in ('float32', 'bfloat16')},
             'rl': {'prompts_per_update': _int, 'generations': _int, 'extra_prompts': _int, 'max_target_length': _int}}
COMMON = {'name': lambda v: isinstance(v, str) and bool(v), 'hosts': _int, 'devices': _int, 'fsdp': _int, 'tp': _int}
_bool = lambda v: isinstance(v, bool)  # noqa: E731
REQUIRED = {'sft': dict(COMMON, per_device_batch=_num),
            'rl': dict(COMMON, micro=_int, rollout_dp=_int, rollout_tp=_int, rollout_ep=_int, max_num_seqs=_int,
                       offload=_bool, dp_attention=_bool, split_axes=_bool, hbm_vllm=_num)}
_SHARED_OPTIONAL = {'extra_args': _strs, 'zones': _strs, 'verified': lambda v: isinstance(v, list),
                    'notes': lambda v: isinstance(v, str)}
OPTIONAL = {'sft': dict(_SHARED_OPTIONAL), 'rl': dict(_SHARED_OPTIONAL, block_size=_int, kv_blocks=_int)}
VERIFIED_KEYS = {'run': lambda v: isinstance(v, str) and bool(v), 'evidence': lambda v: isinstance(v, str) and bool(v),
                 'differs': lambda v: isinstance(v, str)}


# Hardware settings a recipe.yml may set at top level, which every layout of the file inherits unless the layout sets
# its own value; "recipe_settings" records them (rl files only), and the tests check them against the recipe. A host
# shim uses them to rebuild the old layouts.py dicts, which left inherited values out.
RECIPE_SETTINGS = {'hbm_utilization_vllm': _num, 'vllm_num_gpu_blocks_override': _int, 'enable_dp_attention': _bool,
                   'allow_split_physical_axes': _bool, 'rollout_expert_parallelism': _int,
                   'rollout_data_parallelism': _int}


class LayoutFileError(ValueError):
  pass


def _check(where, got, required, optional=None):
  optional = optional or {}
  if not isinstance(got, dict):
    raise LayoutFileError(f'{where}: must be an object, not {type(got).__name__}')
  missing, unknown = set(required) - set(got), set(got) - set(required) - set(optional)
  if missing or unknown:
    raise LayoutFileError(f'{where}: missing {sorted(missing)}, unknown {sorted(unknown)}')
  bad = [k for k, v in got.items() if not {**required, **optional}[k](v)]
  if bad:
    raise LayoutFileError(f'{where}: wrong type or value for {sorted(bad)}: {[got[k] for k in sorted(bad)]}')


def recipe_of(doc):
  s = doc['sized_for']
  if doc['kind'] == 'sft':
    return SftRecipe(global_batch=s['global_batch'])
  return RlRecipe(prompts_per_update=s['prompts_per_update'], generations=s['generations'],
                  extra_prompts=s['extra_prompts'])


def parse(doc, where='layout file'):
  """(layouts in file order, ModelFacts, recipe) from a decoded layout file."""
  if not isinstance(doc, dict):
    raise LayoutFileError(f'{where}: top level must be an object')
  _check(where, doc, FILE_KEYS, {'recipe_settings': lambda v: isinstance(v, dict)})
  if doc['schema_version'] != SCHEMA_VERSION:
    raise LayoutFileError(f'{where}: schema_version {doc["schema_version"]!r}, expected {SCHEMA_VERSION}')
  kind = doc['kind']
  if kind not in REQUIRED:
    raise LayoutFileError(f'{where}: kind must be sft or rl, not {kind!r}')
  if doc['model'] not in MODELS:
    raise LayoutFileError(f'{where}: unknown model {doc["model"]!r} (models.MODELS: {sorted(MODELS)})')
  _check(f'{where} sized_for', doc['sized_for'], SIZED_FOR[kind])
  if 'recipe_settings' in doc:
    if kind != 'rl':
      raise LayoutFileError(f'{where}: recipe_settings is for rl files only')
    _check(f'{where} recipe_settings', doc['recipe_settings'], {}, RECIPE_SETTINGS)
  out = []
  catalog = set(accelerators.names())
  for acc, entries in doc['layouts'].items():
    if acc not in catalog:
      raise LayoutFileError(f'{where}: unknown accelerator {acc[:40]!r} (not in accelerators.py)')
    if not isinstance(entries, list) or not entries:
      raise LayoutFileError(f'{where} {acc}: needs a non-empty list of layouts')
    for i, e in enumerate(entries):
      at = f'{where} {acc}[{i}]'
      _check(at, e, REQUIRED[kind], OPTIONAL[kind])
      for j, v in enumerate(e.get('verified', [])):
        _check(f'{at} verified[{j}]', v, VERIFIED_KEYS)
    names = [e['name'] for e in entries]
    if len(set(names)) != len(names):
      raise LayoutFileError(f'{where} {acc}: duplicate layout names {names}')
    for e in entries:
      fields = {k: v for k, v in e.items() if k not in ('verified', 'extra_args', 'zones')}
      out.append(Layout(accelerator=acc, kind=kind, extra_args=tuple(e.get('extra_args', ())),
                        zones=tuple(e.get('zones', ())), verified=tuple(e.get('verified', ())), source=where,
                        **fields))
  return out, MODELS[doc['model']], recipe_of(doc)


def _no_duplicates(pairs):
  keys = [k for k, _ in pairs]
  dup = sorted({k for k in keys if keys.count(k) > 1})
  if dup:
    raise LayoutFileError(f'duplicate JSON keys {dup}')
  return dict(pairs)


def _no_constant(name):
  raise LayoutFileError(f'{name} is not valid in a layout file')


def _finite_float(text):
  v = float(text)
  if not math.isfinite(v):
    raise LayoutFileError(f'{text} overflows a float')
  return v


def decode(text, where='layout file'):
  try:
    return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant, parse_float=_finite_float)
  except LayoutFileError as e:
    raise LayoutFileError(f'{where}: {e}') from None
  except ValueError as e:   # JSONDecodeError, or an integer literal past Python's digit limit
    raise LayoutFileError(f'{where}: not valid JSON: {e}') from None


def load(name_or_path):
  """Load 'gemma4-e4b-rl' (from DIR) or a path to a layout file."""
  path = Path(name_or_path)
  if path.suffix != '.json':
    path = DIR / f'{name_or_path}.json'
  return parse(decode(path.read_text(), where=path.name), where=path.name)


def sized_for(name_or_path):
  """The sized_for block of a layout file (lengths and dtype too, which the recipe object leaves out)."""
  path = Path(name_or_path)
  if path.suffix != '.json':
    path = DIR / f'{name_or_path}.json'
  doc = decode(path.read_text(), where=path.name)
  parse(doc, where=path.name)
  return doc['sized_for']


def names():
  return sorted(p.stem for p in DIR.glob('*.json'))


def sweep_entry(layout):
  """One layout in the E4B sft/sweep.json format, keys in that file's order, so json.dumps gives the same SFT_LAYOUT
  string the supervisor passed to workers before the switch."""
  if layout.kind != 'sft':
    raise ValueError(f'{layout.name}: only sft layouts have a sweep.json form')
  return {'name': layout.name, 'devices': layout.devices, 'processes': layout.hosts,
          'ici_fsdp_parallelism': layout.fsdp, 'ici_tensor_parallelism': layout.tp,
          'per_device_batch_size': layout.per_device_batch, 'extra_args': list(layout.extra_args)}


def sweep_table(name_or_path='gemma4-e4b-sft'):
  """{accelerator: [sweep.json-format layout, ...]} in file order: what supervisor.py's LAYOUTS held when it read
  sft/sweep.json. A fresh copy on every call, so a caller that filters it does not change another's."""
  layouts, _, _ = load(name_or_path)
  out = {}
  for x in layouts:
    out.setdefault(x.accelerator, []).append(sweep_entry(x))
  return out


def fallbacks(layouts, accelerator):
  """The ordered layouts for one accelerator (first is preferred; the next is tried after an OOM)."""
  return [x for x in layouts if x.accelerator == accelerator]
