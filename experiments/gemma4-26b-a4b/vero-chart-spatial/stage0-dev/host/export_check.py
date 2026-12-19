"""Checks of a MaxText -> Hugging Face export against the base snapshot, tensor by tensor (Python with numpy; it reads
the safetensors files itself, so no JAX, torch or safetensors package is involved; host/export.sh runs it with the
runtime venv's Python, the tests with the controller's).

    export_check.py index     SNAPSHOT_DIR OUT.json           the snapshot's tensors {name: dtype, shape, file} (headers only)
    export_check.py shard     MODEL SHARD.safetensors SHARD_NAME SNAPSHOT_DIR INDEX.json RECORDS.jsonl WORK_DIR [TOWER]
                              one exported shard against the snapshot: a record per tensor (with the shard it is in) is
                              appended to RECORDS.jsonl; the projector's bytes are kept as WORK_DIR/projector-<MODEL>.bin.
                              With TOWER (export_projector.py --tower: the checkpoint's vision tower as stored, in HF
                              names and orientation), every vision-tower tensor of the shard is also compared, element by
                              element, with that tensor rounded to bf16 (tower_exact / tower_size in its record)
    export_check.py exported-index MODEL EXPORTED_model.safetensors.index.json RECORDS.jsonl
                              the index file serving will read: exactly the exported tensors, each at the shard holding it
    export_check.py verdict   base INDEX.json BASE.jsonl                      -> result tokens, or EXPORT_FAIL <reason> <detail>
    export_check.py verdict   trained INDEX.json TRAINED.jsonl BASE.jsonl     (the vision encoder was frozen)
    export_check.py verdict   vision INDEX.json TRAINED.jsonl BASE.jsonl TOWER_TRAINED.json TOWER_BASE.json
                              (the vision encoder trained; the two tower fingerprints from `tower-fingerprint`)
    export_check.py projector TRAINED_CKPT.safetensors BASE_CKPT.safetensors WORK_DIR
                              the projector as each CHECKPOINT stores it (export_projector.py: stored dtype, HF
                              orientation) against the exported bf16 projectors
    export_check.py tower-fingerprint TOWER.safetensors INDEX.json OUT.json
                              per vision-tower tensor of a checkpoint's tower: stored dtype, shape, non-finite count and the
                              SHA-256 of its values as float32 (what `verdict vision` compares, float32 against float32)
    export_check.py config    GENERATED_config.json SNAPSHOT_config.json OUT.json    the keys that differ (a record only)

What must hold (export.sh fails the step on EXPORT_FAIL, exit 1):
  both models   every exported tensor is one of the snapshot's, every snapshot tensor is exported (1,013: 657 language
                model, 355 vision tower, 1 projector; none is exempt), each with the snapshot's shape and dtype and a
                byte span of exactly numel x the dtype's size (the snapshot's too); no tensor holds a non-finite value;
                the exported index file lists exactly those tensors at their shards;
  base          the round trip snapshot -> MaxText -> export gives the snapshot's values. Reported: the largest
                difference in bf16 steps and in value, and how many tensors are not bit-identical. Allowed: two adjacent
                bf16 values per element, counted as steps between representable values, not as a relative error (the
                embedding table is multiplied by sqrt(hidden size) on the way in and divided on the way out, in bf16);
  trained       (a frozen encoder) every vision-tower tensor is bit-identical to the base EXPORT's (this is equality
                of the exported bf16 bytes, so a movement smaller than a bf16 step would not show), and at least one
                language-model tensor differs;
  vision        (a trained encoder: the profile's sft.train_vision_encoder; pexport reads which from the training run's
                PLAN.json) the trained checkpoint STORES every vision-tower tensor in float32; EVERY one of them differs
                from the base checkpoint's, float32 against float32 (every tower parameter is used, so one Adam update
                moves each; a frozen or partly frozen encoder fails); every exported bf16 tower tensor equals the trained
                checkpoint's tensor (in HF orientation: TOWER_MAP) rounded to bf16 in EVERY element (the export is that
                tower, from that checkpoint); and at least one language-model tensor differs. Reported: how many tower
                tensors changed in the exported bf16 against the base export;
  projector     the trained checkpoint STORES the projector in float32 (the dtype of the stored leaf, not of the read);
                it differs from the base checkpoint's projector, float32 against float32 (the proof that it trained,
                even where 20 updates at 1e-5 round away in bf16); the exported bf16 projector equals that float32
                tensor rounded to bf16 in EVERY element, and the base export's equals the base checkpoint's. Reported
                separately: how many bf16 elements changed.
"""
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

import numpy as np

PROJECTOR = 'model.embed_vision.embedding_projection.weight'
GROUPS = (('lm', 'model.language_model.'), ('vision', 'model.vision_tower.'), ('proj', 'model.embed_vision.'))
NP_DTYPE = {'BF16': '<u2', 'F16': '<f2', 'F32': '<f4', 'F64': '<f8', 'I64': '<i8', 'I32': '<i4', 'I16': '<i2', 'I8': 'i1',
            'U8': 'u1', 'BOOL': 'u1'}
MAX_STEPS = 2          # adjacent bf16 values an exported base element may be away from the snapshot's
CHUNK = 1 << 24        # elements compared at a time (bounds the checker's memory whatever the tensor)

# The vision tower, MaxText -> Hugging Face: the leaf path under the encoder (Gemma4VisionEncoderLayer_0) -> (the HF name
# under model.vision_tower., how a MaxText array becomes the HF tensor). Written from the fork's
# GEMMA4_MAXTEXT_TO_HF_PARAM_MAPPING / _HOOK_FN (checkpoint_conversion/utils/param_mapping.py, saving_to_hf), not
# imported from it, so the check does not share the converter's code:
#   kernel     reshape to the HF shape reversed, then transpose (reshape_kernel): [in, heads, head_dim] or
#              [heads, head_dim, out] or [in, out] -> [out, in]
#   transpose  [in, out] -> [out, in] (the patch embedding)
#   swap01     the first two axes swapped (the position embedding table)
#   same       the values as they are, in the HF shape (norm scales: the 1.0 shift is folded into the weights; std_*)
TOWER_ENCODER = 'Gemma4VisionEncoderLayer_0'
TOWER_PREFIX = 'model.vision_tower.'
TOWER_GLOBAL = {('vision_entry', 'input_projection', 'kernel'): ('patch_embedder.input_proj.weight', 'transpose'),
                ('vision_entry', 'pos_emb_param'): ('patch_embedder.position_embedding_table', 'swap01'),
                ('std_scale',): ('std_scale', 'same'),
                ('std_bias',): ('std_bias', 'same')}
TOWER_LAYER = {('attention', 'query', 'kernel'): ('self_attn.q_proj.linear.weight', 'kernel'),
               ('attention', 'key', 'kernel'): ('self_attn.k_proj.linear.weight', 'kernel'),
               ('attention', 'value', 'kernel'): ('self_attn.v_proj.linear.weight', 'kernel'),
               ('attention', 'out', 'kernel'): ('self_attn.o_proj.linear.weight', 'kernel'),
               ('attention', 'query_norm', 'scale'): ('self_attn.q_norm.weight', 'same'),
               ('attention', 'key_norm', 'scale'): ('self_attn.k_norm.weight', 'same'),
               ('pre_attention_norm', 'scale'): ('input_layernorm.weight', 'same'),
               ('post_attention_norm', 'scale'): ('post_attention_layernorm.weight', 'same'),
               ('pre_ffw_norm', 'scale'): ('pre_feedforward_layernorm.weight', 'same'),
               ('post_ffw_norm', 'scale'): ('post_feedforward_layernorm.weight', 'same'),
               ('mlp', 'wi_0', 'kernel'): ('mlp.gate_proj.linear.weight', 'kernel'),
               ('mlp', 'wi_1', 'kernel'): ('mlp.up_proj.linear.weight', 'kernel'),
               ('mlp', 'wo', 'kernel'): ('mlp.down_proj.linear.weight', 'kernel')}


class Problem(Exception):
  def __init__(self, reason, detail):
    super().__init__(f'{reason} {detail}')
    self.reason, self.detail = reason, detail


def group(name):
  return next((g for g, prefix in GROUPS if name.startswith(prefix)), 'other')


# ---- safetensors: 8 bytes little-endian header length, the JSON header, then the tensors' bytes -------------------------
def read_header(path):
  """{name: {dtype, shape, start, end}} with absolute byte offsets."""
  with open(path, 'rb') as f:
    (n,) = struct.unpack('<Q', f.read(8))
    header = json.loads(f.read(n))
  out = {}
  for name, e in header.items():
    if name == '__metadata__':
      continue
    out[name] = dict(dtype=e['dtype'], shape=list(e['shape']), start=8 + n + e['data_offsets'][0], end=8 + n + e['data_offsets'][1])
  return out


def write_safetensors(path, tensors):
  """tensors: {name: (dtype name, shape, bytes)}. Used for the checkpoint's projector and by the tests."""
  header, offset, blobs = {}, 0, []
  for name, (dtype, shape, data) in sorted(tensors.items()):
    header[name] = dict(dtype=dtype, shape=list(shape), data_offsets=[offset, offset + len(data)])
    offset += len(data)
    blobs.append(data)
  raw_header = json.dumps(header, separators=(',', ':')).encode()
  raw_header += b' ' * (-len(raw_header) % 8)
  with open(path, 'wb') as f:
    f.write(struct.pack('<Q', len(raw_header)) + raw_header)
    for b in blobs:
      f.write(b)


def span_problem(entry):
  """None when the tensor's byte span is exactly numel x the dtype's size; otherwise what is wrong (a header can declare
  the right shape and dtype over an empty or short span: the loader would then refuse the file)."""
  if entry['dtype'] not in NP_DTYPE:
    return f"unknown dtype {entry['dtype']}"
  numel = 1
  for d in entry['shape']:
    numel *= int(d)
  want, got = numel * np.dtype(NP_DTYPE[entry['dtype']]).itemsize, entry['end'] - entry['start']
  return None if got == want else f"byte span {got}, the shape {entry['shape']} {entry['dtype']} needs {want}"


def raw(path, entry):
  """The tensor's stored values as a flat numpy array (bf16 as uint16), memory-mapped."""
  if entry['end'] == entry['start']:
    return np.zeros(0, dtype=NP_DTYPE[entry['dtype']])
  return np.memmap(path, dtype=NP_DTYPE[entry['dtype']], mode='r', offset=entry['start'],
                   shape=((entry['end'] - entry['start']) // np.dtype(NP_DTYPE[entry['dtype']]).itemsize,))


def as_float32(values, dtype):
  if dtype == 'BF16':   # bfloat16 is the top half of a float32
    return (np.asarray(values, dtype=np.uint32) << 16).view(np.float32)
  return np.asarray(values, dtype=np.float32)


def to_bf16(values):
  """float32 -> bfloat16 bits, round to nearest even (what a dtype cast does)."""
  bits = np.asarray(values, dtype=np.float32).view(np.uint32).astype(np.uint64)
  return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_ordinal(bits):
  """bf16 bit patterns as integers that count representable values in order (-0 and +0 both 0): the difference of two
  ordinals is the number of bf16 steps between the values."""
  b = np.asarray(bits, dtype=np.uint16).astype(np.int32)
  return np.where(b & 0x8000, -(b & 0x7FFF), b & 0x7FFF)


def nonfinite(values, dtype):
  """How many elements are NaN or infinite."""
  if dtype == 'BF16':
    return int(np.count_nonzero((np.asarray(values, dtype=np.uint16) & 0x7F80) == 0x7F80))
  if dtype in ('F16', 'F32', 'F64'):
    return int(np.count_nonzero(~np.isfinite(np.asarray(values))))
  return 0


def snapshot_index(directory):
  """{name: {dtype, shape, file}} of the snapshot's weights, from the shards' headers; must agree with its index file."""
  directory = Path(directory)
  listed = json.loads((directory / 'model.safetensors.index.json').read_text())['weight_map']
  out = {}
  for shard in sorted(set(listed.values())):
    for name, e in read_header(directory / shard).items():
      if name in out:
        raise Problem('snapshot', f'{name} is in two shards')
      if span_problem(e):
        raise Problem('snapshot', f'{name}: {span_problem(e)}')
      out[name] = dict(dtype=e['dtype'], shape=e['shape'], file=shard)
  if set(out) != set(listed) or any(listed[n] != out[n]['file'] for n in out):
    raise Problem('snapshot', 'model.safetensors.index.json does not list exactly the tensors in its shards')
  return out


# ---- comparisons ------------------------------------------------------------------------------------------------------------
def compare(a, b, dtype):
  """a, b: stored values of one tensor (flat). {equal, differ: elements, max_abs, max_steps, bad}: for bf16, max_steps
  is the largest distance in adjacent bf16 values and bad counts the elements more than MAX_STEPS apart; any other dtype
  must be identical (every differing element is bad). Compared in chunks."""
  if a.shape != b.shape:   # not comparable at all: both verdicts fail on it
    return dict(equal=False, differ=int(max(a.size, b.size)), max_abs=float('inf'), max_steps=-1, bad=int(max(a.size, b.size)),
                size_mismatch=True)
  out = dict(equal=True, differ=0, max_abs=0.0, max_steps=0, bad=0)
  for i in range(0, a.size, CHUNK):
    x, y = np.asarray(a[i:i + CHUNK]), np.asarray(b[i:i + CHUNK])
    if np.array_equal(x, y):
      continue
    moved = x != y
    out['equal'] = False
    out['differ'] += int(np.count_nonzero(moved))
    with np.errstate(invalid='ignore', over='ignore'):
      gap = np.abs(as_float32(x[moved], dtype).astype(np.float64) - as_float32(y[moved], dtype).astype(np.float64))
    finite = gap[np.isfinite(gap)]
    if finite.size:
      out['max_abs'] = max(out['max_abs'], float(finite.max()))
    if dtype == 'BF16':
      steps = np.abs(bf16_ordinal(x[moved]) - bf16_ordinal(y[moved]))
      out['max_steps'] = max(out['max_steps'], int(steps.max()))
      out['bad'] += int(np.count_nonzero(steps > MAX_STEPS))
    else:
      out['max_steps'], out['bad'] = -1, out['bad'] + int(np.count_nonzero(moved))
  return out


def tower_map(path):
  """(HF name, kind) of a checkpoint leaf of the vision tower, or None for any other leaf. `path` is the leaf's keys;
  what follows TOWER_ENCODER (once in the path) is looked up, less a trailing 'value' (an NNX state leaf's own key)."""
  keys = [str(k) for k in path]
  if keys.count(TOWER_ENCODER) != 1:
    return None
  rel = keys[keys.index(TOWER_ENCODER) + 1:]
  if rel and rel[-1] == 'value':
    rel = rel[:-1]
  rel = tuple(rel)
  if rel in TOWER_GLOBAL:
    name, kind = TOWER_GLOBAL[rel]
    return TOWER_PREFIX + name, kind
  m = re.fullmatch(r'layer_(0|[1-9][0-9]*)', rel[0]) if rel else None
  if m and rel[1:] in TOWER_LAYER:
    name, kind = TOWER_LAYER[rel[1:]]
    return f'{TOWER_PREFIX}encoder.layers.{m.group(1)}.{name}', kind
  return None


def tower_to_hf(kind, array, shape, name=''):
  """A MaxText vision-tower array (any dtype: only its layout changes) in HF orientation and the snapshot's `shape`,
  or Problem('vision_coverage') when it cannot be."""
  a = np.asarray(array)
  shape = tuple(int(d) for d in shape)
  numel = 1
  for d in shape:
    numel *= d
  ok = a.size == numel and {'kernel': len(shape) == 2, 'transpose': a.ndim == 2, 'swap01': a.ndim == 3, 'same': True}.get(kind, False)
  if ok:
    out = {'kernel': lambda: a.reshape(shape[::-1]).T, 'transpose': lambda: a.T, 'swap01': lambda: a.transpose(1, 0, 2),
           'same': lambda: a.reshape(shape)}[kind]()
    ok = out.shape == shape
  if not ok:
    raise Problem('vision_coverage', f'{name}: a {kind} of the checkpoint array {list(a.shape)} does not give the snapshot shape {list(shape)}')
  return np.ascontiguousarray(out)


def f32_hash(h, f, zero_sign=False):
  """Adds float32 values to a SHA-256 as little-endian float32 bytes. By default -0.0 is taken as +0.0 (a sign of zero
  is no movement: the training check); zero_sign=True keeps every bit (what a bf16 rounding sees: the binding of the
  shard comparisons to the fingerprinted tower)."""
  f = np.asarray(f, dtype=np.float32)
  h.update(np.ascontiguousarray(f if zero_sign else f + np.float32(0.0), dtype='<f4').tobytes())


def compare_tower(values, entry, tower_path, ref):
  """An exported vision-tower tensor (stored values, flat) against the checkpoint's (TOWER file entry `ref`, HF
  orientation): {tower_exact: elements equal to the checkpoint value rounded to bf16, tower_size, tower_sha256: the
  bit-exact float32 hash of the checkpoint tensor compared (tower_fingerprint's sha256_exact, so the verdict can tell
  that the shards were compared with the very tower it judges)[, tower_problem]}."""
  size = int(values.size)
  if ref is None:
    return dict(tower_exact=0, tower_size=size, tower_problem='not in the checkpoint tower')
  problem = span_problem(ref)
  if not problem and (entry['dtype'] != 'BF16' or ref['dtype'] not in ('F32', 'BF16') or list(ref['shape']) != list(entry['shape'])):
    problem = f"exported {entry['dtype']} {entry['shape']}, checkpoint {ref['dtype']} {ref['shape']}"
  if problem:
    return dict(tower_exact=0, tower_size=size, tower_problem=problem)
  want, h = raw(tower_path, ref), hashlib.sha256()
  exact = 0
  for i in range(0, size, CHUNK):
    f = as_float32(np.asarray(want[i:i + CHUNK]), ref['dtype'])
    f32_hash(h, f, zero_sign=True)
    exact += int(np.count_nonzero(to_bf16(f) == np.asarray(values[i:i + CHUNK])))
  return dict(tower_exact=exact, tower_size=size, tower_sha256=h.hexdigest())


def tower_fingerprint(path, index):
  """{name: {dtype, shape, nonfinite, sha256, sha256_exact}} of a checkpoint's vision tower (export_projector.py
  --tower), each SHA-256 taken over the values as little-endian float32 (bf16 widened exactly), so equal values give
  equal hashes whatever the stored dtype: sha256 with -0.0 taken as +0.0 (did the tensor move), sha256_exact bit for bit
  (which tensor the shard checks compared). It must hold exactly the snapshot's vision-tower tensors, in their shapes."""
  out = {}
  for name, e in sorted(read_header(path).items()):
    if span_problem(e) or e['dtype'] not in ('F32', 'BF16'):
      raise Problem('vision_coverage', f"{Path(path).name}: {name} is {e['dtype']} {e['shape']} ({span_problem(e) or 'not F32 or BF16'})")
    values, h, hx, bad = raw(path, e), hashlib.sha256(), hashlib.sha256(), 0
    for i in range(0, values.size, CHUNK):
      f = as_float32(np.asarray(values[i:i + CHUNK]), e['dtype'])
      bad += int(np.count_nonzero(~np.isfinite(f)))
      f32_hash(h, f)
      f32_hash(hx, f, zero_sign=True)
    out[name] = dict(dtype=e['dtype'], shape=list(e['shape']), nonfinite=bad, sha256=h.hexdigest(), sha256_exact=hx.hexdigest())
  want = sorted(n for n in index if group(n) == 'vision')
  wrong = sorted(n for n in want if n in out and list(out[n]['shape']) != list(index[n]['shape']))
  if sorted(out) != want or wrong:
    missing, extra = sorted(set(want) - set(out)), sorted(set(out) - set(want))
    parts = [f'{len(v)} {what} (e.g. {v[0]})' for what, v in (('snapshot vision-tower tensors missing', missing),
                                                              ('not vision-tower tensors of the snapshot', extra),
                                                              ('in another shape', wrong)) if v]
    raise Problem('vision_coverage', f"{Path(path).name}: {'; '.join(parts)}")
  return out


def check_shard(model, shard, snapshot_dir, index, work, shard_name=None, tower=None):
  """A record for every tensor of one exported shard: the shard's name, a SHA-256 of the stored bytes, how many
  elements are not finite, and the comparison with the snapshot. A tensor the snapshot does not have, or with another
  shape or dtype, is recorded as such (the verdict fails on it). With `tower` (a checkpoint's vision tower in HF names
  and orientation, export_projector.py --tower), each vision-tower tensor is compared with it too (compare_tower)."""
  records, headers = [], {}
  tower_header = read_header(tower) if tower else None
  for name, e in sorted(read_header(shard).items()):
    rec = dict(model=model, name=name, dtype=e['dtype'], shape=e['shape'], group=group(name), shard=shard_name or Path(shard).name)
    span = span_problem(e)
    if span:                       # nothing of it is read: the export fails on it (coverage), whatever else holds
      rec.update(problem=span, sha256=None, nonfinite=0, equal=False, differ=0, max_abs=0.0, max_steps=-1, bad=1)
      records.append(rec)
      continue
    values = raw(shard, e)
    rec['sha256'] = hashlib.sha256(values.tobytes() if values.size < (1 << 16) else values).hexdigest()
    rec['nonfinite'] = sum(nonfinite(values[i:i + CHUNK], e['dtype']) for i in range(0, values.size, CHUNK))
    ref = index.get(name)
    if ref is None:
      rec['problem'] = 'not in the snapshot'
    elif ref['dtype'] != e['dtype'] or ref['shape'] != e['shape']:
      rec['problem'] = f"{e['dtype']} {e['shape']}, the snapshot has {ref['dtype']} {ref['shape']}"
    else:
      if ref['file'] not in headers:
        headers[ref['file']] = read_header(Path(snapshot_dir) / ref['file'])
      rec.update(compare(values, raw(Path(snapshot_dir) / ref['file'], headers[ref['file']][name]), e['dtype']))
    if tower_header is not None and rec['group'] == 'vision':
      rec.update(compare_tower(values, e, tower, tower_header.get(name)))
    if name == PROJECTOR:
      Path(work, f'projector-{model}.bin').write_bytes(values.tobytes())
      Path(work, f'projector-{model}.json').write_text(json.dumps(dict(dtype=e['dtype'], shape=e['shape'])))
    records.append(rec)
  return records


def coverage(index, records):
  """Counts per group, or Problem('export_coverage'); Problem('nonfinite') when any tensor holds a NaN or an infinity."""
  names = [r['name'] for r in records]
  twice = sorted({n for n in names if names.count(n) > 1}) if len(names) != len(set(names)) else []
  spans = sorted(f"{r['name']}: {r['problem']}" for r in records if str(r.get('problem', '')).startswith(('byte span', 'unknown dtype')))
  unknown = sorted(r['name'] for r in records if r.get('problem') == 'not in the snapshot')
  shaped = sorted(f"{r['name']}: {r['problem']}" for r in records if r.get('problem') and r['name'] not in unknown
                  and not str(r['problem']).startswith(('byte span', 'unknown dtype')))
  unmatched = sorted(r['name'] for r in records if r.get('size_mismatch'))
  missing = sorted(set(index) - set(names))
  if twice or spans or unknown or shaped or unmatched or missing:
    parts = [f'{len(v)} {what} (e.g. {v[0]})' for what, v in (('exported twice', twice), ('with a malformed byte span', spans),
                                                              ('not in the snapshot', unknown),
                                                              ('with another shape or dtype', shaped),
                                                              ('not comparable with the snapshot element by element', unmatched),
                                                              ('snapshot tensors not exported', missing)) if v]
    raise Problem('export_coverage', '; '.join(parts))
  counts = {g: sum(1 for r in records if r['group'] == g) for g in ('lm', 'vision', 'proj', 'other')}
  if counts['other']:
    raise Problem('export_coverage', f"{counts['other']} tensors outside the language model, the vision tower and the projector")
  broken = sorted((r for r in records if r.get('nonfinite')), key=lambda r: -r['nonfinite'])
  if broken:
    raise Problem('nonfinite', f"{len(broken)} tensors hold NaN or infinite values, e.g. {broken[0]['name']} ({broken[0]['nonfinite']} elements)")
  return counts


def check_exported_index(index_json, records):
  """The exported model.safetensors.index.json must list exactly the exported tensors, each at the shard that holds it
  (serving loads by this file). Returns the number of entries, or Problem('export_index')."""
  listed = index_json.get('weight_map')
  if not isinstance(listed, dict):
    raise Problem('export_index', 'the exported index has no weight_map')
  held = {r['name']: r['shard'] for r in records}
  missing, extra = sorted(set(held) - set(listed)), sorted(set(listed) - set(held))
  wrong = sorted(n for n in held if n in listed and listed[n] != held[n])
  if missing or extra or wrong:
    parts = [f'{len(v)} {what} (e.g. {v[0]})' for what, v in (('tensors missing from the index', missing),
                                                              ('index entries without a tensor', extra),
                                                              ('entries pointing at another shard', wrong)) if v]
    raise Problem('export_index', '; '.join(parts))
  return len(listed)


def verdict_base(index, records):
  c = coverage(index, records)
  bad = [r for r in records if r['bad']]
  tokens = [f'tensors={len(records)}', f"lm={c['lm']}", f"vision={c['vision']}", f"proj={c['proj']}",
            f"base_roundtrip_max_steps={max((r['max_steps'] for r in records), default=0)}",
            f"base_roundtrip_max={max((r['max_abs'] for r in records), default=0.0):.3g}",
            f"base_roundtrip_differ={sum(1 for r in records if not r['equal'])}"]
  if bad:
    b = max(bad, key=lambda r: r['bad'])
    raise Problem('base_roundtrip', f"{len(bad)} tensors differ from the snapshot by more than {MAX_STEPS} bf16 steps, e.g. {b['name']} "
                                    f"({b['bad']} elements, up to {b['max_steps']} steps, max abs {b['max_abs']:.3g})")
  return tokens


def verdict_trained(index, records, base_records):
  """Coverage (which refuses a malformed byte span, a tensor not comparable element by element, and any non-finite
  value, so a NaN never counts as "changed"), the vision tower bit-identical to the base export, the language model
  changed. A trained element more than MAX_STEPS bf16 steps from the snapshot is training, not an error: 21 Adam
  updates at 1e-5 move small weights by many bf16 steps, so `bad` is not a failure here (it is in the base verdict)."""
  c = coverage(index, records)
  base = {r['name']: r['sha256'] for r in base_records}
  same = lambda g: [r for r in records if r['group'] == g and base.get(r['name']) == r['sha256']]  # noqa: E731
  vision_same, lm_same = len(same('vision')), len(same('lm'))
  tokens = [f"vision_same={vision_same}/{c['vision']}", f"lm_changed={c['lm'] - lm_same}/{c['lm']}"]
  if vision_same != c['vision']:
    moved = sorted(r['name'] for r in records if r['group'] == 'vision' and base.get(r['name']) != r['sha256'])
    raise Problem('vision_changed', f"{len(moved)} of {c['vision']} vision-tower tensors differ from the base export, e.g. {moved[0]}")
  if lm_same == c['lm']:
    raise Problem('lm_unchanged', f"all {c['lm']} language-model tensors equal the base export's: nothing trained, or the wrong checkpoint")
  return tokens


def verdict_vision(index, records, base_records, trained_fp, base_fp):
  """A trained vision encoder: coverage (as verdict_trained); both checkpoint towers (tower_fingerprint) hold exactly
  the snapshot's tower tensors, finite; the trained one stores every tower tensor in float32; every exported tower
  tensor is the trained checkpoint's rounded to bf16 in every element (the shard records' tower_exact, and their
  tower_sha256 equal to the trained fingerprint's sha256_exact: a tensor never compared, or compared with another
  tower, fails too); EVERY tower tensor differs from the base checkpoint's, float32 against float32; the language
  model changed. In the export a trained tower element many bf16 steps from the snapshot is training, not a fault."""
  c = coverage(index, records)
  names = sorted(n for n in index if group(n) == 'vision')
  for label, fp in (('trained', trained_fp), ('base', base_fp)):
    if sorted(fp) != names or any(list(fp[n]['shape']) != list(index[n]['shape']) for n in names):
      raise Problem('vision_coverage', f"the {label} checkpoint's tower does not hold exactly the snapshot's {len(names)} "
                                       'vision-tower tensors in their shapes')
    broken = [n for n in names if fp[n].get('nonfinite')]
    if broken:
      raise Problem('nonfinite', f"{len(broken)} tower tensors of the {label} checkpoint hold NaN or infinite values, e.g. {broken[0]}")
  stored = sorted({trained_fp[n]['dtype'] for n in names})
  if stored != ['F32']:
    raise Problem('vision_fp32', f'the trained checkpoint stores the vision tower as {stored}, not float32 only: fp32 master '
                                 'weights were not in effect')
  vrecs = {r['name']: r for r in records if r['group'] == 'vision'}
  base = {r['name']: r['sha256'] for r in base_records}
  same = [n for n in names if trained_fp[n]['sha256'] == base_fp[n]['sha256']]
  inexact = [n for n in names if not (vrecs.get(n, {}).get('tower_size') and vrecs[n].get('tower_exact') == vrecs[n]['tower_size']
                                      and vrecs[n].get('tower_sha256') and vrecs[n]['tower_sha256'] == trained_fp[n].get('sha256_exact'))]
  bf16_changed = sum(1 for n in names if base.get(n) != vrecs.get(n, {}).get('sha256'))
  lm_same = sum(1 for r in records if r['group'] == 'lm' and base.get(r['name']) == r['sha256'])
  base_stored = '/'.join(sorted({base_fp[n]['dtype'].lower() for n in names}))
  tokens = [f'vision_fp32_changed={len(names) - len(same)}/{len(names)}', f'vision_export_exact={len(names) - len(inexact)}/{len(names)}',
            f'vision_bf16_changed={bf16_changed}/{len(names)}', f"lm_changed={c['lm'] - lm_same}/{c['lm']}",
            f'vision_stored=f32/{base_stored}']
  if same:
    raise Problem('vision_unchanged', f"{len(same)} of {len(names)} vision-tower tensors of the trained checkpoint equal the base "
                                      f"checkpoint's in float32: the encoder did not train, or only in part, e.g. {same[0]}")
  if inexact:
    r = vrecs.get(inexact[0], {})
    how = r.get('tower_problem') or (f"{r.get('tower_exact')} of {r.get('tower_size')} elements equal"
                                     if r.get('tower_exact') != r.get('tower_size') or not r.get('tower_size')
                                     else "compared with a tower other than the trained checkpoint's fingerprinted one")
    raise Problem('vision_export_mismatch', f'{len(inexact)} of {len(names)} exported vision-tower tensors are not the trained '
                                            f"checkpoint's float32 values rounded to bf16 in every element, e.g. {inexact[0]} ({how})")
  if lm_same == c['lm']:
    raise Problem('lm_unchanged', f"all {c['lm']} language-model tensors equal the base export's: nothing trained, or the wrong checkpoint")
  return tokens


def checkpoint_projector(path):
  """(stored dtype name, shape, values as float32) of a checkpoint's projector as export_projector.py wrote it."""
  e = read_header(path)[PROJECTOR]
  if e['dtype'] not in ('F32', 'BF16'):
    raise Problem('projector_fp32', f"{Path(path).name}: the projector is stored as {e['dtype']}")
  return e['dtype'], e['shape'], as_float32(np.asarray(raw(path, e)), e['dtype'])


def verdict_projector(trained_file, base_file, work):
  """The projector of the trained checkpoint (must be stored in float32) and of the base checkpoint, both in HF
  orientation, against the exported bf16 projectors of the two models."""
  t_dtype, shape, t32 = checkpoint_projector(trained_file)
  b_dtype, b_shape, b32 = checkpoint_projector(base_file)
  if t_dtype != 'F32':
    raise Problem('projector_fp32', f'the trained checkpoint stores the projector as {t_dtype}, not float32: fp32 master weights were not in effect')
  meta = {m: json.loads(Path(work, f'projector-{m}.json').read_text()) for m in ('base', 'trained')}
  if b_shape != shape or any(v['dtype'] != 'BF16' or v['shape'] != shape for v in meta.values()):
    raise Problem('projector_fp32', f'shapes or dtypes differ: trained checkpoint {shape}, base checkpoint {b_shape} {b_dtype}, exports {meta}')
  if not (np.isfinite(t32).all() and np.isfinite(b32).all()):
    raise Problem('nonfinite', 'a checkpoint projector holds NaN or infinite values')
  base, trained = (np.frombuffer(Path(work, f'projector-{m}.bin').read_bytes(), dtype='<u2') for m in ('base', 'trained'))
  changed32 = int(np.count_nonzero(t32 != b32))             # float32 against float32: did training move it
  changed16 = int(np.count_nonzero(trained != base))        # what of that is visible in the exported bf16
  exact = int(np.count_nonzero(to_bf16(t32) == trained))
  base_exact = int(np.count_nonzero(to_bf16(b32) == base))
  tokens = [f'proj_fp32_changed={changed32}/{t32.size}', f'proj_changed_elems={changed16}', f'proj_export_exact={exact}/{t32.size}',
            f'proj_stored={t_dtype.lower()}/{b_dtype.lower()}']
  if changed32 == 0:
    raise Problem('projector_unchanged', 'in float32 the trained checkpoint projector equals the base checkpoint projector: it did not train')
  if exact != t32.size:
    raise Problem('projector_mismatch', f'{t32.size - exact} of {t32.size} exported projector elements are not the trained checkpoint '
                                        'value rounded to bf16: the export is not the trained projector')
  if base_exact != b32.size:
    raise Problem('projector_base_mismatch', f'{b32.size - base_exact} of {b32.size} elements of the base export projector are not the '
                                             'base checkpoint value')
  return tokens


def config_diff(generated, snapshot, prefix=''):
  """Dotted keys whose values differ between two config dicts (missing on one side counts)."""
  out = []
  for k in sorted(set(generated) | set(snapshot)):
    a, b = generated.get(k, '<absent>'), snapshot.get(k, '<absent>')
    if isinstance(a, dict) and isinstance(b, dict):
      out += config_diff(a, b, f'{prefix}{k}.')
    elif a != b:
      out.append(dict(key=f'{prefix}{k}', generated=a, snapshot=b))
  return out


def load_records(path):
  return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def main(argv):
  cmd = argv[1] if len(argv) > 1 else ''
  try:
    if cmd == 'index':
      Path(argv[3]).write_text(json.dumps(snapshot_index(argv[2])))
      print(f'tensors={len(json.loads(Path(argv[3]).read_text()))}')
    elif cmd == 'shard':
      if len(argv) not in (9, 10):
        print(__doc__, file=sys.stderr)
        return 2
      model, shard, shard_name, snap, index, out, work = argv[2:9]
      tower = argv[9] if len(argv) == 10 else None
      records = check_shard(model, shard, snap, json.loads(Path(index).read_text()), work, shard_name, tower=tower)
      with open(out, 'a') as f:
        for r in records:
          f.write(json.dumps(r) + '\n')
      print(f'tensors={len(records)}')
    elif cmd == 'exported-index':
      n = check_exported_index(json.loads(Path(argv[3]).read_text()), load_records(argv[4]))
      print(f'{argv[2]}_index_entries={n}')
    elif cmd == 'verdict' and argv[2] == 'base':
      print(' '.join(verdict_base(json.loads(Path(argv[3]).read_text()), load_records(argv[4]))))
    elif cmd == 'verdict' and argv[2] == 'trained':
      print(' '.join(verdict_trained(json.loads(Path(argv[3]).read_text()), load_records(argv[4]), load_records(argv[5]))))
    elif cmd == 'verdict' and argv[2] == 'vision':
      print(' '.join(verdict_vision(json.loads(Path(argv[3]).read_text()), load_records(argv[4]), load_records(argv[5]),
                                    json.loads(Path(argv[6]).read_text()), json.loads(Path(argv[7]).read_text()))))
    elif cmd == 'projector':
      print(' '.join(verdict_projector(argv[2], argv[3], argv[4])))
    elif cmd == 'tower-fingerprint':
      fp = tower_fingerprint(argv[2], json.loads(Path(argv[3]).read_text()))
      Path(argv[4]).write_text(json.dumps(fp, indent=1, sort_keys=True) + '\n')
      print(f"tower_tensors={len(fp)} tower_stored={'/'.join(sorted({v['dtype'].lower() for v in fp.values()}))}")
    elif cmd == 'config':
      diff = config_diff(json.loads(Path(argv[2]).read_text()), json.loads(Path(argv[3]).read_text()))
      Path(argv[4]).write_text(json.dumps(diff, indent=1, default=str) + '\n')
      print(f'config_diff_keys={len(diff)}')
    else:
      print(__doc__, file=sys.stderr)
      return 2
  except Problem as e:
    print(f'EXPORT_FAIL {e.reason} {e.detail}')
    return 1
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
