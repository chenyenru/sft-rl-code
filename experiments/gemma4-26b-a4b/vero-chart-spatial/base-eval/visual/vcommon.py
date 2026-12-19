"""Shared helpers of the visual eval (pure Python; imported by vrun.py, vchart.py, vscore.py, vtasks.py and the tests).

The protocol (eval/visual_protocol.json, staged as protocol/visual_protocol.json) is the one source of every setting
that changes outputs or scores. These helpers read it, check the staged files against it, and give the engine its
settings and the chip group its environment, so a runner never carries a second copy of a setting.

Staged layout on a TPU VM (the launcher builds it; every name and sha256 is in the protocol's "files"):
  ROOT/protocol/visual_protocol.json
  ROOT/chart/{ceval_run,ceval_tasks,dev_images,dev_score,vero_chart_reward}.py   chart-sft/, unmodified
  ROOT/host/{serve_run,serve_score}.py                                          stage0-dev/host/, unmodified
  ROOT/vero/...                                                                 stage0-dev/vero/ (Vero ChartQA rule)
  ROOT/prompts/{shared_format.py,chat_template.jinja,shared_system_prompt.txt} data/prompts/
  ROOT/rows/dev-rows.parquet, ROOT/build_sft_parquet.py                         the chart dev set and its question rule
  ROOT/visual/*.py, ROOT/visual/vero_eval/...                                   this folder
The chart names are the ones stage0-dev/driver.py stages for the checkpoint auto-eval (cserve), so ceval_run.py finds
host/ beside chart/ exactly as it does there.
"""
import hashlib
import json
import os
from pathlib import Path

NATIVE = 'tpu_inference.models.jax.gemma4_mm.Gemma4ForConditionalGeneration'


def file_sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
      h.update(chunk)
  return h.hexdigest()


def load_protocol(path):
  """(protocol dict, sha256 of the file's bytes)."""
  raw = Path(path).read_bytes()
  return json.loads(raw), hashlib.sha256(raw).hexdigest()


def verify_staged(protocol, root, names=None):
  """[problem, ...]: every protocol file (or only `names`) must exist under ROOT at its staged name with its sha256."""
  problems = []
  files = protocol['files']
  for name in (names if names is not None else sorted(files)):
    if name not in files:
      problems.append(f'{name}: not a protocol file')
      continue
    p = Path(root) / name
    if not p.is_file():
      problems.append(f'{name}: not staged')
    elif file_sha256(p) != files[name]['sha256']:
      problems.append(f'{name}: sha256 differs from the protocol')
  return problems


def chip_env(protocol, group):
  """The environment of one engine on chip group 0 (chips 0-3, TP4), 1 (chips 4-7, TP4) or all (chips 0-7, TP8) of a
  v6e-8: one JAX process on those chips, the engine in-process, offline (the protocol's base-eval layout plus the
  engine's env)."""
  groups = protocol['layouts']['base_eval']['chip_groups']
  if str(group) not in groups:
    raise ValueError(f'chip group {group!r}: the protocol has {sorted(groups)}')
  env = dict(protocol['layouts']['base_eval']['common_env'])
  env.update(groups[str(group)])
  env.update(protocol['engine']['env'])
  return {k: str(v) for k, v in env.items()}


def apply_env(env, environ=None):
  """Sets `env` in os.environ (before JAX or vLLM is imported); ValueError when a variable is already set to another
  value (a launcher that set its own chip split must not be silently overridden)."""
  environ = os.environ if environ is None else environ
  clash = {k: (environ[k], v) for k, v in env.items() if k in environ and environ[k] != v}
  if clash:
    raise ValueError(f'environment already set differently: {clash}')
  environ.update(env)


def engine_tp(protocol, group=None):
  """tensor_parallel_size of the engine on base-eval chip group `group` (layouts.base_eval.chip_group_tp: 4 for groups 0
  and 1, 8 for all), or engine.tensor_parallel_size (4) for None. ValueError for a chip group the protocol lacks."""
  if group is None:
    return protocol['engine']['tensor_parallel_size']
  tps = protocol['layouts']['base_eval'].get('chip_group_tp') or {}
  if str(group) not in protocol['layouts']['base_eval']['chip_groups']:
    raise ValueError(f'chip group {group!r}: the protocol has {sorted(protocol["layouts"]["base_eval"]["chip_groups"])}')
  return int(tps.get(str(group), protocol['engine']['tensor_parallel_size']))


def engine_kwargs(protocol, device_indexes, max_images=1, tp=None):
  """vllm.LLM(...) keyword arguments, as chart-sft/ceval_run.py passes them (the protocol test compares the two).
  max_images > 1 only for a multi-image benchmark (its own engine; protocol benchmarks.<name>.max_images). tp: the
  chip group's engine_tp (default the protocol engine's, 4)."""
  e = protocol['engine']
  limit = dict(e['limit_mm_per_prompt'])
  if max_images != 1:
    limit['image'] = int(max_images)
  return dict(tensor_parallel_size=e['tensor_parallel_size'] if tp is None else int(tp), gpu_memory_utilization=e['gpu_memory_utilization'],
              trust_remote_code=e['trust_remote_code'], disable_log_stats=True, max_model_len=e['max_model_len'],
              max_num_batched_tokens=e['max_num_batched_tokens'], max_num_seqs=e['max_num_seqs'], seed=e['seed'],
              enable_prefix_caching=e['enable_prefix_caching'], generation_config=e['generation_config'],
              limit_mm_per_prompt=limit, disable_chunked_mm_input=e['disable_chunked_mm_input'],
              additional_config={'sharding': {'sharding_strategy': {
                  'expert_parallelism': e['sharding']['expert_parallelism'], 'device_indexes': list(device_indexes),
                  'enable_dp_attention': e['sharding']['enable_dp_attention']}}})


def sampling_kwargs(protocol):
  """vllm.SamplingParams(...) keyword arguments of the scored generations (ceval_run.py's `params`)."""
  d = protocol['decoding']
  out = dict(n=d['n'], temperature=d['temperature'], top_p=d['top_p'], max_tokens=d['max_tokens'],
             stop_token_ids=list(d['stop_token_ids']), skip_special_tokens=d['skip_special_tokens'])
  if d.get('top_k') is not None:
    out['top_k'] = d['top_k']
  return out


def runtime_problems(protocol, part, md=None):
  """[problem, ...] of this python's installed runtime against the protocol. part 'engine': the tpu-inference version,
  the vLLM commit (its PEP 610 direct_url.json, written by the git install), and the markers patches/tpu_inference.py
  leaves in tpu-inference's files; part 'scoring': the scorers' packages (math-verify)."""
  if md is None:
    import importlib.metadata as md  # pylint: disable=import-outside-toplevel,redefined-outer-name
  section = protocol['engine'] if part == 'engine' else protocol['scoring']
  out = []

  def dist(pkg):
    try:
      return md.distribution(pkg)
    except md.PackageNotFoundError:
      return None
  for pkg, want in section['packages'].items():
    d = dist(pkg)
    if d is None or d.version != want:
      out.append(f"{pkg} {None if d is None else d.version}, the protocol pins {want}")
  if part == 'engine':
    d = dist('vllm')
    try:
      commit = ((json.loads((d.read_text('direct_url.json') if d else None) or 'null') or {}).get('vcs_info') or {}).get('commit_id')
    except ValueError:
      commit = None
    if commit != section['vllm_commit']:
      out.append(f"vllm installed from commit {commit}, the protocol pins {section['vllm_commit']}")
    ti = dist('tpu-inference')
    for rel, marker in section['patch_markers'].items():
      p = Path(str(ti.locate_file(rel))) if ti else None
      if p is None or not p.is_file() or marker not in p.read_text(errors='replace'):
        out.append(f'tpu-inference {rel} lacks the patch marker {marker!r} (patches/tpu_inference.py not applied)')
  return out


def shard_of(index, shards):
  """The engine that asks item `index` (0-based position in the benchmark): index mod shards, as ceval_tasks.tasks."""
  return index % shards


def parse_shard(text):
  """'K/N' -> (K, N) with 0 <= K < N."""
  k, _, n = str(text).partition('/')
  k, n = int(k), int(n)
  if not 0 <= k < n:
    raise ValueError(f'shard {text!r}: want K/N with 0 <= K < N')
  return k, n


def atomic_write(path, text):
  path = Path(path)
  tmp = path.with_name('.' + path.name + '.tmp')
  tmp.write_text(text)
  tmp.replace(path)


def json_line(rec):
  """One JSONL record with every non-ASCII character escaped, so no reader that splits on Unicode line breaks
  (U+2028, U+0085, ...) can cut it."""
  return json.dumps(rec, ensure_ascii=True, default=str) + '\n'


def read_jsonl(path):
  """The records of a JSONL file, split on '\\n' only (str.splitlines would also split inside a string at U+2028)."""
  return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').split('\n') if l.strip()]


def ascii_jsonl(path):
  """Rewrites a JSONL file with the same records, every non-ASCII character escaped (json_line), so a reader that
  splits on Unicode line breaks (chart-sft/ceval_tasks.py uses str.splitlines) cannot cut a record at a U+2028 or
  U+0085 inside a generated text. Returns the number of records."""
  recs = read_jsonl(path)
  atomic_write(path, ''.join(json_line(r) for r in recs))
  return len(recs)


MODEL_MARK = '.vero-visual-verified.json'
WEIGHT_SUFFIXES = ('.safetensors', '.bin', '.pt', '.pth', '.gguf', '.msgpack', '.h5')


def model_problems(protocol, root, model_dir, hash_file=None):
  """[problem, ...] of the model dir against the base snapshot pin (ROOT/snapshot.json, itself a protocol file): every
  pinned file present with its sha256, weights included, so a trained export (which carries the snapshot's config and
  tokenizer files) cannot pass for the base, and no other weight file beside them. Hashing 52 GB takes minutes, so a
  verified dir gets a marker with the pin's sha256 and every file's size, mtime, inode and ctime; a later check with
  an unchanged stat trusts it (vtasks.py verify-model writes it once per VM, before the engines start)."""
  hash_file = hash_file or file_sha256
  pin_path = Path(root) / 'snapshot.json'
  pin_sha = file_sha256(pin_path)
  if pin_sha != protocol['files']['snapshot.json']['sha256']:
    return ['snapshot.json is not the protocol\'s pin']
  pin = json.loads(pin_path.read_text())
  if pin['revision'] != protocol['model']['base']['revision']:
    return [f"the pin is revision {pin['revision']}, the protocol's base is {protocol['model']['base']['revision']}"]
  d = Path(model_dir)
  missing = [n for n in pin['files'] if not (d / n).is_file()]
  if missing:
    return [f'{n}: missing in the model dir' for n in missing]
  # weight files the pin does not name: vLLM's loader may pick them (it prefers consolidated*.safetensors when present)
  extra = sorted(p.name for p in d.iterdir() if p.is_file() and p.suffix in WEIGHT_SUFFIXES and p.name not in pin['files'])
  if extra:
    return [f'{n}: a weight file the pin does not name' for n in extra]
  stat = {n: [s.st_size, s.st_mtime_ns, s.st_ino, s.st_ctime_ns] for n in sorted(pin['files']) for s in [(d / n).stat()]}
  try:
    mark = json.loads((d / MODEL_MARK).read_text())
  except (OSError, ValueError):
    mark = None
  if isinstance(mark, dict) and mark.get('pin_sha256') == pin_sha and mark.get('stat') == stat:
    return []
  bad = [n for n, sha in sorted(pin['files'].items()) if hash_file(d / n) != sha]
  if bad:
    return [f'{n}: not the pinned file (sha256)' for n in bad]
  try:
    atomic_write(d / MODEL_MARK, json.dumps(dict(pin_sha256=pin_sha, revision=pin['revision'], stat=stat), sort_keys=True) + '\n')
  except OSError:
    pass
  return []
