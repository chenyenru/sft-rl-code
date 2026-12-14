#!/usr/bin/env python3
"""OLMicro-2.7B checkpoint eval on a multi-host v6e-32 (8 hosts x 4 chips; user 2026-12-06 'also build eval for v6e-32
so that we can evaluate checkpoints'), under the same protocol as olmicro_eval.py: same requests, prompts, sampling,
n, max tokens, shards, row format, prefix layout, create-once shard commits, grading and result.json. It runs beside
olmicro_eval.py in the same staged data dir and reuses it; nothing in olmicro_eval.py changes.

Every worker runs `mh_eval.py all ...` at once (tpu-parity remote.sh evalmh). The hosts form one multi-controller JAX job
(jax.distributed.initialize) and build ONE vLLM engine over all 32 chips, the shape the OLMicro RL rollout runs on this
slice (src/sftrl/hw/layouts/olmicro-2.7b-rl.json v6e-32: vLLM TP 16 x EP 2 with dp_attention, i.e. attention DP 4 x TP 8
over the 8 KV / 16 GDN heads, 256-token pages, MAXTEXT_VLLM_GLOBAL_MESH, compact GDN cache sized from one reading over all
hosts). Every host enqueues the same requests in the same order and steps the engine in lock-step; the sampled tokens
are one global array, so every host sees the same outputs. Only process 0 writes to the bucket.
  Why not one engine per host: 8 independent 4-chip engines on a v6e-32 means splitting the slice with
  TPU_PROCESS_BOUNDS, which failed TPU init and preceded maintenance events (jobman-agents memory
  v6e32-split-subslice-failed); the RL path already runs this multi-host engine on v6e-32. Why not vLLM data parallelism
  across hosts: replicated schedulers sample independently on each controller and enqueue different programs (RL
  layout notes).

Differences from olmicro_eval.py, none of which changes what is sampled or how it is scored:
  - the engine layout above (olmicro_eval.py: TP over one host's chips), hbm 0.8 as there, max_num_seqs 64 per
    attention rank (4 ranks: 256 sequences at once, as olmicro_eval.py's 256), block_size 256 (vLLM's startup check
    otherwise charges ~52 GiB for one 34K-token request on this slice, RL layout notes);
  - process 0 broadcasts the engine seed and the requests still to generate, so every host enqueues the same work;
    tpu-inference's time-based prefill batching (DP_SCHED_BATCH_PREFILL) and vLLM's random request-id suffix are off,
    and the generation process runs with PYTHONHASHSEED=0, so the controllers' schedulers see identical inputs and walk
    their sets in the same order; every CHECK_STEPS steps the hosts compare a digest of the rows finished so far;
  - partial progress below shard granularity (spot v6e-32s here live ~10-40 min): finished requests that every host agrees on go to
    PREFIX/parts/p-<launch>-<seq>-<sha16>.jsonl about every FLUSH_S seconds (a header line, then rows in olmicro_eval's row
    format), create-once; a relaunch skips every request found in a part. When every request of a shard has a row, the
    shard is assembled in its request order and committed exactly as olmicro_eval.py commits it (data object, then
    metadata), so grading, merging and the prefix layout are unchanged. A preemption loses the requests in flight and
    at most FLUSH_S seconds of finished ones.
  - PREFIX/key.json also pins this file and the layout (the prefix is refused by a v6e-8 run and vice versa).
Shard metadata keeps olmicro_eval's fields (wall_s and tok_per_s are null: a shard's rows may come from several
launches) and adds accelerator, ep, dp_attention, engine_seeds and parts.

  mh_eval.py all WORK --maxtext SRC/maxtext --data DIR --ckpt ITEMS --label LABEL --out PREFIX [--deadline-s N]
Prints EVAL_DONE label=... (process 0, after grading) or EVALMH_WORKER_DONE (other hosts), EVAL_FAIL on failure.
"""
import argparse
import functools
import hashlib
import json
import os
import pathlib
import queue
import re
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import olmicro_eval as oe  # noqa: E402
import parity  # noqa: E402  (tpu-parity helpers, staged beside this file)
import step0_probe as sp  # noqa: E402

MH_FILE = 'mh_eval.py'
HOSTS, LOCAL_CHIPS = 8, 4
# the engine (see the docstring); load_fsdp: the MaxText model is loaded FSDP over all chips, as olmicro_eval.py does
# on one host, and the weight sync reshards it into vLLM's layout
LAYOUT = dict(accelerator='v6e-32', hosts=HOSTS, devices=HOSTS * LOCAL_CHIPS, load_fsdp=HOSTS * LOCAL_CHIPS, tp=16, ep=2,
              dp_attention=True, block_size=256, max_num_seqs=64, hbm=0.8)
FLUSH_S = 120
# every CHECK_STEPS engine steps (the same step on every host) the hosts compare a digest of the rows finished so far, and
# process 0 tells them whether it seals a part now: only rows every host agrees on are ever written (Codex c20261206-005225)
CHECK_STEPS = 32
PARTS = 'parts'
PART_SCHEMA = 'olmicro-mh-part-v1'
PART_RE = re.compile(r'p-\d{8}T\d{6}Z-[0-9a-f]{8}-\d{4}-([0-9a-f]{16})\.jsonl')
UPLOAD_TRIES = 6   # x (cp and ls, each up to gcloud's 900 s timeout, + <= 60 s back-off) ~3.1 h: inside END_BARRIER_MS
END_BARRIER_MS = 8 * 3600 * 1000
# the generation process runs with a fixed Python hash seed on every host: tpu-inference walks the finished request ids
# as a set when it frees GDN slots and batch rows, so a per-process hash seed would give the controllers different slot
# and row orders (Codex c20261206-005225)
GEN_ENV = dict(PYTHONHASHSEED='0')


def log(msg):
  print(msg, flush=True)


_BASE_KEY_PARTS = oe.key_parts


@functools.lru_cache(maxsize=None)
def key_parts(data, maxtext, ckpt, label, out):
  """olmicro_eval's key parts plus this file's hash and the layout (hbm and max_num_seqs are the layout's)."""
  parts = dict(_BASE_KEY_PARTS(data, maxtext, ckpt, label, out))
  parts['files'] = dict(parts['files'], **{MH_FILE: oe.sha_file(pathlib.Path(data) / MH_FILE)})
  parts.update(hbm=LAYOUT['hbm'], max_num_seqs=LAYOUT['max_num_seqs'], layout=dict(LAYOUT))
  return parts


oe.key_parts = key_parts   # olmicro_eval's key(), work_dir(), sync_prefix() and cmd_grade() look it up at call time


def sha16(blob):
  return hashlib.sha256(blob).hexdigest()[:16]


def row_line(req, out_tokens, finish):
  """One generated row, exactly as olmicro_eval.cmd_gen writes it (same keys, same order)."""
  rid, b, pid, k, ids_in = req
  return json.dumps(dict(id=rid, benchmark=b, problem_id=pid, sample=k, prompt_tokens=len(ids_in),
                         tokens=[int(x) for x in out_tokens], finish=finish))


def part_name(launch, seq, blob):
  return f'p-{launch}-{seq:04d}-{sha16(blob)}.jsonl'


def part_blob(header, lines):
  return (json.dumps(header, sort_keys=True) + '\n' + '\n'.join(lines) + '\n').encode()


def parse_part(name, blob, key):
  """(header, row lines) of a part, checked: name pattern and content hash, schema, key, row count."""
  m = PART_RE.fullmatch(name)
  if not m or sha16(blob) != m.group(1):
    raise RuntimeError(f'part {name}: name or content hash does not match')
  lines = blob.decode().split('\n')
  if lines[-1] != '':
    raise RuntimeError(f'part {name}: no final newline')
  head, rows = json.loads(lines[0]), lines[1:-1]
  if head.get('schema') != PART_SCHEMA or head.get('key') != key or head.get('n') != len(rows):
    raise RuntimeError(f'part {name}: schema {head.get("schema")}, key {head.get("key")} (want {key}), '
                       f'n {head.get("n")} vs {len(rows)} rows')
  return head, rows


def index_part(rows, name, head, lines, by_id, max_new):
  """Add a part's rows to rows {request id: (line, part name, header)}; each row checked against its request. A request
  already there keeps its row (parts are indexed in name order: earliest launch, then sequence, wins)."""
  for line in lines:
    rid = json.loads(line)['id']
    if rid not in by_id:
      raise RuntimeError(f'part {name}: row {rid!r} is no request of this protocol')
    oe.check_rows([line], [by_id[rid]], max_new)
    rows.setdefault(rid, (line, name, head))


def load_parts(args, wd, reqs, max_new):
  """Every part committed under PREFIX/parts (downloaded once into WD/parts), indexed by request id."""
  r = oe.gs('ls', f'{args.out}/{PARTS}/p-*', check=False)
  if r.returncode != 0 and 'matched no objects' not in r.stderr:
    raise RuntimeError(f'listing {args.out}/{PARTS} failed: {r.stderr[-300:]}')
  names = sorted(n for n in (u.rsplit('/', 1)[1] for u in r.stdout.split()) if PART_RE.fullmatch(n))
  (wd / PARTS).mkdir(parents=True, exist_ok=True)
  key, by_id, rows = oe.key(args), {q[0]: q for q in reqs}, {}
  for name in names:
    f = wd / PARTS / name
    if not (f.exists() and sha16(f.read_bytes()) == PART_RE.fullmatch(name).group(1)):
      oe.gs('cp', '-q', f'{args.out}/{PARTS}/{name}', str(f))
    head, lines = parse_part(name, f.read_bytes(), key)
    log(f'MH part {name} read ({len(lines)} rows)')   # also keeps the log fresh for the driver's stall check
    index_part(rows, name, head, lines, by_id, max_new)
  log(f'MH parts {len(names)} with {len(rows)} rows')
  return rows


def upload_part(args, wd, name, sleep=time.sleep):
  """Create-once upload of one part, retried until it lands. A refused or failed create counts as landed when the
  object exists: its name holds its content hash."""
  dst, why = f'{args.out}/{PARTS}/{name}', ''
  for i in range(UPLOAD_TRIES):
    try:
      r = oe.gs('cp', '-q', '--if-generation-match=0', str(wd / PARTS / name), dst, check=False)
      if r.returncode == 0 or oe.gs('ls', dst, check=False).returncode == 0:
        return
      why = (r.stderr or r.stdout).strip()[-300:]
    except subprocess.TimeoutExpired as e:
      why = f'timeout: {e}'
    log(f'MH part {name} upload try {i + 1} failed: {why}')
    sleep(min(60, 5 * 2 ** i))
  raise RuntimeError(f'part {name} not uploaded after {UPLOAD_TRIES} tries: {why}')


def commit_complete(args, wd, p, reqs, rows, done):
  """Commit every shard not in done whose requests all have rows: assembled in the shard's request order and committed
  as olmicro_eval commits a generated shard (oe.upload_shard). Returns the shards committed here."""
  max_new, new = p['sampling']['max_new_tokens'], set()
  for s in range(p['shards']):
    exp = oe.shard_requests(reqs, p, s)
    if s in done or not all(q[0] in rows for q in exp):
      continue
    lines = [rows[q[0]][0] for q in exp]
    oe.check_rows(lines, exp, max_new)
    heads = [rows[q[0]][2] for q in exp]
    same = {json.dumps([h['synced_leaves'], h['tp'], h['versions']], sort_keys=True) for h in heads}
    if len(same) != 1:
      raise RuntimeError(f'shard {s}: parts disagree on synced leaves, tp or versions')
    tmp = wd / f'{oe.shard_name(s)}.tmp'
    tmp.write_text('\n'.join(lines) + '\n')
    n_tok = sum(len(json.loads(l)['tokens']) for l in lines)
    seeds = sorted({h['engine_seed'] for h in heads})
    meta = dict(shard=s, n=len(lines), new_tokens=n_tok, wall_s=None, tok_per_s=None,
                synced_leaves=heads[0]['synced_leaves'], sha256=oe.sha_file(tmp), tp=heads[0]['tp'],
                engine_seed=heads[0]['engine_seed'], versions=heads[0]['versions'],
                accelerator=heads[0]['accelerator'], ep=heads[0]['ep'], dp_attention=heads[0]['dp_attention'],
                engine_seeds=seeds, parts=sorted({rows[q[0]][1] for q in exp}))
    (wd / f'{oe.shard_name(s)}.meta.json').write_text(json.dumps(meta))
    tmp.rename(wd / oe.shard_name(s))
    oe.upload_shard(args, wd, s)
    new.add(s)
    log(f'GEN shard {s} n={len(lines)} new_tokens={n_tok} committed from {len(meta["parts"])} part(s)')
  return new


def todo_order(reqs, p, done, rows):
  """Indices of the requests still to generate: shard by shard (so shards complete one after another), in request
  order within a shard."""
  n = p['shards']
  return sorted((i for i, q in enumerate(reqs) if i % n not in done and q[0] not in rows), key=lambda i: (i % n, i))


def plan(args, wd, p, reqs):
  """Process 0: check or create key.json, sync committed shards (olmicro_eval.sync_prefix), index the parts, commit the
  shards they complete. Returns (todo indices, rows, done shards)."""
  todo_shards = set(oe.sync_prefix(args, p))
  rows = load_parts(args, wd, reqs, p['sampling']['max_new_tokens'])
  done = set(range(p['shards'])) - todo_shards
  done |= commit_complete(args, wd, p, reqs, rows, done)
  todo = todo_order(reqs, p, done, rows)
  log(f'MH plan: shards done {sorted(done)}, rows in parts {len(rows)}, requests to generate {len(todo)}')
  return todo, rows, done


class Committer:
  """Process 0's bucket writer, in a thread so the engine keeps stepping: seal() writes finished rows as a local part
  (main thread); the thread uploads parts in order, each retried until it lands, then indexes its rows and commits every
  shard they complete. An error stops the thread and is raised by check() or finish()."""

  def __init__(self, args, wd, p, reqs, rows, done, header):
    self.args, self.wd, self.p, self.reqs, self.rows, self.done, self.header = args, wd, p, reqs, rows, done, header
    self.by_id = {q[0]: q for q in reqs}
    self.seq, self.err, self.q = 0, None, queue.Queue()
    (wd / PARTS).mkdir(parents=True, exist_ok=True)
    self.thread = threading.Thread(target=self._run, name='mh-committer', daemon=True)
    self.thread.start()

  def seal(self, lines, wall_s):
    self.seq += 1
    head = dict(self.header, seq=self.seq, n=len(lines), wall_s=round(wall_s))
    blob = part_blob(head, lines)
    name = part_name(self.header['launch'], self.seq, blob)
    tmp = self.wd / PARTS / (name + '.tmp')
    tmp.write_bytes(blob)
    tmp.rename(self.wd / PARTS / name)
    self.q.put(name)
    return name

  def _run(self):
    try:
      while True:
        name = self.q.get()
        if name is None:
          return
        upload_part(self.args, self.wd, name)
        head, lines = parse_part(name, (self.wd / PARTS / name).read_bytes(), self.header['key'])
        index_part(self.rows, name, head, lines, self.by_id, self.p['sampling']['max_new_tokens'])
        self.done |= commit_complete(self.args, self.wd, self.p, self.reqs, self.rows, self.done)
        log(f'MH part {name} committed ({len(lines)} rows); shards done {sorted(self.done)}')
    except BaseException as e:  # pylint: disable=broad-except
      self.err = e

  def check(self):
    if self.err is not None:
      raise RuntimeError(f'bucket writer failed: {self.err!r}') from self.err

  def finish(self):
    self.q.put(None)
    self.thread.join()
    self.check()


def run_engine(eng, id_to_idx, on_row, after_step):   # returns the number of steps
  """LLM._run_engine's loop (vllm entrypoints offline_utils), row by row: every host calls step() the same number of
  times, so the controllers stay in lock-step. on_row(index, output) for each finished request; after_step(k) after
  step k (1, 2, ...): any collective it makes must depend only on k, never on host-local state such as the clock."""
  n = k = 0
  while eng.has_unfinished_requests():
    for o in eng.step():
      if o.finished:
        on_row(id_to_idx[o.request_id], o)
        n += 1
    k += 1
    after_step(k)
  return k


def agreed_flush(allgather, digest_hex, want_flush, step, final=False, abort=False):
  """One consistency check, made by every host at the same point: the digests of the finished rows, the step count and
  the phase (periodic or final) must match on every host, and process 0's flags (row 0) decide for all: abort (its bucket
  writer failed) raises on every host together, so no host is left alone in a collective; want_flush says whether it
  seals a part now. allgather: host vector -> (hosts, len) array."""
  import numpy as np  # pylint: disable=import-outside-toplevel
  mine = np.concatenate([digest_ints(digest_hex), np.array([step, int(final), int(want_flush), int(abort)], np.int32)])
  every = np.asarray(allgather(mine))
  if every.ndim != 2 or every.shape[1] != mine.shape[0]:
    raise RuntimeError(f'check gathered shape {every.shape}')
  if every[0, -1]:
    raise RuntimeError('process 0 aborted (its bucket writer failed)')
  if (every[:, :-2] != every[0, :-2]).any():
    raise RuntimeError(f'hosts disagree on the generated rows or the step: {every[:, -4:-2].tolist()}')
  return bool(every[0, -2])


def patch_multihost_cache():
  """The two tpu-inference fixes the OLMicro RL entry installs for multi-host (label-budget/rl/entry.py, copied, not
  imported: entry.py patches them inside its main()): (1) compact GDN cache sizing from one HBM reading over all hosts
  (per-host readings give different block counts, different allocation programs, and a chip halts); (2) after a
  reinitialize_kv_cache that rebuilt the InputBatch, set has_mamba_layers and size the mamba pools to the allocated
  blocks (the weight sync below reinitializes the cache)."""
  import numpy as np  # pylint: disable=import-outside-toplevel
  from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel
  from tpu_inference.runner import kv_cache_manager as tpu_kv  # pylint: disable=import-outside-toplevel
  compact = tpu_kv.KVCacheManager._maybe_set_compact_mamba_num_blocks_override  # pylint: disable=protected-access

  @functools.wraps(compact)
  def compact_same_on_all_hosts(self, *a, **k):
    original_usage = tpu_kv.utils.hbm_usage_bytes
    failed = []

    def usage(devices):
      devices = list(devices)
      try:   # every host joins the allgather, with a status, even when its own reading fails
        local = original_usage(devices)
        mine = [1, -(-max(u for u, _ in local) // 1024), min(l for _, l in local) // 1024]   # KiB: fits int32
      except Exception as e:  # pylint: disable=broad-except
        mine = [0, 0, 0]
        failed.append(f'local reading: {e!r}')
      every = np.asarray(multihost_utils.process_allgather(np.array(mine, dtype=np.int32)))
      if every.ndim != 2 or (every[:, 0] != 1).any():
        failed.append(f'some host could not read HBM: {every.tolist()}')
        raise RuntimeError(failed[-1])
      used, limit = int(every[:, 1].max()) * 1024, int(every[:, 2].min()) * 1024
      log(f'MH compact cache sizing from all {every.shape[0]} hosts: used {used} limit {limit} per device, '
          f'{len(devices)} devices')
      return [(used, limit)] * len(devices)
    tpu_kv.utils.hbm_usage_bytes = usage
    try:
      out = compact(self, *a, **k)
    finally:
      tpu_kv.utils.hbm_usage_bytes = original_usage
    if failed:   # the manager swallows exceptions and falls back to per-host sizing: fail every host instead
      raise RuntimeError('compact cache sizing failed on some host: ' + '; '.join(failed))
    if getattr(self.runner.cache_config, 'num_gpu_blocks_override', None) is None:
      raise RuntimeError('compact cache sizing set no num_gpu_blocks_override; refusing per-host sizing')
    log(f'MH compact cache sizing: num_gpu_blocks_override={self.runner.cache_config.num_gpu_blocks_override}')
    return out
  tpu_kv.KVCacheManager._maybe_set_compact_mamba_num_blocks_override = compact_same_on_all_hosts  # pylint: disable=protected-access

  kvm_reinit = tpu_kv.KVCacheManager.reinitialize_kv_cache

  @functools.wraps(kvm_reinit)
  def reinit_with_mamba_pools(self, *a, **k):
    before = self.runner.input_batch
    out = kvm_reinit(self, *a, **k)
    batch = self.runner.input_batch
    if batch is not before:
      batch.has_mamba_layers = self.runner.kv_cache_config.has_mamba_layers
      if self.actual_mamba_num_blocks is not None:
        batch.init_mamba_pools(self.actual_mamba_num_blocks)
      log(f'MH reinit input batch: has_mamba_layers={batch.has_mamba_layers} mamba_blocks={self.actual_mamba_num_blocks}')
    return out
  tpu_kv.KVCacheManager.reinitialize_kv_cache = reinit_with_mamba_pools


def replicated_rows(x, start, stop):
  """Rows [start, stop) of a global array, replicated on its own mesh and read on this host (every host calls it in the
  same order: it is one small program on all of them)."""
  import jax  # pylint: disable=import-outside-toplevel
  import numpy as onp  # pylint: disable=import-outside-toplevel
  from jax.sharding import Mesh, NamedSharding, PartitionSpec  # pylint: disable=import-outside-toplevel
  # jit needs input and output on the same ORDERED device assignment: x's own mesh, or its assignment in order
  # (sorting by id fails on a topology-ordered mesh; Codex c20261206-005225)
  mesh = x.sharding.mesh if isinstance(x.sharding, NamedSharding) else Mesh(
      onp.array(x.sharding._device_assignment), ('all',))  # pylint: disable=protected-access
  y = jax.jit(lambda a: a[start:stop], out_shardings=NamedSharding(mesh, PartitionSpec()))(x)
  if not y.is_fully_replicated:
    raise RuntimeError('slice is not replicated')
  return onp.asarray(y.addressable_shards[0].data)


def sampler_for(args, seed):
  """One MaxTextVllmSampler over all 32 chips (LAYOUT), every weight synced from ITEMS (bf16) and checked: keys, shapes,
  and the embedding's first and last 2,048 rows byte for byte (olmicro_eval checks the whole embedding, which a
  multi-host array cannot hand to one host without a 0.5 GB replica on every chip)."""
  import jax  # pylint: disable=import-outside-toplevel
  from flax import nnx  # pylint: disable=import-outside-toplevel
  import transformers_plugin  # pylint: disable=import-outside-toplevel
  transformers_plugin.register_config()
  from tunix.generate.vllm_sampler import VllmConfig  # pylint: disable=import-outside-toplevel
  from tunix.generate import mappings  # pylint: disable=import-outside-toplevel
  from maxtext.common.common_types import MODEL_MODE_AUTOREGRESSIVE  # pylint: disable=import-outside-toplevel
  from maxtext.integration.vllm.maxtext_vllm_rollout import MaxTextVllmSampler  # pylint: disable=import-outside-toplevel
  from maxtext.utils import model_creation_utils  # pylint: disable=import-outside-toplevel
  p = oe.proto(args.data)
  mml = oe.max_model_len(p)
  devices = jax.devices()
  d = sp.hf_dir(args.work)
  hf_cfg = json.loads((d / 'config.json').read_text())
  o = parity.olmicro_overrides(hf_cfg, 0, mml, p['max_prompt_tokens'], pathlib.Path(args.work) / 'evalmh-run', args.ckpt)
  for k in parity.FP32:
    o.pop(k, None)
  o.update(model_name='olmicro-2.7b', dtype='bfloat16', weight_dtype='bfloat16', attention='dot_product',
           ici_fsdp_parallelism=LAYOUT['load_fsdp'])
  trainer_cfg = parity.mt_config(args.maxtext, o)
  # the mesh from_pretrained builds is MaxText's device order for this config (train_rl builds its rollout mesh the same
  # way from the same config and devices); vLLM takes its device order from it
  model, mesh = model_creation_utils.from_pretrained(trainer_cfg, devices=devices, model_mode=MODEL_MODE_AUTOREGRESSIVE,
                                                     wrap_with_tunix_adapter=True)
  state = nnx.state(model, nnx.Param)
  del model
  tok = parity.tok_load(d)
  vcfg = VllmConfig(mesh=mesh, hbm_utilization=LAYOUT['hbm'], init_with_random_weights=True,
                    tensor_parallel_size=LAYOUT['tp'], data_parallel_size=1, expert_parallel_size=LAYOUT['ep'],
                    enable_dp_attention=LAYOUT['dp_attention'], mapping_config=mappings.MappingConfig(),
                    additional_config=dict(maxtext_config=dict(model_name='olmicro-275m', model_call_mode='inference',
                                                               log_config=False, weight_dtype='bfloat16',
                                                               max_target_length=mml, **sp.arch_overrides(hf_cfg))),
                    engine_kwargs=dict(model=str(d), max_model_len=mml, max_num_seqs=LAYOUT['max_num_seqs'],
                                       block_size=LAYOUT['block_size'], async_scheduling=False,
                                       enable_prefix_caching=False, seed=seed,
                                       hf_overrides=dict(architectures=['MaxTextForCausalLM'],
                                                         max_position_embeddings=max(mml, 8192))))
  sampler = MaxTextVllmSampler(tokenizer=tok, config=vcfg, converter=None, direct_maxtext_sync=True, scan_axis=1,
                               layer_pattern_length=trainer_cfg.inhomogeneous_layer_cycle_interval)
  sampler.update_params(state)
  src = parity._flat_params(state)  # pylint: disable=protected-access
  dst = {k: v for k, v in parity._flat_params(sampler.transformer_state).items() if 'cache' not in k}  # pylint: disable=protected-access
  missing = sorted('.'.join(k) for k in dst if k not in src)
  shape = sorted('.'.join(k) for k in dst if k in src and tuple(dst[k].shape) != tuple(src[k].shape))
  emb = sorted(k for k in dst if k[-1] == 'embedding' and 'token_embedder' in k and k in src)
  emb_ok = len(emb) == 1 and not shape
  if emb_ok:
    k = emb[0]
    rows = dst[k].shape[0]
    for a, b in ((0, min(2048, rows)), (max(0, rows - 2048), rows)):
      got, want = replicated_rows(dst[k], a, b), replicated_rows(src[k], a, b)
      emb_ok = emb_ok and got.tobytes() == want.astype(got.dtype).tobytes()
  if missing or shape or not emb_ok:
    raise RuntimeError(f'weight sync: {len(missing)} target weights missing in source {missing[:5]}, '
                       f'{len(shape)} shape mismatches {shape[:5]}, embedding synced={emb_ok}')
  del state, src
  log(f"GEN sampler ready: tp={LAYOUT['tp']} ep={LAYOUT['ep']} dp_attention={LAYOUT['dp_attention']} "
      f"max_model_len={mml} max_num_seqs={LAYOUT['max_num_seqs']}/rank synced_leaves={len(dst)}")
  return sampler, len(dst)


def digest_ints(hexdigest):
  import numpy as np  # pylint: disable=import-outside-toplevel
  return np.frombuffer(bytes.fromhex(hexdigest[:32]), dtype=np.int32).copy()


def cmd_gen(args):
  if os.environ.get('PYTHONHASHSEED') != GEN_ENV['PYTHONHASHSEED']:   # set at interpreter start (cmd_all), see GEN_ENV
    raise RuntimeError(f"gen needs PYTHONHASHSEED={GEN_ENV['PYTHONHASHSEED']} (run it through `all`)")
  # before anything imports jax or tpu-inference
  os.environ.update(NEW_MODEL_DESIGN='1', MAXTEXT_VLLM_GLOBAL_MESH='1', NUM_PRECOMPILE_WORKERS='1',
                    VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_DISABLE_REQUEST_ID_RANDOMIZATION='1',
                    DP_SCHED_BATCH_PREFILL='0')
  os.environ.setdefault('RUN_NAME', f'olmicro-evalmh-{args.label}')   # names tpu-inference's cache-allocation barriers
  import jax  # pylint: disable=import-outside-toplevel
  jax.distributed.initialize(initialization_timeout=600)
  import numpy as np  # pylint: disable=import-outside-toplevel
  from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel
  from jax._src import distributed as jax_distributed  # pylint: disable=import-outside-toplevel
  pi = jax.process_index()
  topo = (jax.process_count(), jax.device_count(), jax.local_device_count())
  (pathlib.Path(args.work) / 'logs' / 'evalmh-proc.json').write_text(json.dumps(dict(process_index=pi, topology=topo)))
  log(f'MH process {pi} of {topo[0]}, {topo[1]} devices, {topo[2]} local')
  if topo != (HOSTS, LAYOUT['devices'], LOCAL_CHIPS):
    raise RuntimeError(f'topology {topo}, layout needs {(HOSTS, LAYOUT["devices"], LOCAL_CHIPS)}')
  p = oe.proto(args.data)
  max_new = p['sampling']['max_new_tokens']
  reqs, _ = oe.requests(args)
  # every host built the same requests (same staged files, same tokenizer): checked before anything depends on it
  rd = hashlib.sha256(json.dumps([[q[0], list(map(int, q[4]))] for q in reqs]).encode()).hexdigest()
  every = np.asarray(multihost_utils.process_allgather(digest_ints(rd)))
  if (every != every[0]).any():
    raise RuntimeError('hosts built different request lists')
  wd = committer = None
  mask, seed = np.zeros(len(reqs), np.int32), np.zeros(1, np.int32)
  if pi == 0:
    wd = oe.work_dir(args)
    wd.mkdir(parents=True, exist_ok=True)
    todo, rows, done = plan(args, wd, p, reqs)
    mask[todo] = 1
    seed[0] = oe.SEED & 0x7FFFFFFF
  # the other hosts wait for the plan (bucket listing, downloads, commits) at a coordination barrier, not in a collective
  jax_distributed.global_state.client.wait_at_barrier(f"{os.environ['RUN_NAME']}_evalmh_plan", END_BARRIER_MS)
  mask = np.asarray(multihost_utils.broadcast_one_to_all(mask))
  seed = int(np.asarray(multihost_utils.broadcast_one_to_all(seed))[0])
  todo = todo_order(reqs, p, set(), {q[0] for i, q in enumerate(reqs) if not mask[i]})
  if pi == 0 and sorted(todo) != sorted(np.flatnonzero(mask).tolist()):
    raise RuntimeError('broadcast todo differs from the plan')
  if not todo:
    log('GEN nothing to do')
    return
  patch_multihost_cache()
  sampler, n_target = sampler_for(args, seed)
  from vllm import SamplingParams  # pylint: disable=import-outside-toplevel
  smp = p['sampling']
  sps = SamplingParams(temperature=smp['temperature'], top_p=smp['top_p'], top_k=smp['top_k'],
                       max_tokens=smp['max_new_tokens'], stop_token_ids=smp['stop_token_ids'], ignore_eos=False,
                       detokenize=False)
  if pi == 0:
    launch = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + f'-{seed:08x}'
    committer = Committer(args, wd, p, reqs, rows, done, dict(
        schema=PART_SCHEMA, key=oe.key(args), launch=launch, engine_seed=seed, synced_leaves=n_target,
        tp=LAYOUT['tp'], ep=LAYOUT['ep'], dp_attention=LAYOUT['dp_attention'], accelerator=LAYOUT['accelerator'],
        versions=oe.versions()))
  llm = sampler.llm
  ids = llm.enqueue([{'prompt_token_ids': [int(x) for x in reqs[i][4]]} for i in todo], sps, use_tqdm=False)
  if len(ids) != len(todo) or len(set(ids)) != len(ids):
    raise RuntimeError(f'enqueue returned {len(ids)} ids for {len(todo)} requests')
  id_to_idx = dict(zip(ids, todo))
  digest, pending = hashlib.sha256(), []
  t0 = last = time.time()
  state = dict(n=0)

  def on_row(i, o):
    line = row_line(reqs[i], o.outputs[0].token_ids, o.outputs[0].finish_reason)
    oe.check_rows([line], [reqs[i]], max_new)
    digest.update(line.encode() + b'\n')
    state['n'] += 1
    if pi == 0:
      pending.append(line)

  def after_step(k):
    # every CHECK_STEPS steps (the same step on every host): digests compared, process 0's flush decision shared; a part
    # holds only rows that every host has seen identically
    nonlocal last
    if k % CHECK_STEPS:
      return
    abort = pi == 0 and committer.err is not None
    want = pi == 0 and bool(pending) and time.time() - last >= FLUSH_S
    try:
      flush = agreed_flush(multihost_utils.process_allgather, digest.hexdigest(), want, k, abort=abort)
    except RuntimeError:
      if abort:
        committer.check()   # process 0 raises the writer's own error
      raise
    if flush and pi == 0:
      name = committer.seal(list(pending), time.time() - last)
      log(f'GEN part {name}: {len(pending)} rows; {state["n"]}/{len(todo)} finished in {time.time() - t0:.0f}s')
      pending.clear()
      last = time.time()

  log(f'GEN generating {len(todo)} requests')
  steps = run_engine(llm.llm_engine, id_to_idx, on_row, after_step)
  wall = time.time() - t0
  # the rows after the last check (a deterministic point: right after the last step on every host)
  agreed_flush(multihost_utils.process_allgather, digest.hexdigest(), False, steps, final=True,
               abort=pi == 0 and committer.err is not None)
  if state['n'] != len(todo):
    raise RuntimeError(f'{state["n"]} of {len(todo)} requests finished')
  if pi == 0:
    if pending:
      committer.seal(list(pending), time.time() - last)
    committer.finish()
    left = sorted(set(range(p['shards'])) - set(oe.remote_done(args)))
    if left:
      raise RuntimeError(f'generation finished but shards {left} are not committed')
  log(f'GEN finished {len(todo)} requests in {wall:.0f}s')
  # the other hosts wait here (coordination service, no device collective) while process 0 uploads and commits
  jax_distributed.global_state.client.wait_at_barrier(f"{os.environ['RUN_NAME']}_evalmh_end", END_BARRIER_MS)


def cmd_grade(args):
  oe.cmd_grade(args)   # olmicro_eval's grading under this file's key (key_parts above)


def clear_stale_libtpu_lock():
  """rl_host.sh's check: remove /tmp/libtpu_lockfile when no process holds a TPU chip (a killed earlier run leaves it)."""
  lf = pathlib.Path('/tmp/libtpu_lockfile')
  if not lf.exists():
    return
  chips = [f'/dev/vfio/{n}' for n in os.listdir('/dev/vfio') if n.isdigit()]
  if subprocess.run(['sudo', '-n', 'fuser', *chips], capture_output=True, check=False).returncode != 0:
    subprocess.run(['sudo', '-n', 'rm', '-f', str(lf)], capture_output=True, check=False)


def cmd_all(args):
  t_all = time.time()
  work = pathlib.Path(args.work)
  (work / 'logs').mkdir(parents=True, exist_ok=True)
  proc_file = work / 'logs' / 'evalmh-proc.json'
  proc_file.unlink(missing_ok=True)
  me = [sys.executable, str(pathlib.Path(__file__).resolve())]
  common = [str(work), '--maxtext', args.maxtext, '--data', str(args.data), '--ckpt', args.ckpt, '--label', args.label,
            '--out', args.out]
  cpu = dict(os.environ, JAX_PLATFORMS='cpu', TPU_VISIBLE_DEVICES='')
  keep = (9,) if oe.lock_fd_open() else ()   # remote.sh evalmh holds logs/evalmh.lock on fd 9: every child keeps it
  left = lambda: args.deadline_s - (time.time() - t_all)

  def step(cmd, name, env):
    if left() <= 0:
      raise SystemExit(f'deadline before {name}')
    lf = work / 'logs' / f'evalmh-{name}.log'
    with open(lf, 'w') as f:
      pr = subprocess.Popen(cmd + common, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            pass_fds=keep)
      try:
        rc = pr.wait(timeout=max(1, left()))
      except subprocess.TimeoutExpired:
        pr.kill()
        pr.wait()
        raise SystemExit(f'{name} failed: deadline')   # pylint: disable=raise-missing-from
    if rc:
      raise SystemExit(f'{name} failed: {lf.read_text()[-600:]}')
    return lf

  clear_stale_libtpu_lock()
  step([sys.executable, str(HERE / 'olmicro_eval.py'), 'fetch'], 'fetch', cpu)
  step(me + ['gen'], 'gen', dict(os.environ, **GEN_ENV))
  pi = json.loads(proc_file.read_text())['process_index']
  if pi != 0:
    log(f'EVALMH_WORKER_DONE process={pi} label={args.label}')
    return
  lf = step(me + ['grade'], 'grade', cpu)
  log([l for l in lf.read_text().splitlines() if l.startswith('EVAL_DONE ')][-1])


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('cmd', choices=['all', 'gen', 'grade'])
  ap.add_argument('work')
  ap.add_argument('--maxtext', required=True)
  ap.add_argument('--data', required=True, type=pathlib.Path)
  ap.add_argument('--ckpt', required=True)
  ap.add_argument('--label', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--deadline-s', type=int, default=oe.GEN_DEADLINE_S)
  args = ap.parse_args()
  os.environ.setdefault('OLMICRO_MAXTEXT', args.maxtext)
  try:
    {'all': cmd_all, 'gen': cmd_gen, 'grade': cmd_grade}[args.cmd](args)
  except BaseException as e:  # pylint: disable=broad-except
    if args.cmd == 'all':
      log(f'EVAL_FAIL label={args.label} {type(e).__name__}: {str(e)[-600:]}')
    raise


if __name__ == '__main__':
  main()
