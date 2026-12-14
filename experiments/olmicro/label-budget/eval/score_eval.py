#!/usr/bin/env python3
"""Teacher-forced scores of one finished OLMicro-2.7B eval (user 2026-12-13: 'for the eval, record these metrics also
... entropy (nats/tok), opening entropy (bits), self-perplexity' and 'and also kl divergence from base'): the eval's own
samples are fed back through the checkpoint and through the base model, and per benchmark this records

  entropy_nats_tok          mean over completion tokens of the checkpoint's full-vocabulary next-token entropy at T=1,
                            H_t = -sum_v p_ckpt(v | prefix_t) ln p_ckpt(v | prefix_t), in nats, token-weighted over the
                            benchmark (sum of H_t over all scored tokens / number of scored tokens)
  entropy_nats_sample_mean  the same entropy averaged per sample first, then over samples
  opening_entropy_bits      per sample, the mean of H_t over its first OPEN_TOKENS (32) completion tokens (fewer when
                            the completion is shorter), divided by ln 2; then averaged over samples
  self_ppl                  exp(-mean over completion tokens of ln p_ckpt(sampled token)), token-weighted; also
                            self_nll_nats_tok, the exponent
  kl_base_nats_tok          mean over completion tokens of ln p_ckpt(tok) - ln p_base(tok), token-weighted: the k1 Monte
                            Carlo estimate of KL(ckpt || base) in nats/token on the checkpoint's own samples. Per token it
                            can be negative; only its mean estimates the KL. kl_base_nats_sample_mean averages per sample
  base_entropy_nats_tok     the base model's entropy on the same prefixes (computed anyway: same program)
  plus samples, tokens_scored, samples_cut (completions longer than MAX_SCORE_TOKENS) and mean_tokens_scored.

Caveats, stated in scores.json too:
  - The eval sampled with temperature 1.0 and top_p 0.95 (protocol.json), not pure T=1 ancestral sampling. Every
    probability above is the model's full softmax at T=1 (no nucleus renormalization). So self_ppl is the full-distribution
    perplexity of nucleus samples (lower than for T=1 samples), and kl_base is k1 of KL(ckpt || base) on samples from the
    nucleus-truncated checkpoint, not an unbiased estimate of KL(ckpt || base) itself.
  - Only the first MAX_SCORE_TOKENS (default 16,384; --max-score-tokens) completion tokens of each sample are scored: a
    longer sample (e.g. one truncated at the 32,768-token eval cap) is scored on that prefix, and every metric counts
    only scored tokens. The final <|endoftext|> of a finished sample is a completion token like any other.
  - The prompt is rebuilt exactly as the eval built it (olmicro_eval.requests: shared_format.prompt_ids with OLMICRO
    tokens); the staged protocol, benchmark and prompt files must hash to the ones in PREFIX/key.json, and every shard row
    is checked against its request (olmicro_eval.check_rows). Prompt + scored completion must fit the model length
    (max_prompt_tokens + MAX_SCORE_TOKENS rounded up to BUCKET), checked per sample.
  - Numerics: MaxText olmicro-2.7b in train mode (no dropout), bf16 weights and activations (the eval sampler's weight
    dtype), flash attention, logits in fp32 for the softmax; the log-probs and entropies come from tunix
    rl.common.compute_chunked_logps (LOGPS_CHUNK-token chunks of the LM head, as the RL trainer). The vLLM sampler's
    own logprobs are not used. Sequences are right-padded (prompt, completion, then pad), so no pad token precedes a
    real one: the Gated DeltaNet layers ignore segment ids, and right padding keeps their recurrence on real tokens only.
  - Base: the converted base checkpoint in the eval's bucket (afterpretraining/olmicro-2.7b/base-maxtext-<rev8>-
    unscanned/0/items, the RL-Zero reference and starting point), or --base. When the checkpoint is the base itself, KL
    is exactly 0 (one model, scored once).

Host side: every worker of the slice runs `score_eval.py all ...` at once (tpu-parity remote_score.sh); with --hosts 8
(v6e-32) the hosts form one multi-controller JAX job (jax.distributed.initialize), load both models FSDP over all chips
and score identical global batches (every host reads the same shards; a digest of the inputs is compared across hosts);
--hosts 1 runs the same code on one host (v6e-8). Batches hold per_device_batch x devices samples, sorted longest first
and padded to a multiple of BUCKET tokens (one compile per length bucket, shared by both models).
Bucket I/O (only this region's bucket): reads PREFIX/key.json, result.json and the committed shards; process 0 writes
OUT/samples-<sha16>.jsonl.gz (per-sample sums) and then OUT/scores.json create-once, OUT = PREFIX with
'/olmicro-label-budget/eval/' replaced by '/olmicro-label-budget/eval-metrics/' (eval_metrics.py's sibling prefix). It
never writes into PREFIX. An existing scores.json is reported, not recomputed (its max_score_tokens must match).

  score_eval.py all WORK --maxtext SRC/maxtext --data DIR --label LABEL --prefix PREFIX [--hosts 8]
                [--max-score-tokens 16384] [--base ITEMS] [--deadline-s N]
Prints `SCORES label=LABEL {benchmark: {...}}` (process 0), SCORE_WORKER_DONE (other hosts) or SCORES_FAIL.
DIR holds olmicro_eval.py's staged files (protocol.json, benchmarks.jsonl, prompts, parity.py, step0_probe.py) and this
file.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time
import types

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import olmicro_eval as oe  # noqa: E402  (requests, check_rows, shard names, gs, sha_file, fetch)

SCHEMA = 'olmicro-eval-scores-v1'
MAX_SCORE_TOKENS, OPEN_TOKENS = 16384, 32
BUCKET = 2048          # sequence lengths are padded to a multiple of this (flash attention blocks, few compiles)
LOGPS_CHUNK = 1024     # tokens per LM-head chunk (label-budget/rl/entry.py LOGPS_CHUNK)
PER_DEVICE_BATCH = 1
WEIGHT_DTYPE, DTYPE, ATTENTION = 'bfloat16', 'bfloat16', 'flash'
DEADLINE_S = 4 * 3600
BARRIER_MS = 8 * 3600 * 1000
PROMPT_FILES = ('protocol.json', 'benchmarks.jsonl', 'shared_format.py', 'chat_template.jinja', 'shared_system_prompt.txt')
# the code that rebuilds prompts from those files (olmicro_eval.requests, step0_probe.load_fmt, parity.tok_load): its
# hashes in key.json are compared and recorded in scores.json (helpers_match), not required, so that an older eval stays
# scorable after an unrelated edit of parity.py; prompt lengths are checked per row either way (Codex c20261213-093312)
HELPER_FILES = ('olmicro_eval.py', 'step0_probe.py', 'parity.py')
EVAL_PREFIX = re.compile(r'gs://([a-z0-9][a-z0-9_.-]*)/olmicro-label-budget/eval/([0-9a-f]{12}(?:-v6e32)?)/([A-Za-z0-9._-]+)')
LN2 = math.log(2.0)


def log(msg):
  print(msg, flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# pure parts (tested locally: test_score_eval.py)

def parse_prefix(prefix, label):
  """The bucket of an eval prefix gs://BUCKET/olmicro-label-budget/eval/<sha12>[-v6e32]/<label>; raises otherwise."""
  m = EVAL_PREFIX.fullmatch(prefix)
  if not m or m.group(3) != label:
    raise ValueError(f'not an eval prefix of label {label}: {prefix}')
  return m.group(1)


def sibling(prefix):
  """eval_metrics.sibling: the eval-metrics prefix beside an eval prefix."""
  head, sep, tail = prefix.rstrip('/').rpartition('/olmicro-label-budget/eval/')
  if not sep or not head or not tail:
    raise ValueError(f'not an eval prefix: {prefix}')
  return f'{head}/olmicro-label-budget/eval-metrics/{tail}'


def base_items(bucket):
  """The converted base checkpoint (label-budget/rl/rl_host.sh, prepare_base.sh) in this bucket."""
  return f'gs://{bucket}/afterpretraining/olmicro-2.7b/base-maxtext-{oe.REVISION[:8]}-unscanned/0/items'


def model_len(max_prompt_tokens, max_score, bucket=BUCKET):
  return -(-(max_prompt_tokens + max_score) // bucket) * bucket


def assemble(prompt_ids, completion_ids, max_score):
  """(sequence, P, n): the prompt then the first max_score completion tokens. Completion token k (0-based) sits at
  sequence index P + k and is predicted from position P + k - 1."""
  prompt, comp = [int(x) for x in prompt_ids], [int(x) for x in completion_ids[:max_score]]
  if not prompt or not comp:
    raise ValueError(f'empty prompt ({len(prompt)}) or completion ({len(comp)})')
  return prompt + comp, len(prompt), len(comp)


def plan_batches(lengths, batch, bucket, max_len):
  """[(indices, L)]: samples sorted longest first (ties by index), in groups of at most batch, each padded to the
  smallest multiple of bucket that holds its longest sequence. Raises when a sequence exceeds max_len."""
  if batch <= 0 or bucket <= 0:
    raise ValueError(f'batch {batch} and bucket {bucket} must be positive')
  over = [i for i, n in enumerate(lengths) if n > max_len or n < 2]
  if over:
    raise ValueError(f'{len(over)} sequences outside 2..{max_len} tokens, e.g. index {over[0]} ({lengths[over[0]]})')
  order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
  out = []
  for k in range(0, len(order), batch):
    idx = order[k:k + batch]
    L = -(-max(lengths[i] for i in idx) // bucket) * bucket
    if L > max_len:   # max_len is a multiple of bucket (model_len), so this only guards a caller's mistake
      raise ValueError(f'bucket length {L} exceeds the model length {max_len}')
    out.append((idx, L))
  return out


def pack(seqs, L, batch):
  """(tokens, segment ids, valid) int32 arrays [batch, L]: each sequence right-padded with token 0 / segment 0. Rows
  past len(seqs) repeat the last sequence and are marked invalid (no all-pad row reaches the attention kernel)."""
  import numpy as np  # pylint: disable=import-outside-toplevel
  if not 0 < len(seqs) <= batch:
    raise ValueError(f'{len(seqs)} sequences for a batch of {batch}')
  tok, seg = np.zeros((batch, L), np.int32), np.zeros((batch, L), np.int32)
  valid = np.zeros(batch, bool)
  for r in range(batch):
    s = seqs[min(r, len(seqs) - 1)]
    if len(s) > L:
      raise ValueError(f'sequence of {len(s)} tokens in a batch of length {L}')
    tok[r, :len(s)] = s
    seg[r, :len(s)] = 1
    valid[r] = r < len(seqs)
  return tok, seg, valid


def row_stats(logp_c, logp_b, ent_c, ent_b, P, n, open_tokens=OPEN_TOKENS):
  """Per-sample sums from one row of the shifted per-token arrays (index t holds the prediction of sequence token t+1,
  so completion token k is at index P - 1 + k). float64 sums; raises on a non-finite value."""
  import numpy as np  # pylint: disable=import-outside-toplevel
  lo, hi = P - 1, P - 1 + n
  if P < 1 or n < 1 or hi > len(logp_c):
    raise ValueError(f'scored span [{lo}, {hi}) outside a row of {len(logp_c)}')
  lc, lb = np.asarray(logp_c[lo:hi], np.float64), np.asarray(logp_b[lo:hi], np.float64)
  ec, eb = np.asarray(ent_c[lo:hi], np.float64), np.asarray(ent_b[lo:hi], np.float64)
  if not all(np.isfinite(x).all() for x in (lc, lb, ec, eb)):
    raise FloatingPointError('non-finite log-prob or entropy in a scored span')
  k = min(open_tokens, n)
  return dict(n_scored=int(n), ent_sum=float(ec.sum()), open_n=int(k), ent_open_sum=float(ec[:k].sum()),
              logp_sum=float(lc.sum()), kl_sum=float((lc - lb).sum()), base_ent_sum=float(eb.sum()))


def aggregate(rows, benchmarks):
  """{benchmark: metrics} from per-sample rows (row_stats fields plus benchmark, cut). benchmarks: {name: expected
  sample count}; every benchmark must have exactly that many rows."""
  out = {}
  for b, want in benchmarks.items():
    rs = [r for r in rows if r['benchmark'] == b]
    if len(rs) != want or not rs:
      raise ValueError(f'{b}: {len(rs)} scored samples, expected {want}')
    ntok = sum(r['n_scored'] for r in rs)
    nll = -sum(r['logp_sum'] for r in rs) / ntok
    out[b] = dict(
        samples=len(rs), tokens_scored=ntok, mean_tokens_scored=ntok / len(rs),
        samples_cut=sum(1 for r in rs if r['cut']),
        entropy_nats_tok=sum(r['ent_sum'] for r in rs) / ntok,
        entropy_nats_sample_mean=sum(r['ent_sum'] / r['n_scored'] for r in rs) / len(rs),
        opening_entropy_bits=sum(r['ent_open_sum'] / r['open_n'] for r in rs) / len(rs) / LN2,
        self_nll_nats_tok=nll, self_ppl=math.exp(nll),
        kl_base_nats_tok=sum(r['kl_sum'] for r in rs) / ntok,
        kl_base_nats_sample_mean=sum(r['kl_sum'] / r['n_scored'] for r in rs) / len(rs),
        base_entropy_nats_tok=sum(r['base_ent_sum'] for r in rs) / ntok)
  extra = sorted({r['benchmark'] for r in rows} - set(benchmarks))
  if extra:
    raise ValueError(f'rows of benchmarks outside the protocol: {extra}')
  return out


SHORT = (('entropy_nats_tok', 'ent', 4), ('opening_entropy_bits', 'open_bits', 3), ('self_ppl', 'ppl', 4),
         ('kl_base_nats_tok', 'kl', 4), ('samples_cut', 'cut', 0))


def short(summary):
  return {b: {k: (int(v[f]) if d == 0 else round(v[f], d)) for f, k, d in SHORT} for b, v in summary.items()}


def scores_line(label, summary):
  return f'SCORES label={label} ' + json.dumps(short(summary), separators=(',', ':'))


def digest_ints(items):
  """16 bytes of the sha256 of every sample's id, scored sequence and scored span (P, n), as 4 int32 (compared across
  hosts; the span too, since one token list splits into prompt and completion in many ways: Codex c20261213-093312)."""
  import numpy as np  # pylint: disable=import-outside-toplevel
  h = hashlib.sha256(json.dumps([[it['id'], it['P'], it['n'], it['seq']] for it in items]).encode()).digest()[:16]
  return np.frombuffer(h, dtype=np.int32).copy()


def samples_blob(rows):
  """gzip of the per-sample rows, deterministic (mtime 0), and its content name samples-<sha16>.jsonl.gz."""
  raw = ('\n'.join(json.dumps(r, sort_keys=True) for r in rows) + '\n').encode()
  blob = gzip.compress(raw, mtime=0)
  return blob, f'samples-{hashlib.sha256(blob).hexdigest()[:16]}.jsonl.gz'


# ---------------------------------------------------------------------------------------------------------------------
# bucket reads and writes (oe.gs: gcloud storage, this region's bucket only)

def gs_json(uri):
  r = oe.gs('cat', uri, check=False)
  if r.returncode != 0:
    raise RuntimeError(f'cannot read {uri}: {(r.stderr or "")[-200:]}')
  return json.loads(r.stdout)


def check_eval(a, bucket):
  """key.json and result.json of a finished eval of this label, made with the staged prompt files. Returns (key.json,
  {helper file: whether the staged copy hashes as in key.json})."""
  k = gs_json(f'{a.prefix}/key.json')
  res = gs_json(f'{a.prefix}/result.json')   # the eval graded: every shard committed
  files = k.get('files') or {}
  bad = [n for n in PROMPT_FILES if files.get(n) != oe.sha_file(pathlib.Path(a.data) / n)]
  if bad:
    raise RuntimeError(f'staged {bad} differ from the files the eval used (PREFIX/key.json): stage the eval\'s protocol')
  if (k.get('out'), k.get('label'), k.get('revision')) != (a.prefix, a.label, oe.REVISION):
    raise RuntimeError(f"key.json is for {k.get('out')} / {k.get('label')} / revision {k.get('revision')}")
  if (res.get('label'), res.get('checkpoint'), res.get('key')) != (a.label, k.get('ckpt'), k.get('key')):
    raise RuntimeError(f"result.json is for {res.get('label')} / {res.get('checkpoint')} / key {res.get('key')}")
  if not str(k.get('ckpt', '')).startswith(f'gs://{bucket}/'):
    raise RuntimeError(f"checkpoint {k.get('ckpt')} is not in gs://{bucket}")
  d = pathlib.Path(a.data)
  return k, {n: (d / n).is_file() and files.get(n) == oe.sha_file(d / n) for n in HELPER_FILES}


def load_rows(prefix, wd, p, reqs):
  """The committed shards' rows (metadata, then the data object it names, sha256 checked; olmicro_eval.check_rows)."""
  wd.mkdir(parents=True, exist_ok=True)
  rows = []
  for s in range(p['shards']):
    meta = gs_json(f'{prefix}/{oe.shard_name(s)}.meta.json')
    if meta.get('shard') != s or not re.fullmatch(r'[0-9a-f]{64}', str(meta.get('sha256'))):
      raise RuntimeError(f'shard {s} metadata is malformed')
    f = wd / oe.shard_name(s)
    if not (f.exists() and oe.sha_file(f) == meta['sha256']):
      tmp = wd / (oe.shard_name(s) + '.tmp')
      oe.gs('cp', '-q', f"{prefix}/{oe.data_object(s, meta['sha256'])}", str(tmp))
      if oe.sha_file(tmp) != meta['sha256']:
        raise RuntimeError(f'shard {s} data does not match its sha256')
      tmp.rename(f)
    rows += oe.check_rows(f.read_text().splitlines(), oe.shard_requests(reqs, p, s), p['sampling']['max_new_tokens'])
  if sorted(r['id'] for r in rows) != sorted(q[0] for q in reqs):
    raise RuntimeError(f'{len(rows)} rows do not match the {len(reqs)} requests one to one')
  return rows


def build_items(rows, reqs, max_score, max_len):
  """One item per sample: request fields, the scored sequence and its span, in request order."""
  by_id = {q[0]: q for q in reqs}
  items = []
  order = {q[0]: i for i, q in enumerate(reqs)}
  for g in sorted(rows, key=lambda r: order[r['id']]):
    rid, b, pid, k, prompt = by_id[g['id']]
    seq, P, n = assemble(prompt, g['tokens'], max_score)
    if len(seq) > max_len:
      raise ValueError(f'{rid}: {len(seq)} tokens exceed the model length {max_len}')
    items.append(dict(id=rid, benchmark=b, problem_id=pid, sample=k, finished=g['finish'] == 'stop',
                      new_tokens=len(g['tokens']), cut=len(g['tokens']) > max_score, seq=seq, P=P, n=n))
  return items


def stored_scores(out, a, base, key):
  """The scores.json already in OUT (None when there is none); raises when it is not this eval's (prefix, label, eval
  key, checkpoint) at this setting (max_score_tokens, base). key: {'key': ..., 'ckpt': ...} (key.json's)."""
  r = oe.gs('ls', f'{out}/scores.json', check=False)
  if r.returncode != 0:
    if 'matched no objects' in (r.stderr or '') or 'No URLs matched' in (r.stderr or ''):
      return None
    raise RuntimeError(f'cannot list {out}/scores.json: {(r.stderr or "")[-200:]}')
  s = gs_json(f'{out}/scores.json')
  if s.get('prefix') != a.prefix or s.get('label') != a.label or not isinstance(s.get('summary'), dict):
    raise RuntimeError(f'{out}/scores.json is not for {a.prefix}')
  if s.get('max_score_tokens') != a.max_score_tokens:
    raise RuntimeError(f"{out}/scores.json scored {s.get('max_score_tokens')} tokens per sample, not {a.max_score_tokens}")
  if (s.get('eval_key'), s.get('checkpoint')) != (key.get('key'), key.get('ckpt')):
    raise RuntimeError(f"{out}/scores.json is for eval key {s.get('eval_key')} / {s.get('checkpoint')}, not the "
                       f"prefix's {key.get('key')} / {key.get('ckpt')}")
  if s.get('base') != base:
    raise RuntimeError(f"{out}/scores.json measured KL against {s.get('base')}, not {base}")
  return s


def write_results(a, out, rows, doc, wd):
  """samples-<sha16>.jsonl.gz (content-named, create-once; an existing object of that name holds these bytes), then
  scores.json create-once; a refused scores.json means another attempt wrote one first: that one is the result."""
  blob, name = samples_blob(rows)
  f = wd / name
  f.write_bytes(blob)
  r = oe.gs('cp', '-q', '--if-generation-match=0', str(f), f'{out}/{name}', check=False)
  if r.returncode != 0 and oe.gs('ls', f'{out}/{name}', check=False).returncode != 0:
    raise RuntimeError(f'cannot write {out}/{name}: {(r.stderr or "")[-200:]}')
  doc = dict(doc, samples_object=name, samples_sha256=hashlib.sha256(blob).hexdigest())
  sf = wd / 'scores.json'
  sf.write_text(json.dumps(doc, indent=1, sort_keys=True))
  r = oe.gs('cp', '-q', '--if-generation-match=0', str(sf), f'{out}/scores.json', check=False)
  if r.returncode == 0:   # created: this document is the result (no reread that a transient error could fail)
    return doc
  stored = stored_scores(out, a, doc['base'], dict(key=doc['eval_key'], ckpt=doc['checkpoint']))
  if stored is None:
    raise RuntimeError(f'cannot write {out}/scores.json: {(r.stderr or "")[-200:]}')
  log('SCORE scores.json already written by another attempt; reporting that one')
  return stored


# ---------------------------------------------------------------------------------------------------------------------
# TPU side

class Hosts:
  """Cross-host agreement: barrier (coordination service, no device collective) then allgather of a small int vector.
  One host: both trivial."""

  def __init__(self, multi):
    self.multi = multi

  def barrier(self, name):
    if self.multi:
      from jax._src import distributed as jax_distributed  # pylint: disable=import-outside-toplevel
      jax_distributed.global_state.client.wait_at_barrier(f"{os.environ['RUN_NAME']}_score_{name}", BARRIER_MS)

  def allgather(self, vec):
    import numpy as np  # pylint: disable=import-outside-toplevel
    vec = np.asarray(vec, np.int32)
    if not self.multi:
      return vec[None]
    from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel
    every = np.asarray(multihost_utils.process_allgather(vec))
    if every.ndim != 2 or every.shape[1] != vec.shape[0]:
      raise RuntimeError(f'allgather shape {every.shape}')
    return every

  def agreed(self, name, fn, width):
    """fn() -> (value, [width ints]) on every host; every host reaches the barrier even when its fn raised, then all
    learn who failed and raise together. Returns (value, every host's ints)."""
    err, val, mine = None, None, [0] * width
    try:
      val, mine = fn()
    except Exception as e:  # pylint: disable=broad-except
      err = e
    self.barrier(name)
    every = self.allgather([0 if err is None else 1] + [int(x) for x in mine])
    if err is not None:
      raise err
    if every[:, 0].any():
      raise RuntimeError(f'{name}: hosts {[int(i) for i in every[:, 0].nonzero()[0]]} failed')
    return val, every[:, 1:]


def make_score_fn(chunk, chunked_logps=None):
  """jit(graphdef, state, tokens, positions, segs) -> (log-probs, entropies) [B, L-1] float32: hidden states of the
  whole sequence (skip_lm_head), then tunix's chunked LM head on positions 0..L-2 against tokens 1..L-1."""
  import jax  # pylint: disable=import-outside-toplevel
  from flax import nnx  # pylint: disable=import-outside-toplevel
  if chunked_logps is None:
    from tunix.rl.common import compute_chunked_logps as chunked_logps  # pylint: disable=import-outside-toplevel

  @jax.jit
  def fn(graphdef, state, tokens, positions, segs):
    model = nnx.merge(graphdef, state)
    hidden, _ = model(tokens, positions, None, None, decoder_segment_ids=segs, skip_lm_head=True)
    return chunked_logps(model, hidden[:, :-1, :], tokens[:, 1:], 1.0, chunk, True)
  return fn


def load_models(a, p, ckpt, base, max_len, devices):
  """(graphdef, ckpt state, base state or None when base == ckpt, mesh, config): MaxText olmicro-2.7b in train mode,
  FSDP over every chip, wrapped in the tunix adapter (skip_lm_head / compute_final_logits), no pad-id segment synthesis
  (segment ids are passed explicitly)."""
  import jax  # pylint: disable=import-outside-toplevel
  from flax import nnx  # pylint: disable=import-outside-toplevel
  import transformers_plugin  # pylint: disable=import-outside-toplevel
  transformers_plugin.register_config()
  import parity  # pylint: disable=import-outside-toplevel
  import step0_probe as sp  # pylint: disable=import-outside-toplevel
  from maxtext.common.common_types import MODEL_MODE_TRAIN  # pylint: disable=import-outside-toplevel
  from maxtext.utils import model_creation_utils  # pylint: disable=import-outside-toplevel
  from maxtext.integration.tunix import tunix_adapter  # pylint: disable=import-outside-toplevel
  if not hasattr(tunix_adapter.TunixMaxTextAdapter, 'compute_final_logits'):
    raise RuntimeError('MaxText tree without the chunked log-probability port (skip_lm_head / compute_final_logits)')
  hf_cfg = json.loads((sp.hf_dir(a.work) / 'config.json').read_text())

  def config(items):
    o = parity.olmicro_overrides(hf_cfg, 0, max_len, p['max_prompt_tokens'], pathlib.Path(a.work) / 'score-run', items)
    for k in parity.FP32:
      o.pop(k, None)
    o.update(model_name='olmicro-2.7b', dtype=DTYPE, weight_dtype=WEIGHT_DTYPE, attention=ATTENTION,
             ici_fsdp_parallelism=len(devices), per_device_batch_size=a.per_device_batch, enable_dropout='false',
             dropout_rate=0.0, pure_nnx_decoder='true')
    return parity.mt_config(a.maxtext, o)
  cfg = config(ckpt)
  model, mesh = model_creation_utils.from_pretrained(cfg, devices=devices, model_mode=MODEL_MODE_TRAIN,
                                                     wrap_with_tunix_adapter=True)
  graphdef, state_c = nnx.split(model)
  del model
  state_b = None
  if base != ckpt:
    bmodel = model_creation_utils.from_pretrained(config(base), mesh=mesh, devices=devices, model_mode=MODEL_MODE_TRAIN,
                                                  wrap_with_tunix_adapter=True)
    _, state_b = nnx.split(bmodel)
    del bmodel
    # both states run under the checkpoint's graphdef (its static config differs from the base's only in the load
    # path), so one compiled program per length serves both: their trees, shapes, dtypes and shardings must match
    sig = lambda s: (jax.tree.structure(s), [(x.shape, x.dtype, getattr(x, 'sharding', None)) for x in jax.tree.leaves(s)])
    if sig(state_b) != sig(state_c):
      raise RuntimeError('the base and checkpoint states differ in structure, shape, dtype or sharding')
  log(f'SCORE models loaded: ckpt {ckpt}, base {"(same)" if state_b is None else base}, {len(devices)} devices, '
      f'max_len {max_len}, weights {WEIGHT_DTYPE}, attention {ATTENTION}')
  return graphdef, state_c, state_b, mesh, cfg


def cmd_score(a):
  os.environ.setdefault('RUN_NAME', f'olmicro-score-{a.label}')
  import jax  # pylint: disable=import-outside-toplevel
  multi = a.hosts > 1
  if multi:
    jax.distributed.initialize(initialization_timeout=600)
  import numpy as np  # pylint: disable=import-outside-toplevel
  from jax.sharding import NamedSharding, PartitionSpec  # pylint: disable=import-outside-toplevel
  from jax.experimental import multihost_utils  # pylint: disable=import-outside-toplevel
  from flax.linen import partitioning as nn_partitioning  # pylint: disable=import-outside-toplevel
  pi = jax.process_index()
  devices = jax.devices()
  topo = (jax.process_count(), len(devices), jax.local_device_count())
  (pathlib.Path(a.work) / 'logs' / 'score-proc.json').write_text(json.dumps(dict(process_index=pi, topology=topo)))
  log(f'SCORE process {pi} of {topo[0]}, {topo[1]} devices, {topo[2]} local')
  if topo[0] != a.hosts or topo[1] != topo[0] * topo[2]:
    raise RuntimeError(f'topology {topo}, expected {a.hosts} hosts')
  hosts = Hosts(multi)
  bucket = parse_prefix(a.prefix, a.label)
  out = sibling(a.prefix)
  base = a.base or base_items(bucket)
  if not base.startswith(f'gs://{bucket}/'):
    raise RuntimeError(f'base {base} is not in gs://{bucket}')
  p = oe.proto(a.data)
  max_len = model_len(p['max_prompt_tokens'], a.max_score_tokens, a.bucket)

  # 1. process 0: an existing scores.json ends the job on every host
  def look():
    s = stored_scores(out, a, base, gs_json(f'{a.prefix}/key.json')) if pi == 0 else None
    return s, [s is not None]
  stored, every = hosts.agreed('stored', look, 1)
  if every[0, 0]:
    if pi == 0:
      log(f'SCORE {out}/scores.json exists (created {stored.get("created")}); not recomputed')
      log(scores_line(a.label, stored['summary']))
    return

  # 2. every host: the eval's key and result, its shards, the scored sequences; process 0 also re-hashes the checkpoint
  wd = pathlib.Path(a.work) / 'score' / f"{a.label}-{hashlib.sha256(a.prefix.encode()).hexdigest()[:16]}"

  def prepare():
    k, helpers = check_eval(a, bucket)
    if not all(helpers.values()):
      log(f"SCORE WARNING prompt-building code differs from the eval's (key.json): {helpers}; prompt lengths still "
          'checked per row')
    if pi == 0 and oe.ckpt_metadata_sha(k['ckpt']) != k.get('ckpt_metadata'):
      raise RuntimeError(f"checkpoint {k['ckpt']} changed since the eval (_CHECKPOINT_METADATA differs)")
    reqs, _ = oe.requests(types.SimpleNamespace(data=a.data, work=a.work))
    rows = load_rows(a.prefix, wd, p, reqs)
    its = build_items(rows, reqs, a.max_score_tokens, max_len)
    return (k, helpers, its), digest_ints(its)
  (key, helpers, items), every = hosts.agreed('prepare', prepare, 4)
  if (every != every[0]).any():
    raise RuntimeError('hosts built different scoring inputs')
  log(f'SCORE {len(items)} samples, {sum(it["n"] for it in items)} tokens to score, '
      f'{sum(it["cut"] for it in items)} cut at {a.max_score_tokens}')

  graphdef, state_c, state_b, mesh, cfg = load_models(a, p, key['ckpt'], base, max_len, devices)
  axes = tuple(n for n in mesh.axis_names if mesh.shape[n] > 1)
  shards = math.prod(mesh.shape[n] for n in axes)
  batch = a.per_device_batch * len(devices)
  if shards != len(devices) or batch % shards:
    raise RuntimeError(f'mesh {dict(mesh.shape)}: batch axes {axes} cover {shards} of {len(devices)} devices')
  sharding = NamedSharding(mesh, PartitionSpec(axes if len(axes) > 1 else axes[0], None))
  fn = make_score_fn(a.chunk)

  def put(x):
    return jax.make_array_from_callback(x.shape, sharding, lambda idx: x[idx])

  def fetch(x):
    return np.asarray(x) if x.is_fully_addressable else np.asarray(multihost_utils.process_allgather(x, tiled=True))

  plan = plan_batches([len(it['seq']) for it in items], batch, a.bucket, max_len)
  rows, t0 = [], time.time()
  for bi, (idx, L) in enumerate(plan):
    tok, seg, valid = pack([items[i]['seq'] for i in idx], L, batch)
    pos = np.broadcast_to(np.arange(L, dtype=np.int32), (batch, L)).copy()
    args = [put(x) for x in (tok, pos, seg)]
    with mesh, nn_partitioning.axis_rules(cfg.logical_axis_rules):
      lc, ec = fn(graphdef, state_c, *args)
      lb, eb = (lc, ec) if state_b is None else fn(graphdef, state_b, *args)
    lc, ec, lb, eb = (fetch(x) for x in (lc, ec, lb, eb))
    if lc.shape != (batch, L - 1) or not valid[:len(idx)].all():
      raise RuntimeError(f'batch {bi}: output shape {lc.shape}, expected {(batch, L - 1)}')
    for r, i in enumerate(idx):
      it = items[i]
      rows.append(dict(id=it['id'], benchmark=it['benchmark'], problem_id=it['problem_id'], sample=it['sample'],
                       finished=it['finished'], new_tokens=it['new_tokens'], cut=it['cut'],
                       **row_stats(lc[r], lb[r], ec[r], eb[r], it['P'], it['n'], OPEN_TOKENS)))
    log(f'SCORE batch {bi + 1}/{len(plan)} L={L} samples={len(idx)} {time.time() - t0:.0f}s')
  rows.sort(key=lambda r: r['id'])
  want = {b: spec['problems'] * spec['n'] for b, spec in p['benchmarks'].items()}
  summary = aggregate(rows, want)

  # 3. process 0 writes; the other hosts wait at the barrier (no device collective during bucket I/O)
  def write():
    if pi != 0:
      return None, [0]
    try:   # the base's identity, when its step directory or item holds a _CHECKPOINT_METADATA
      base_meta = None if state_b is None else oe.ckpt_metadata_sha(base)
    except RuntimeError:
      base_meta = None
    doc = dict(base_metadata=base_meta, helpers_match=helpers,schema=SCHEMA, label=a.label, prefix=a.prefix, out=out, eval_key=key['key'], checkpoint=key['ckpt'],
               checkpoint_metadata=key.get('ckpt_metadata'), base=base, base_is_checkpoint=state_b is None,
               protocol=p['schema'], protocol_sha256=oe.sha_file(pathlib.Path(a.data) / 'protocol.json'),
               sampling=p['sampling'], max_score_tokens=a.max_score_tokens, open_tokens=OPEN_TOKENS,
               model_len=max_len, bucket=a.bucket, logps_chunk=a.chunk, weight_dtype=WEIGHT_DTYPE, dtype=DTYPE,
               attention=ATTENTION, hosts=a.hosts, devices=len(devices), batch=batch,
               score_eval_sha256=oe.sha_file(pathlib.Path(__file__)), versions=oe.versions(),
               created=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), wall_s=round(time.time() - t0),
               caveats='samples drawn at T 1.0 / top_p 0.95; probabilities are full-softmax T=1; first '
                       f'{a.max_score_tokens} completion tokens per sample scored; see score_eval.py docstring',
               definitions='score_eval.py docstring', summary=summary)
    return write_results(a, out, rows, doc, wd), [0]
  final, _ = hosts.agreed('write', write, 1)
  if pi == 0:
    log(scores_line(a.label, final['summary']))


def clear_stale_libtpu_lock():
  """mh_eval.py's check: remove /tmp/libtpu_lockfile when no process holds a TPU chip (a killed earlier run leaves it)."""
  lf = pathlib.Path('/tmp/libtpu_lockfile')
  if not lf.exists():
    return
  chips = [f'/dev/vfio/{n}' for n in os.listdir('/dev/vfio') if n.isdigit()]
  if subprocess.run(['sudo', '-n', 'fuser', *chips], capture_output=True, check=False).returncode != 0:
    subprocess.run(['sudo', '-n', 'rm', '-f', str(lf)], capture_output=True, check=False)


def cmd_all(a):
  """fetch (CPU: the tokenizer and config from Hugging Face, read-only), then score (TPU); prints the SCORES line."""
  t_all = time.time()
  work = pathlib.Path(a.work)
  (work / 'logs').mkdir(parents=True, exist_ok=True)
  proc_file = work / 'logs' / 'score-proc.json'
  proc_file.unlink(missing_ok=True)
  me = [sys.executable, str(pathlib.Path(__file__).resolve())]
  common = [str(work), '--maxtext', a.maxtext, '--data', str(a.data)]
  mine = ['--label', a.label, '--prefix', a.prefix, '--hosts', str(a.hosts), '--max-score-tokens',
          str(a.max_score_tokens), '--bucket', str(a.bucket), '--chunk', str(a.chunk), '--per-device-batch',
          str(a.per_device_batch)] + (['--base', a.base] if a.base else [])
  cpu = dict(os.environ, JAX_PLATFORMS='cpu', TPU_VISIBLE_DEVICES='')
  keep = (9,) if oe.lock_fd_open() else ()   # remote_score.sh holds logs/score.lock on fd 9: every child keeps it
  left = lambda: a.deadline_s - (time.time() - t_all)

  def step(cmd, name, env):
    if left() <= 0:
      raise SystemExit(f'deadline before {name}')
    lf = work / 'logs' / f'score-{name}.log'
    with open(lf, 'w') as f:
      pr = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, pass_fds=keep)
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
  # olmicro_eval fetch reads only WORK; its other arguments are required by its parser
  step([sys.executable, str(pathlib.Path(a.data) / 'olmicro_eval.py'), 'fetch'] + common
       + ['--ckpt', 'none', '--label', a.label, '--out', a.prefix], 'fetch', cpu)
  lf = step(me + ['score'] + common + mine, 'score', dict(os.environ))
  pi = json.loads(proc_file.read_text())['process_index']
  if pi != 0:
    log(f'SCORE_WORKER_DONE process={pi} label={a.label}')
    return
  log([l for l in lf.read_text().splitlines() if l.startswith(f'SCORES label={a.label} ')][-1])


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('cmd', choices=['all', 'score'])
  ap.add_argument('work')
  ap.add_argument('--maxtext', required=True)
  ap.add_argument('--data', required=True, type=pathlib.Path)
  ap.add_argument('--label', required=True)
  ap.add_argument('--prefix', required=True)
  ap.add_argument('--hosts', type=int, default=1)
  ap.add_argument('--max-score-tokens', type=int, default=MAX_SCORE_TOKENS)
  ap.add_argument('--base', default='', help='base parameter item (default: the converted base in the eval bucket)')
  ap.add_argument('--bucket', type=int, default=BUCKET)
  ap.add_argument('--chunk', type=int, default=LOGPS_CHUNK)
  ap.add_argument('--per-device-batch', type=int, default=PER_DEVICE_BATCH)
  ap.add_argument('--deadline-s', type=int, default=DEADLINE_S)
  a = ap.parse_args()
  if not re.fullmatch(r'[A-Za-z0-9._-]+', a.label):
    ap.error(f'bad label {a.label}')
  a.prefix = a.prefix.rstrip('/')
  if not (0 < a.max_score_tokens <= 1 << 20 and a.hosts >= 1 and a.bucket > 0 and a.chunk > 0 and a.per_device_batch > 0
          and a.bucket % 512 == 0):
    ap.error('bad --max-score-tokens, --hosts, --bucket (a multiple of 512), --chunk or --per-device-batch')
  os.environ.setdefault('OLMICRO_MAXTEXT', a.maxtext)
  try:
    {'all': cmd_all, 'score': cmd_score}[a.cmd](a)
  except BaseException as e:  # pylint: disable=broad-except
    if a.cmd == 'all':
      log(f'SCORES_FAIL label={a.label} {type(e).__name__}: {str(e)[-600:]}')
    raise


if __name__ == '__main__':
  main()
