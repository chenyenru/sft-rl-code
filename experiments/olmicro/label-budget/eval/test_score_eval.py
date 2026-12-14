"""score_eval.py without a TPU: prefix rules, sequence assembly and truncation, batching and padding, the per-token span
of each sample, aggregation (token-weighted and per-sample means, bits, perplexity, KL), the eval checks and shard reads
against an in-memory fake of olmicro_eval.gs, the create-once writes, and (when jax and flax are installed) the jitted
scoring function on a toy causal model with tunix's own compute_chunked_logps, against a brute-force reference.
  cd experiments/olmicro && uv run --no-project --with pytest --with numpy --with jax --with flax --with absl-py \
    --with humanize --with fsspec --with huggingface_hub python -I -m pytest -q label-budget/eval/test_score_eval.py
"""
import fnmatch
import gzip
import hashlib
import json
import math
import pathlib
import subprocess
import sys
import types

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'tpu-parity' / 'tools'))   # parity.py, step0_probe.py (staged beside it on hosts)
sys.path.insert(0, str(HERE))
import olmicro_eval as oe  # noqa: E402  pylint: disable=wrong-import-position
import score_eval as se  # noqa: E402  pylint: disable=wrong-import-position

TUNIX = pathlib.Path('/home/chenyenru/repo/tunix-olmicro/tunix')
EOS = oe.EOS_ID
B = 'rebecca_east5'
PREFIX = f'gs://{B}/olmicro-label-budget/eval/0123456789ab-v6e32/lab1'


class FakeBucket:
  def __init__(self):
    self.objs = {}

  def gs(self, *cmd, check=True):
    args = [c for c in cmd if not c.startswith('-')]
    once = '--if-generation-match=0' in cmd
    rc, out, err = 0, '', ''
    if args[0] == 'cp':
      src, dst = args[1], args[2]
      if dst.startswith('gs://'):
        if once and dst in self.objs:
          rc, err = 1, 'PreconditionFailed'
        else:
          self.objs[dst] = pathlib.Path(src).read_bytes()
      elif src in self.objs:
        pathlib.Path(dst).write_bytes(self.objs[src])
      else:
        rc, err = 1, 'not found'
    elif args[0] == 'ls':
      hits = sorted(k for k in self.objs if fnmatch.fnmatch(k, args[1]))
      rc, out, err = (0, '\n'.join(hits) + '\n', '') if hits else (1, '', 'One or more URLs matched no objects.')
    elif args[0] == 'cat':
      if args[1] in self.objs:
        out = self.objs[args[1]].decode()
      else:
        rc, err = 1, 'not found'
    r = subprocess.CompletedProcess(cmd, rc, out, err)
    if check and rc:
      raise subprocess.CalledProcessError(rc, cmd, out, err)
    return r


@pytest.fixture
def bucket(monkeypatch):
  fb = FakeBucket()
  monkeypatch.setattr(oe, 'gs', fb.gs)
  return fb


# --- pure parts --------------------------------------------------------------------------------------------------------

def test_prefix_rules():
  assert se.parse_prefix(PREFIX, 'lab1') == B
  assert se.parse_prefix(PREFIX.replace('-v6e32', ''), 'lab1') == B
  for bad, lab in ((PREFIX, 'lab2'), (PREFIX + '/x', 'lab1'), (PREFIX.replace('/eval/', '/eval-metrics/'), 'lab1'),
                   (PREFIX.replace('0123456789ab', 'xyz'), 'lab1'), ('gs:///olmicro-label-budget/eval/0123456789ab/lab1', 'lab1')):
    with pytest.raises(ValueError):
      se.parse_prefix(bad, lab)
  assert se.sibling(PREFIX) == f'gs://{B}/olmicro-label-budget/eval-metrics/0123456789ab-v6e32/lab1'
  assert se.sibling(PREFIX + '/') == se.sibling(PREFIX)
  with pytest.raises(ValueError):
    se.sibling(f'gs://{B}/elsewhere/lab1')
  assert se.base_items(B) == f'gs://{B}/afterpretraining/olmicro-2.7b/base-maxtext-7a7826f1-unscanned/0/items'


def test_model_len_rounds_up_to_bucket():
  assert se.model_len(2048, 16384) == 18432
  assert se.model_len(3584, 16384) == 20480   # science prompts
  assert se.model_len(1, 1, bucket=512) == 512


def test_assemble_truncates_completion_only():
  seq, P, n = se.assemble([1, 2, 3], [4, 5, 6, 7], 16)
  assert (seq, P, n) == ([1, 2, 3, 4, 5, 6, 7], 3, 4)
  seq, P, n = se.assemble([1, 2, 3], list(range(10, 30)), 5)
  assert (seq, P, n) == ([1, 2, 3, 10, 11, 12, 13, 14], 3, 5)
  for prompt, comp in (([], [1]), ([1], [])):
    with pytest.raises(ValueError):
      se.assemble(prompt, comp, 4)


def test_plan_batches_sorts_and_buckets():
  lengths = [5, 600, 513, 1000, 7, 512]
  plan = se.plan_batches(lengths, 2, 512, 1024)
  assert plan == [([3, 1], 1024), ([2, 5], 1024), ([4, 0], 512)]
  assert sorted(i for idx, _ in plan for i in idx) == list(range(len(lengths)))
  assert se.plan_batches([3, 3, 3], 2, 512, 512) == [([0, 1], 512), ([2], 512)]   # ties by index; a short last batch
  with pytest.raises(ValueError):
    se.plan_batches([5, 1025], 2, 512, 1024)
  with pytest.raises(ValueError):
    se.plan_batches([1], 2, 512, 1024)   # nothing to predict
  with pytest.raises(ValueError):
    se.plan_batches([5], 0, 512, 1024)


def test_pack_right_pads_and_repeats_last_row():
  tok, seg, valid = se.pack([[1, 2, 3], [4, 5]], 6, 4)
  assert tok.tolist() == [[1, 2, 3, 0, 0, 0], [4, 5, 0, 0, 0, 0], [4, 5, 0, 0, 0, 0], [4, 5, 0, 0, 0, 0]]
  assert seg.tolist() == [[1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]]
  assert valid.tolist() == [True, True, False, False]
  assert tok.dtype == np.int32 and seg.dtype == np.int32
  with pytest.raises(ValueError):
    se.pack([[1] * 7], 6, 1)
  with pytest.raises(ValueError):
    se.pack([[1]] * 3, 6, 2)


def test_row_stats_takes_the_completion_span():
  # shifted arrays of a 10-token row: index t predicts token t+1; prompt of 4 tokens, 5 scored completion tokens at
  # sequence indices 4..8, predicted at indices 3..7
  idx = np.arange(9, dtype=np.float32)
  lc, lb = -idx, -2 * idx
  ec, eb = idx / 10, idx / 100
  s = se.row_stats(lc, lb, ec, eb, P=4, n=5, open_tokens=2)
  span = np.arange(3, 8)
  assert s['n_scored'] == 5 and s['open_n'] == 2
  assert s['logp_sum'] == pytest.approx(-span.sum())
  assert s['kl_sum'] == pytest.approx(span.sum())             # (-t) - (-2t)
  assert s['ent_sum'] == pytest.approx(span.sum() / 10)
  assert s['ent_open_sum'] == pytest.approx((3 + 4) / 10)
  assert s['base_ent_sum'] == pytest.approx(span.sum() / 100)
  assert se.row_stats(lc, lb, ec, eb, P=4, n=1, open_tokens=32)['open_n'] == 1   # shorter than the opening window
  with pytest.raises(ValueError):
    se.row_stats(lc, lb, ec, eb, P=4, n=7)   # past the row (n=6 ends exactly at the last index)
  bad = ec.copy()
  bad[5] = np.nan
  with pytest.raises(FloatingPointError):
    se.row_stats(lc, lb, bad, eb, P=4, n=5)
  se.row_stats(lc, lb, bad, eb, P=1, n=4)   # a NaN outside the span is ignored (padding)


def row(b, n, ent, logp, kl, open_ent, cut=False, base_ent=0.0):
  k = min(32, n)
  return dict(benchmark=b, n_scored=n, ent_sum=ent * n, open_n=k, ent_open_sum=open_ent * k, logp_sum=logp * n,
              kl_sum=kl * n, base_ent_sum=base_ent * n, cut=cut)


def test_aggregate_weights_and_units():
  rows = [row('a', 100, 1.0, -0.5, 0.2, 2.0), row('a', 300, 2.0, -1.0, 0.4, 4.0, cut=True), row('b', 10, 0.5, -0.1, 0.0, 1.0)]
  m = se.aggregate(rows, {'a': 2, 'b': 1})
  a = m['a']
  assert a['samples'] == 2 and a['tokens_scored'] == 400 and a['samples_cut'] == 1 and a['mean_tokens_scored'] == 200
  assert a['entropy_nats_tok'] == pytest.approx((100 * 1 + 300 * 2) / 400)          # token-weighted: 1.75
  assert a['entropy_nats_sample_mean'] == pytest.approx(1.5)                         # per sample first
  assert a['opening_entropy_bits'] == pytest.approx(3.0 / math.log(2))               # nats -> bits
  assert a['self_nll_nats_tok'] == pytest.approx((100 * 0.5 + 300 * 1.0) / 400)
  assert a['self_ppl'] == pytest.approx(math.exp(0.875))
  assert a['kl_base_nats_tok'] == pytest.approx((100 * 0.2 + 300 * 0.4) / 400)
  assert a['kl_base_nats_sample_mean'] == pytest.approx(0.3)
  assert m['b']['self_ppl'] == pytest.approx(math.exp(0.1)) and m['b']['kl_base_nats_tok'] == 0
  with pytest.raises(ValueError):
    se.aggregate(rows, {'a': 3, 'b': 1})        # a missing sample
  with pytest.raises(ValueError):
    se.aggregate(rows, {'a': 2})                # rows of a benchmark outside the protocol
  line = se.scores_line('lab1', m)
  assert line.startswith('SCORES label=lab1 {')
  short = json.loads(line.split(' ', 2)[2])
  assert short['a'] == dict(ent=1.75, open_bits=round(3 / math.log(2), 3), ppl=round(math.exp(0.875), 4), kl=0.35, cut=1)


def test_samples_blob_is_deterministic_and_content_named():
  rows = [dict(id='x#0', n_scored=3), dict(id='x#1', n_scored=4)]
  b1, n1 = se.samples_blob(rows)
  b2, n2 = se.samples_blob(rows)
  assert b1 == b2 and n1 == n2 == f'samples-{hashlib.sha256(b1).hexdigest()[:16]}.jsonl.gz'
  assert [json.loads(l) for l in gzip.decompress(b1).decode().splitlines()] == rows


def test_digest_changes_with_inputs():
  its = [dict(id='a#0', seq=[1, 2, 3], P=1, n=2)]
  d = se.digest_ints(its)
  assert d.shape == (4,) and d.dtype == np.int32
  assert (d == se.digest_ints([dict(id='a#0', seq=[1, 2, 3], P=1, n=2)])).all()
  assert (d != se.digest_ints([dict(id='a#0', seq=[1, 2, 4], P=1, n=2)])).any()
  assert (d != se.digest_ints([dict(id='a#0', seq=[1, 2, 3], P=2, n=1)])).any()   # same tokens, another span


def test_hosts_agreed_single_host():
  h = se.Hosts(False)
  val, every = h.agreed('x', lambda: ('v', [7]), 1)
  assert val == 'v' and every.tolist() == [[7]]

  def boom():
    raise KeyError('mine')
  with pytest.raises(KeyError):
    h.agreed('y', boom, 1)


def test_hosts_agreed_raises_everywhere_when_another_host_failed(monkeypatch):
  h = se.Hosts(True)
  monkeypatch.setattr(h, 'barrier', lambda name: None)
  monkeypatch.setattr(h, 'allgather', lambda v: np.array([v, [1, 0]], np.int32))   # host 1 failed
  with pytest.raises(RuntimeError, match=r'hosts \[1\] failed'):
    h.agreed('z', lambda: (None, [0]), 1)


# --- bucket parts ------------------------------------------------------------------------------------------------------

def stage(tmp_path):
  """A data dir with the five prompt files; returns (dir, their sha256s)."""
  d = tmp_path / 'data'
  d.mkdir()
  for n in se.PROMPT_FILES:
    (d / n).write_text(f'content of {n}\n')
  return d, {n: oe.sha_file(d / n) for n in se.PROMPT_FILES}


def put_eval(fb, files, ckpt=f'gs://{B}/sft/run/checkpoints/9/model_params', **over):
  key = dict(key='k' * 16, files=dict(files, **{'olmicro_eval.py': 'x'}), ckpt=ckpt, ckpt_metadata='m' * 64,
             label='lab1', out=PREFIX, revision=oe.REVISION)
  key.update(over)
  fb.objs[f'{PREFIX}/key.json'] = json.dumps(key).encode()
  fb.objs[f'{PREFIX}/result.json'] = json.dumps(dict(label='lab1', checkpoint=ckpt, key='k' * 16)).encode()
  return key


def test_check_eval(tmp_path, bucket):
  d, files = stage(tmp_path)
  a = types.SimpleNamespace(prefix=PREFIX, label='lab1', data=d)
  put_eval(bucket, files)
  k, helpers = se.check_eval(a, B)
  assert k['ckpt'].startswith(f'gs://{B}/')
  assert helpers == dict(zip(se.HELPER_FILES, (False, False, False)))   # recorded, not required
  (d / 'olmicro_eval.py').write_text('helper\n')
  put_eval(bucket, dict(files, **{'olmicro_eval.py': oe.sha_file(d / 'olmicro_eval.py')}))
  assert se.check_eval(a, B)[1]['olmicro_eval.py'] is False   # put_eval writes 'x' for it unless overridden
  key = json.loads(bucket.objs[f'{PREFIX}/key.json'])
  key['files']['olmicro_eval.py'] = oe.sha_file(d / 'olmicro_eval.py')
  bucket.objs[f'{PREFIX}/key.json'] = json.dumps(key).encode()
  assert se.check_eval(a, B)[1]['olmicro_eval.py'] is True
  put_eval(bucket, files)
  (d / 'protocol.json').write_text('another protocol\n')
  with pytest.raises(RuntimeError, match='protocol.json'):
    se.check_eval(a, B)
  (d / 'protocol.json').write_text('content of protocol.json\n')
  put_eval(bucket, files, out=PREFIX + 'x')
  with pytest.raises(RuntimeError, match='key.json is for'):
    se.check_eval(a, B)
  put_eval(bucket, files, ckpt='gs://rebecca_central1/x/model_params')
  with pytest.raises(RuntimeError, match='not in'):
    se.check_eval(a, B)
  put_eval(bucket, files)
  del bucket.objs[f'{PREFIX}/result.json']   # not graded yet
  with pytest.raises(RuntimeError, match='result.json'):
    se.check_eval(a, B)


MAX_NEW = 8


def reqs6():
  return [(f'p{i // 2}#{i % 2}', 'math500' if i < 4 else 'aime26', f'p{i // 2}', i % 2, [11, 12, 13 + i])
          for i in range(6)]


def line(q, toks, finish):
  return json.dumps(dict(id=q[0], benchmark=q[1], problem_id=q[2], sample=q[3], prompt_tokens=len(q[4]), tokens=toks,
                         finish=finish))


def put_shards(fb, reqs, p, comp):
  for s in range(p['shards']):
    mine = oe.shard_requests(reqs, p, s)
    blob = ('\n'.join(line(q, *comp[q[0]]) for q in mine) + '\n').encode()
    sha = hashlib.sha256(blob).hexdigest()
    fb.objs[f'{PREFIX}/{oe.data_object(s, sha)}'] = blob
    fb.objs[f'{PREFIX}/{oe.shard_name(s)}.meta.json'] = json.dumps(dict(shard=s, sha256=sha, n=len(mine))).encode()


def comps(reqs):
  out = {}
  for i, q in enumerate(reqs):
    out[q[0]] = ([7] * MAX_NEW, 'length') if i == 3 else ([20 + i] * (i + 1) + [EOS], 'stop')
  return out


def test_load_rows_and_build_items(tmp_path, bucket):
  reqs, p = reqs6(), dict(shards=2, sampling=dict(max_new_tokens=MAX_NEW))
  put_shards(bucket, reqs, p, comps(reqs))
  rows = se.load_rows(PREFIX, tmp_path / 'wd', p, reqs)
  items = se.build_items(rows, reqs, max_score=4, max_len=512)
  assert [it['id'] for it in items] == [q[0] for q in reqs]   # request order
  it0, it3, it5 = items[0], items[3], items[5]
  assert it0['seq'] == [11, 12, 13, 20, EOS] and (it0['P'], it0['n'], it0['cut'], it0['finished']) == (3, 2, False, True)
  assert it3['seq'] == [11, 12, 16, 7, 7, 7, 7] and (it3['n'], it3['cut'], it3['finished'], it3['new_tokens']) == \
      (4, True, False, MAX_NEW)
  assert it5['n'] == 4 and it5['cut'] and it5['finished'] and it5['benchmark'] == 'aime26'   # 6 + EOS cut to 4
  with pytest.raises(ValueError):
    se.build_items(rows, reqs, max_score=4, max_len=6)   # prompt + scored completion past the model length
  # a second read uses the local copies; a corrupted data object is refused
  assert se.load_rows(PREFIX, tmp_path / 'wd', p, reqs) == rows
  sha0 = json.loads(bucket.objs[f'{PREFIX}/{oe.shard_name(0)}.meta.json'])['sha256']
  bucket.objs[f'{PREFIX}/{oe.data_object(0, sha0)}'] += b' '
  with pytest.raises(RuntimeError, match='sha256'):
    se.load_rows(PREFIX, tmp_path / 'wd2', p, reqs)


def test_load_rows_refuses_rows_of_other_requests(tmp_path, bucket):
  reqs, p = reqs6(), dict(shards=2, sampling=dict(max_new_tokens=MAX_NEW))
  put_shards(bucket, reqs, p, comps(reqs))
  other = [(q[0], q[1], q[2], q[3], q[4] + [1]) for q in reqs]   # prompts one token longer than the rows say
  with pytest.raises(RuntimeError):
    se.load_rows(PREFIX, tmp_path / 'wd', p, other)


BASE = se.base_items(B)
CK = f'gs://{B}/sft/run/checkpoints/9/model_params'
KEY = dict(key='k' * 16, ckpt=CK)


def doc(**over):
  return dict(dict(label='lab1', prefix=PREFIX, max_score_tokens=16384, summary={'a': {}}, created='t', base=BASE,
                   eval_key='k' * 16, checkpoint=CK), **over)


def test_stored_scores(bucket):
  a = types.SimpleNamespace(prefix=PREFIX, label='lab1', max_score_tokens=16384)
  out = se.sibling(PREFIX)
  assert se.stored_scores(out, a, BASE, KEY) is None
  bucket.objs[f'{out}/scores.json'] = json.dumps(doc()).encode()
  assert se.stored_scores(out, a, BASE, KEY)['created'] == 't'
  with pytest.raises(RuntimeError, match='measured KL against'):   # another --base
    se.stored_scores(out, a, BASE + 'x', KEY)
  with pytest.raises(RuntimeError, match='eval key'):   # the eval was redone under another key
    se.stored_scores(out, a, BASE, dict(KEY, key='j' * 16))
  a.max_score_tokens = 8192
  with pytest.raises(RuntimeError, match='scored 16384'):
    se.stored_scores(out, a, BASE, KEY)
  bucket.objs[f'{out}/scores.json'] = json.dumps(doc(prefix=PREFIX + 'x')).encode()
  with pytest.raises(RuntimeError, match='not for'):
    se.stored_scores(out, a, BASE, KEY)


def test_write_results_create_once(tmp_path, bucket):
  a = types.SimpleNamespace(prefix=PREFIX, label='lab1', max_score_tokens=16384)
  out = se.sibling(PREFIX)
  rows = [dict(id='x#0', n_scored=3)]
  def unreadable(*args):   # a committed upload is the result: no reread that a transient error could fail
    raise RuntimeError('listing failed')
  orig, se.stored_scores = se.stored_scores, unreadable
  try:
    got = se.write_results(a, out, rows, doc(created='first'), tmp_path)
  finally:
    se.stored_scores = orig
  blob, name = se.samples_blob(rows)
  assert got['created'] == 'first' and got['samples_object'] == name and bucket.objs[f'{out}/{name}'] == blob
  assert not any(k.startswith(PREFIX + '/') for k in bucket.objs)   # nothing written into the eval prefix
  # a second attempt: the samples object exists with the same bytes, scores.json is refused, the stored one wins
  got = se.write_results(a, out, rows, doc(created='second'), tmp_path)
  assert got['created'] == 'first'
  with pytest.raises(RuntimeError, match='measured KL against'):   # the stored winner used another base
    se.write_results(a, out, rows, doc(created='third', base=BASE + 'x'), tmp_path)


# --- the jitted scoring function on a toy causal model (jax + flax; tunix loaded from the fork checkout) --------------

def load_tunix_chunked():
  if not TUNIX.is_dir():
    pytest.skip('no tunix checkout')
  if 'tunix' not in sys.modules:   # the package's __init__ imports every trainer; only rl.common is needed
    m = types.ModuleType('tunix')
    m.__path__ = [str(TUNIX)]
    sys.modules['tunix'] = m
  try:
    from tunix.rl.common import compute_chunked_logps  # pylint: disable=import-outside-toplevel
  except ImportError as e:
    pytest.skip(f'tunix.rl.common not importable: {e}')
  return compute_chunked_logps


def test_score_fn_matches_brute_force():
  jax = pytest.importorskip('jax')
  jnp = pytest.importorskip('jax.numpy')
  nnx = pytest.importorskip('flax.nnx')
  chunked = load_tunix_chunked()
  V, E = 23, 8

  class Toy(nnx.Module):
    """Causal: the hidden state at t is the running mean of the embeddings up to t (right padding cannot leak back)."""
    def __init__(self, seed):
      k1, k2 = jax.random.split(jax.random.key(seed))
      self.emb = nnx.Param(jax.random.normal(k1, (V, E)))
      self.out = nnx.Param(jax.random.normal(k2, (E, V)) * 2)

    def __call__(self, tokens, positions, cache, attention_mask, decoder_segment_ids=None, skip_lm_head=False):
      h = jnp.cumsum(self.emb[...][tokens], axis=1) / (positions[..., None] + 1.0)
      return (h if skip_lm_head else self.compute_final_logits(h)), None

    def compute_final_logits(self, h):
      return jnp.tanh(h) @ self.out[...]

  ckpt, base = Toy(0), Toy(1)
  gd, sc = nnx.split(ckpt)
  _, sb = nnx.split(base)
  rng = np.random.default_rng(0)
  samples = [(list(rng.integers(1, V, 4)), list(rng.integers(1, V, 9))),
             (list(rng.integers(1, V, 2)), list(rng.integers(1, V, 40))),   # cut at max_score
             (list(rng.integers(1, V, 6)), list(rng.integers(1, V, 3)))]
  max_score, L, batch = 12, 32, 4
  items = [se.assemble(p, c, max_score) for p, c in samples]
  tok, seg, _ = se.pack([s for s, _, _ in items], L, batch)
  pos = np.broadcast_to(np.arange(L, dtype=np.int32), (batch, L)).copy()
  fn = se.make_score_fn(chunk=5, chunked_logps=chunked)   # a chunk that does not divide L - 1
  lc, ec = (np.asarray(x) for x in fn(gd, sc, tok, pos, seg))
  lb, eb = (np.asarray(x) for x in fn(gd, sb, tok, pos, seg))
  assert lc.shape == ec.shape == (batch, L - 1)

  def brute(model, seq):
    """[(log p(seq[t+1]), entropy at t)] for t over the whole unpadded sequence, float64."""
    x = np.array(seq, np.int32)[None]
    logits = np.asarray(model(x, np.arange(len(seq), dtype=np.int32)[None], None, None)[0], np.float64)[0]
    lsm = logits - np.log(np.exp(logits - logits.max(-1, keepdims=True)).sum(-1, keepdims=True)) - logits.max(-1, keepdims=True)
    return [(lsm[t, seq[t + 1]], -(np.exp(lsm[t]) * lsm[t]).sum()) for t in range(len(seq) - 1)]

  for r, (seq, P, n) in enumerate(items):
    s = se.row_stats(lc[r], lb[r], ec[r], eb[r], P, n, open_tokens=3)
    rc, rb = brute(ckpt, seq), brute(base, seq)
    comp_c, comp_b = rc[P - 1:P - 1 + n], rb[P - 1:P - 1 + n]   # completion tokens only
    assert len(comp_c) == n == min(len(samples[r][1]), max_score)
    assert s['logp_sum'] == pytest.approx(sum(x[0] for x in comp_c), rel=1e-4, abs=1e-4)
    assert s['ent_sum'] == pytest.approx(sum(x[1] for x in comp_c), rel=1e-4, abs=1e-4)
    assert s['ent_open_sum'] == pytest.approx(sum(x[1] for x in comp_c[:3]), rel=1e-4, abs=1e-4)
    assert s['kl_sum'] == pytest.approx(sum(c[0] - b[0] for c, b in zip(comp_c, comp_b)), rel=1e-4, abs=1e-4)
    assert s['base_ent_sum'] == pytest.approx(sum(x[1] for x in comp_b), rel=1e-4, abs=1e-4)
    assert 0 < s['ent_sum'] / n < math.log(V)
