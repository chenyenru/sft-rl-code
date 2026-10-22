"""Build the OpenR1-Math-220k (default) full-data SFT set and its grid-first training order (controller, CPU).

  build_data.py --raw <dir with data/train-*.parquet> --eval-sets <dir> --tokenizers <dir> --out <dir> [--max-length 16384]

Model-agnostic: one data set and one order serve both Qwen3.5-4B-Base and Gemma 4 26B-A4B, so a trace is eligible
only if it fits --max-length under BOTH tokenizers (rendered with each model's SFT chat template, counted as MaxText's
SFT path counts them). Every random choice is a sha256 of (seed, purpose, uuid), so nothing depends on file order.

1. Verify the pinned parquet files (raw-files.json).
2. Pass 1 (metadata, token lengths): per problem, the eligible generations are those with correctness_math_verify
   true, is_reasoning_complete true, one leading <think> ... </think> block and a \\boxed answer after it, and that fit.
3. Dedupe problems on normalized text, then decontaminate against MATH-500, AIME 2024/2025/2026, the 445-question
   PostTraining9.8k held-out set and GSM8K test with Olmo 3's SFT rule (>= 50% of the eval item's word 8-grams found in
   the training problem, ignoring 8-grams mostly of 1-character tokens) plus exact normalized matches. AIME 2026
   postdates the data, so it checks the rule's looseness: more than 3 matches there fails the build.
4. One eligible trace per problem, uniform with seed 42.
5. Hold out 500 source-stratified problems for evaluation. Order the rest: the grid's 10,000-problem math pool first,
   source-stratified so that every prefix is within about one row of the source proportions (the grid's SFT arms are
   its first 2,496 / 4,992 / 9,984 rows, whole updates of 32; rows 9,984-9,999 are RL-only), then the remaining
   problems in a seeded shuffle, trimmed to a multiple of 32.
6. Pass 2 writes train.jsonl ({"question", "answer"} lines, MaxText train_data_columns) by positional writes at
   offsets computed in pass 1, so no intermediate copy is needed. Hashes of every grid prefix are recorded.
"""
import argparse
import collections
import hashlib
import json
import os
import pickle
import re
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
RAW = json.loads((HERE / 'raw-files.json').read_text())
SEED = 42
NGRAM = 8
OVERLAP = 0.5  # Olmo 3 SFT rule: contaminated when >= 50% of the eval item's 8-grams occur in the training problem
AUDIT = 0.2  # kept, but listed for review
PASS1_VERSION = 1  # bump when pass 1 (eligibility, token counting) changes; the cache is keyed on it
POOL = 10000  # the domain-mix grid's math pool (SFT + RL prompts)
GRID_SFT = (2496, 4992, 9984)  # grid SFT arm sizes: whole updates of 32 (user 2026-10-22); 16 pool prompts are RL-only
CHECKPOINT_ROWS = GRID_SFT + (19968, 39936)  # pinned learning-curve points (updates 78/156/312/624/1248) besides the final
HELDOUT = 500  # source-stratified OpenR1 held-out slice for evaluation, never trained on
BATCH = 32
UUID_RE = re.compile(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$')
COLUMNS = ['problem', 'answer', 'problem_type', 'question_type', 'source', 'uuid', 'is_reasoning_complete', 'generations',
           'correctness_math_verify', 'correctness_llama', 'finish_reasons']
# The experiments' SFT chat templates (plain turns, content verbatim): prompt with the generation prompt, completion =
# the rest of the rendered conversation, as MaxText's _get_completion_in_chat_template.
TEMPLATES = {
    'qwen3.5-4b-base-1001bb4d': dict(prompt='<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n', end='<|im_end|>\n'),
    'gemma4-26b-a4b-24548b62': dict(prompt='<bos><|turn>user\n{q}<turn|>\n<|turn>model\n', end='<turn|>\n'),
}


def sha256_file(path, limit=None):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    left = limit
    while True:
      chunk = f.read(1 << 22 if left is None else min(1 << 22, left))
      if not chunk:
        break
      h.update(chunk)
      if left is not None:
        left -= len(chunk)
        if not left:
          break
  return h.hexdigest()


def key(purpose, uuid):
  return hashlib.sha256(f'{SEED}:{purpose}:{uuid}'.encode()).hexdigest()


def normalize(text):
  return ' '.join(re.findall(r'[a-z0-9]+', unicodedata.normalize('NFKC', text).lower()))


def ngrams(words, n=NGRAM):
  return {' '.join(words[i:i + n]) for i in range(len(words) - n + 1)}


def eval_ngrams(words, n=NGRAM):
  # Olmo 3 (Sec. 4.2.1): ignore n-grams where most tokens have length 1, typically math symbols.
  return {' '.join(g) for g in (words[i:i + n] for i in range(len(words) - n + 1)) if sum(len(w) == 1 for w in g) * 2 <= n}


def trace_format_ok(g):
  if not g.startswith('<think>') or g.count('<think>') != 1 or g.count('</think>') != 1:
    return False
  tail = g.split('</think>', 1)[1]
  return bool(tail.strip()) and '\\boxed' in tail


def line_bytes(question, answer):
  return (json.dumps(dict(question=question, answer=answer), ensure_ascii=False) + '\n').encode()


def load_eval_sets(d):
  d = Path(d)
  sets = {}
  sets['math500'] = [(r['unique_id'], r['problem']) for r in map(json.loads, (d / 'math500.jsonl').open())]
  sets['aime2024'] = [(f"2024-{r['index']}", r['problem']) for r in json.loads((d / 'aime2024.json').read_text())]
  sets['aime2024_h4'] = [(str(r['id']), r['problem']) for r in pq.read_table(d / 'aime2024-h4.parquet').to_pylist()]
  sets['aime2025'] = [(f"2025-{r['problem_idx']}", r['problem']) for r in pq.read_table(d / 'aime2025.parquet').to_pylist()]
  sets['aime2025_matharena'] = [(f"2025-{r['problem_idx']}", r['problem']) for r in pq.read_table(d / 'aime2025-matharena.parquet').to_pylist()]
  sets['aime2026'] = [(f"2026-{r['problem_idx']}", r['problem']) for r in pq.read_table(d / 'aime2026.parquet').to_pylist()]
  sets['heldout445'] = [(r['id'], r['problem']) for r in pq.read_table(d / 'heldout445-validation.parquet', columns=['id', 'problem']).to_pylist()]
  sets['gsm8k_test'] = [(str(i), r['question']) for i, r in enumerate(pq.read_table(d / 'gsm8k-test.parquet').to_pylist())]
  expected = dict(math500=500, aime2024=30, aime2024_h4=30, aime2025=30, aime2025_matharena=30, aime2026=30, heldout445=445,
                  gsm8k_test=1319)
  assert {k: len(v) for k, v in sets.items()} == expected, {k: len(v) for k, v in sets.items()}
  files = {p.name: sha256_file(p) for p in sorted(d.iterdir()) if p.is_file()}
  return sets, files


def stratified_order(groups):
  """Interleave per-source lists so every prefix holds each source within one row of its share.

  At each position take the source furthest below its quota (n+1)*p_s - c_s; ties go to the larger source, then the name.
  """
  total = sum(len(v) for v in groups.values())
  share = {s: len(v) / total for s, v in groups.items()}
  taken = collections.Counter()
  order = []
  for n in range(total):
    s = max((s for s in groups if taken[s] < len(groups[s])),
            key=lambda s: ((n + 1) * share[s] - taken[s], len(groups[s]), s))
    order.append(groups[s][taken[s]])
    taken[s] += 1
  return order


def pass1(raw, files, count):
  problems = {}  # id -> metadata and per-eligible-trace (index, tokens per model, line bytes)
  drops = collections.Counter()
  prompt_check = 0
  row_in_file = collections.Counter()
  for fi, f in enumerate(files):
    pf = pq.ParquetFile(raw / f)
    for rg in range(pf.num_row_groups):
      t = pf.read_row_group(rg, columns=COLUMNS + (['messages'] if prompt_check < 2000 else []))
      rows, batch = [], {n: [] for n in TEMPLATES}  # one tokenizer call per row group and model (Rust-parallel)
      for r in t.to_pylist():
        if 'messages' in r:
          assert r['messages'][0]['role'] == 'user' and r['messages'][0]['content'] == r['problem'], r['uuid']
          prompt_check += 1
        # Some rows carry uuid 'NaN' (and could repeat one): their id is the row position in the pinned revision.
        pid = r['uuid'] if UUID_RE.match(r['uuid'] or '') and r['uuid'] not in problems else f'row-{fi:02d}-{row_in_file[f]:06d}'
        r['row'] = row_in_file[f]
        row_in_file[f] += 1
        r['uuid_original'], r['uuid'] = r['uuid'], pid
        assert pid not in problems, pid
        gens = r['generations']
        mv, complete = r['correctness_math_verify'] or [], r['is_reasoning_complete'] or []
        assert len(mv) == len(gens) == len(complete), r['uuid']
        verified = [i for i in range(len(gens)) if mv[i] is True]
        cand = [i for i in verified if complete[i] is True]
        fmt = [i for i in cand if trace_format_ok(gens[i])]
        drops['generations'] += len(gens)
        drops['generations_math_verify_true'] += len(verified)
        drops['generations_reasoning_complete'] += len(cand)
        drops['generations_format_ok'] += len(fmt)
        meta = dict(uuid=r['uuid'], uuid_original=r['uuid_original'], row=r['row'], source=r['source'], problem_type=r['problem_type'], question_type=r['question_type'],
                    problem=r['problem'], answer=r['answer'], n_generations=len(gens), n_verified=len(verified),
                    llama_only=bool(not verified and any(x is True for x in (r['correctness_llama'] or []))), file=f, row_group=rg,
                    traces=[])
        problems[r['uuid']] = meta
        if fmt:
          for name, tpl in TEMPLATES.items():
            batch[name].append(tpl['prompt'].format(q=r['problem']))
            batch[name].extend(gens[i] + tpl['end'] for i in fmt)
          rows.append((meta, fmt, [len(line_bytes(r['problem'], gens[i])) for i in fmt]))
      counted = {n: count(n, texts) for n, texts in batch.items()}
      cursor = 0
      for meta, fmt, nbytes in rows:
        prompt = {n: counted[n][cursor] for n in TEMPLATES}
        meta['prompt_tokens'] = prompt
        for j, i in enumerate(fmt):
          c = {n: counted[n][cursor + 1 + j] for n in TEMPLATES}
          meta['traces'].append(dict(index=i, tokens={n: prompt[n] + c[n] for n in TEMPLATES}, completion_tokens=c, bytes=nbytes[j]))
        cursor += 1 + len(fmt)
      assert all(cursor == len(v) for v in counted.values())
      print(f'{f} row group {rg}: {len(problems)} problems', flush=True)
  assert prompt_check >= min(2000, len(problems))
  return problems, drops


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--raw', required=True)
  ap.add_argument('--eval-sets', required=True)
  ap.add_argument('--tokenizers', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--max-length', type=int, default=16384)
  ap.add_argument('--threads', type=int, default=2)
  ap.add_argument('--max-files', type=int, default=None)
  ap.add_argument('--cache', default=None, help='pass-1 cache (default: <out>/../pass1-cache.pkl)')
  args = ap.parse_args()
  os.environ.setdefault('RAYON_NUM_THREADS', str(args.threads))
  import transformers  # pylint: disable=import-outside-toplevel
  raw, out = Path(args.raw), Path(args.out)
  out.mkdir(parents=True, exist_ok=True)

  files = sorted(f for f in RAW['files'] if f.startswith('data/'))[:args.max_files]  # --max-files: dry run only
  for f in files:
    assert sha256_file(raw / f) == RAW['files'][f]['sha256'], f'{f}: hash differs from the pinned revision'
  toks = {}
  for name in TEMPLATES:
    tdir = Path(args.tokenizers) / name
    # As prepare_data.py of the PostTraining9.8k SFT: the template writes any BOS, so no tokenizer-added specials.
    tok = transformers.AutoTokenizer.from_pretrained(str(tdir), add_bos_token=False, add_eos_token=False, legacy=False,
                                                     extra_special_tokens={})
    toks[name] = (tok, sha256_file(tdir / 'tokenizer.json'))

  def count(name, texts):
    tok = toks[name][0]
    return [len(x) for x in tok(texts, add_special_tokens=False)['input_ids']]

  # ------------------------------------------------------------------------------------------------- pass 1
  # Pass 1 depends only on the pinned files, tokenizers, templates and this code version, not on --max-length, so it
  # is cached (a file this script wrote) and later builds with other settings take minutes instead of ~40.
  cache = Path(args.cache or out.parent / f'pass1-cache-{len(files)}files.pkl')
  cache_key = dict(version=PASS1_VERSION, files={f: RAW['files'][f]['sha256'] for f in files}, templates=TEMPLATES,
                   tokenizers={n: h for n, (_, h) in toks.items()})
  cached = pickle.loads(cache.read_bytes()) if cache.exists() else None
  if cached and cached['key'] == cache_key:
    problems, drops = cached['problems'], cached['drops']
    print(f'pass 1 from cache {cache}', flush=True)
  else:
    problems, drops = pass1(raw, files, count)
    tmp = cache.with_suffix('.tmp')
    tmp.write_bytes(pickle.dumps(dict(key=cache_key, problems=problems, drops=drops), protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(cache)

  # ----------------------------------------------------------------------------------- eligibility and dedupe
  stats = dict(problems=len(problems), rows_without_usable_uuid=sum(1 for p in problems.values() if p['uuid'].startswith('row-')), **drops)
  for p in problems.values():
    p['fits'] = [t for t in p['traces'] if max(t['tokens'].values()) <= args.max_length]
  stats['problems_with_verified_trace'] = sum(1 for p in problems.values() if p['n_verified'])
  stats['problems_llama_only_correct'] = sum(1 for p in problems.values() if p['llama_only'])
  stats['problems_with_format_ok_trace'] = sum(1 for p in problems.values() if p['traces'])
  stats['problems_with_trace_within_max_length'] = sum(1 for p in problems.values() if p['fits'])
  eligible = sorted((p for p in problems.values() if p['fits']), key=lambda p: p['uuid'])
  seen, dupes, kept = {}, [], []
  for p in eligible:
    n = normalize(p['problem'])
    if not n:
      dupes.append(dict(uuid=p['uuid'], reason='empty_normalized_problem'))
      continue
    if n in seen:
      dupes.append(dict(uuid=p['uuid'], duplicate_of=seen[n]))
      continue
    seen[n] = p['uuid']
    kept.append(p)
  stats['duplicates_removed'] = len(dupes)

  # ------------------------------------------------------------------------------------------ decontamination
  eval_sets, eval_files = load_eval_sets(args.eval_sets)
  exact, grams, size = {}, collections.defaultdict(set), {}
  for name, rows in eval_sets.items():
    for eid, text in rows:
      words = normalize(text).split()
      e = f'{name}:{eid}'
      exact.setdefault(' '.join(words), set()).add(e)
      mine = eval_ngrams(words)
      size[e] = len(mine)
      for g in mine:
        grams[g].add(e)
  # Olmo 3's SFT decontamination (Sec. 4.2.1): word 8-grams, contaminated when >= 50% of the test item's 8-grams match
  # a training item, ignoring 8-grams made mostly of 1-character tokens. Plus exact normalized matches. A raw
  # any-shared-8-gram rule removed ~6% on a 1-file dry run, including 69 matches to AIME 2026, which postdates the data.
  contaminated, audit, clean = [], [], []
  for p in kept:
    words = normalize(p['problem']).split()
    mine = ngrams(words)
    hits = collections.Counter()
    for g in mine:
      for e in grams.get(g, ()):
        hits[e] += 1
    matches = [dict(eval=e, exact=False, shared_8grams=n, share=round(n / size[e], 3)) for e, n in hits.items()]
    matches += [dict(eval=e, exact=True, shared_8grams=len(mine), share=1.0) for e in exact.get(' '.join(words), ())]
    matches.sort(key=lambda m: (-m['exact'], -m['share']))
    record = dict(uuid=p['uuid'], source=p['source'], problem=p['problem'][:600], matches=matches[:5])
    if any(m['exact'] or m['share'] >= OVERLAP for m in matches):
      contaminated.append(record)
      continue
    if any(m['share'] >= AUDIT for m in matches):
      audit.append(record)
    clean.append(p)
  by_eval = collections.Counter(m['eval'].split(':')[0] for c in contaminated for m in c['matches'] if m['exact'] or m['share'] >= OVERLAP)
  stats.update(decontamination_removed=len(contaminated), decontamination_removed_by_eval_set=dict(by_eval),
               decontamination_audit_kept=len(audit), clean_problems=len(clean))
  # AIME 2026 postdates the data (Feb 2025), so matches there must be rare and real (a problem that was online before the
  # contest reused it): on 2026-10-22 one (problem 1, verbatim in an aops_forum row). Boilerplate-only overlap stays < 0.4.
  assert by_eval.get('aime2026', 0) <= 3, f'{by_eval.get("aime2026")} AIME 2026 matches: the rule looks too loose'

  # ------------------------------------------------------------------------------------------ trace selection
  for p in clean:
    k = int(key('trace', p['uuid']), 16) % len(p['fits'])
    p['chosen'] = p['fits'][k]

  # ------------------------------------------------------------------------------------- held-out and ordering
  def by_source_sorted(rows, purpose):
    groups = collections.defaultdict(list)
    for p in rows:
      groups[p['source']].append(p)
    for v in groups.values():
      v.sort(key=lambda p: key(purpose, p['uuid']))
    return groups

  heldout = stratified_order(by_source_sorted(clean, 'heldout'))[:HELDOUT]
  heldout_ids = {p['uuid'] for p in heldout}
  trainable = [p for p in clean if p['uuid'] not in heldout_ids]
  by_source = by_source_sorted(trainable, 'order')
  stratified = stratified_order(by_source)
  pool = stratified[:POOL]
  pool_ids = {p['uuid'] for p in pool}
  rest = sorted((p for p in trainable if p['uuid'] not in pool_ids), key=lambda p: key('rest', p['uuid']))
  order = pool + rest
  assert len(order) == len(trainable) == len({p['uuid'] for p in order})
  n_train = len(order) // BATCH * BATCH  # no partial final update
  tail_dropped = order[n_train:]
  order = order[:n_train]
  assert not heldout_ids & {p['uuid'] for p in order}
  shares = {s: len(v) / len(trainable) for s, v in by_source.items()}
  worst = 0.0
  counts = collections.Counter()
  for n, p in enumerate(pool, 1):
    counts[p['source']] += 1
    worst = max(worst, max(abs(counts[s] - n * shares[s]) for s in shares))
  stats.update(grid_max_source_deviation_rows=round(worst, 3), heldout=len(heldout), trainable=len(trainable),
               training_rows=n_train, tail_dropped_for_whole_batches=len(tail_dropped), optimizer_updates=n_train // BATCH)

  def tier(n):
    if n < GRID_SFT[-1]:
      return next(g for g in GRID_SFT if n < g)
    return 'pool-rl-only' if n < POOL else None

  # ---------------------------------------------------------------------------------------------------- pass 2
  offsets = np.concatenate([[0], np.cumsum([p['chosen']['bytes'] for p in order])]).astype(np.int64)
  position = {p['uuid']: n for n, p in enumerate(order)}
  jsonl = out / 'train.jsonl'
  fd = os.open(jsonl, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
  os.ftruncate(fd, int(offsets[-1]))
  written = 0
  by_row = {(p['file'], p['row']): p['uuid'] for p in order}
  for f in files:
    pf, row = pq.ParquetFile(raw / f), 0
    for rg in range(pf.num_row_groups):
      t = pf.read_row_group(rg, columns=['uuid', 'problem', 'generations'])
      for r in t.to_pylist():
        pid = by_row.get((f, row))
        row += 1
        if pid is None:
          continue
        n = position[pid]
        assert r['problem'] == order[n]['problem'] and r['uuid'] == order[n]['uuid_original'], pid
        data = line_bytes(r['problem'], r['generations'][order[n]['chosen']['index']])
        assert len(data) == offsets[n + 1] - offsets[n], pid
        os.pwrite(fd, data, int(offsets[n]))
        written += 1
  os.fsync(fd)
  os.close(fd)
  assert written == len(order)

  # ---------------------------------------------------------------------------------------- outputs and hashes
  with (out / 'order.jsonl').open('w') as f:
    for n, p in enumerate(order):
      c = p['chosen']
      f.write(json.dumps(dict(position=n, uuid=p['uuid'], uuid_original=p['uuid_original'], file=p['file'], row=p['row'],
                              source=p['source'], problem_type=p['problem_type'], question_type=p['question_type'], trace_index=c['index'], n_eligible_traces=len(p['fits']),
                              tokens=c['tokens'], completion_tokens=c['completion_tokens'],
                              grid_sft_tier=tier(n), line_bytes=c['bytes']), ensure_ascii=False) + '\n')
  with (out / 'grid-pool-10k.jsonl').open('w') as f:
    for n, p in enumerate(pool):
      f.write(json.dumps(dict(position=n, uuid=p['uuid'], uuid_original=p['uuid_original'], source=p['source'],
                              problem_type=p['problem_type'], question_type=p['question_type'], problem=p['problem'], answer=p['answer'],
                              grid_sft_arms=[g for g in GRID_SFT if n < g], rl_only_in_grid=n >= GRID_SFT[-1]),
                         ensure_ascii=False) + '\n')
  with (out / 'heldout-openr1-500.jsonl').open('w') as f:
    for n, p in enumerate(heldout):
      f.write(json.dumps(dict(position=n, uuid=p['uuid'], uuid_original=p['uuid_original'], source=p['source'],
                              problem_type=p['problem_type'], question_type=p['question_type'], problem=p['problem'],
                              answer=p['answer'], reference_trace_tokens=p['chosen']['tokens']), ensure_ascii=False) + '\n')
  (out / 'decontamination.json').write_text(json.dumps(dict(
      rule=f'Olmo 3 SFT rule: >= {OVERLAP:.0%} of the eval item\'s word {NGRAM}-grams (ignoring those mostly of 1-char tokens) '
           'occur in the training problem, or exact normalized match',
      audit_rule=f'kept, listed for review: {AUDIT:.0%} <= share < {OVERLAP:.0%}',
      looseness_check='aime2026 postdates the data (Feb 2025): at most 3 matches allowed; matches there are problems online before the contest',
      removed=contaminated, audit_kept=audit, duplicates=dupes), ensure_ascii=False, indent=1))

  def ids_hash(rows):
    return hashlib.sha256('\n'.join(sorted(p['uuid'] for p in rows)).encode()).hexdigest()

  prefixes = {}
  for n in sorted(x for x in set(CHECKPOINT_ROWS) | {POOL, len(order)} if x <= len(order)):
    prefixes[str(n)] = dict(rows=n, optimizer_updates=n / BATCH, jsonl_bytes=int(offsets[n]), jsonl_prefix_sha256=sha256_file(jsonl, int(offsets[n])),
                            uuid_set_sha256=ids_hash(order[:n]), sources=dict(collections.Counter(p['source'] for p in order[:n]).most_common()))

  def dist(values):
    v = np.asarray(values)
    q = lambda k: int(np.percentile(v, k))  # noqa: E731
    return dict(n=int(v.size), mean=round(float(v.mean()), 1), p50=q(50), p90=q(90), p99=q(99), max=int(v.max()),
                sum=int(v.sum()), over={str(x): int((v > x).sum()) for x in (4096, 8192, 12288, 16384, 32768)})

  lengths = {}
  for name in TEMPLATES:
    all_fmt = [t['tokens'][name] for p in problems.values() for t in p['traces']]
    lengths[name] = dict(
        all_format_ok_traces=dist(all_fmt), selected_all=dist([p['chosen']['tokens'][name] for p in order]),
        selected_grid_10k=dist([p['chosen']['tokens'][name] for p in pool]),
        heldout_reference=dist([p['chosen']['tokens'][name] for p in heldout]),
        selected_completion=dist([p['chosen']['completion_tokens'][name] for p in order]),
        problems_without_format_ok_trace_within={str(x): sum(1 for p in problems.values() if p['traces'] and
                                                             min(t['tokens'][name] for t in p['traces']) > x)
                                                 for x in (8192, 12288, 16384)},
        selected_by_source={s: dist([p['chosen']['tokens'][name] for p in order if p['source'] == s]) for s in sorted(by_source)})
  manifest = dict(
      dataset=RAW['repo'], config=RAW['config'], revision=RAW['revision'], raw_files=RAW['files'], max_length=args.max_length,
      seed=SEED, ngram=NGRAM, overlap_threshold=OVERLAP, audit_threshold=AUDIT, pool=POOL, grid_sft=list(GRID_SFT),
      checkpoint_rows=list(CHECKPOINT_ROWS), heldout_rows=HELDOUT, batch=BATCH, tokenizers={n: dict(tokenizer_json_sha256=h) for n, (_, h) in toks.items()},
      templates=TEMPLATES, eval_sets=dict(files=eval_files, rows={k: len(v) for k, v in eval_sets.items()}),
      stats=stats, training_rows=len(order), train_jsonl_sha256=sha256_file(jsonl), train_jsonl_bytes=int(offsets[-1]),
      order_jsonl_sha256=sha256_file(out / 'order.jsonl'), grid_pool_sha256=sha256_file(out / 'grid-pool-10k.jsonl'),
      heldout_sha256=sha256_file(out / 'heldout-openr1-500.jsonl'), heldout_uuid_set_sha256=ids_hash(heldout),
      grid_pool_uuid_set_sha256=ids_hash(pool), tail_dropped=[p['uuid'] for p in tail_dropped],
      decontamination_sha256=sha256_file(out / 'decontamination.json'), prefixes=prefixes,
      sources=dict(collections.Counter(p['source'] for p in order).most_common()),
      heldout_sources=dict(collections.Counter(p['source'] for p in heldout).most_common()),
      grid_sources=dict(collections.Counter(p['source'] for p in pool).most_common()),
      question_types=dict(collections.Counter(p['question_type'] for p in order).most_common()),
      grid_question_types=dict(collections.Counter(p['question_type'] for p in pool).most_common()),
      token_lengths=lengths, code_sha256=sha256_file(Path(__file__)))
  (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n')
  print(json.dumps(dict(stats=stats, train_jsonl_sha256=manifest['train_jsonl_sha256']), indent=1))


if __name__ == '__main__':
  main()
