"""Merge and score the visual eval's non-chart benchmarks (vrun.py shards), and the one summary line per benchmark that
the chart path (vchart.py score) prints too. Staged as visual/vscore.py; runs on the TPU VM that holds the data (the
runtime python: math-verify 0.9.0, pyarrow, pyyaml, Pillow). Nothing is downloaded.

    python vscore.py score --protocol P --root ROOT --data-dir D --runs DIR[,DIR...] --out OUT [--allow-limit]

  runs     vrun.py output dirs (run.json, meta.json, generations.jsonl). A dir without meta.json is an unfinished
           shard and refused. Every run must carry this protocol's sha256.
  merge    per benchmark: the runs that asked it must have one N and shards K = 0..N-1 exactly once; every item each run
           should have asked (its whole shard: every item of the benchmark, or for a smoke run the items
           vtasks.limited picks with its --limit / --pick) exactly once, from the shard it belongs to (index mod N), with
           the question the loader gives now (a loader that drifted between engines fails); a missing, duplicate,
           misplaced, unexpected or foreign item fails the merge (exit 1, MERGE_FAIL with counts and examples). Smoke
           runs are refused unless --allow-limit. The staged scorer files and math-verify's version must be the
           protocol's.
  score    vtasks.score (the Vero *_reasoning rule) on text_plain (decoded without special tokens, as Vero scores) per
           item, and the format the checkpoint evals report on text (special tokens kept):
             format_valid  shared_format.parse valid AND the generation's last token was <eos> (ended_with_eos)
             no_box        no \\boxed{} in the final answer region (shared_format.extract_answer is None): the
                           extraction failures
             truncated     finish_reason "length"
             capped        the prompt left less than 16,384 new tokens under max_model_len (budget below max_tokens)
  writes   OUT/scores.jsonl (one line per item), OUT/summary.json (per benchmark, the protocol sha256, the inputs'
           sha256); prints one line per benchmark:

  VSCORE bench=<name> metric=<metric> correct=<sum of scores>/<n> acc=<100*mean> se=<100*SE> trunc=<count>/<n>
         tokens_mean=<mean completion tokens> no_box=<count>/<n> valid=<count>/<n> guessed=<count> capped=<count>
         [micro_acc=<100*mean over items> groups=<count>]

  acc is the benchmark's official aggregate: the mean item score, except BLINK, whose blink_reasoning group averages
  its 14 subtasks unweighted (lmms-eval weight_by_size false); there micro_acc is the item mean. se: the population
  standard deviation of the item scores over sqrt(n) (the binomial SE for 0/1 scores); for BLINK the subtask SEs
  combined, sqrt(sum se_g^2) / G.
"""
import argparse
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def mean_se(scores):
  n = len(scores)
  if not n:
    return None, None
  m = sum(scores) / n
  return m, math.sqrt(sum((s - m) ** 2 for s in scores) / n / n)


def summarize(rows, name, metric, macro_by=None):
  """rows: dicts with score, completion_tokens, truncated, format_valid, no_box and optionally guessed, capped, group.
  Returns the summary dict, its 'line' the VSCORE line."""
  n = len(rows)
  scores = [float(r['score']) for r in rows]
  micro, micro_se = mean_se(scores)
  acc, se, groups = micro, micro_se, None
  if macro_by is not None and n:
    by = {}
    for r in rows:
      by.setdefault(r.get(macro_by), []).append(float(r['score']))
    stats = {g: mean_se(v) for g, v in by.items()}
    groups = {str(g): dict(n=len(by[g]), acc=m, se=s) for g, (m, s) in sorted(stats.items(), key=lambda kv: str(kv[0]))}
    acc = sum(m for m, _ in stats.values()) / len(stats)
    se = math.sqrt(sum(s ** 2 for _, s in stats.values())) / len(stats)
  count = lambda k: sum(1 for r in rows if r.get(k))  # noqa: E731
  tokens = sum(int(r['completion_tokens']) for r in rows)
  out = dict(bench=name, metric=metric, n=n, score_sum=sum(scores), acc=acc, se=se, micro_acc=micro, micro_se=micro_se,
             truncated=count('truncated'), format_valid=count('format_valid'), no_box=count('no_box'),
             guessed=count('guessed'), capped=count('capped'), completion_tokens=tokens,
             mean_completion_tokens=tokens / n if n else None, groups=groups)
  pct = lambda x: 'na' if x is None else f'{100 * x:.2f}'  # noqa: E731
  ssum = f'{out["score_sum"]:.0f}' if all(s in (0.0, 1.0) for s in scores) else f'{out["score_sum"]:.2f}'
  line = (f"VSCORE bench={name} metric={metric} correct={ssum}/{n} acc={pct(acc)} se={pct(se)} trunc={out['truncated']}/{n} "
          f"tokens_mean={'na' if not n else round(tokens / n)} no_box={out['no_box']}/{n} valid={out['format_valid']}/{n} "
          f"guessed={out['guessed']} capped={out['capped']}")
  if macro_by is not None:
    line += f' micro_acc={pct(micro)} groups={len(groups or {})}'
  out['line'] = line
  return out


def format_fields(text, ended_with_eos, fmt):
  """format_valid and no_box of one generation by the shared format's rules (as stage 0's serve_score.score_row)."""
  return dict(format_valid=ended_with_eos is True and bool(fmt.parse(text).valid), no_box=fmt.extract_answer(text) is None)


def read_runs(dirs, psha, model_pin=None):
  """[(run.json, meta.json, [generation rows], dir)]; ValueError for an unfinished run, another protocol, or a
  generations file that is not the one the run's meta.json recorded (by sha256), or a meta.json of another run."""
  import vcommon  # pylint: disable=import-outside-toplevel
  out = []
  for d in dirs:
    d = Path(d)
    if not (d / 'meta.json').is_file():
      raise ValueError(f'{d}: no meta.json (an unfinished shard)')
    run, meta = json.loads((d / 'run.json').read_text()), json.loads((d / 'meta.json').read_text())
    for what, rec in (('run.json', run), ('meta.json', meta)):
      if rec.get('protocol_sha256') != psha:
        raise ValueError(f'{d}/{what}: protocol {str(rec.get("protocol_sha256"))[:12]}, not this protocol {psha[:12]}')
    if meta.get('run') != run or meta.get('run_json_sha256') != vcommon.file_sha256(d / 'run.json') or not run.get('run_id'):
      raise ValueError(f'{d}: meta.json was written by another run than run.json describes')
    if model_pin is not None and (meta.get('model_pin_sha256') != model_pin or meta.get('model_verified') is not True):
      raise ValueError(f'{d}: the engine did not serve the verified base snapshot of this protocol')
    if meta.get('generations_sha256') != vcommon.file_sha256(d / 'generations.jsonl'):
      raise ValueError(f'{d}: generations.jsonl is not the file its meta.json recorded')
    out.append((run, meta, vcommon.read_jsonl(d / 'generations.jsonl'), d))
  return out


def merge(runs, items_by_bench, allow_limit=False, limited=None):
  """{bench: [(item, row)] in index order}. Each benchmark's runs must cover shards 0..N-1 once; every item the runs
  should have asked (all of the shard, or vtasks.limited's choice for a smoke run, which only allow_limit admits) must
  be there exactly once. ValueError naming what is missing, duplicate, misplaced, unexpected or unknown."""
  if limited is None:
    import vtasks  # pylint: disable=import-outside-toplevel
    limited = vtasks.limited
  problems, plan, expected, settings = [], {}, {b: set() for b in items_by_bench}, {}
  for run, _meta, _rows, d in runs:
    if run.get('limit') and not allow_limit:
      problems.append(f'{d}: a smoke run (--limit {run["limit"]})')
    k, _, n = run['shard'].partition('/')
    k, n = int(k), int(n)
    for b in run['benchmarks']:
      plan.setdefault(b, []).append((k, n, d))
      settings.setdefault(b, set()).add((run.get('limit') or 0, (run.get('pick') or 'first') if run.get('limit') else 'first'))
      if b in items_by_bench:
        mine = [it for it in items_by_bench[b] if it['index'] % n == k]
        expected[b] |= {it['index'] for it in limited(mine, run.get('limit') or 0, run.get('pick') or 'first')}
  for b in items_by_bench:
    shards = plan.get(b, [])
    ns = {n for _, n, _ in shards}
    ks = sorted(k for k, _, _ in shards)
    if len(ns) != 1 or ks != list(range(next(iter(ns)) if ns else 0)) or not shards:
      problems.append(f'{b}: shards {[f"{k}/{n}" for k, n, _ in sorted(shards, key=lambda s: (s[1], s[0]))]} do not cover 0..N-1 once')
    if len(settings.get(b, ())) > 1:
      problems.append(f'{b}: its shards were run with different --limit / --pick {sorted(settings[b])}')
  got = {b: {} for b in items_by_bench}
  for run, _meta, rows, d in runs:
    k, _, n = run['shard'].partition('/')
    k, n = int(k), int(n)
    for r in rows:
      b, i = r.get('bench'), r.get('index')
      if b not in got or not isinstance(i, int) or not 0 <= i < len(items_by_bench[b]):
        problems.append(f'{d}: unknown item {b} {i}')
        continue
      if i % n != k or b not in run['benchmarks']:
        problems.append(f'{d}: {b} {i} is not in shard {k}/{n}')
      elif i in got[b]:
        problems.append(f'{b} {i} twice')
      elif i not in expected[b]:
        problems.append(f'{d}: {b} {i} is not among the items its run should ask')
      elif r.get('question') != items_by_bench[b][i]['question']:
        problems.append(f'{b} {i}: the generation was asked another question than the loader gives')
      elif r.get('image_sha256') != items_by_bench[b][i]['image_sha256'] or r.get('shard') != run['shard'] \
          or r.get('run_id') != run.get('run_id'):
        problems.append(f'{b} {i}: the generation records other images, another shard or another run than the item and its run')
      elif not all(isinstance(r.get(f), str) for f in ('text', 'text_plain')) or 'completion_tokens' not in r or 'finish_reason' not in r:
        problems.append(f'{b} {i}: a generation without text, text_plain, completion_tokens or finish_reason')
      else:
        got[b][i] = r
  for b, rows in got.items():
    missing = sorted(expected[b] - set(rows))
    if missing:
      problems.append(f'{b}: {len(missing)} items without a generation, e.g. {missing[:5]}')
  if problems:
    raise ValueError(f'{len(problems)} problems: ' + '; '.join(problems[:8]))
  merge.settings = {b: next(iter(v)) for b, v in settings.items()}
  return {b: [(items_by_bench[b][i], rows[i]) for i in sorted(rows)] for b, rows in got.items()}


def score_merged(protocol, merged, fmt, vtasks, settings=None):
  """{bench: (scored rows, summary)}."""
  out = {}
  max_tokens = protocol['decoding']['max_tokens']
  for b, pairs in merged.items():
    rows = []
    for it, r in pairs:
      s = vtasks.score(protocol, it, r['text'], plain=r['text_plain'])
      rows.append(dict(bench=b, index=it['index'], native_id=it['native_id'], group=it['group'], gold=it['gold'], **s,
                       **format_fields(r['text'], r.get('ended_with_eos'), fmt), truncated=r['finish_reason'] == 'length',
                       finish_reason=r['finish_reason'], completion_tokens=int(r['completion_tokens']),
                       budget=r.get('budget'), capped=(r.get('budget') or max_tokens) < max_tokens))
    spec = protocol['benchmarks'][b]
    summ = summarize(rows, b, spec['metric_name'], macro_by='group' if spec.get('aggregate') == 'macro_by_group' else None)
    limit, pick = (settings or {}).get(b, (0, 'first'))
    if limit:   # a smoke run's numbers are marked as such
      summ.update(limit=limit, pick=pick, line=summ['line'] + f' smoke_limit={limit} pick={pick}')
    out[b] = (rows, summ)
  return out


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument('cmd', choices=['score'])
  for name in ('protocol', 'root', 'data-dir', 'runs', 'out'):
    ap.add_argument(f'--{name}', required=True)
  ap.add_argument('--allow-limit', action='store_true')
  a = ap.parse_args(argv)
  root = Path(a.root)
  for p in (str(HERE), str(root / 'prompts')):
    if p not in sys.path:
      sys.path.insert(0, p)
  import vcommon  # pylint: disable=import-outside-toplevel
  import vtasks  # pylint: disable=import-outside-toplevel
  import shared_format as fmt  # pylint: disable=import-outside-toplevel,import-error
  protocol, psha = vcommon.load_protocol(a.protocol)
  scorer = sorted({f for b in protocol['benchmarks'].values() if b.get('path') == 'visual' for f in b['scorer_files']}
                  | {'visual/vscore.py', 'visual/vcommon.py', 'visual/vtasks.py', 'prompts/shared_format.py'})
  problems = vcommon.verify_staged(protocol, root, scorer) + vcommon.runtime_problems(protocol, 'scoring')
  if problems:
    print(f'MERGE_FAIL protocol {problems[:3]}')
    return 1
  out = Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  for f in ('scores.jsonl', 'summary.json'):
    if (out / f).exists():
      print(f'MERGE_FAIL exists {out / f}')
      return 1
  try:
    runs = read_runs([d for d in a.runs.split(',') if d], psha, protocol['files']['snapshot.json']['sha256'])
    names = sorted({b for run, _m, _r, _d in runs for b in run['benchmarks']})
    vtasks.benchmark_names(protocol, ','.join(names))
    items = {b: vtasks.load(protocol, a.data_dir, b, with_images=False) for b in names}
    merged = merge(runs, items, a.allow_limit)
  except (ValueError, OSError, KeyError) as e:
    print(f'MERGE_FAIL {type(e).__name__}: {str(e)[:1500]}')
    return 1
  scored = score_merged(protocol, merged, fmt, vtasks, getattr(merge, 'settings', {}))
  with open(out / 'scores.jsonl', 'x', encoding='utf-8') as f:
    for b in names:
      for r in scored[b][0]:
        f.write(vcommon.json_line(r))
  summary = dict(protocol_sha256=psha, runs=[str(d) for _r, _m, _rows, d in runs],
                 generations_sha256={str(d): vcommon.file_sha256(Path(d) / 'generations.jsonl') for _r, _m, _rows, d in runs},
                 allow_limit=a.allow_limit, benchmarks={b: scored[b][1] for b in names})
  (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=str) + '\n')
  for b in names:
    print(scored[b][1]['line'])
  return 0


if __name__ == '__main__':
  sys.exit(main())
