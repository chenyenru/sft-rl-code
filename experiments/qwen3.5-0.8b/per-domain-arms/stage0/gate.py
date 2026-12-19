"""Score the stage-0 generations and decide the gate per domain (protocol "gate").

    gate.py --items 'ITEMS/*.jsonl' --gens 'OUT/gen-*.jsonl' --data DATA --out OUT

Writes OUT/scores.jsonl (one line per sample), OUT/summary.json and OUT/summary.md, and prints one line
`FINAL {...}` with the gate decision per domain.

Per (domain, set, mode): items, accuracy = mean over items of the item's mean sample score, with its standard error
over items (sample std, ddof 1); cap_rate = share of samples that stopped at max_new_tokens; prompt_too_long_rate (reported apart);
loop_rate = share of samples whose completion ends in a loop (loops.py); extractable_rate = share of finished samples
from which an answer was read; mean completion tokens. PaperScorer also gets AUC (P(Accept) per paper = the share of
its samples answering Accept, ties averaged) and the predicted-accept rate; OCR also gets olmOCR-Bench's headline score
(ocrtests.bench_score).

Every expected sample must be present (each item x each requested mode x samples_per_item; diagnostic modes on the
subset items only) before anything is decided: a lost shard or mode stops the gate instead of deciding on what is left.

Gate (dev `subset` set): a domain passes in a mode when accuracy >= max(min_accuracy, chance + closed_choice_margin
if the domain has a chance rate), cap_rate (samples stopped at max_new_tokens) <= max_cap_rate, no prompt was too long,
loop_rate <= max_loop_rate and extractable_rate >= min_extractable_rate. Thinking decides; a domain that fails in
thinking uses non-thinking if that passes.
"""
import argparse
import glob
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import score  # noqa: E402


def mean_se(xs):
  n = len(xs)
  if n == 0:
    return None, None
  m = sum(xs) / n
  if n < 2:
    return m, None
  var = sum((x - m) ** 2 for x in xs) / (n - 1)
  return m, math.sqrt(var / n)


def auc(scores, labels):
  """Mann-Whitney AUC of scores for label 1 vs 0, ties counted half; None if a class is missing."""
  pos = [s for s, l in zip(scores, labels) if l]
  neg = [s for s, l in zip(scores, labels) if not l]
  if not pos or not neg:
    return None
  wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
  return wins / (len(pos) * len(neg))


def summarize(rows, items_by_id, ocr_groups=None):
  """rows: scored samples of one (domain, set, mode)."""
  per_item = {}
  for r in rows:
    per_item.setdefault(r['item_id'], []).append(r)
  item_acc = [sum(x['score'] for x in v) / len(v) for v in per_item.values()]
  acc, se = mean_se(item_acc)
  finished = [r for r in rows if r['finish_reason'] == 'stop']
  out = dict(items=len(per_item), samples=len(rows), accuracy=acc, se=se,
             cap_rate=sum(r['finish_reason'] == 'length' for r in rows) / len(rows),
             prompt_too_long_rate=sum(r['finish_reason'] == 'prompt_too_long' for r in rows) / len(rows),
             loop_rate=sum(r['loop_period'] is not None for r in rows) / len(rows),
             extractable_rate=(sum(r['extracted'] for r in finished) / len(finished)) if finished else 0.0,
             mean_completion_tokens=sum(r['completion_tokens'] for r in rows) / len(rows))
  kinds = {items_by_id[i]['grade']['kind'] for i in per_item}
  if kinds == {'accept_reject'}:
    ids = list(per_item)
    p = [sum(x['pred'] == 'Accept' for x in per_item[i]) / len(per_item[i]) for i in ids]
    labels = [items_by_id[i]['grade']['label'] == 'Accept' for i in ids]
    out.update(auc=auc(p, labels), predicted_accept_rate=sum(x['pred'] == 'Accept' for x in rows) / len(rows))
  if kinds == {'olmocr'} and ocr_groups is not None:
    import ocrtests  # pylint: disable=import-outside-toplevel
    results = {}
    for i, v in per_item.items():
      pid = score.ocr_key(items_by_id[i]['grade'])
      ntests = len(ocr_groups[pid])
      results[pid] = [(x['detail'] or {}).get('results', [False] * ntests) if isinstance(x['detail'], dict)
                      else [False] * ntests for x in v]
    headline, by_group = ocrtests.bench_score(results, {pid: ocr_groups[pid] for pid in results})
    out.update(olmocr_bench_score=headline, olmocr_groups=by_group)
  return out


def expected_inventory(protocol, domains):
  """{(domain, set): item count} stage 0 needs: each domain's dev subset, and the benchmarks of protocol sets.benchmarks
  (a benchmark whose domain is 'paperscorer' belongs to both PaperScorer variants)."""
  inv = {(d, 'subset'): protocol['sets']['dev_subset_per_domain'] for d in domains}
  for b in protocol['sets']['benchmarks'].values():
    targets = [d for d in domains if d == b['domain'] or d.startswith(b['domain'] + '_')]
    for d in targets:
      inv[(d, 'bench')] = inv.get((d, 'bench'), 0) + b['items']
  return inv


def check_inventory(items, protocol, domains):
  """Counts per (domain, set) as the protocol says, and the two PaperScorer variants on the same papers per set."""
  ps = {}
  for it in items.values():
    if it['domain'] in ('paperscorer_text', 'paperscorer_vision'):
      ps.setdefault((it['set'], it['domain']), {})[it['id']] = it['grade']['label']
  for st in ('subset', 'bench'):
    t, v = ps.get((st, 'paperscorer_text')), ps.get((st, 'paperscorer_vision'))
    if t is not None and v is not None and t != v:
      raise ValueError(f'paperscorer {st}: Text and Vision items are not the same papers with the same labels')
  have = {}
  for it in items.values():
    if it['domain'] in domains and it['set'] in ('subset', 'bench'):
      have[(it['domain'], it['set'])] = have.get((it['domain'], it['set']), 0) + 1
  want = expected_inventory(protocol, domains)
  wrong = {k: (have.get(k, 0), v) for k, v in want.items() if have.get(k, 0) != v}
  unknown = [k for k in have if k not in want]
  if wrong or unknown:
    raise ValueError(f'item inventory differs from the protocol: (have, want) {wrong}; unexpected {unknown}')


def gate_one(s, protocol, domain):
  g = protocol['gate']
  chance = protocol['domains'].get(domain, {}).get('chance', 0.0)
  bar = max(g['min_accuracy'], chance + g['closed_choice_margin']) if chance else g['min_accuracy']
  checks = dict(accuracy=(s['accuracy'] or 0) >= bar, cap=s['cap_rate'] <= g['max_cap_rate'],
                prompts=s.get('prompt_too_long_rate', 0) == 0,
                loops=s['loop_rate'] <= g['max_loop_rate'], extractable=s['extractable_rate'] >= g['min_extractable_rate'])
  return dict(passed=all(checks.values()), bar=bar, checks=checks)


def decide(summary, protocol):
  g = protocol['gate']
  decisions = {}
  for domain in sorted({k.split('|')[0] for k in summary}):
    res = {}
    for mode in [m for m in (g['decided_by_mode'], g.get('fallback_mode')) if m]:
      s = summary.get(f'{domain}|subset|{mode}')
      res[mode] = gate_one(s, protocol, domain) if s else None
    first, second = res[g['decided_by_mode']], res.get(g.get('fallback_mode'))
    if first and first['passed']:
      decisions[domain] = dict(passed=True, mode=g['decided_by_mode'], detail=res)
    elif second and second['passed']:
      decisions[domain] = dict(passed=True, mode=g['fallback_mode'], detail=res)
    else:
      decisions[domain] = dict(passed=False, mode=None, detail=res,
                               missing=[m for m, r in res.items() if r is None])
  return decisions


def table(summary, decisions):
  lines = ['| domain | set | mode | items | accuracy | cap | prompt too long | loop | extractable | tokens | extra |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
  for k in sorted(summary):
    d, st, m = k.split('|')
    s = summary[k]
    extra = []
    if s.get('auc') is not None:
      extra.append(f"AUC {s['auc']:.3f}, accept {s['predicted_accept_rate']:.2f}")
    if s.get('olmocr_bench_score') is not None:
      extra.append(f"olmOCR-Bench {100 * s['olmocr_bench_score']:.1f}")
    acc = f"{100 * s['accuracy']:.1f} ± {100 * (s['se'] or 0):.1f}" if s['accuracy'] is not None else '-'
    lines.append(f"| {d} | {st} | {m} | {s['items']} | {acc} | {100 * s['cap_rate']:.1f}% | "
                 f"{100 * s['prompt_too_long_rate']:.1f}% | "
                 f"{100 * s['loop_rate']:.1f}% | {100 * s['extractable_rate']:.1f}% | "
                 f"{s['mean_completion_tokens']:.0f} | {'; '.join(extra)} |")
  lines += ['', '| domain | gate | mode |', '|---|---|---|']
  for d, r in sorted(decisions.items()):
    lines.append(f"| {d} | {'pass' if r['passed'] else 'FAIL'} | {r['mode'] or '-'} |")
  return '\n'.join(lines) + '\n'


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--items', required=True)
  ap.add_argument('--gens', required=True)
  ap.add_argument('--data', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--modes', default=None,
                  help='modes that must be complete: every item in each non-diagnostic mode, every subset item in '
                       'each diagnostic mode; default protocol run_modes; the gate mode and any fallback mode are required')
  ap.add_argument('--domains', default=None,
                  help='comma list: decide only these domains (default: every domain in the protocol); their subset '
                       'and benchmark item files must all be present')
  a = ap.parse_args(argv)
  protocol = common.load_protocol()
  domains = a.domains.split(',') if a.domains else list(protocol['domains'])
  items = {}
  for f in sorted(glob.glob(a.items)):
    m = re.fullmatch(r'([a-z_]+)\.(subset|bench)\.jsonl', Path(f).name)   # items.py writes <domain>.<set>.jsonl
    if not m or m.group(1) not in domains:
      continue
    for it in common.read_jsonl(f):
      if it['set'] not in ('subset', 'bench') or it['domain'] not in domains:
        continue   # stage 0 decides on the dev subsets and benchmarks of the chosen domains only
      if it['item_id'] in items:
        raise ValueError(f"duplicate item {it['item_id']}")
      items[it['item_id']] = it
  modes = (a.modes or ','.join(protocol['run_modes'])).split(',')
  import items as items_mod  # pylint: disable=import-outside-toplevel
  stale = [i for i, it in items.items()
           if {k: it[k] for k in ('max_new_tokens', 'max_prompt_tokens')} != items_mod._limits(protocol, it['domain'])]
  if stale:
    raise ValueError(f'{len(stale)} items carry caps that differ from the protocol, e.g. {stale[:3]}')
  need = {m for m in (protocol['gate']['decided_by_mode'], protocol['gate'].get('fallback_mode')) if m}
  if not need <= set(modes):
    raise ValueError(f'the gate needs the modes {sorted(need)}')
  check_inventory(items, protocol, domains)
  ocr = [it for it in items.values() if it['grade']['kind'] == 'olmocr']
  ocr_tests, ocr_groups = None, None
  if ocr:
    import ocrtests  # pylint: disable=import-outside-toplevel
    ocr_tests = ocrtests.load(a.data, ocr)
    ocr_groups = {pid: [g for g, _ in v] for pid, v in ocr_tests.items()}
  import gen  # pylint: disable=import-outside-toplevel
  import images  # pylint: disable=import-outside-toplevel
  resolver, sig_cache = images.Resolver(a.data, protocol), {}
  scored, seen = [], set()
  for f in sorted(glob.glob(a.gens)):
    for g in common.read_jsonl(f):
      key = (g['item_id'], g['mode'], g['sample'])
      if g['item_id'].split('/', 1)[0] not in domains:
        continue   # another domain's generations in the same files: not decided by this invocation
      if g['item_id'] not in items:
        raise ValueError(f"sample {key} is for an item this gate does not evaluate (a dev item or a stale id)")
      if key in seen:
        raise ValueError(f'duplicate sample {key}')
      seen.add(key)
      it = items[g['item_id']]
      if g['mode'] not in modes:
        raise ValueError(f"sample {key} is of mode {g['mode']!r}, not one of {modes} (a leftover file?)")
      mode = protocol['modes'][g['mode']]
      ck = (g['item_id'], g['mode'])
      if ck not in sig_cache:
        sig_cache[ck] = gen.item_signature(it, g['mode'], protocol, resolver)
      if g.get('sig') != sig_cache[ck]:
        raise ValueError(f'sample {key} was generated from a different prompt, images, caps or sampling')
      if g['finish_reason'] != 'prompt_too_long':
        pt = g.get('prompt_tokens')
        if isinstance(pt, bool) or not isinstance(pt, int) or pt <= 0:
          raise ValueError(f'sample {key} has no engine prompt-token count')
        if pt > it['max_prompt_tokens']:
          g = dict(g, finish_reason='prompt_too_long')   # the engine's count is the authority, not gen.py's estimate
      s = score.score_sample(it, g, mode['enable_thinking'], ocr_tests)
      scored.append(dict(item_id=g['item_id'], domain=it['domain'], set=it['set'], mode=g['mode'], sample=g['sample'],
                         finish_reason=g['finish_reason'], completion_tokens=g['completion_tokens'],
                         loop_period=g['loop_period'], **s))
  n = protocol['samples_per_item']
  expected = set()
  for m in modes:
    for it in items.values():   # gens of other domains or of dev items are refused below as unexpected
      if common.mode_applies(protocol, m, it):
        expected.update((it['item_id'], m, k) for k in range(n))
  missing, extra = expected - seen, seen - expected
  if missing or extra:
    raise ValueError(f'generations do not match the expected samples: {len(missing)} missing '
                     f'(e.g. {sorted(missing)[:3]}), {len(extra)} unexpected (e.g. {sorted(extra)[:3]})')
  groups = {}
  for r in scored:
    groups.setdefault(f"{r['domain']}|{r['set']}|{r['mode']}", []).append(r)
  summary = {k: summarize(v, items, ocr_groups) for k, v in sorted(groups.items())}
  decisions = decide(summary, protocol)
  if not decisions:
    raise ValueError('no domain to decide')
  out = Path(a.out)
  common.write_jsonl(out / 'scores.jsonl', scored)
  common.write_json(out / 'summary.json', dict(protocol=protocol['schema'], summary=summary, gate=decisions))
  (out / 'summary.md').write_text(table(summary, decisions))
  print('FINAL ' + json.dumps({d: dict(passed=r['passed'], mode=r['mode']) for d, r in decisions.items()},
                              sort_keys=True))


if __name__ == '__main__':
  main()
