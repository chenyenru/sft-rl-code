"""Per-domain dev / train / stage-0 subset splits, and the benchmark subsets, for the Qwen3.5-0.8B per-domain study.

Every split uses common.split_groups (seeded sha256 order over groups that never straddle dev and train). Sizes are the
design's (DESIGN.md, Decisions 8): dev 500 (OCR: what is left after 1,800 train pages), train 2,000 (OCR 1,800), stage-0
subset 200 of dev. PaperScorer is split by its own release (train / validation / test keys), balanced Accept/Reject.

    splits.py local --pool POOL.parquet --science-dir SFT_V1_DIR --charts-dir VERO_EXPORT/chart_ocr --out DIR
        math (olmicro-pool-v1, group = the pool's normalized question, bigsft/build_set.tokens_ops), science (SCP-116K sft-v1, group = SCP key),
        charts (Vero chart split, chart sources only, group = original image sha256); runs on the controller
    splits.py ocr --synthmix SYNTHMIX_DIR --out DIR               olmOCR-synthmix tests, group = the page's PDF (host)
    splits.py paperscorer --text-dir PS_TEXT_DIR --vision-ids IDS.json --out DIR
                                                                  PaperScorer-Text ICLR releases, papers also in Vision (host)

Each writes DIR/<domain>.json: dev, train, subset (ids), counts, and the sha256 of every input file read.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

DEV, TRAIN, SUBSET = 500, 2000, 200
OCR_TRAIN = 1800
PS_SIZES = dict(train=2000, validation=500, subset=200, test=500)


def _record(domain, split, inputs, extra=None):
  out = dict(domain=domain, dev=split['dev'], train=split['train'], subset=split['subset'],
             counts={k: len(split[k]) for k in ('dev', 'train', 'subset')}, inputs=inputs, salt=common.SALT)
  out.update(extra or {})
  return out


# ---- local domains -------------------------------------------------------------------------------------------------

def math_items(pool_path):
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  rows = pq.read_table(pool_path, columns=['problem_id', 'problem', 'answer', 'source']).to_pylist()
  return [dict(id=r['problem_id'], problem=r['problem'], answer=r['answer'], source=r['source']) for r in rows]


def math_group(it):
  """The pool deduplicates on (build_set.tokens_ops(question), answer), so one question can survive twice with
  different answers; grouping on the question's own normalization (aliases such as \\dbinom/\\binom unified,
  operators kept) puts such copies on the same side of the split."""
  bigsft = Path(__file__).resolve().parents[3] / 'gemma4-e4b/openr1-sftrl/bigsft'
  if str(bigsft) not in sys.path:
    sys.path.insert(0, str(bigsft))
  import build_set  # pylint: disable=import-outside-toplevel
  return ' '.join(build_set.tokens_ops(it['problem']))


def science_items(sft_dir):
  sft_dir = Path(sft_dir)
  rows = common.read_jsonl(sft_dir / 'train.jsonl')
  prov = common.read_jsonl(sft_dir / 'provenance.jsonl')
  if len(rows) != len(prov):
    raise ValueError(f'science: {len(rows)} rows vs {len(prov)} provenance lines')
  out = []
  for row, p in zip(rows, prov):
    roles = [m['role'] for m in row['messages']]
    if roles != ['system', 'user', 'assistant']:
      raise ValueError(f'science: unexpected roles {roles} for {p["key"]}')
    out.append(dict(id=p['key'], question=row['messages'][1]['content'].strip(), gold=p['gold'], scp_domain=p['domain'],
                    shard=p['shard'], row=p['row']))
  return out


def chart_items(charts_dir, sources):
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  cols = ['id', 'data_source', 'reward_type', 'ground_truth', 'tolerance', 'prompt_text', 'vero_file', 'vero_row',
          'image_original_sha256', 'image_sha256']
  out = []
  files = sorted(glob.glob(str(Path(charts_dir) / '*.parquet')))
  if not files:
    raise ValueError(f'charts: no parquet files in {charts_dir}')
  for f in files:
    for r in pq.read_table(f, columns=cols).to_pylist():
      if r['data_source'] in sources:
        out.append(dict(r))
  return out, files


def build_local(a):
  protocol = common.load_protocol()
  out = Path(a.out)
  m = math_items(a.pool)
  split = common.split_groups('math', m, math_group, DEV, TRAIN, SUBSET)
  common.write_json(out / 'math.json', _record('math', split, {str(a.pool): common.sha256_file(a.pool)}))
  s = science_items(a.science_dir)
  split = common.split_groups('science', s, lambda it: it['id'], DEV, TRAIN, SUBSET)
  sci_inputs = {str(Path(a.science_dir) / n): common.sha256_file(Path(a.science_dir) / n)
                for n in ('train.jsonl', 'provenance.jsonl')}
  common.write_json(out / 'science.json', _record('science', split, sci_inputs))
  sources = protocol['domains']['charts']['sources']
  c, files = chart_items(a.charts_dir, sources)
  split = common.split_groups('charts', c, lambda it: it['image_original_sha256'], DEV, TRAIN, SUBSET)
  common.write_json(out / 'charts.json', _record(
      'charts', split, {f: common.sha256_file(f) for f in files},
      dict(sources=sources, note='ChartQA-test overlap (image hash / question) is removed from train on the host at '
                                 'stage 1, before any training; dev is never trained on')))
  for d in ('math', 'science', 'charts'):
    r = json.loads((out / f'{d}.json').read_text())
    print(f"SPLIT {d} dev={r['counts']['dev']} train={r['counts']['train']} subset={r['counts']['subset']}")


# ---- OCR (olmOCR-synthmix tests) ------------------------------------------------------------------------------------

def ocr_pages(synthmix_dir):
  """Every page with at least one unit test in SYNTHMIX/bench_data/*.jsonl: id = the test's pdf (+ page), with the test
  file it came from. A page's tests all live in one file (checked)."""
  pages = {}
  files = sorted(glob.glob(str(Path(synthmix_dir) / 'bench_data' / '*.jsonl')))
  if not files:
    raise ValueError(f'ocr: no bench_data/*.jsonl in {synthmix_dir}')
  for f in files:
    for t in common.read_jsonl(f):
      pid = f"{t['pdf']}#{t.get('page', 1)}"
      prev = pages.setdefault(pid, dict(id=pid, pdf=t['pdf'], page=t.get('page', 1), file=Path(f).name, tests=0))
      if prev['file'] != Path(f).name:
        raise ValueError(f'ocr: page {pid} has tests in {prev["file"]} and {Path(f).name}')
      prev['tests'] += 1
  return list(pages.values()), files


def build_ocr(a):
  pages, files = ocr_pages(a.synthmix)
  dev = min(DEV, len(pages) - OCR_TRAIN)
  if dev < SUBSET:
    raise ValueError(f'ocr: {len(pages)} pages leave {dev} for dev, fewer than the {SUBSET}-page subset')
  split = common.split_groups('ocr', pages, lambda p: p['pdf'], dev, OCR_TRAIN, SUBSET)
  common.write_json(Path(a.out) / 'ocr.json', _record(
      'ocr', split, {f: common.sha256_file(f) for f in files},
      dict(pages=len(pages), note='train pages still need their training/*.md target (checked at stage 1)')))
  print(f"SPLIT ocr pages={len(pages)} dev={len(split['dev'])} train={len(split['train'])} subset={len(split['subset'])}")


def olmocr_bench_subset(test_files, k=500):
  """olmOCR-Bench pages (pdf#page), stratified by test file: each file gets round(k * its pages / all pages) pages,
  largest remainders first, then each file's pages in seeded order. Returns [(file name, page id)]."""
  per_file = {}
  for f in sorted(test_files):
    ids = sorted({f"{t['pdf']}#{t.get('page', 1)}" for t in common.read_jsonl(f)})
    per_file[Path(f).name] = ids
  total = sum(len(v) for v in per_file.values())
  quota = {n: k * len(v) / total for n, v in per_file.items()}
  take = {n: int(q) for n, q in quota.items()}
  for n in sorted(quota, key=lambda n: (-(quota[n] - take[n]), n))[:k - sum(take.values())]:
    take[n] += 1
  out = []
  for n, ids in per_file.items():
    ordered = sorted(ids, key=lambda i: (common.order_key('olmocr_bench', i), i))
    out += [(n, i) for i in ordered[:take[n]]]
  return out


# ---- PaperScorer ----------------------------------------------------------------------------------------------------

def balanced(domain, papers, k):
  """k papers, half Accept and half Reject, each label in seeded order; papers: [dict(id, label)]."""
  out = []
  for label in ('Accept', 'Reject'):
    ids = sorted((p['id'] for p in papers if p['label'] == label), key=lambda i: (common.order_key(domain, i), i))
    if len(ids) < k // 2:
      raise ValueError(f'{domain}: {len(ids)} {label} papers, need {k // 2}')
    out += ids[:k // 2]
  return sorted(out, key=lambda i: (common.order_key(domain, 'mix:' + i), i))


def ps_release(text_dir, protocol, vision_ids=None):
  """{split: [dict(id, label)]} from PaperScorer-Text's openreview-iclr parquet, using manifest.json to map the
  protocol's dataset keys to (release_name, release_split) pairs in each row's `references`. Only papers that are also in
  PaperScorer-Vision (vision_ids) are kept, so both variants use the same papers; a paper listed twice in a release
  counts once (conflicting labels stop the build)."""
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  text_dir = Path(text_dir)
  manifest = json.loads((text_dir / 'manifest.json').read_text())
  keys = protocol['external']['paperscorer_keys']
  refs = {}
  for split, key in keys.items():
    entry = _manifest_entry(manifest, key)
    refs[split] = (entry[0], entry[1])
  files = sorted(glob.glob(str(text_dir / 'iclr' / '*.parquet')))
  if not files:
    raise ValueError(f'paperscorer: no iclr/*.parquet in {text_dir}')
  out = {s: {} for s in keys}
  for f in files:
    for r in pq.read_table(f, columns=['paper_id', 'label', 'references']).to_pylist():
      pairs = {tuple(x) for x in (r['references'] or [])}
      for split, ref in refs.items():
        if ref not in pairs or (vision_ids is not None and r['paper_id'] not in vision_ids):
          continue
        if r['label'] not in ('Accept', 'Reject'):
          raise ValueError(f"paperscorer: {r['paper_id']} label {r['label']!r}")
        prev = out[split].setdefault(r['paper_id'], r['label'])
        if prev != r['label']:
          raise ValueError(f"paperscorer: {r['paper_id']} has labels {prev} and {r['label']} in {split}")
  return {s: [dict(id=i, label=l) for i, l in sorted(v.items())] for s, v in out.items()}, files, refs


def _manifest_entry(manifest, key):
  """The (release_name, release_split) of a dataset key, read as the release's own reconstruction.py reads it
  (PaperScorer @ 94f11102, scripts/reconstruction.py: manifest["keys"][key]["release_name" / "release_split"])."""
  entry = (manifest.get('keys') or {}).get(key) if isinstance(manifest, dict) else None
  if not (isinstance(entry, dict) and entry.get('release_name') and entry.get('release_split')):
    raise ValueError(f'paperscorer: manifest.json keys[{key!r}] has no release_name / release_split')
  return [entry['release_name'], entry['release_split']]


def build_paperscorer(a):
  protocol = common.load_protocol()
  vision_ids = set(json.loads(Path(a.vision_ids).read_text()))
  rel, files, refs = ps_release(a.text_dir, protocol, vision_ids)
  ids = {s: [p['id'] for p in v] for s, v in rel.items()}
  for s1 in ids:
    for s2 in ids:
      if s1 < s2 and set(ids[s1]) & set(ids[s2]):
        raise ValueError(f'paperscorer: {s1} and {s2} share papers')
  train = balanced('paperscorer', rel['train'], PS_SIZES['train'])
  dev = balanced('paperscorer', rel['validation'], PS_SIZES['validation'])
  dev_set = {i: l for i, l in ((p['id'], p['label']) for p in rel['validation'])}
  subset = balanced('paperscorer:subset', [dict(id=i, label=dev_set[i]) for i in dev], PS_SIZES['subset'])
  test = balanced('paperscorer:test', rel['test'], PS_SIZES['test'])
  split = dict(dev=dev, train=train, subset=subset)
  labels = {p['id']: p['label'] for v in rel.values() for p in v}
  rec = _record('paperscorer', split, {f: common.sha256_file(f) for f in files},
                dict(test=test, labels={i: labels[i] for i in dev + train + test},
                     release_refs={k: list(v) for k, v in refs.items()},
                     release_counts={k: len(v) for k, v in rel.items()}))
  common.write_json(Path(a.out) / 'paperscorer.json', rec)
  print(f"SPLIT paperscorer dev={len(dev)} train={len(train)} subset={len(subset)} test={len(test)}")


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest='cmd', required=True)
  p = sub.add_parser('local')
  p.add_argument('--pool', required=True)
  p.add_argument('--science-dir', required=True)
  p.add_argument('--charts-dir', required=True)
  p.add_argument('--out', required=True)
  p = sub.add_parser('ocr')
  p.add_argument('--synthmix', required=True)
  p.add_argument('--out', required=True)
  p = sub.add_parser('paperscorer')
  p.add_argument('--text-dir', required=True)
  p.add_argument('--vision-ids', required=True, help="fetch.py vision-ids output: the Vision release's ICLR paper ids")
  p.add_argument('--out', required=True)
  a = ap.parse_args(argv)
  dict(local=build_local, ocr=build_ocr, paperscorer=build_paperscorer)[a.cmd](a)


if __name__ == '__main__':
  main()
