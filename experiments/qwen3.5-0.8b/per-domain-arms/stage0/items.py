"""Eval items for the Qwen3.5-0.8B stage-0 eval (and the later per-domain evals), one jsonl per domain and set.

An item: {item_id, domain, set, id, system?, content: [text | image(ref)], grade: {kind, ...}, max_new_tokens,
max_prompt_tokens}. Images are references resolved on the TPU host (images.py); no image bytes are written here.
Sets: `subset` (the 200-item stage-0 dev subset), `dev` (the 500-item dev set) and `bench` (the domain's benchmark rows
for stage 0, protocol sets.benchmarks).

    items.py local --splits DIR --pool POOL --science-dir SFT_V1 --charts-dir CHART_OCR --benchmarks E4B_BENCH.jsonl
                   --gpqa-csv GPQA.csv --out DIR
        math (subset, dev, bench = MATH-500), science (subset, dev, bench = GPQA Diamond), charts (subset, dev). Runs
        on the controller. GPQA rows go only into the git-ignored run folder (its authors ask that it not be re-hosted).
    items.py host --splits DIR --data DIR --out DIR [--domains chartqa,ocr,paperscorer]
        charts bench (500 ChartQA test rows), ocr (subset, dev, bench = 500 olmOCR-Bench pages), paperscorer_text and
        paperscorer_vision (subset, dev, bench = 500 test papers). Runs on the host, after fetch.py.
"""
import argparse
import csv
import io
import glob
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import prompts  # noqa: E402
import splits  # noqa: E402


def _limits(protocol, domain):
  mn, mp = protocol['max_new_tokens'], protocol['max_prompt_tokens']
  return dict(max_new_tokens=mn.get(domain, mn['default']), max_prompt_tokens=mp.get(domain, mp['default']))


def _item(protocol, domain, set_name, id_, content, grade, system=None, group=None):
  it = dict(item_id=f'{domain}/{set_name}/{id_}', domain=domain, set=set_name, id=id_, content=content, grade=grade,
            **_limits(protocol, domain))
  if system:
    it['system'] = system
  if group:
    it['group'] = group
  return it


def _write(out, domain, set_name, items):
  ids = [it['item_id'] for it in items]
  if len(set(ids)) != len(ids):
    raise ValueError(f'{domain}.{set_name}: duplicate item ids')
  common.write_jsonl(Path(out) / f'{domain}.{set_name}.jsonl', items)
  print(f'ITEMS {domain}.{set_name} {len(items)}')


def _by_id(rows):
  return {r['id']: r for r in rows}


# ---- local --------------------------------------------------------------------------------------------------------

def gpqa_items(protocol, csv_bytes):
  """GPQA Diamond as experiments/scp116k-science/eval_science.py builds it: options shuffled with
  random.Random(int(sha256(Record ID), 16)), each option on one line; here with this study's letter suffix."""
  rows = list(csv.DictReader(io.StringIO(csv_bytes.decode('utf-8'), newline='')))
  if len(rows) != protocol['sets']['benchmarks']['gpqa_diamond']['items']:
    raise ValueError(f'gpqa: {len(rows)} rows')
  out = []
  for row in rows:
    one = lambda t: ' '.join(t.split())  # noqa: E731
    options = [(one(row['Correct Answer']), True)] + [(one(row[f'Incorrect Answer {i}']), False) for i in (1, 2, 3)]
    random.Random(int(common.sha256_bytes(row['Record ID'].encode()), 16)).shuffle(options)
    answer = chr(ord('A') + [good for _, good in options].index(True))
    out.append(_item(protocol, 'science', 'bench', f"gpqa-{row['Record ID']}",
                     prompts.mc_content(row['Question'], [t for t, _ in options]),
                     dict(kind='letter', answer=answer, options=4, bench='gpqa_diamond')))
  return out


def build_local(a):
  protocol = common.load_protocol()
  sp = Path(a.splits)
  # math
  s = json.loads((sp / 'math.json').read_text())
  pool = _by_id(splits.math_items(a.pool))
  for set_name in ('subset', 'dev'):
    _write(a.out, 'math', set_name, [
        _item(protocol, 'math', set_name, i, prompts.math_content(pool[i]['problem']),
              dict(kind='math', answer=pool[i]['answer'])) for i in s[set_name]])
  bench = [r for r in common.read_jsonl(a.benchmarks) if r['source'] == 'math500']
  if len(bench) != protocol['sets']['benchmarks']['math500']['items']:
    raise ValueError(f'math500: {len(bench)} rows')
  _write(a.out, 'math', 'bench', [
      _item(protocol, 'math', 'bench', r['problem_id'], prompts.math_content(r['problem']),
            dict(kind='math', answer=r['answer'], bench='math500')) for r in bench])
  # science
  s = json.loads((sp / 'science.json').read_text())
  sci = _by_id(splits.science_items(a.science_dir))
  for set_name in ('subset', 'dev'):
    _write(a.out, 'science', set_name, [
        _item(protocol, 'science', set_name, i, prompts.math_content(sci[i]['question']),
              dict(kind='scp', gold=sci[i]['gold'], key=i, shard=sci[i]['shard'], row=sci[i]['row'])) for i in s[set_name]])
  _write(a.out, 'science', 'bench', gpqa_items(protocol, Path(a.gpqa_csv).read_bytes()))
  # charts (dev rows; images are Vero-600k rows, resolved on the host)
  s = json.loads((sp / 'charts.json').read_text())
  rows, _ = splits.chart_items(a.charts_dir, protocol['domains']['charts']['sources'])
  ch = _by_id(rows)
  for set_name in ('subset', 'dev'):
    _write(a.out, 'charts', set_name, [
        _item(protocol, 'charts', set_name, i,
              prompts.image_question_content(
                  dict(kind='vero_row', file=ch[i]['vero_file'], row=int(ch[i]['vero_row']),
                       original_sha256=ch[i]['image_original_sha256']), ch[i]['prompt_text']),
              dict(kind='vero', ground_truth=ch[i]['ground_truth'], reward_type=ch[i]['reward_type'],
                   tolerance=ch[i]['tolerance'], data_source=ch[i]['data_source']),
              group=ch[i]['image_original_sha256']) for i in s[set_name]])


# ---- host ---------------------------------------------------------------------------------------------------------

def chartqa_bench(protocol, parquet_path, k=500):
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  ext = protocol['external']['chartqa']
  if common.sha256_file(parquet_path) != ext['sha256']:
    raise ValueError(f'chartqa: {parquet_path} is not the pinned file')
  rows = pq.read_table(parquet_path, columns=['question', 'answer', 'type']).to_pylist()
  idx = [i for i, r in enumerate(rows) if r['type'] in ('human_test', 'augmented_test')]
  if len(idx) != protocol['sets']['benchmarks']['chartqa']['of']:
    raise ValueError(f'chartqa: {len(idx)} test rows')
  pick = sorted(idx, key=lambda i: (common.order_key('chartqa', str(i)), i))[:k]
  return [_item(protocol, 'charts', 'bench', f'chartqa-{i}',
                prompts.image_question_content(dict(kind='parquet_image', file=ext['file'], row=i, column='image'),
                                               rows[i]['question']),
                dict(kind='chartqa', answer=rows[i]['answer'], type=rows[i]['type'], bench='chartqa')) for i in pick]


def ocr_items(protocol, split, set_name, pages, pdf_root, file_of):
  out = []
  for pid in pages:
    pdf, page = pid.rsplit('#', 1)
    out.append(_item(protocol, 'ocr', set_name, pid,
                     prompts.ocr_content(dict(kind='pdf_page', root=pdf_root, pdf=pdf, page=int(page))),
                     dict(kind='olmocr', page_id=pid, tests_root=pdf_root, tests_file=file_of[pid],
                          bench='olmocr_bench' if set_name == 'bench' else None)))
  return out


def build_host(a):
  protocol = common.load_protocol()
  sp, data, domains = Path(a.splits), Path(a.data), set(a.domains.split(','))
  if 'chartqa' in domains:
    ext = protocol['external']['chartqa']
    _write(a.out, 'charts', 'bench', chartqa_bench(protocol, data / 'chartqa' / ext['file']))
  if 'ocr' in domains:
    s = json.loads((sp / 'ocr.json').read_text())
    pages, _ = splits.ocr_pages(data / 'olmocr-synthmix')
    file_of = {p['id']: p['file'] for p in pages}
    for set_name in ('subset', 'dev'):
      _write(a.out, 'ocr', set_name, ocr_items(protocol, s, set_name, s[set_name], 'olmocr-synthmix/bench_data', file_of))
    files = sorted(glob.glob(str(data / 'olmocr-bench' / 'bench_data' / '*.jsonl')))
    pick = splits.olmocr_bench_subset(files, protocol['sets']['benchmarks']['olmocr_bench']['items'])
    _write(a.out, 'ocr', 'bench', ocr_items(protocol, s, 'bench', [p for _, p in pick], 'olmocr-bench/bench_data',
                                            {p: f for f, p in pick}))
  if 'paperscorer' in domains:
    build_paperscorer(a, protocol, sp, data)


def build_paperscorer(a, protocol, sp, data):
  """Both variants on the same papers. Text: prompt + content, the content cut from the end so the rendered prompt fits
  max_prompt_tokens (counted with the model's tokenizer). Vision: title + abstract + one image part per page, pages
  dropped from the end to fit (per-page token estimate, protocol image.tokens_per_image_estimate)."""
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
  s = json.loads((sp / 'paperscorer.json').read_text())
  tok = Tokenizer.from_file(str(Path(a.model_dir) / 'tokenizer.json'))
  sets = dict(subset=s['subset'], dev=s['dev'], bench=s['test'])
  wanted = {i for v in sets.values() for i in v}
  text_rows = {}
  for f in sorted(glob.glob(str(data / 'paperscorer-text' / 'iclr' / '*.parquet'))):
    for r in pq.read_table(f, columns=['paper_id', 'content', 'label']).to_pylist():
      if r['paper_id'] in wanted:
        text_rows[r['paper_id']] = r
  vis = json.loads((data / 'paperscorer-vision' / 'index.json').read_text())   # fetch.py: paper_id -> pages
  pinned = protocol['domains']['paperscorer_vision']['source'].split('@')[1].split(',')[0].strip()
  stale = [i for i in wanted if i in vis and vis[i].get('revision') != pinned]
  if stale:
    raise ValueError(f'paperscorer: {len(stale)} Vision index entries are not from {pinned}, e.g. {stale[:3]}')
  missing = wanted - set(text_rows)
  if missing or wanted - set(vis):
    raise ValueError(f'paperscorer: {len(missing)} papers missing in Text, {len(wanted - set(vis))} in Vision')
  stats = dict(text_truncated=0, vision_pages_dropped=0)
  for set_name, ids in sets.items():
    t_items, v_items = [], []
    for i in ids:
      label = s['labels'][i]
      grade = dict(kind='accept_reject', label=label, bench='paperscorer_test' if set_name == 'bench' else None)
      lim = _limits(protocol, 'paperscorer_text')
      content, cut = fit_text(tok, text_rows[i]['content'], lim['max_prompt_tokens'])
      stats['text_truncated'] += cut
      t_items.append(_item(protocol, 'paperscorer_text', set_name, i, content, grade, system=prompts.PS_SYSTEM))
      v = vis[i]
      pages, dropped = fit_pages(tok, v, _limits(protocol, 'paperscorer_vision')['max_prompt_tokens'],
                                 protocol['image']['max_pixels'], protocol['image']['processor'],
                                 protocol['image'].get('grid'))
      stats['vision_pages_dropped'] += dropped
      refs = [dict(kind='ps_vision_page', paper_id=i, page=k) for k in range(len(pages))]
      content_v = v['content'].split('<image>')
      kept = '<image>'.join(content_v[:len(pages) + 1])
      v_items.append(_item(protocol, 'paperscorer_vision', set_name, i, prompts.ps_vision_content(kept, refs), grade,
                           system=prompts.PS_SYSTEM))
    _write(a.out, 'paperscorer_text', set_name, t_items)
    _write(a.out, 'paperscorer_vision', set_name, v_items)
  print('PSFIT ' + json.dumps(stats, sort_keys=True))


def _render_len(tok, item):
  """Prompt tokens in the longer of the two chat modes (both are generated from one item)."""
  return max(len(tok.encode(prompts.render(item, enable_thinking=th), add_special_tokens=False).ids)
             for th in (True, False))


def fit_text(tok, paper, max_tokens):
  """The text content, its paper cut from the end (by tokens) until the rendered prompt fits. Returns (content, cut)."""
  item = dict(system=prompts.PS_SYSTEM, content=prompts.ps_text_content(paper))
  n = _render_len(tok, item)
  if n <= max_tokens:
    return item['content'], 0
  ids = tok.encode(paper, add_special_tokens=False).ids
  keep = max(0, len(ids) - (n - max_tokens) - 8)
  while True:
    item['content'] = prompts.ps_text_content(tok.decode(ids[:keep]))
    if _render_len(tok, item) <= max_tokens:
      return item['content'], 1
    if keep == 0:
      raise ValueError(f'paperscorer: the prompt without any paper text exceeds {max_tokens} tokens')
    keep = max(0, keep - 64)


def page_tokens(w, h, max_pixels, processor=None, grid=None):
  """Tokens of one page image as the model sees it: capped at max_pixels, fitted to its grid (images.Resolver), then
  smart_resize; the <|image_pad|> placeholder is replaced by them, and <|vision_start|>/<|vision_end|> are already in the
  rendered text."""
  import images  # pylint: disable=import-outside-toplevel
  cw, ch = images.capped_size(w, h, max_pixels)
  g = images.grid_size(cw, ch, grid)
  if g:
    cw, ch = g
  return images.qwen_image_tokens(cw, ch, processor) - 1


def fit_pages(tok, v, max_tokens, max_pixels, processor=None, grid=None):
  """The most pages k (from the front) whose prompt fits: the rendered prompt with the first k pages' placeholders
  and the text between them (longer chat mode), plus each kept page's image tokens. v = {content, sizes: [[w, h]...]}.
  The total grows with k, so a binary search over k with the exact count finds it. Returns (kept sizes, dropped)."""
  pieces = v['content'].split('<image>')
  sizes = v['sizes']

  def total(k):
    content = '<image>'.join(pieces[:k + 1])
    item = dict(system=prompts.PS_SYSTEM,
                content=prompts.ps_vision_content(content, [dict(kind='x')] * k))
    return _render_len(tok, item) + sum(page_tokens(w, h, max_pixels, processor, grid) for w, h in sizes[:k])

  lo, hi = 0, len(sizes)
  if total(0) > max_tokens:
    raise ValueError('paperscorer-vision: the prompt without any page exceeds the cap')
  while lo < hi:
    mid = (lo + hi + 1) // 2
    if total(mid) <= max_tokens:
      lo = mid
    else:
      hi = mid - 1
  return sizes[:lo], len(sizes) - lo


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest='cmd', required=True)
  p = sub.add_parser('local')
  for k in ('splits', 'pool', 'science-dir', 'charts-dir', 'benchmarks', 'gpqa-csv', 'out'):
    p.add_argument(f'--{k}', required=True)
  p = sub.add_parser('host')
  for k in ('splits', 'data', 'out', 'model-dir'):
    p.add_argument(f'--{k}', required=True)
  p.add_argument('--domains', default='chartqa,ocr,paperscorer')
  a = ap.parse_args(argv)
  dict(local=build_local, host=build_host)[a.cmd](a)


if __name__ == '__main__':
  main()
