"""olmOCR unit tests for the OCR items, loaded as olmOCR-Bench's benchmark.py loads them (third_party/olmocr, a byte copy
at commit f7cfe4c2): every test of the page's jsonl file (olmocr.bench.tests.load_tests), plus one BaselineTest per PDF
(id "<pdf>_baseline", page 1, group "baseline") when the file has none, as benchmark.py adds them.

bench_score() is olmOCR-Bench's headline for a set of pages: a test passes when more than half of its samples (repeats)
pass; each group (jsonl file, or "baseline") scores the share of its tests that pass; the score is the mean over groups.
MathTest renders LaTeX with Playwright + headless Chromium (python -m playwright install chromium on the host).
"""
import sys
from pathlib import Path

THIRD_PARTY = Path(__file__).resolve().parent / 'third_party' / 'olmocr'


def _olmocr():
  if str(THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(THIRD_PARTY))
  from olmocr.bench import tests  # pylint: disable=import-outside-toplevel
  return tests


def load(data_dir, items):
  """{score.ocr_key(grade): [(group, test)]} for the OCR items: each page gets the tests of its own dataset folder and
  jsonl file only (a pdf name may exist in both synthmix and the bench). The group is the jsonl file name, as in
  benchmark.py; a PDF with no explicit baseline test gets the synthetic one (page 1, group "baseline")."""
  import score  # pylint: disable=import-outside-toplevel
  t = _olmocr()
  wanted = {}
  for it in items:
    g = it['grade']
    if g['kind'] == 'olmocr':
      wanted[score.ocr_key(g)] = g
  out = {k: [] for k in wanted}
  for root, name in sorted({(g['tests_root'], g['tests_file']) for g in wanted.values()}):
    tests = t.load_tests(str(Path(data_dir) / root / name))
    with_baseline = {x.pdf for x in tests if x.type == 'baseline'}
    for x in tests:
      k = f'{root}|{name}|{x.pdf}#{x.page}'
      if k in out:
        out[k].append((name, x))
    for k, g in wanted.items():
      if (g['tests_root'], g['tests_file']) != (root, name):
        continue
      pdf, page = g['page_id'].rsplit('#', 1)
      if pdf not in with_baseline and int(page) == 1:
        out[k].append(('baseline', t.BaselineTest(id=f'{pdf}_baseline', pdf=pdf, page=1, type='baseline')))
  empty = [k for k, v in out.items() if not v]
  if empty:
    raise ValueError(f'ocr: {len(empty)} pages without tests, e.g. {empty[:3]}')
  return out


def bench_score(page_results, page_groups):
  """page_results: {page_id: [[bool per test] per sample]}; page_groups: {page_id: [group per test]}."""
  per_group = {}
  for pid, samples in page_results.items():
    groups = page_groups[pid]
    for k, g in enumerate(groups):
      passes = sum(1 for s in samples if s[k])
      per_group.setdefault(g, []).append(passes / len(samples) > 0.5 if samples else False)
  rates = {g: sum(v) / len(v) for g, v in per_group.items()}
  return (sum(rates.values()) / len(rates) if rates else 0.0), rates
