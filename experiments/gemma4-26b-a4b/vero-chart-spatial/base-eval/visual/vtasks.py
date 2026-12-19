"""Task definitions of the visual eval's non-chart benchmarks: the test set at its pinned revision, the items, the
question in the shared format, and each benchmark's official score, taken from the Vero `*_reasoning` lmms-eval tasks
(vero_eval/, zlab-princeton/vero @ 025ca3c, copied byte for byte; vero_eval/SOURCE.json).

ChartQA and the chart dev set are not here: they run through the checkpoint auto-eval's own code (chart-sft/
ceval_run.py, ceval_tasks.py, dev_score.py; vchart.py runs them). CharXiv reasoning and ChartMuseum need an LLM judge
(DESIGN.md decision 3) and are not built.

    vtasks.py fetch    --protocol P --data-dir D [--benchmarks a,b]  download each benchmark's pinned parquet files from
                       Hugging Face (token=False) into D/<repo>@<revision>/<file>, sha256 checked; prints FETCH lines.
                       Default: every ready benchmark with files (chartqa included, for vchart.py)
    vtasks.py manifest --protocol P --data-dir D --out OUT.jsonl [--benchmarks a,b] [--builder build_sft_parquet.py]
                       one line per item for the stage-1 decontamination (chartqa and the benchmarks below): benchmark,
                       index, native id, the question as asked, the sha256 of every image's original bytes (what the
                       data build matches as image_original_sha256), the EXIF orientation tags, and (with --builder)
                       the normalized question of the data build's test-set match (build_sft_parquet.normalize_question)
    vtasks.py verify-model --protocol P --root ROOT --model-dir SNAPSHOT
                       every file of the base snapshot pin (ROOT/snapshot.json) hashed, weights included, and the
                       dir marked verified (vcommon.model_problems); run once per VM before the engines start

Per benchmark (protocol "benchmarks.<name>"; TASKS below names the Vero functions):
  items     every row of the pinned files, in the protocol's file order; item index = the row's position in that order
            (0-based), so the engines' shards (index mod N) and the scorer agree without any other id
  question  the task's doc_to_text with the *_reasoning task's pre_prompt "" and post_prompt "": the question text
            Vero's reasoning task sends, with no suffix (the shared format has none)
  images    the task's doc_to_visual (its own choice and order of images, converted to RGB), then each image resized to
            960x672 BICUBIC, as the chart eval does (vcommon / protocol "image")
  score     the task's process_results on the generation decoded without special tokens (vrun.py's text_plain: what
            Vero's lmms-eval scores, vLLM's default decode), reduced to one number per item: the metric's value
            (relaxed_overall and anls are in [0, 1]) or its is_correct flag. The multiple-choice parsers pick a random
            option when they find none: here that draw is seeded by the item (sha256 of benchmark:index) and recorded
            as `guessed` (Vero draws from one sequential generator, so a guess is not replayable exactly).
            The chart path (vchart.py) keeps chart-sft's rule: the text with special tokens, its final "<eos>" taken off.
"""
import argparse
import ast
import hashlib
import importlib
import io
import json
import logging
from pathlib import Path
import random as _random
import sys
import types

HERE = Path(__file__).resolve().parent
VERO = HERE / 'vero_eval'
REASONING_KWARGS = {'pre_prompt': '', 'post_prompt': ''}   # every *_reasoning yaml's lmms_eval_specific_kwargs
EOS = '<eos>'

# name -> the Vero task folder and functions (process_results / doc_to_text as the *_reasoning yaml or the template it
# includes names them), the metric key process_results returns, and fields kept for the report.
TASKS = {
    'chartqa_pro': dict(module='chartqa_pro', doc_to_text='chartqa_pro_doc_to_text_alt', doc_to_visual='chartqa_pro_doc_to_visual',
                        process_results='chartqa_pro_process_results', metric='relaxed_overall', gold='Answer',
                        native_id=None, group='Question Type'),
    'infovqa_val': dict(module='infovqa', doc_to_text='infovqa_doc_to_text', doc_to_visual='infovqa_doc_to_visual',
                        process_results='infovqa_zs_process_results', metric='anls', gold='answers', native_id='questionId',
                        group=None),
    'evochart': dict(module='evochart', doc_to_text='evochart_doc_to_text', doc_to_visual='evochart_doc_to_visual',
                     process_results='evochart_process_results', metric='accuracy', gold='answer', native_id=None,
                     group='chart_type'),
    'cv_bench': dict(module='cv_bench', doc_to_text='cv_bench_doc_to_text', doc_to_visual='cv_bench_doc_to_visual',
                     process_results='cv_bench_process_results', metric='cv_bench_acc', gold='answer', native_id='idx',
                     group='source'),
    'embspatial': dict(module='embspatial', doc_to_text='embspatial_doc_to_text', doc_to_visual='embspatial_doc_to_visual',
                       process_results='embspatial_process_results', metric='embspatial_acc', gold='answer',
                       native_id='question_id', group='relation'),
    'game_qa_lite': dict(module='game_qa', doc_to_text='game_qa_doc_to_text', doc_to_visual='game_qa_doc_to_visual',
                         process_results='game_qa_process_results', metric='game_qa_acc', gold='answer', native_id='state',
                         group='game_name'),
    'erqa': dict(module='erqa', doc_to_text='erqa_doc_to_text_removepost', doc_to_visual='erqa_doc_to_visual',
                 process_results='erqa_process_results', metric='erqa_acc', gold='answer', native_id='question_id',
                 group='question_type'),
    'blink': dict(module='blink', doc_to_text='blink_doc_to_text', doc_to_visual='blink_doc_to_visual',
                  process_results='blink_process_results', metric='blink_acc', gold='answer', native_id='idx',
                  group='sub_task'),
}

# ---- the Vero modules ------------------------------------------------------------------------------------------------


class _Unused(types.ModuleType):
  """A stand-in for an lmms-eval module the *_reasoning scoring paths import but never call."""

  def __init__(self, name, what):
    super().__init__(name)
    self._what = what

  def __getattr__(self, attr):
    if attr.startswith('__'):
      raise AttributeError(attr)

    def not_used(*_a, **_k):
      raise RuntimeError(f'{self.__name__}.{attr} ({self._what}) is not part of the *_reasoning scoring path')
    return not_used


def _metrics_module():
  """lmms_eval.api.metrics with only anls and levenshtein_distance, compiled from the vendored file's own source text
  (the rest of the file needs sacrebleu and the lmms-eval registry)."""
  path = VERO / 'lmms_eval' / 'api' / 'metrics.py'
  src = path.read_text()
  tree = ast.parse(src)
  mod = types.ModuleType('lmms_eval.api.metrics')
  mod.__file__ = str(path)
  wanted = {'levenshtein_distance', 'anls'}
  found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
  if sorted(n.name for n in found) != sorted(wanted):
    raise RuntimeError(f'{path}: expected one definition each of {sorted(wanted)}')
  for node in found:   # the def without its decorators (ast gives the def line as lineno)
    exec(compile(ast.get_source_segment(src, node), str(path), 'exec'), mod.__dict__)  # pylint: disable=exec-used
  return mod


_LOADED = {}


def vero_module(name):
  """The Vero task's utils module (vero_eval/lmms_eval/tasks/<name>/utils.py), imported once with the stand-ins."""
  if name in _LOADED:
    return _LOADED[name]
  if str(VERO) not in sys.path:
    sys.path.insert(0, str(VERO))
  stubs = {'lmms_eval.tasks._task_utils.answer_parsing': _Unused('lmms_eval.tasks._task_utils.answer_parsing', 'LLM-judge CoT extraction'),
           'lmms_eval.tasks._task_utils.eval_utils': _Unused('lmms_eval.tasks._task_utils.eval_utils', 'bbox filters'),
           'lmms_eval.api.metrics': _metrics_module()}
  try:
    import loguru  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
  except ImportError:
    lg = types.ModuleType('loguru')
    lg.logger = logging.getLogger('loguru-standin')
    stubs['loguru'] = lg
  for k, v in stubs.items():
    sys.modules.setdefault(k, v)
  mod = importlib.import_module(f'lmms_eval.tasks.{name}.utils')
  if not str(Path(mod.__file__).resolve()).startswith(str(VERO.resolve())):
    raise RuntimeError(f'lmms_eval.tasks.{name}.utils came from {mod.__file__}, not {VERO}')
  if hasattr(mod, 'random'):
    mod.random = SeededChoice()
  _LOADED[name] = mod
  return mod


class SeededChoice:
  """Stands in for the `random` module inside a Vero utils module: choice() draws from a generator seeded per item and
  records that a draw happened (the parser found no option); everything else is the seeded generator's."""

  def __init__(self):
    self.rng, self.used = _random.Random(0), False

  def reset(self, key):
    self.rng = _random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))
    self.used = False

  def choice(self, seq):
    self.used = True
    return self.rng.choice(seq)

  def __getattr__(self, attr):
    return getattr(self.rng, attr)


# ---- data ------------------------------------------------------------------------------------------------------------


def data_path(data_dir, bench_spec, f):
  return Path(data_dir) / f"{bench_spec['repo']}@{bench_spec['revision']}" / f['path']


def fetch(protocol, data_dir, names, download=None):
  """Downloads every pinned file of the named benchmarks (and checks the sha256 of files already there). Returns
  [(benchmark, file, 'ok'|'fetched')]; raises ValueError on a sha256 that differs after download."""
  from vcommon import file_sha256  # pylint: disable=import-outside-toplevel
  if download is None:
    def download(repo, filename, revision, local_dir):
      from huggingface_hub import hf_hub_download  # pylint: disable=import-outside-toplevel
      return hf_hub_download(repo, filename, repo_type='dataset', revision=revision, local_dir=local_dir, token=False)
  out = []
  for name in names:
    b = protocol['benchmarks'][name]
    for f in b['files']:
      p = data_path(data_dir, b, f)
      if p.is_file() and file_sha256(p) == f['sha256']:
        out.append((name, f['path'], 'ok'))
        continue
      download(b['repo'], f['path'], b['revision'], str(Path(data_dir) / f"{b['repo']}@{b['revision']}"))
      if not p.is_file() or file_sha256(p) != f['sha256']:
        raise ValueError(f"{name}: {b['repo']}@{b['revision'][:8]} {f['path']} is not the pinned file (sha256)")
      out.append((name, f['path'], 'fetched'))
  return out


def _cell_images(value, kind):
  """Original image bytes of one cell: [] for a null, [bytes] for an image / binary cell, the list's for a list."""
  if value is None:
    return []
  if kind == 'image_list':
    return [b for v in value for b in _cell_images(v, 'image')]
  raw = value.get('bytes') if isinstance(value, dict) else value
  if not isinstance(raw, (bytes, bytearray)) or not raw:
    raise ValueError('an image cell without bytes')
  return [bytes(raw)]


def load(protocol, data_dir, name, with_images=True):
  """[item] of one benchmark in index order. item: bench, index, native_id, question, gold, group, n_images,
  image_sha256 (original bytes, in doc_to_visual's order), doc (the row without its image columns), raw_images
  (with_images only). Checks the files' sha256 and the item count against the protocol."""
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  from vcommon import file_sha256  # pylint: disable=import-outside-toplevel
  b, t = protocol['benchmarks'][name], TASKS[name]
  mod = vero_module(t['module'])
  doc_to_text = getattr(mod, t['doc_to_text'])
  cols = b['image_columns']   # {column: 'image' | 'image_list' | 'binary'}, in the doc's column order
  items = []
  for f in b['files']:
    p = data_path(data_dir, b, f)
    if not p.is_file():
      raise FileNotFoundError(f'{name}: {p} is missing (run vtasks.py fetch)')
    if file_sha256(p) != f['sha256']:
      raise ValueError(f"{name}: {f['path']} is not the pinned file (sha256)")
    table = pq.read_table(p)
    missing = sorted(set(cols) - set(table.column_names))
    if missing:
      raise ValueError(f"{name}: {f['path']} has no column(s) {missing}")
    for row in table.to_pylist():
      per_col = {c: _cell_images(row[c], kind) for c, kind in cols.items()}
      raws = [r for c in cols for r in per_col[c]]
      doc = {k: v for k, v in row.items() if k not in cols}
      gold = doc.get(t['gold'])
      item = dict(bench=name, index=len(items), native_id=None if t['native_id'] is None else doc.get(t['native_id']),
                  question=doc_to_text(dict(doc), dict(REASONING_KWARGS)), gold=gold,
                  group=None if t['group'] is None else doc.get(t['group']), n_images=len(raws),
                  image_sha256=[hashlib.sha256(r).hexdigest() for r in raws], doc=doc, file=f['path'],
                  cells={c: len(v) for c, v in per_col.items()})
      if with_images:
        item['raw_images'] = raws
      items.append(item)
  if len(items) != b['items']:
    raise ValueError(f"{name}: {len(items)} rows, the protocol says {b['items']}")
  if any(it['n_images'] < 1 for it in items):
    raise ValueError(f"{name}: an item without an image (index {next(it['index'] for it in items if it['n_images'] < 1)})")
  if max(it['n_images'] for it in items) > b.get('max_images', 1):
    raise ValueError(f"{name}: an item with more than the protocol's max_images={b.get('max_images', 1)} images")
  return items


def visuals(protocol, item):
  """The item's images as the engine gets them: the Vero task's doc_to_visual on the row (its images opened with
  PIL, as Hugging Face datasets decodes an Image column; a binary column stays bytes), then each resized to the
  protocol's size with its resample filter."""
  from PIL import Image  # pylint: disable=import-outside-toplevel
  b, t = protocol['benchmarks'][item['bench']], TASKS[item['bench']]
  mod = vero_module(t['module'])
  doc, k = dict(item['doc']), 0
  raws = item['raw_images']
  # put the images back into their own columns, in column order, opened as datasets would (a null stays null)
  for c, kind in b['image_columns'].items():
    n = item['cells'][c]
    if kind == 'binary':
      doc[c] = raws[k] if n else None
    elif kind == 'image':
      doc[c] = Image.open(io.BytesIO(raws[k])) if n else None
    else:
      doc[c] = [Image.open(io.BytesIO(r)) for r in raws[k:k + n]]
    k += n
  ims = getattr(mod, t['doc_to_visual'])(doc)
  if len(ims) != len(raws):
    raise ValueError(f"{item['bench']} {item['index']}: doc_to_visual gave {len(ims)} images for {len(raws)}")
  w, h = protocol['image']['size_wh']
  resample = getattr(Image.Resampling, protocol['image']['resample'])
  return [im.convert('RGB').resize((w, h), resample=resample) for im in ims]


def score(protocol, item, text, plain=None):
  """{'score': float in [0, 1], 'pred': str | None, 'guessed': bool} of one generation by the Vero task's rule.
  plain: the generation decoded without special tokens, the text Vero's lmms-eval scores (vLLM's default decode); when
  absent, `text` (decoded with special tokens kept) without its closing "<eos>"."""
  t = TASKS[item['bench']]
  mod = vero_module(t['module'])
  if plain is None:
    plain = text[:-len(EOS)] if text.endswith(EOS) else text
  rng = getattr(mod, 'random', None)
  if isinstance(rng, SeededChoice):
    rng.reset(f"{item['bench']}:{item['index']}")
  out = getattr(mod, t['process_results'])(dict(item['doc']), [plain])
  value = out[t['metric']]
  if isinstance(value, dict):
    s = 1.0 if value['is_correct'] else 0.0
    pred = value.get('pred_parsed', value.get('pred'))
  else:   # relaxed_overall / anls / accuracy: the answer the rule extracted (Vero's extract_final_answer), for the record
    from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer  # pylint: disable=import-outside-toplevel,import-error
    s, pred = float(value), (out.get('submission') or {}).get('answer', extract_final_answer(plain))
  if not 0.0 <= s <= 1.0:
    raise ValueError(f"{item['bench']} {item['index']}: score {s} outside [0, 1]")
  return dict(score=s, pred=None if pred is None else str(pred), guessed=bool(isinstance(rng, SeededChoice) and rng.used))


PICKS = ('first', 'multi')


def limited(items, limit, pick='first'):
  """The items a smoke run (--limit) asks of one shard's items (index order), in index order. 'first': the first
  `limit`; 'multi': the item with the most images, then the items with several images, then the rest, first `limit`
  of that order (a multi-image smoke that reaches the largest prompts). limit 0: all items."""
  items = sorted(items, key=lambda it: it['index'])
  if not limit:
    return items
  if pick == 'first':
    return items[:limit]
  if pick != 'multi':
    raise ValueError(f'pick {pick!r}: one of {PICKS}')
  top = max(items, key=lambda it: (it['n_images'], -it['index']))['index'] if items else None
  order = ([it for it in items if it['index'] == top] + [it for it in items if it['index'] != top and it['n_images'] > 1]
           + [it for it in items if it['index'] != top and it['n_images'] <= 1])
  return sorted(order[:limit], key=lambda it: it['index'])


def benchmark_names(protocol, text=None, runnable=True, defined=None):
  """The named benchmarks (comma list), or every benchmark of `defined` (default: those vtasks defines); ValueError
  for an unknown or unbuilt one."""
  defined = list(TASKS) if defined is None else list(defined)
  names = [n for n in (text.split(',') if text else defined) if n]
  if len(set(names)) != len(names):
    raise ValueError(f'a benchmark named twice: {names}')
  bad = [n for n in names if n not in defined or n not in protocol['benchmarks']]
  if bad:
    raise ValueError(f'unknown benchmark(s) {bad}; defined: {sorted(defined)}')
  if runnable:
    left = [n for n in names if protocol['benchmarks'][n].get('status') != 'ready']
    if left:
      raise ValueError(f'benchmark(s) {left} are not ready in the protocol')
  return names


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  ap.add_argument('cmd', choices=['fetch', 'manifest', 'verify-model'])
  ap.add_argument('--protocol', required=True)
  ap.add_argument('--data-dir')
  ap.add_argument('--root', help='verify-model: the staged root (its snapshot.json)')
  ap.add_argument('--model-dir', help='verify-model: the base snapshot directory')
  ap.add_argument('--benchmarks', default='')
  ap.add_argument('--out')
  ap.add_argument('--builder', help='build_sft_parquet.py (its normalize_question) for the manifest')
  a = ap.parse_args(argv)
  sys.path.insert(0, str(HERE))
  from vcommon import load_protocol  # pylint: disable=import-outside-toplevel
  protocol, psha = load_protocol(a.protocol)
  if a.cmd == 'verify-model':
    from vcommon import model_problems  # pylint: disable=import-outside-toplevel
    bad = model_problems(protocol, a.root, a.model_dir)
    print(f'VERIFY_MODEL {"ok" if not bad else "FAIL"} {bad[:3] if bad else a.model_dir}')
    return 1 if bad else 0
  if not a.data_dir:
    ap.error(f'{a.cmd} needs --data-dir')
  with_files = [n for n, b in protocol['benchmarks'].items() if b.get('status') == 'ready' and b.get('files')]
  if a.cmd == 'fetch':
    names = benchmark_names(protocol, a.benchmarks, defined=with_files)
    for name, f, how in fetch(protocol, a.data_dir, names):
      print(f'FETCH bench={name} file={f} {how}', flush=True)
    print(f'FETCH_DONE benchmarks={len(names)} protocol={psha[:12]}')
    return 0
  if not a.out:
    ap.error('manifest needs --out')
  norm = None
  if a.builder:
    import importlib.util  # pylint: disable=import-outside-toplevel
    spec = importlib.util.spec_from_file_location('build_sft_parquet', a.builder)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    norm = mod.normalize_question
  names = benchmark_names(protocol, a.benchmarks, runnable=False, defined=[n_ for n_ in with_files if n_ in TASKS or n_ == 'chartqa'])
  n = rotated = 0
  with open(a.out, 'x', encoding='utf-8') as f:
    for name in names:
      for it in (chartqa_items(protocol, a.data_dir) if name == 'chartqa' else load(protocol, a.data_dir, name, with_images=True)):
        raw_q = it['doc'].get('question', it['doc'].get('prompt', it['doc'].get('Question')))
        exif = [exif_orientation(r) for r in it.pop('raw_images')]
        rotated += any(o not in (None, 1) for o in exif)
        rec = dict(bench=name, index=it['index'], native_id=it['native_id'], question=it['question'],
                   image_sha256=it['image_sha256'], exif_orientation=exif, file=it['file'])
        if norm is not None:
          rec.update(question_norm=norm(it['question']),
                     raw_question_norm=norm(raw_q[-1] if isinstance(raw_q, list) else str(raw_q or '')))
        f.write(json.dumps(rec, ensure_ascii=True, default=str) + '\n')
        n += 1
  print(f'MANIFEST items={n} exif_rotated_items={rotated} benchmarks={",".join(names)} protocol={psha[:12]}')
  return 0


def chartqa_items(protocol, data_dir):
  """ChartQA test rows for the manifest only (the chart path asks them through chart-sft/ceval_tasks.py): every row of
  type human_test or augmented_test, index = the row index (ceval_tasks.chartqa_indexes), question = the row's."""
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  from vcommon import file_sha256  # pylint: disable=import-outside-toplevel
  b = protocol['benchmarks']['chartqa']
  p = data_path(data_dir, b, b['files'][0])
  if not p.is_file() or file_sha256(p) != b['files'][0]['sha256']:
    raise ValueError(f'chartqa: {p} is missing or not the pinned file')
  out = []
  for i, r in enumerate(pq.read_table(p, columns=['type', 'question', 'image']).to_pylist()):
    if r['type'] in ('human_test', 'augmented_test'):
      raw = _cell_images(r['image'], 'image')
      out.append(dict(index=i, native_id=r['type'], question=r['question'], doc={'question': r['question']}, raw_images=raw,
                      image_sha256=[hashlib.sha256(x).hexdigest() for x in raw], file=b['files'][0]['path']))
  if len(out) != b['items']:
    raise ValueError(f"chartqa: {len(out)} test rows, the protocol says {b['items']}")
  return out


def exif_orientation(raw):
  """The image's EXIF orientation tag (None without one). Neither this eval nor the chart eval applies it (images are
  opened with PIL as stored); Hugging Face datasets, which Vero's lmms-eval loads through, may. The manifest counts
  the items it concerns."""
  from PIL import Image  # pylint: disable=import-outside-toplevel
  try:
    with Image.open(io.BytesIO(raw)) as im:
      return im.getexif().get(274)
  except Exception:  # pylint: disable=broad-except
    return None


if __name__ == '__main__':
  sys.exit(main())
