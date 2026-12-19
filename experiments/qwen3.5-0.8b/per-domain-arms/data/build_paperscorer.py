#!/usr/bin/env python3
"""PaperScorer-Vision (ICLR) data for the Qwen3.5-0.8B per-domain arms, plus the paired PaperScorer-Text test set, in
the common schema (schema.py). Runs on a us-east5 TPU VM: only the ICLR shards of the Vision dataset are streamed
(row groups holding wanted papers), pages go to rebecca_east5.

  build_paperscorer.py --work WORK --tokenizer TOKENIZER_JSON --out OUT [--workers 16]

Pins: skonan/PaperScorer-Vision @ 6b09d6e7 and skonan/PaperScorer-Text @ c39ba04e, config openreview-iclr; release keys
from stage0 protocol external.paperscorer_keys (train = iclr-21k train, validation, test = iclr-balanced-test 2025-26),
resolved through the Text repo's manifest.json (stage0/splits.ps_release). Only papers present in both variants.

  train   per label (Accept, Reject) the papers in order_key('paperscorer', paper_id) order (the order stage 0's
          splits.balanced uses, so the 2,000 are stage 0's train set); rank r of label L gets order 2r (Accept) or
          2r + 1 (Reject), so every size N (500, 1K, 2K) is the first N/2 of each label: balanced and nested. The A3
          half is r % 2 (alternating within each label), so both halves are balanced and a paper keeps its half.
  dev     stage 0's dev: splits.balanced('paperscorer', validation, 500).
  test    every paper of the test release (n ~ 1,670), in order_key('paperscorer:test', id) order, Vision and Text
          rows for the same papers (meta.stage0_bench marks stage 0's 500).
  prompt  PaperScorer's own (stage0/prompts PS_SYSTEM + PS_ICLR_PROMPT + content). Vision: title + abstract + one image
          per page, pages dropped from the end until the prompt fits 24,576 tokens (stage0/items.fit_pages, the
          protocol image rule). Text: the paper cut from the end by tokens to fit (items.fit_text).
  target  answer-only: \\boxed{Accept} / \\boxed{Reject}.
"""
import argparse
import collections
import concurrent.futures as cf
import glob
import hashlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import schema  # noqa: E402
import common  # noqa: E402
import prompts  # noqa: E402
import splits  # noqa: E402
import items as s0items  # noqa: E402

PS_TEXT = dict(repo='skonan/PaperScorer-Text', revision='c39ba04eb7d14b6303507762a4438030f0fed4a1')
PS_VISION = dict(repo='skonan/PaperScorer-Vision', revision='6b09d6e7d13318fbeb28a720f66faef8fe40253a')
TRAIN_PER_LABEL = 1000
N_DEV = 500
STAGE0_TEST = 500   # stage 0's benchmark papers (marked in meta.stage0_bench)
SIZES = (500, 1000, 2000)
CAP = 24576
N_DEV_SAMPLES, N_TEST_SAMPLES = 4, 4


def fetch_text(work):
  import huggingface_hub as hub  # pylint: disable=import-outside-toplevel
  hub.snapshot_download(PS_TEXT['repo'], revision=PS_TEXT['revision'], repo_type='dataset', token=False,
                        local_dir=Path(work) / 'paperscorer-text', allow_patterns=['manifest.json', 'iclr/*.parquet'])


def _vision_files():
  import huggingface_hub as hub  # pylint: disable=import-outside-toplevel
  fs = hub.HfFileSystem(token=False)
  root = f"datasets/{PS_VISION['repo']}@{PS_VISION['revision']}"
  files = sorted(fs.glob(f'{root}/iclr/*.parquet'))
  if not files:
    raise SystemExit('paperscorer-vision: no iclr/*.parquet')
  return files


def _ids_of(f):
  import huggingface_hub as hub  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  pf = pq.ParquetFile(hub.HfFileSystem(token=False).open(f, block_size=1 << 20))
  return [pf.read_row_group(g, columns=['paper_id']).column('paper_id').to_pylist() for g in range(pf.num_row_groups)]


def vision_ids(work, workers):
  """{file: [[paper ids of row group g]]} of the Vision ICLR shards (cached in WORK/paperscorer-vision/ids.json)."""
  p = Path(work) / 'paperscorer-vision' / 'ids-by-file.json'
  if p.exists():
    return json.loads(p.read_text())
  files = _vision_files()
  with cf.ThreadPoolExecutor(workers) as ex:
    out = dict(zip(files, ex.map(_ids_of, files)))
  common.write_json(p, out)
  return out


def _fetch_file(args):
  """Pages of the wanted papers in one Vision shard -> out/<paper_id>/<k>.png + meta.json (content, sizes, sha256)."""
  f, groups, wanted, out = args
  import huggingface_hub as hub  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  from PIL import Image  # pylint: disable=import-outside-toplevel
  out = Path(out)
  pf = pq.ParquetFile(hub.HfFileSystem(token=False).open(f, block_size=1 << 22))
  n = 0
  for g, ids in enumerate(groups):
    hit = [k for k, i in enumerate(ids) if i in wanted and not (out / i / 'meta.json').exists()]
    if not hit:
      continue
    t = pf.read_row_group(g, columns=['paper_id', 'content', 'images'])
    for k in hit:
      rec = t.slice(k, 1).to_pylist()[0]
      d = out / rec['paper_id']
      d.mkdir(parents=True, exist_ok=True)
      sizes, shas = [], []
      for p, im in enumerate(rec['images'] or []):
        raw = im['bytes'] if isinstance(im, dict) else im
        with Image.open(io.BytesIO(raw)) as x:
          sizes.append(list(x.size))
          fmt = (x.format or 'PNG').upper()
        if fmt != 'PNG':
          raise RuntimeError(f"{rec['paper_id']} page {p}: {fmt}, not PNG")
        (d / f'{p}.png').write_bytes(raw)
        shas.append(hashlib.sha256(raw).hexdigest())
      if rec['content'].count('<image>') != len(sizes):
        raise RuntimeError(f"{rec['paper_id']}: {rec['content'].count('<image>')} placeholders, {len(sizes)} images")
      common.write_json(d / 'meta.json', dict(content=rec['content'], sizes=sizes, sha256=shas,
                                               revision=PS_VISION['revision'], file=f))
      n += 1
  return n


def fetch_pages(work, ids_by_file, wanted, workers):
  out = Path(work) / 'paperscorer-vision' / 'pages'
  out.mkdir(parents=True, exist_ok=True)
  jobs = [(f, groups, wanted, str(out)) for f, groups in ids_by_file.items()
          if any(i in wanted for ids in groups for i in ids)]
  with cf.ProcessPoolExecutor(workers) as ex:
    list(ex.map(_fetch_file, jobs))
  meta = {}
  for i in wanted:
    p = out / i / 'meta.json'
    if p.exists():
      meta[i] = json.loads(p.read_text())
  return out, meta


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--work', required=True)
  ap.add_argument('--tokenizer', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--workers', type=int, default=16)
  a = ap.parse_args(argv)
  protocol = common.load_protocol()
  tok = schema.Tok(a.tokenizer)
  work = Path(a.work)
  if not (work / 'paperscorer-text' / 'manifest.json').exists():
    fetch_text(work)
  ids_by_file = vision_ids(work, a.workers)
  vids = {i for groups in ids_by_file.values() for ids in groups for i in ids}
  rel, text_files, refs = splits.ps_release(work / 'paperscorer-text', protocol, vids)
  ids_by = {s: {p['id'] for p in v} for s, v in rel.items()}
  for s1 in ids_by:
    for s2 in ids_by:
      if s1 < s2 and ids_by[s1] & ids_by[s2]:
        raise SystemExit(f'paperscorer: {s1} and {s2} share {len(ids_by[s1] & ids_by[s2])} papers')
  labels = {p['id']: p['label'] for v in rel.values() for p in v}

  ranked = {}
  for lab in ('Accept', 'Reject'):
    ranked[lab] = sorted((p['id'] for p in rel['train'] if p['label'] == lab),
                         key=lambda i: (common.order_key('paperscorer', i), i))
  dev = splits.balanced('paperscorer', rel['validation'], N_DEV)
  test = sorted((p['id'] for p in rel['test']), key=lambda i: (common.order_key('paperscorer:test', i), i))
  stage0_test = set(splits.balanced('paperscorer:test', rel['test'], STAGE0_TEST))
  # candidates: a margin per label in case a paper cannot be used
  cand = {lab: ranked[lab][:TRAIN_PER_LABEL + 50] for lab in ranked}
  wanted = set(dev) | set(test) | {i for v in cand.values() for i in v}

  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  text_rows = {}
  for f in text_files:
    for r in pq.read_table(f, columns=['paper_id', 'content']).to_pylist():
      if r['paper_id'] in wanted:
        text_rows.setdefault(r['paper_id'], r['content'])
  pages_dir, meta = fetch_pages(work, ids_by_file, wanted, a.workers)
  print(f'PS pages fetched for {len(meta)} of {len(wanted)} papers', flush=True)

  stats = collections.Counter()

  def vision_row(pid, split_name, order, half, n_samples, bench=''):
    v = meta[pid]
    sizes, dropped = s0items.fit_pages(tok.tok, v, CAP, protocol['image']['max_pixels'], protocol['image']['processor'],
                                       protocol['image'].get('grid'))
    if not sizes:
      raise ValueError('no page fits')
    stats[f'{split_name}_papers'] += 1
    stats[f'{split_name}_pages'] += len(v['sizes'])
    stats[f'{split_name}_pages_dropped'] += dropped
    stats[f'{split_name}_papers_with_pages_dropped'] += bool(dropped)
    refs_ = [schema.gcs('paperscorer_vision', 'pages', pid, f'{k}.png') for k in range(len(sizes))]
    kept = '<image>'.join(v['content'].split('<image>')[:len(sizes) + 1])
    content = prompts.ps_vision_content(kept, refs_)
    label = labels[pid]
    return schema.row(schema.stage0_item(content, prompts.PS_SYSTEM), id=pid, domain='paperscorer_vision',
                      split=split_name, bench=bench, order=order, group=pid, half=half, answer=label,
                      grade=dict(kind='accept_reject', label=label), trace='', final=f'\\boxed{{{label}}}',
                      source='iclr', tok=tok, n_samples=n_samples,
                      image_tokens=sum(schema.image_tokens(w, h, protocol) for w, h in sizes),
                      meta=dict(pages=len(v['sizes']), pages_kept=len(sizes), page_sha256=v['sha256'][:len(sizes)],
                                stage0_bench=pid in stage0_test if split_name == 'test' else None))

  def text_row(pid, order):
    content, cut = s0items.fit_text(tok.tok, text_rows[pid], CAP)
    stats['text_test_truncated'] += cut
    label = labels[pid]
    return schema.row(schema.stage0_item(content, prompts.PS_SYSTEM), id=pid, domain='paperscorer_text', split='test',
                      bench='iclr_balanced_test_text', order=order, group=pid, half=-1, answer=label,
                      grade=dict(kind='accept_reject', label=label), trace='', final=f'\\boxed{{{label}}}',
                      source='iclr', tok=tok, n_samples=N_TEST_SAMPLES,
                      meta=dict(truncated=bool(cut), stage0_bench=pid in stage0_test))

  drops = collections.Counter()
  train = []
  for lab in ('Accept', 'Reject'):
    r_ok = 0
    for pid in cand[lab]:
      if r_ok >= TRAIN_PER_LABEL:
        break
      if pid not in meta:
        drops['no Vision pages fetched'] += 1
        continue
      try:
        row = vision_row(pid, 'train', 2 * r_ok + (lab == 'Reject'), r_ok % 2, 0)
      except ValueError as e:
        drops[f'unusable: {e}'] += 1
        continue
      train.append(row)
      r_ok += 1
    if r_ok < TRAIN_PER_LABEL:
      raise SystemExit(f'paperscorer: only {r_ok} {lab} train papers')
  train.sort(key=lambda r: r['order'])
  if [r['order'] for r in train] != list(range(len(train))):
    raise SystemExit('paperscorer: train order has gaps')
  missing = [i for i in dev + test if i not in meta or i not in text_rows]
  if missing:
    raise SystemExit(f'paperscorer: {len(missing)} dev/test papers missing a variant, e.g. {missing[:3]}')
  dev_rows = [vision_row(pid, 'dev', k, -1, N_DEV_SAMPLES) for k, pid in enumerate(dev)]
  test_v = [vision_row(pid, 'test', k, -1, N_TEST_SAMPLES, bench='iclr_balanced_test') for k, pid in enumerate(test)]
  test_t = [text_row(pid, k) for k, pid in enumerate(test)]

  manifest = dict(
      sources=dict(vision=PS_VISION, text=PS_TEXT, release_refs={k: list(v) for k, v in refs.items()},
                   text_files={Path(f).name: common.sha256_file(f) for f in text_files},
                   vision_files=sorted(ids_by_file), tokenizer=dict(sha256=tok.sha256)),
      release_counts={k: len(v) for k, v in rel.items()},
      release_label_counts={k: dict(collections.Counter(p['label'] for p in v)) for k, v in rel.items()},
      vision_iclr_papers=len(vids), drops=dict(drops), truncation=dict(stats), prompt_cap=CAP,
      test_labels=dict(collections.Counter(labels[i] for i in test)),
      lengths=dict(prompt=schema.lengths(train, 'prompt_tokens'), image_tokens=schema.lengths(train, 'image_tokens')),
      split_rule='train: per label order_key("paperscorer", id) order (stage 0 balanced order), order = 2*rank + '
                 '(label == Reject); dev = stage 0 dev; test = whole test release',
      halves='half = rank % 2 within each label (0 = A3 SFT, 1 = A3 RL)',
      pages=dict(bucket=schema.gcs('paperscorer_vision', 'pages'), papers=len(meta)))
  m = schema.write_domain(a.out, 'paperscorer_vision', train, dev_rows,
                          {'iclr_balanced_test': test_v, 'iclr_balanced_test_text': test_t}, manifest, sizes=SIZES)
  print('PS ' + json.dumps(dict(train=len(train), dev=len(dev_rows), test=len(test), drops=dict(drops),
                                trunc=dict(stats), sizes=m['sizes'], pages_dir=str(pages_dir)), sort_keys=True))


if __name__ == '__main__':
  main()
