#!/usr/bin/env python3
"""Charts & OCR data for the Qwen3.5-0.8B per-domain arms: Vero-600k "Chart and OCR" rows of six chart sources with
their correct Qwen3.8-27B traces, decontaminated against the ChartQA test set, in the common schema (schema.py). Runs on
a us-east5 TPU VM: images come from Hugging Face there and go to rebecca_east5; the trace parquets (the merged export,
~57 MB) are staged from the controller.

  build_charts.py --merged MERGED_CHART_OCR_DIR --work WORK --tokenizer TOKENIZER_JSON --out OUT [--threads 16]

Steps:
  1. rows: the merged export (qwen38-27b-vero-sft-traces-20261024/export/merged/chart_ocr/*.parquet), sources
     stage0 protocol domains.charts.sources; split exactly as stage 0 (common.split_groups('charts', rows,
     group = image_original_sha256, dev=500, train=None)), dev checked against runs/splits/charts.json when present.
  2. images: the original bytes of every dev and train-candidate row from zlab-princeton/Vero-600k @ a7ee5f0e (read by
     row group; sha256 checked against image_original_sha256) -> WORK/images/vero/<sha256>.<ext>; ChartQA test
     (lmms-lab-encoder/ChartQA @ 9e63b7df, sha256-pinned parquet) images -> WORK/images/chartqa_test/<row>.<ext>.
  3. decontamination of train against the 2,500 ChartQA test rows: (a) same image bytes (sha256), (b) a near-identical
     decoded image (256-bit dHash on 17x16 grayscale, Hamming distance <= 10; near-blank hashes with < 24 set bits are
     not matched this way), (c) same normalized question
     (lower case, non-alphanumerics to one space, Vero's "Please reason step by step..." suffix removed). Dev is not
     filtered (never trained on) but its overlap is reported.
  4. train filters, in order: decontamination; the trace is not "<think>trace</think> final"; no closed \\boxed{} in the
     final; the final does not pass Vero's grader against the ground truth; prompt over 4,096 tokens (image tokens
     included); thinking target over 8,192 tokens. Train rows are taken in order until 4,000 pass.
  5. test: ChartQA test, all 2,500 rows (human_test + augmented_test), lmms-eval relaxed accuracy.
"""
import argparse
import collections
import concurrent.futures as cf
import glob
import hashlib
import io
import json
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import schema  # noqa: E402
import common  # noqa: E402
import prompts  # noqa: E402
import splits  # noqa: E402
import graders  # noqa: E402

STAGE0_SPLIT = HERE.parent / 'runs/splits/charts.json'
SUFFIX = prompts.BOXED_SUFFIX


def norm_q(q):
  """NFKC, the Vero suffix removed, case-folded, every run of non-alphanumerics (Unicode-aware) to one space."""
  q = unicodedata.normalize('NFKC', q or '').replace(SUFFIX, '').casefold()
  return ' '.join(re.sub(r'[\W_]+', ' ', q).split())


DH = 16           # dHash side: 16 x 16 = 256 bits
DH_MAX_DIST = 10  # near-duplicate: Hamming distance <= 10 of 256 bits
DH_MIN_BITS = 24  # hashes with fewer set bits (near-blank images) are not matched by dHash


def dhash(raw, n=DH):
  """Difference hash: grayscale (n+1) x n, one bit per horizontally adjacent pair (left brighter than right)."""
  from PIL import Image  # pylint: disable=import-outside-toplevel
  with Image.open(io.BytesIO(raw)) as im:
    g = im.convert('L').resize((n + 1, n), Image.LANCZOS)
    px = g.tobytes()
  bits = 0
  for y in range(n):
    for x in range(n):
      bits = (bits << 1) | (px[y * (n + 1) + x] > px[y * (n + 1) + x + 1])
  return bits


def near(d, hashes):
  return bin(d).count('1') >= DH_MIN_BITS and any(bin(d ^ x).count('1') <= DH_MAX_DIST for x in hashes)


def img_info(raw):
  from PIL import Image  # pylint: disable=import-outside-toplevel
  with Image.open(io.BytesIO(raw)) as im:
    fmt = (im.format or 'png').lower()
    w, h = im.size
  return {'jpeg': 'jpg'}.get(fmt, fmt), w, h


def fetch_vero(rows, out_dir, threads):
  """Original image bytes of rows (dicts with vero_file, vero_row, id, image_original_sha256) -> out_dir/<sha>.<ext>.
  Returns {sha: filename}. Reads only the row groups that hold wanted rows."""
  import huggingface_hub as hub  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  vero = common.load_protocol()['external']['vero']
  out_dir = Path(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  have = {p.stem: p.name for p in out_dir.iterdir() if not p.name.endswith('.tmp')}
  todo, seen = collections.defaultdict(dict), set()
  for r in rows:   # one fetch per image (an image can sit in several rows and shards)
    sha = r['image_original_sha256']
    if sha not in have and sha not in seen:
      seen.add(sha)
      todo[r['vero_file']][int(r['vero_row'])] = (r['id'], sha)

  def one_file(file):
    fs = hub.HfFileSystem(token=False)
    want = todo[file]
    pf = pq.ParquetFile(fs.open(f"datasets/{vero['repo']}@{vero['revision']}/{file}", block_size=1 << 22))
    starts = [0]
    for i in range(pf.num_row_groups):
      starts.append(starts[-1] + pf.metadata.row_group(i).num_rows)
    got = {}
    for g in range(pf.num_row_groups):
      hit = [r for r in want if starts[g] <= r < starts[g + 1]]
      if not hit:
        continue
      t = pf.read_row_group(g, columns=['id', 'image'])
      for r in hit:
        rec = t.slice(r - starts[g], 1).to_pylist()[0]
        id_, sha = want[r]
        raw = rec['image']['bytes'] if isinstance(rec['image'], dict) else rec['image']
        if rec['id'] != id_ or hashlib.sha256(raw).hexdigest() != sha:
          raise RuntimeError(f'vero {file} row {r}: id or image sha256 differs')
        ext = img_info(raw)[0]
        tmp = out_dir / f'{sha}.{ext}.{abs(hash((file, r)))}.tmp'
        tmp.write_bytes(raw)
        tmp.replace(out_dir / f'{sha}.{ext}')
        got[sha] = f'{sha}.{ext}'
    return got

  with cf.ThreadPoolExecutor(threads) as ex:
    for got in ex.map(one_file, sorted(todo)):
      have.update(got)
  return have


def chartqa_test(work):
  import huggingface_hub as hub  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  ext = common.load_protocol()['external']['chartqa']
  p = hub.hf_hub_download(ext['repo'], ext['file'], revision=ext['revision'], repo_type='dataset', token=False,
                          local_dir=Path(work) / 'chartqa')
  if common.sha256_file(p) != ext['sha256']:
    raise SystemExit('chartqa: parquet sha256 differs from the pin')
  rows = pq.read_table(p, columns=['question', 'answer', 'type', 'image']).to_pylist()
  out_dir = Path(work) / 'images/chartqa_test'
  out_dir.mkdir(parents=True, exist_ok=True)
  test = []
  for i, r in enumerate(rows):
    if r['type'] not in ('human_test', 'augmented_test'):
      continue
    raw = r['image']['bytes'] if isinstance(r['image'], dict) else r['image']
    e, w, h = img_info(raw)
    name = f'{i:05d}.{e}'
    (out_dir / name).write_bytes(raw)
    test.append(dict(row=i, question=r['question'], answer=r['answer'], type=r['type'], name=name, w=w, h=h,
                     sha=hashlib.sha256(raw).hexdigest(), dhash=dhash(raw)))
  if len(test) != 2500:
    raise SystemExit(f'chartqa: {len(test)} test rows')
  return test, ext


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('--merged', required=True)
  ap.add_argument('--work', required=True)
  ap.add_argument('--tokenizer', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--threads', type=int, default=16)
  ap.add_argument('--chunk', type=int, default=1500)
  a = ap.parse_args(argv)
  protocol = common.load_protocol()
  tok = schema.Tok(a.tokenizer)
  sources = protocol['domains']['charts']['sources']
  rows, files = splits.chart_items(a.merged, sources)
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  full = {}
  for f in files:
    for r in pq.read_table(f, columns=['id', 'target', 'image_original_width', 'image_original_height']).to_pylist():
      full[r['id']] = r
  by_id = {r['id']: dict(r, **full[r['id']]) for r in rows}
  split = common.split_groups('charts', rows, lambda it: it['image_original_sha256'], schema.DEV, None, 200)
  if STAGE0_SPLIT.exists():
    s0 = json.loads(STAGE0_SPLIT.read_text())
    if s0['dev'] != split['dev'] or split['train'][:len(s0['train'])] != s0['train']:
      raise SystemExit('charts: dev/train order differs from the stage-0 split')

  test, cq = chartqa_test(a.work)
  t_sha = {t['sha'] for t in test}
  t_dh = [t['dhash'] for t in test]
  t_q = {norm_q(t['question']) for t in test}
  vero_dir = Path(a.work) / 'images/vero'

  def image_bytes(r, name):
    raw = (vero_dir / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != r['image_original_sha256']:
      raise SystemExit(f"charts: cached image {name} does not match its sha256 (delete it and rerun)")
    return raw

  def contam(r, raw):
    why = []
    if r['image_original_sha256'] in t_sha:
      why.append('image sha256')
    if near(dhash(raw), t_dh):
      why.append('image dhash')
    if norm_q(r['prompt_text']) in t_q:
      why.append('question')
    return why

  def mk(r, split_name, order, trace, final, name, n_samples=0):
    w, h = int(r['image_original_width']), int(r['image_original_height'])
    path = schema.gcs('charts', 'images/vero', name)
    content = prompts.image_question_content(path, r['prompt_text'])
    g = dict(kind='vero', ground_truth=r['ground_truth'], reward_type=r['reward_type'], tolerance=r['tolerance'],
             data_source=r['data_source'])
    return schema.row(schema.stage0_item(content), id=r['id'], domain='charts', split=split_name, order=order,
                      group=r['image_original_sha256'], half=-1, answer=r['ground_truth'], grade=g, trace=trace,
                      final=final, source=r['data_source'], tok=tok, n_samples=n_samples,
                      image_tokens=schema.image_tokens(w, h, protocol),
                      meta=dict(vero_file=r['vero_file'], vero_row=int(r['vero_row']), reward_type=r['reward_type'],
                                image_sha256=r['image_original_sha256'], image_size=[w, h],
                                teacher=r.get('teacher_model')))

  have = fetch_vero([by_id[i] for i in split['dev']], vero_dir, a.threads)
  dev_rows, dev_contam = [], collections.Counter()
  for k, i in enumerate(split['dev']):
    r = by_id[i]
    name = have[r['image_original_sha256']]
    for w in contam(r, image_bytes(r, name)):
      dev_contam[w] += 1
    try:
      t, f = schema.split_native(r['target'])
    except ValueError:
      t, f = '', ''
    dev_rows.append(mk(r, 'dev', k, t, f, name, n_samples=4))

  drops, contam_kinds = collections.Counter(), collections.Counter()
  kept, examined, pos = [], 0, 0
  train = split['train']
  while len(kept) < max(schema.SIZES) and pos < len(train):
    block = train[pos:pos + a.chunk]
    pos += len(block)
    have = fetch_vero([by_id[i] for i in block], vero_dir, a.threads)
    for i in block:
      if len(kept) >= max(schema.SIZES):
        break
      examined += 1
      r = by_id[i]
      name = have[r['image_original_sha256']]
      why = contam(r, image_bytes(r, name))
      if why:
        drops['ChartQA-test overlap'] += 1
        for w in why:
          contam_kinds[w] += 1
        continue
      try:
        t, f = schema.split_native(r['target'])
      except ValueError:
        drops['trace not "<think>...</think> final"'] += 1
        continue
      g = dict(kind='vero', ground_truth=r['ground_truth'], reward_type=r['reward_type'], tolerance=r['tolerance'])
      res = graders.grade(g, '\n</think>\n\n' + f, True)
      if not res['format_ok']:
        drops['no closed \\boxed{} in the final'] += 1
        continue
      if res['correct'] < 1:
        drops["final fails Vero's grader"] += 1
        continue
      row = mk(r, 'train', len(kept), t, f, name)
      if row['prompt_tokens'] > schema.PROMPT_CAP:
        drops[f'prompt over {schema.PROMPT_CAP} tokens'] += 1
        continue
      if row['target_tokens_think'] > schema.RESPONSE_CAP:
        drops[f'thinking target over {schema.RESPONSE_CAP} tokens'] += 1
        continue
      kept.append(row)
  if len(kept) < max(schema.SIZES):
    raise SystemExit(f'charts: only {len(kept)} train rows pass')
  schema.assign_halves(kept)

  test_rows = []
  for k, t in enumerate(test):
    path = schema.gcs('charts', 'images/chartqa_test', t['name'])
    test_rows.append(schema.row(
        schema.stage0_item(prompts.image_question_content(path, t['question'])), id=f"chartqa-{t['row']}",
        domain='charts', split='test', bench='chartqa', order=k, group=t['sha'], half=-1, answer=t['answer'],
        grade=dict(kind='chartqa', answer=t['answer'], type=t['type'], bench='chartqa'), trace='', final='',
        source='chartqa_test', tok=tok, n_samples=1, image_tokens=schema.image_tokens(t['w'], t['h'], protocol),
        meta=dict(row=t['row'], type=t['type'], image_sha256=t['sha'])))

  used = sorted({json.loads(r['meta'])['image_sha256'] for r in kept + dev_rows})
  manifest = dict(
      sources=dict(vero=dict(protocol['external']['vero'], sources=sources),
                   traces=dict(files={Path(f).name: common.sha256_file(f) for f in files},
                               teacher='Qwen/Qwen3.8-27B @ 1d4bf0f2 (merged export qwen38-27b-vero-sft-traces-20261024)'),
                   chartqa=cq, tokenizer=dict(sha256=tok.sha256)),
      pool=len(rows), pool_by_source=dict(collections.Counter(r['data_source'] for r in rows)),
      train_pool=len(train), examined=examined, kept=len(kept), drops=dict(drops),
      drop_rate=round(sum(drops.values()) / max(examined, 1), 4), contamination_matches=dict(contam_kinds),
      dev_overlap_with_chartqa_test=dict(dev_contam),
      kept_by_source=dict(collections.Counter(r['source'] for r in kept)),
      images=dict(train_dev=len(used), test=len(test_rows), bucket=schema.gcs('charts', 'images'),
                  note='original bytes; the loader applies the stage-0 image rule (protocol image: cap, grid)'),
      lengths=dict(target_think=schema.lengths(kept, 'target_tokens_think'),
                   target_nothink=schema.lengths(kept, 'target_tokens_nothink'),
                   target_nothink_trace=schema.lengths(kept, 'target_tokens_nothink_trace'),
                   prompt=schema.lengths(kept, 'prompt_tokens')),
      split_rule="common.split_groups('charts', rows, image_original_sha256, dev=500, train=None): dev = stage-0 dev",
      halves='half = parity of the image group rank in train order (0 = A3 SFT, 1 = A3 RL)')
  m = schema.write_domain(a.out, 'charts', kept, dev_rows, {'chartqa': test_rows}, manifest, sizes=schema.SIZES)
  print('CHARTS ' + json.dumps(dict(kept=len(kept), examined=examined, drops=dict(drops), contam=dict(contam_kinds),
                                    dev_overlap=dict(dev_contam), sizes=m['sizes']), sort_keys=True))


if __name__ == '__main__':
  main()
