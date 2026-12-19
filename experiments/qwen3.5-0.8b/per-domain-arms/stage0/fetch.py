"""Download the stage-0 data from Hugging Face onto the TPU host (us-east5), at pinned revisions, with token=False.
Nothing here runs on the controller: the Vision papers alone are ~500 GB in their repo, so only the needed rows are read.

    fetch.py model  --dir DIR                   the pinned Qwen/Qwen3.5-0.8B snapshot (weights included), the protocol's
                                                file sha256s checked
    fetch.py base   --data DATA                 ChartQA test parquet (sha256 checked), olmOCR-synthmix and olmOCR-Bench
                                                bench_data (jsonl tests + pdfs), PaperScorer-Text manifest.json + iclr/*.parquet
    fetch.py vision-ids --data DATA             the paper ids in PaperScorer-Vision's ICLR shards (paper_id column only),
                                                for splits.py paperscorer --vision-ids
    fetch.py rows   --data DATA --items DIR --splits DIR
                                                the original image bytes of every charts dev row (Vero-600k, one row
                                                group at a time, sha256 checked against the item) and, for every
                                                PaperScorer paper in the splits, its Vision pages (PNG per page) and
                                                content, into DATA/paperscorer-vision/<paper_id>/ and index.json
Prints one FETCH line per step.
"""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

PS_TEXT = dict(repo='skonan/PaperScorer-Text', revision='c39ba04eb7d14b6303507762a4438030f0fed4a1')
PS_VISION = dict(repo='skonan/PaperScorer-Vision', revision='6b09d6e7d13318fbeb28a720f66faef8fe40253a')
SYNTHMIX = dict(repo='allenai/olmOCR-synthmix-1025', revision='02ce25410bbd992e6b1d52ab9913049d81b03342')


def _hub():
  import huggingface_hub  # pylint: disable=import-outside-toplevel
  return huggingface_hub


def base(a):
  hub, protocol, data = _hub(), common.load_protocol(), Path(a.data)
  ext = protocol['external']['chartqa']
  p = hub.hf_hub_download(ext['repo'], ext['file'], revision=ext['revision'], repo_type='dataset', token=False,
                          local_dir=data / 'chartqa')
  if common.sha256_file(p) != ext['sha256']:
    raise SystemExit(f'chartqa: {p} sha256 differs from the pin')
  print('FETCH chartqa ok', flush=True)
  for name, spec in (('olmocr-synthmix', SYNTHMIX), ('olmocr-bench', protocol['external']['olmocr_bench'])):
    hub.snapshot_download(spec['repo'], revision=spec['revision'], repo_type='dataset', token=False,
                          local_dir=data / name, allow_patterns=['bench_data/*.jsonl', 'bench_data/pdfs/**'])
    print(f'FETCH {name} ok', flush=True)
  hub.snapshot_download(PS_TEXT['repo'], revision=PS_TEXT['revision'], repo_type='dataset', token=False,
                        local_dir=data / 'paperscorer-text', allow_patterns=['manifest.json', 'iclr/*.parquet'])
  print('FETCH paperscorer-text ok', flush=True)


def _vero_images(data, items_dir, protocol):
  hub = _hub()
  fs = hub.HfFileSystem(token=False)
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  vero = protocol['external']['vero']
  want = {}
  for set_name in ('subset', 'dev'):
    for it in common.read_jsonl(Path(items_dir) / f'charts.{set_name}.jsonl'):
      ref = it['content'][0]['ref']
      want[(ref['file'], ref['row'])] = (it['id'], ref['original_sha256'])
  out = Path(data) / 'vero_images'
  out.mkdir(parents=True, exist_ok=True)
  for file in sorted({f for f, _ in want}):
    rows = sorted(r for f, r in want if f == file)
    pf = pq.ParquetFile(fs.open(f"datasets/{vero['repo']}@{vero['revision']}/{file}", block_size=1 << 20))
    starts = [0]
    for i in range(pf.num_row_groups):
      starts.append(starts[-1] + pf.metadata.row_group(i).num_rows)
    outside = [r for r in rows if not 0 <= r < starts[-1]]
    if outside:
      raise SystemExit(f'vero {file}: rows {outside[:5]} outside 0..{starts[-1] - 1}')
    for g in sorted({max(i for i in range(pf.num_row_groups) if starts[i] <= r) for r in rows}):
      t = pf.read_row_group(g, columns=['id', 'image'])
      for r in rows:
        if starts[g] <= r < starts[g + 1]:
          rec = t.slice(r - starts[g], 1).to_pylist()[0]
          id_, sha = want[(file, r)]
          raw = rec['image']['bytes']
          if rec['id'] != id_ or hashlib.sha256(raw).hexdigest() != sha:
            raise SystemExit(f'vero {file} row {r}: id or image sha256 differs')
          (out / f'{sha}.bin').write_bytes(raw)
  missing = sorted({sha for _, sha in want.values() if not (out / f'{sha}.bin').exists()})
  if missing:
    raise SystemExit(f'vero_images: {len(missing)} images not written, e.g. {missing[:3]}')
  print(f'FETCH vero_images {len(want)}', flush=True)


def _pages_ok(d, entry):
  """The entry was fetched from the pinned revision and every page PNG is on disk at its recorded sha256."""
  if entry.get('revision') != PS_VISION['revision']:
    return False
  shas = entry.get('sha256') or []
  if len(shas) != len(entry['sizes']):
    return False
  for k, sha in enumerate(shas):
    p = d / f'{k}.png'
    if not p.exists() or common.sha256_file(p) != sha:
      return False
  return True


def _ps_vision(data, splits_dir):
  hub = _hub()
  fs = hub.HfFileSystem(token=False)
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  from PIL import Image  # pylint: disable=import-outside-toplevel
  s = json.loads((Path(splits_dir) / 'paperscorer.json').read_text())
  wanted = set(s['dev']) | set(s['subset']) | set(s['test'])
  root = f"datasets/{PS_VISION['repo']}@{PS_VISION['revision']}"
  files = sorted(p for p in fs.glob(f'{root}/iclr/*.parquet'))
  out = Path(data) / 'paperscorer-vision'
  index = json.loads((out / 'index.json').read_text()) if (out / 'index.json').exists() else {}
  # an entry counts only if every page PNG it lists is on disk (a restored or partial index is repaired)
  index = {i: v for i, v in index.items() if _pages_ok(out / i, v)}
  for f in files:
    if wanted <= set(index):
      break
    pf = pq.ParquetFile(fs.open(f, block_size=1 << 20))
    for g in range(pf.num_row_groups):
      ids = pf.read_row_group(g, columns=['paper_id']).column('paper_id').to_pylist()
      hit = [k for k, i in enumerate(ids) if i in wanted and i not in index]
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
            x.load()
            sizes.append(list(x.size))
          tmp = d / f'{p}.png.tmp'
          tmp.write_bytes(raw)
          tmp.replace(d / f'{p}.png')
          shas.append(hashlib.sha256(raw).hexdigest())
        if rec['content'].count('<image>') != len(sizes):
          raise SystemExit(f"{rec['paper_id']}: {rec['content'].count('<image>')} placeholders, {len(sizes)} images")
        index[rec['paper_id']] = dict(content=rec['content'], sizes=sizes, sha256=shas, revision=PS_VISION['revision'])
    common.write_json(out / 'index.json', index)
  missing = wanted - set(index)
  if missing:
    raise SystemExit(f'paperscorer-vision: {len(missing)} papers not found, e.g. {sorted(missing)[:3]}')
  print(f'FETCH paperscorer-vision {len(wanted)}', flush=True)


def model(a):
  hub, protocol = _hub(), common.load_protocol()
  m = protocol['model']
  if Path(a.dir).exists() and any(Path(a.dir).iterdir()):
    raise SystemExit(f'model: {a.dir} is not empty; download into a fresh directory so no other file is mixed in')
  p = Path(hub.snapshot_download(m['repo'], revision=m['revision'], token=False, local_dir=a.dir))
  bad = [n for n, h in m['files_sha256'].items() if common.sha256_file(p / n) != h]
  if bad:
    raise SystemExit(f'model: {bad} differ from the protocol pins')
  files = {str(f.relative_to(p)): common.sha256_file(f) for f in sorted(p.rglob('*'))
           if f.is_file() and '.cache' not in f.parts and f.name != MODEL_MARKER}
  common.write_json(p / MODEL_MARKER, dict(repo=m['repo'], revision=m['revision'], files=files))
  print(f'FETCH model ok {p} files={len(files)}', flush=True)


MODEL_MARKER = 'stage0-model.json'


def verify_model(model_dir, protocol):
  """The snapshot fetch.py model wrote for the protocol's revision, every file still at its recorded sha256 (weights
  included). Raises otherwise."""
  p = Path(model_dir)
  marker = json.loads((p / MODEL_MARKER).read_text())
  if (marker['repo'], marker['revision']) != (protocol['model']['repo'], protocol['model']['revision']):
    raise SystemExit(f"model: {p} holds {marker['repo']}@{marker['revision']}, not the protocol's")
  on_disk = {str(f.relative_to(p)) for f in p.rglob('*')
             if f.is_file() and '.cache' not in f.parts and f.name != MODEL_MARKER}
  if on_disk != set(marker['files']):
    raise SystemExit(f'model: files added or removed since fetch: {sorted(on_disk ^ set(marker["files"]))[:5]}')
  bad = [n for n, h in marker['files'].items() if common.sha256_file(p / n) != h]
  if bad:
    raise SystemExit(f'model: {bad[:3]} changed since fetch')
  for n, h in protocol['model']['files_sha256'].items():
    if marker['files'].get(n) != h:
      raise SystemExit(f'model: {n} is not the protocol pin')


def vision_ids(a):
  """The paper ids of PaperScorer-Vision's ICLR shards (the paper_id column only, read row group by row group), so the
  splits keep only papers both variants have. Writes DATA/paperscorer-vision/ids.json."""
  hub = _hub()
  fs = hub.HfFileSystem(token=False)
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  root = f"datasets/{PS_VISION['repo']}@{PS_VISION['revision']}"
  ids = set()
  files = sorted(fs.glob(f'{root}/iclr/*.parquet'))
  if not files:
    raise SystemExit('paperscorer-vision: no iclr/*.parquet')
  for f in files:
    pf = pq.ParquetFile(fs.open(f, block_size=1 << 20))
    for g in range(pf.num_row_groups):
      ids.update(pf.read_row_group(g, columns=['paper_id']).column('paper_id').to_pylist())
  common.write_json(Path(a.data) / 'paperscorer-vision' / 'ids.json', sorted(ids))
  print(f'FETCH paperscorer-vision ids {len(ids)} from {len(files)} files', flush=True)


def rows(a):
  _vero_images(a.data, a.items, common.load_protocol())
  _ps_vision(a.data, a.splits)


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest='cmd', required=True)
  p = sub.add_parser('model')
  p.add_argument('--dir', required=True)
  p = sub.add_parser('base')
  p.add_argument('--data', required=True)
  p = sub.add_parser('vision-ids')
  p.add_argument('--data', required=True)
  p = sub.add_parser('rows')
  p.add_argument('--data', required=True)
  p.add_argument('--items', required=True)
  p.add_argument('--splits', required=True)
  a = ap.parse_args(argv)
  dict(model=model, base=base, rows=rows, **{'vision-ids': vision_ids})[a.cmd](a)


if __name__ == '__main__':
  main()
