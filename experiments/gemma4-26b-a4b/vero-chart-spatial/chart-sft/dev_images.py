"""The chart dev set with its images, for the eval engines (step `cserve`, worker 0, once per region; staged as
chart/dev_images.py; needs Hugging Face read access, anonymous).

    python dev_images.py DEV_ROWS.parquet BUILDER.py OUT_DIR

DEV_ROWS.parquet  data/select_chart_sft.py's dev-rows.parquet (no images; every prompt_text ends with Vero's suffix).
BUILDER.py        data/build_sft_parquet.py as staged: its vero_image (the original image bytes from Vero-600k at the
                  row's pinned revision, one row group at a time) and its question rule (prompt_text without Vero's
                  suffix, stripped) are used, so the dev questions are asked exactly as the training rows were built.
OUT_DIR           must not exist or be empty. Gets dev-images.parquet (id, question, image{bytes}) in the dev file's
                  row order, and report.json (rows, the inputs' sha256, the output's sha256).
Every image is checked against the row's image_original_sha256 and opened with PIL. Prints the report as one line.
"""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys


def file_sha256(path):
  h = hashlib.sha256()
  with open(path, 'rb') as f:
    for chunk in iter(lambda: f.read(1 << 20), b''):
      h.update(chunk)
  return h.hexdigest()


def load_builder(path):
  spec = importlib.util.spec_from_file_location('build_sft_parquet', path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def question(row, builder):
  """The question as build_sft_parquet.text_example renders it (ValueError when the prompt lacks Vero's suffix)."""
  text = row['prompt_text']
  if not text.endswith(builder.VERO_SUFFIX):
    raise ValueError(f"dev row {row['id']}: prompt without the Vero suffix")
  q = text[:-len(builder.VERO_SUFFIX)].strip()
  if not q or builder.IMAGE_TOKEN in q:
    raise ValueError(f"dev row {row['id']}: empty question or an image token in it")
  return q


def build(rows, builder, fetch):
  """[{'id', 'question', 'image': {'bytes', 'path'}}] in the rows' order; fetch(row) gives the original image bytes.
  Rows are fetched in (vero_file, vero_row) order so each row group is read once."""
  from PIL import Image  # pylint: disable=import-outside-toplevel
  images = {}
  for row in sorted(rows, key=lambda r: (r['vero_file'], r['vero_row'])):
    raw = fetch(row)
    if hashlib.sha256(raw).hexdigest() != row['image_original_sha256']:
      raise ValueError(f"dev row {row['id']}: image sha256 differs from image_original_sha256")
    with Image.open(io.BytesIO(raw)) as im:
      im.convert('RGB').load()
    images[row['id']] = raw
  return [dict(id=r['id'], question=question(r, builder), image=dict(bytes=images[r['id']], path=None)) for r in rows]


def main(argv=None):
  argv = sys.argv[1:] if argv is None else argv
  if len(argv) != 3:
    print(__doc__, file=sys.stderr)
    return 2
  dev_path, builder_path, out = Path(argv[0]), Path(argv[1]), Path(argv[2])
  if out.exists() and any(out.iterdir()):
    raise SystemExit(f'{out} is not empty')
  out.mkdir(parents=True, exist_ok=True)
  import pyarrow as pa  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  builder = load_builder(builder_path)
  rows = pq.read_table(dev_path).to_pylist()
  if len({r['id'] for r in rows}) != len(rows):
    raise SystemExit('duplicate ids in the dev rows')
  from huggingface_hub import HfFileSystem  # pylint: disable=import-outside-toplevel
  fs, cache = HfFileSystem(token=False), {}          # a public dataset: never send a token
  records = build(rows, builder, lambda r: builder.vero_image(r, fs, cache))
  schema = pa.schema([('id', pa.string()), ('question', pa.string()),
                      ('image', pa.struct([('bytes', pa.binary()), ('path', pa.string())]))])
  pq.write_table(pa.Table.from_pylist(records, schema=schema), out / 'dev-images.parquet')
  report = dict(rows=len(records), dev_rows_sha256=file_sha256(dev_path), builder_sha256=file_sha256(builder_path),
                script_sha256=file_sha256(Path(__file__)), parquet_sha256=file_sha256(out / 'dev-images.parquet'),
                unique_images=len({hashlib.sha256(r['image']['bytes']).hexdigest() for r in records}))
  (out / 'report.json').write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
  print(json.dumps(report, sort_keys=True))
  return 0


if __name__ == '__main__':
  sys.exit(main())
