"""Image references of the stage-0 items, resolved on the TPU host from the data folder fetch.py fills.

    vero_row         DATA/vero_images/<original_sha256>.bin (the Vero-600k row's original image bytes, sha256 checked)
    parquet_image    a row's `image` struct bytes from a pinned parquet (ChartQA test: DATA/chartqa/<file>)
    pdf_page         DATA/<root>/pdfs/<pdf> page <page>, rendered with poppler's pdftoppm so the longest side is 1288 px
                     (olmOCR 2's target_longest_image_dim; olmocr/data/renderpdf.py's rule: resolution from pdfinfo's
                     MediaBox)
    ps_vision_page   DATA/paperscorer-vision/<paper_id>/<page>.png

Every image becomes RGB. All but pdf_page are then capped at protocol image.max_pixels (scaled down, BICUBIC). Then
every image is fitted to one of a few fixed grids (protocol image.grid; user 2026-12-18 'round image sizes to a small set of
fixed grids'): tpu-inference compiles its vision tower once per image shape, and free sizes made nearly every image a new
compile. to_grid scales the image to fit the grid (up or down, aspect kept), centred on white.
"""
import io
import math
import re
import subprocess
import tempfile
from pathlib import Path

OCR_LONGEST = 1288


def cap_pixels(im, max_pixels):
  from PIL import Image  # pylint: disable=import-outside-toplevel
  size = capped_size(im.size[0], im.size[1], max_pixels)
  return im if size == im.size else im.resize(size, Image.BICUBIC)


def _open(raw):
  from PIL import Image  # pylint: disable=import-outside-toplevel
  im = Image.open(io.BytesIO(raw))
  im.load()
  return im.convert('RGB')


def pdf_page_size(pdf, page):
  out = subprocess.run(['pdfinfo', '-f', str(page), '-l', str(page), '-box', '-enc', 'UTF-8', str(pdf)],
                       check=True, capture_output=True, text=True).stdout
  num = r'(-?[\d.]+)'
  m = re.search(rf'Page\s+{page}\s+MediaBox:\s+{num}\s+{num}\s+{num}\s+{num}', out)
  if not m:
    m = re.search(rf'MediaBox:\s+{num}\s+{num}\s+{num}\s+{num}', out)
  if not m:
    raise ValueError(f'{pdf}: no MediaBox for page {page}')
  x0, y0, x1, y1 = map(float, m.groups())
  return abs(x1 - x0), abs(y1 - y0)


def render_pdf_page(pdf, page, longest=OCR_LONGEST):
  w, h = pdf_page_size(pdf, page)
  dpi = longest * 72 / max(w, h)
  with tempfile.TemporaryDirectory() as d:
    stem = Path(d) / 'page'
    subprocess.run(['pdftoppm', '-png', '-f', str(page), '-l', str(page), '-r', f'{dpi}', '-singlefile', str(pdf),
                    str(stem)], check=True, capture_output=True)
    return _open((stem.with_suffix('.png')).read_bytes())


def smart_resize(height, width, factor=32, min_pixels=65536, max_pixels=16777216):
  """transformers' qwen2_vl smart_resize (the pinned snapshot's Qwen2VLImageProcessorFast: patch 16, merge 2, so factor
  32; min/max pixels = preprocessor_config size.shortest_edge / longest_edge)."""
  if max(height, width) / min(height, width) > 200:
    raise ValueError(f'aspect ratio of {width}x{height} exceeds 200')
  h_bar = round(height / factor) * factor
  w_bar = round(width / factor) * factor
  if h_bar * w_bar > max_pixels:
    beta = math.sqrt((height * width) / max_pixels)
    h_bar = max(factor, math.floor(height / beta / factor) * factor)
    w_bar = max(factor, math.floor(width / beta / factor) * factor)
  elif h_bar * w_bar < min_pixels:
    beta = math.sqrt(min_pixels / (height * width))
    h_bar = math.ceil(height * beta / factor) * factor
    w_bar = math.ceil(width * beta / factor) * factor
  return h_bar, w_bar


def qwen_image_tokens(width, height, processor=None):
  """Image tokens the model sees for an image of this size (one per 32x32 block after smart_resize)."""
  p = processor or {}
  f = p.get('factor', 32)
  h, w = smart_resize(height, width, f, p.get('min_pixels', 65536), p.get('max_pixels', 16777216))
  return (h // f) * (w // f)


def grid_size(width, height, grid):
  """(W, H) of the grid an image of this size is fitted to: the smallest area tier >= its area (the largest tier if none),
  the aspect nearest in log ratio; each side ceil to a multiple of 32, so the area is >= the tier and smart_resize leaves
  it unchanged."""
  if not grid:
    return None
  area = width * height
  tiers = sorted(grid['tiers_px'])
  a_t = next((t for t in tiers if t >= area), tiers[-1])
  r = width / height
  aspects = [float(n) / float(d) for n, d in (x.split(':') for x in grid['aspects'])]
  asp = min(aspects, key=lambda x: abs(math.log(r / x)))
  f = grid.get('factor', 32)
  return (max(f, math.ceil(math.sqrt(a_t * asp) / f) * f), max(f, math.ceil(math.sqrt(a_t / asp) / f) * f))


def to_grid(im, grid):
  """im fitted to its grid_size: scaled (BICUBIC) so it fits, aspect kept, centred on a white canvas."""
  from PIL import Image  # pylint: disable=import-outside-toplevel
  g = grid_size(im.size[0], im.size[1], grid)
  if g is None or g == im.size:
    return im
  gw, gh = g
  s = min(gw / im.size[0], gh / im.size[1])
  nw, nh = min(gw, max(1, round(im.size[0] * s))), min(gh, max(1, round(im.size[1] * s)))
  if (nw, nh) != im.size:
    im = im.resize((nw, nh), Image.BICUBIC)
  canvas = Image.new('RGB', (gw, gh), (255, 255, 255))
  canvas.paste(im, ((gw - nw) // 2, (gh - nh) // 2))
  return canvas


def capped_size(width, height, max_pixels):
  if width * height <= max_pixels:
    return width, height
  f = math.sqrt(max_pixels / (width * height))
  return max(1, int(width * f)), max(1, int(height * f))


class Resolver:
  def __init__(self, data_dir, protocol):
    self.data = Path(data_dir)
    self.max_pixels = protocol['image']['max_pixels']
    self.grid = protocol['image'].get('grid')
    self.ps_revision = protocol['domains']['paperscorer_vision']['source'].split('@')[1].split(',')[0].strip()
    self._parquet = {}

  def _parquet_bytes(self, ref):
    import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
    key = ref['file']
    if key not in self._parquet:
      self._parquet[key] = pq.read_table(self.data / 'chartqa' / key, columns=[ref.get('column', 'image')])
    v = self._parquet[key].column(ref.get('column', 'image'))[ref['row']].as_py()
    raw = v.get('bytes') if isinstance(v, dict) else v
    if not raw:
      raise ValueError(f'{key} row {ref["row"]}: no image bytes')
    return raw

  def source_sha(self, ref):
    """sha256 of the bytes an image is made from (for generation signatures)."""
    import hashlib  # pylint: disable=import-outside-toplevel
    kind = ref['kind']
    if kind == 'vero_row':
      return ref['original_sha256']
    if kind == 'parquet_image':
      return f"{hashlib.sha256((self.data / 'chartqa' / ref['file']).read_bytes()).hexdigest()}:{ref['row']}"
    if kind == 'pdf_page':
      p = self.data / ref['root'] / 'pdfs' / ref['pdf']
      return f"{hashlib.sha256(p.read_bytes()).hexdigest()}:{ref['page']}:{OCR_LONGEST}"
    if kind == 'ps_vision_page':
      return self._ps_page(ref)[1]
    raise ValueError(f'unknown image ref kind {kind!r}')

  def _ps_page(self, ref):
    """(bytes, sha256) of a PaperScorer page, checked against the sha256 fetch.py recorded in index.json."""
    import hashlib  # pylint: disable=import-outside-toplevel
    import json  # pylint: disable=import-outside-toplevel
    if not hasattr(self, '_ps_index'):
      self._ps_index = json.loads((self.data / 'paperscorer-vision' / 'index.json').read_text())
    entry = self._ps_index[ref['paper_id']]
    if entry.get('revision') != self.ps_revision:
      raise ValueError(f"{ref['paper_id']}: page index is not from the pinned PaperScorer-Vision revision")
    want = entry['sha256'][ref['page']]
    raw = (self.data / 'paperscorer-vision' / ref['paper_id'] / f"{ref['page']}.png").read_bytes()
    if hashlib.sha256(raw).hexdigest() != want:
      raise ValueError(f"{ref['paper_id']} page {ref['page']}: bytes differ from the fetched page")
    return raw, want

  def __call__(self, ref):
    im = self._resolve(ref)
    out = to_grid(im, self.grid)
    if self.grid and smart_resize(out.size[1], out.size[0]) != (out.size[1], out.size[0]):
      raise ValueError(f'grid {out.size} is not a fixed point of smart_resize')
    return out

  def _resolve(self, ref):
    kind = ref['kind']
    if kind == 'vero_row':
      p = self.data / 'vero_images' / f"{ref['original_sha256']}.bin"
      raw = p.read_bytes()
      import hashlib  # pylint: disable=import-outside-toplevel
      if hashlib.sha256(raw).hexdigest() != ref['original_sha256']:
        raise ValueError(f'{p}: sha256 differs')
      return cap_pixels(_open(raw), self.max_pixels)
    if kind == 'parquet_image':
      return cap_pixels(_open(self._parquet_bytes(ref)), self.max_pixels)
    if kind == 'pdf_page':
      return render_pdf_page(self.data / ref['root'] / 'pdfs' / ref['pdf'], ref['page'])
    if kind == 'ps_vision_page':
      return cap_pixels(_open(self._ps_page(ref)[0]), self.max_pixels)
    raise ValueError(f'unknown image ref kind {kind!r}')
