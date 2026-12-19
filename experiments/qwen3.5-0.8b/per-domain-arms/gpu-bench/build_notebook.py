"""Build stage0_bench_gpu.ipynb from cells.py and a packed copy of ../stage0 (the code the notebook runs).

    python3 build_notebook.py [--check]

The stage-0 files the benchmark path needs, plus third_party/olmocr and third_party/vero_chartqa, go into one gzip tar
(sorted names, zero mtimes and owners, so the same files give the same bytes), base64 in the notebook's "[blob]" cell,
with each file's sha256. --check exits 1 if the notebook on disk differs from what this would write (the stage-0 code
or cells.py changed since the last build).
"""
import base64
import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE0 = HERE.parent / 'stage0'
OUT = HERE / 'stage0_bench_gpu.ipynb'
MODULES = ['common.py', 'fetch.py', 'gate.py', 'gen.py', 'images.py', 'items.py', 'loops.py', 'ocrtests.py',
           'prompts.py', 'score.py', 'splits.py', 'tpu_presence.py', 'protocol.json', 'qwen35_chat_template.jinja']
THIRD_PARTY = ['third_party/olmocr', 'third_party/vero_chartqa']


def code_files():
  names = list(MODULES)
  for d in THIRD_PARTY:
    names += [str(p.relative_to(STAGE0)) for p in sorted((STAGE0 / d).rglob('*'))
              if p.is_file() and '__pycache__' not in p.parts]
  return {n: (STAGE0 / n).read_bytes() for n in sorted(names)}


def pack(files):
  raw = io.BytesIO()
  with gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as gz, tarfile.open(fileobj=gz, mode='w') as tf:
    for name, data in files.items():
      info = tarfile.TarInfo(name)
      info.size, info.mode, info.mtime = len(data), 0o644, 0
      tf.addfile(info, io.BytesIO(data))
  return raw.getvalue()


def blob_cell(files):
  b64 = base64.b64encode(pack(files)).decode()
  lines = [b64[i:i + 120] for i in range(0, len(b64), 120)]
  shas = '\n'.join(f'    "{n}": "{hashlib.sha256(d).hexdigest()}",' for n, d in files.items())
  return f'''# The stage-0 code (experiments/qwen3.5-0.8b/per-domain-arms/stage0) and the third-party code it runs: olmOCR-Bench's
# unit tests (allenai/olmocr @ f7cfe4c2, Apache-2.0) and the lmms-eval ChartQA rule. Byte copies, packed as a gzip tar;
# every file is checked against its sha256 below.
import base64
import hashlib
import io
import sys
import tarfile

CODE = WORK / "stage0"
CODE_FILES = {{
{shas}
}}
CODE_BLOB = """
{chr(10).join(lines)}
"""
if CODE.is_symlink():
    raise ValueError(f"{{CODE}} is a symlink; point WORK at a folder of its own")
CODE.mkdir(parents=True, exist_ok=True)
ROOT = CODE.resolve()
with tarfile.open(fileobj=io.BytesIO(base64.b64decode("".join(CODE_BLOB.split()))), mode="r:gz") as tf:
    for m in tf.getmembers():
        if not m.isfile() or m.name not in CODE_FILES:
            raise ValueError(f"unexpected entry {{m.name!r}} in the packed code")
        dst = CODE
        for part in Path(m.name).parts[:-1]:   # every folder on the way is a real folder inside CODE
            dst = dst / part
            if dst.is_symlink():
                raise ValueError(f"{{dst}} is a symlink; remove {{CODE}} and rerun")
            dst.mkdir(exist_ok=True)
        dst = dst / Path(m.name).name
        if dst.is_symlink() or dst.exists():
            dst.unlink()   # a new file, never a write through an existing link
        dst.write_bytes(tf.extractfile(m).read())
bad = [p for p, h in CODE_FILES.items() if hashlib.sha256((CODE / p).read_bytes()).hexdigest() != h]
if bad:
    raise ValueError(f"unpacked files differ from their sha256: {{bad}}")
# CODE first on sys.path, and no copy unpacked earlier in this kernel (another WORK) or its third-party folders
_Q35_CODES = set(globals().get("_Q35_CODES", set())) | {{str(CODE), str(ROOT)}}
sys.path[:] = [p for p in sys.path if not any(p == c or p.startswith(c + "/") for c in _Q35_CODES)]
sys.path.insert(0, str(CODE))
# Load these from CODE even if the kernel already holds a module of the same name (another package's `common`, or an
# older copy of this notebook's code)
STAGE0_MODULES = ["common", "fetch", "gate", "gen", "images", "items", "loops", "ocrtests", "prompts", "score",
                  "splits", "tpu_presence"]
for name in list(sys.modules):
    if name in STAGE0_MODULES or name.split(".")[0] in ("olmocr", "lmms_eval"):
        del sys.modules[name]
import common, fetch, gate, gen, images, items as items_mod, ocrtests, prompts, score, splits  # noqa: E401,E402
# the graders the chosen domains use, loaded now so a wrong copy (an installed package of the same name) stops here
_graders = ([score._chartqa_utils()] if "charts" in DOMAINS else []) + ([ocrtests._olmocr()] if "ocr" in DOMAINS else [])
for mod in [common, fetch, gate, gen, images, items_mod, ocrtests, prompts, score, splits] + _graders:
    if ROOT not in Path(mod.__file__).resolve().parents:
        raise ImportError(f"{{mod.__name__}} loaded from {{mod.__file__}}, not {{ROOT}} (an installed package of "
                          f"the same name? uninstall it from this environment)")
PROTO = common.load_protocol()
print(f"{{len(CODE_FILES)}} files in {{CODE}}; protocol {{PROTO['schema']}}; "
      f"model {{PROTO['model']['repo']}} @ {{PROTO['model']['revision'][:8]}}")'''


def parse_cells(text):
  """[(kind, source)] from cells.py: kind is 'markdown', 'code' or 'blob'. Lines before the first marker are dropped."""
  cells, kind, buf = [], None, []
  for line in text.splitlines():
    if line.startswith('# %%'):
      if kind:
        cells.append((kind, buf))
      tag = line[4:].strip()
      kind, buf = {'': 'code', '[markdown]': 'markdown', '[blob]': 'blob'}[tag], []
    elif kind:
      buf.append(line)
  if kind:
    cells.append((kind, buf))
  out = []
  for kind, lines in cells:
    while lines and not lines[-1].strip():
      lines.pop()
    while lines and not lines[0].strip():
      lines.pop(0)
    if kind == 'markdown':
      lines = [l[2:] if l.startswith('# ') else l.lstrip('#') for l in lines]
    out.append((kind, '\n'.join(lines)))
  return out


def notebook(cells, files):
  nb_cells = []
  for k, (kind, src) in enumerate(cells):
    if kind == 'blob':
      kind, src = 'code', blob_cell(files)
    lines = src.split('\n')
    source = [l + '\n' for l in lines[:-1]] + [lines[-1]]
    cell = dict(cell_type=kind, id=f'cell-{k:02d}', metadata={}, source=source)
    if kind == 'code':
      cell.update(execution_count=None, outputs=[])
    nb_cells.append(cell)
  meta = dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
              language_info=dict(name='python'))
  return json.dumps(dict(cells=nb_cells, metadata=meta, nbformat=4, nbformat_minor=5), indent=1,
                    ensure_ascii=False) + '\n'


def main():
  text = notebook(parse_cells((HERE / 'cells.py').read_text()), code_files())
  if '--check' in sys.argv:
    same = OUT.exists() and OUT.read_text() == text
    print('notebook is current' if same else 'notebook DIFFERS from cells.py + stage0; rebuild it')
    sys.exit(0 if same else 1)
  OUT.write_text(text)
  print(f'{OUT} {len(text) // 1024} KiB, {len(code_files())} packed files')


if __name__ == '__main__':
  main()
