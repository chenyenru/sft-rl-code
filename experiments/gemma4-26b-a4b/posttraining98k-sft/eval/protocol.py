"""Inputs and prompts of the PostTraining9.8k SFT eval (manifest v1 protocol), built on the controller.

- load_datasets(): the three pinned input files, hash-checked against manifest v1, as rows of
  {index, id, question, gold} in file order (all rows).
- render(question): the training chat template (worker/chat-template.jinja) applied to one user turn with the
  generation prompt; it must equal '<bos><|turn>user\\n{question}<turn|>\\n<|turn>model\\n' exactly.
- build_prompts(): rendered prompts and token ids (tokenizer.json via the `tokenizers` library, no special tokens
  added) for every dataset. The TPU runner re-tokenizes with the runtime's transformers tokenizer and refuses any
  difference. Golds never leave the controller.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
MANIFEST_V1 = HERE / 'manifest-v1.json'
MANIFEST_V2 = HERE / 'manifest-v2.json'
TEMPLATE = EXPERIMENT / 'worker/chat-template.jinja'
TOKENIZER_DIR = Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma/data/tokenizer')
RENDERED = '<bos><|turn>user\n{question}<turn|>\n<|turn>model\n'
DATASETS = ('heldout445', 'aime2024', 'aime2025')
BUDGET_CLASS = {'heldout445': 'heldout', 'aime2024': 'aime', 'aime2025': 'aime'}
CLASS_DATASETS = {'heldout': ('heldout445',), 'aime': ('aime2024', 'aime2025')}


def sha256_file(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_v1():
  return json.loads(MANIFEST_V1.read_text())


def load_datasets():
  """{dataset: [{index, id, question, gold}]} from the pinned files, verified against manifest v1."""
  import pyarrow.parquet as pq
  spec = manifest_v1()['datasets']
  out = {}
  for ds in DATASETS:
    s = spec[ds]
    path = Path(s['path'])
    assert sha256_file(path) == s['sha256'], f'{ds}: input file hash differs from manifest v1'
    f = s['fields']
    if path.suffix == '.parquet':
      raw = pq.read_table(path).to_pylist()
    else:
      raw = json.loads(path.read_text())
    rows = [dict(index=i, id=str(r.get(f.get('id', ''), i)) if f.get('id') else str(i), question=r[f['question']], gold=str(r[f['gold']]))
            for i, r in enumerate(raw)]
    assert len(rows) == s['rows'], (ds, len(rows), s['rows'])
    out[ds] = rows
  return out


def render(question):
  import jinja2
  env = jinja2.Environment(undefined=jinja2.StrictUndefined)

  def raise_exception(message):
    raise ValueError(message)
  env.globals['raise_exception'] = raise_exception
  text = env.from_string(TEMPLATE.read_text()).render(messages=[dict(role='user', content=question)], bos_token='<bos>',
                                                       add_generation_prompt=True)
  assert text == RENDERED.format(question=question), 'chat template render differs from the manifest form'
  return text


def tokenizer():
  from tokenizers import Tokenizer
  return Tokenizer.from_file(str(TOKENIZER_DIR / 'tokenizer.json'))


def build_prompts(datasets=None):
  """Deterministic prompts document (no golds) and its bytes."""
  datasets = datasets or load_datasets()
  tok = tokenizer()
  doc = dict(manifest='gemma4-26b-a4b-pt98k-sft-eval', template_sha256=sha256_file(TEMPLATE),
             tokenizer_json_sha256=sha256_file(TOKENIZER_DIR / 'tokenizer.json'), datasets={})
  for ds, rows in datasets.items():
    items = []
    for r in rows:
      prompt = render(r['question'])
      ids = tok.encode(prompt, add_special_tokens=False).ids
      assert ids[0] == 2 and ids.count(2) == 1, (ds, r['index'], 'expected exactly one leading <bos>')
      items.append(dict(index=r['index'], id=r['id'], prompt=prompt, prompt_ids=ids))
    doc['datasets'][ds] = items
  body = json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
  return doc, body
