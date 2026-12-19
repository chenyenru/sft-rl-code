"""The common row schema, chat rendering, SFT targets, train order / sizes / A3 halves and the manifest of the
Qwen3.5-0.8B per-domain training data (build track D; interface notes in ../TRACK-D.md).

One parquet per (domain, size, arm part), plus dev and test, all with the columns of COLUMNS:

  id               the item's id in its source (math problem_id, SQaLe question_id, Vero row id, paper_id, ...)
  domain           math | sql | charts | paperscorer_vision (paperscorer_text only in the paired test set)
  split            train | dev | test
  bench            '' for train and dev; the benchmark name for test rows (math500, gsm8k_platinum, aime26, ...)
  order            position in the file's list, 0..len-1 (train: the hash order after filters; full.parquet of size N
                   holds train orders 0..N-1; in an a3_* file it is the position within that half, same relative order)
  group            the split group (never straddles dev and train; the A3 half alternates by it)
  half             train: 0 = the A3 SFT half, 1 = the A3 RL half; -1 for dev and test
  prompt           JSON: the chat messages, [{"role": "system"|"user", "content": [{"type": "text", "text": ...} |
                   {"type": "image", "image": <images[k]>}]}], images in the order of `images`
  prompt_think     the rendered prompt string, Qwen3.5's own chat template, enable_thinking=True (ends "<think>\\n")
  prompt_nothink   the same with enable_thinking=False (ends "<think>\\n\\n</think>\\n\\n")
  images           list of gs:// paths (rebecca_east5), the original image bytes; [] for text domains
  answer           the gold answer as a string (math answer, gold SQL, chart ground truth, Accept/Reject)
  grade            JSON: everything the domain's grader needs (graders.py), {"kind": ..., ...}
  trace            the teacher's reasoning ('' for answer-only domains)
  final            the teacher's final answer text after its reasoning (for answer-only domains: the gold answer in
                   the domain's answer format)
  sft_target_think    the completion to train on after prompt_think: trace + "\\n</think>\\n\\n" + final + "<|im_end|>"
  sft_target_nothink  non-thinking variant "final": the completion after prompt_nothink: final + "<|im_end|>" (the
                      trace is dropped; see TRACK-D.md, "Non-thinking targets")
  sft_target_nothink_trace  non-thinking variant "trace" (user 2026-12-18 "we need to try both"): the completion after
                      prompt_nothink: trace + "\n\n" + final + "<|im_end|>", the teacher's reasoning shown as the visible
                      answer after the template's empty think block (which ends prompt_nothink); equal to
                      sft_target_nothink when there is no trace (answer-only domains)
  prompt_tokens    tokens of the longer rendered prompt (think / nothink), with each image's one <|image_pad|>
                   replaced by its image tokens
  image_tokens     tokens of all images as the model sees them (stage-0 protocol image rule: cap at max_pixels, fit
                   to the fixed grid, smart_resize; one token per 32x32 block), already in prompt_tokens
  target_tokens_think, target_tokens_nothink, target_tokens_nothink_trace   tokens of the SFT targets (<|im_end|>
                   counted)
  n_samples        eval samples per item (dev and test); 0 for train
  source           the item's source / sub-source
  meta             JSON: anything else (difficulty, data_source, labels, truncation, ...)

The completions end at the EOS: prompt + completion equals the template's rendering of the conversation up to and
including the assistant turn's "<|im_end|>" (the template's newline after it is not part of the target). They are what Qwen3.5's template renders for an assistant turn after the generation prompt: the
template writes "<think>\\n" + reasoning + "\\n</think>\\n\\n" + content + "<|im_end|>" for the last turn, and its
generation prompt is "<think>\\n" (thinking) or "<think>\\n\\n</think>\\n\\n" (non-thinking). An answer-only target in
thinking mode is therefore "\\n</think>\\n\\n" + final + "<|im_end|>" (an empty think block). "<|im_end|>" is the EOS
special token (id 248046); the tokenizer maps the literal text to it.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE0 = HERE.parent / 'stage0'
if str(STAGE0) not in sys.path:
  sys.path.insert(0, str(STAGE0))
import common  # noqa: E402  (stage-0 split rule: split_groups, order_key, SALT)
import prompts  # noqa: E402  (the pinned chat template and the per-domain prompt text)

SCHEMA = 'qwen35-08b-per-domain-data-v2'   # v2 (2026-12-19): + sft_target_nothink_trace, target_tokens_nothink_trace
BUCKET = 'gs://rebecca_east5'
PREFIX = 'qwen35-08b-per-domain/data'
EOS = '<|im_end|>'
SIZES = (500, 1000, 2000, 4000)
DEV = 500
RESPONSE_CAP = 8192        # DESIGN.md "Response cap"; filter on the thinking target (the longer one)
PROMPT_CAP = 4096          # stage0 protocol max_prompt_tokens default
PARTS = ('full', 'a3_sft', 'a3_rl')   # full = A1 (SFT on all N) and A2 (RL on all N); a3_* = the two halves

COLUMNS = ('id', 'domain', 'split', 'bench', 'order', 'group', 'half', 'prompt', 'prompt_think', 'prompt_nothink',
           'images', 'answer', 'grade', 'trace', 'final', 'sft_target_think', 'sft_target_nothink',
           'sft_target_nothink_trace', 'prompt_tokens', 'image_tokens', 'target_tokens_think', 'target_tokens_nothink',
           'target_tokens_nothink_trace', 'n_samples', 'source', 'meta')
INT_COLUMNS = ('order', 'half', 'prompt_tokens', 'image_tokens', 'target_tokens_think', 'target_tokens_nothink',
               'target_tokens_nothink_trace', 'n_samples')


def gcs(*parts):
  return '/'.join([BUCKET, PREFIX] + [str(p).strip('/') for p in parts])


# ---- chat ----------------------------------------------------------------------------------------------------------

def stage0_item(content, system=None):
  """A stage-0 style item (prompts.render input) from content parts; image parts carry their path as the ref."""
  it = dict(content=content)
  if system:
    it['system'] = system
  return it


def messages_json(item):
  """The chat messages of an item, images as {"type": "image", "image": path}."""
  msgs = []
  if item.get('system'):
    msgs.append(dict(role='system', content=[dict(type='text', text=item['system'])]))
  parts = []
  for p in item['content']:
    if p['type'] == 'image':
      parts.append(dict(type='image', image=p['ref']))
    else:
      parts.append(dict(type='text', text=p['text']))
  msgs.append(dict(role='user', content=parts))
  return json.dumps(msgs, ensure_ascii=False)


def targets(trace, final):
  """(think, nothink) SFT completions; trace '' gives the empty think block of an answer-only target."""
  trace, final = (trace or '').strip(), final.strip()
  think = (trace + '\n' if trace else '\n') + '</think>\n\n' + final + EOS
  return think, final + EOS


def target_nothink_trace(trace, final):
  """The non-thinking "trace" variant after prompt_nothink: the reasoning as visible text, a blank line, the final
  answer. The template renders a non-thinking assistant turn as "<think>\n\n</think>\n\n" + content (that block
  ends prompt_nothink), so content = trace + "\n\n" + final. Without a trace it is the "final" variant."""
  trace, final = (trace or '').strip(), final.strip()
  if (trace and not final) or any(t in trace + final for t in ('<think>', '</think>')):
    raise ValueError('a trace without a final, or think tags the template would re-split')
  return (trace + '\n\n' + final if trace else final) + EOS


def split_r1(text):
  """DeepSeek-R1 output in the shared format ("reasoning\\n</think>\\n<answer>\\nfinal\\n</answer>", the OpenR1 SFT
  set) -> (trace, final). Raises on anything else."""
  if text.count('</think>') != 1:
    raise ValueError('expected exactly one </think>')
  trace, rest = text.split('</think>')
  trace = trace.strip()
  if trace.startswith('<think>'):
    trace = trace[len('<think>'):].strip()
  rest = rest.strip()
  if not (rest.startswith('<answer>') and rest.endswith('</answer>')) or rest.count('<answer>') != 1:
    raise ValueError('expected one <answer>...</answer> after </think>')
  return trace, rest[len('<answer>'):-len('</answer>')].strip()


def split_native(text):
  """A Qwen-style output "<think>\\nreasoning\\n</think>\\n\\nfinal" -> (trace, final)."""
  if text.count('</think>') != 1:
    raise ValueError('expected exactly one </think>')
  trace, final = text.split('</think>')
  trace = trace.strip()
  if trace.startswith('<think>'):
    trace = trace[len('<think>'):].strip()
  if '<think>' in trace:
    raise ValueError('nested <think>')
  return trace, final.strip()


class Tok:
  """Token counts with the pinned Qwen3.5 tokenizer (tokenizers >= 0.22)."""

  def __init__(self, path):
    from tokenizers import Tokenizer  # pylint: disable=import-outside-toplevel
    self.tok = Tokenizer.from_file(str(path))
    self.sha256 = common.sha256_file(path)

  def n(self, s):
    return len(self.tok.encode(s, add_special_tokens=False).ids)

  def n_batch(self, ss):
    return [len(e.ids) for e in self.tok.encode_batch(list(ss), add_special_tokens=False)]


def row(item, *, id, domain, split, order, group, half, answer, grade, trace, final, source, tok, meta=None,
        image_tokens=0, bench='', n_samples=0, images=()):  # pylint: disable=redefined-builtin
  """One schema row. item: stage-0 style (content parts, optional system); image parts' ref = their gs:// path."""
  p_think = prompts.render(item, enable_thinking=True)
  p_nothink = prompts.render(item, enable_thinking=False)
  t_think, t_nothink = targets(trace, final)
  t_trace = target_nothink_trace(trace, final)
  imgs = [p['ref'] for p in item['content'] if p['type'] == 'image']
  if list(images) and list(images) != imgs:
    raise ValueError(f'{id}: images out of order')
  return dict(id=str(id), domain=domain, split=split, bench=bench, order=int(order), group=str(group), half=int(half),
              prompt=messages_json(item), prompt_think=p_think, prompt_nothink=p_nothink, images=imgs,
              answer=str(answer), grade=json.dumps(grade, ensure_ascii=False, sort_keys=True), trace=trace or '',
              final=final, sft_target_think=t_think, sft_target_nothink=t_nothink, sft_target_nothink_trace=t_trace,
              prompt_tokens=max(tok.n(p_think), tok.n(p_nothink)) + int(image_tokens) - len(imgs),
              image_tokens=int(image_tokens),
              target_tokens_think=tok.n(t_think), target_tokens_nothink=tok.n(t_nothink),
              target_tokens_nothink_trace=tok.n(t_trace), n_samples=int(n_samples),
              source=str(source), meta=json.dumps(meta or {}, ensure_ascii=False, sort_keys=True))


# ---- train order, sizes, halves ------------------------------------------------------------------------------------

def assign_halves(rows):
  """rows in train order (each with 'group'): half = parity of the group's rank among the groups in that order, so a
  group lands in one half only and the halves nest across sizes (a prefix keeps every earlier assignment)."""
  rank = {}
  for r in rows:
    rank.setdefault(r['group'], len(rank))
    r['half'] = rank[r['group']] % 2
  return rows


def size_parts(rows, n):
  """{part: rows} of size n: the first n train rows (order < n) and its two halves. In a half file `order` is the
  row's position within that half (0..len-1, the train order kept), so every file's order is 0..len-1; the half of a
  smaller size is a prefix of the same half of a larger size."""
  sub = [r for r in rows if r['order'] < n]
  if len(sub) != n or sorted(r['order'] for r in sub) != list(range(n)):
    raise ValueError(f'size {n}: only {len(sub)} train rows')
  sub.sort(key=lambda r: r['order'])

  def half(h):
    return [dict(r, order=k) for k, r in enumerate(r for r in sub if r['half'] == h)]
  return dict(full=sub, a3_sft=half(0), a3_rl=half(1))


def renumber(rows):
  for k, r in enumerate(rows):
    r['order'] = k
  return rows


# ---- output -------------------------------------------------------------------------------------------------------

def write_parquet(path, rows):
  import pyarrow as pa  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  for r in rows:
    if set(r) != set(COLUMNS):
      raise ValueError(f'row {r.get("id")}: columns {sorted(set(r) ^ set(COLUMNS))} differ from the schema')
  schema = pa.schema([(c, pa.list_(pa.string()) if c == 'images' else pa.int64() if c in INT_COLUMNS else pa.string())
                       for c in COLUMNS])
  t = pa.Table.from_pylist([{c: r[c] for c in COLUMNS} for r in rows], schema=schema)
  tmp = path.with_suffix('.parquet.tmp')
  pq.write_table(t, tmp, compression='zstd')
  tmp.replace(path)
  return common.sha256_file(path)


VARIANTS = {
    'thinking': 'sft_target_think after prompt_think: trace + "\\n</think>\\n\\n" + final + "<|im_end|>"',
    'nonthinking_final': 'sft_target_nothink after prompt_nothink: final + "<|im_end|>" (trace dropped)',
    'nonthinking_trace': 'sft_target_nothink_trace after prompt_nothink: trace + "\\n\\n" + final + "<|im_end|>" '
                         '(the reasoning as visible text after the empty think block; user 2026-12-18 "we need to try '
                         'both"); equal to nonthinking_final for rows without a trace'}


def write_domain(out, domain, train_rows, dev_rows, tests, manifest, sizes=SIZES):
  """Writes OUT/<domain>/{train/n<N>/<part>.parquet, dev.parquet, test/<bench>.parquet, manifest.json}. train_rows
  in order with halves assigned. Returns the manifest (files: relative path -> sha256 and rows)."""
  out = Path(out) / domain
  files = {}

  def put(rel, rows):
    files[rel] = dict(sha256=write_parquet(out / rel, rows), rows=len(rows))

  sizes_out = {}
  for n in sizes:
    parts = size_parts(train_rows, n)
    for part, rows in parts.items():
      put(f'train/n{n}/{part}.parquet', rows)
    sizes_out[str(n)] = {p: len(v) for p, v in parts.items()}
    sizes_out[str(n)]['groups_in_both_halves'] = len({r['group'] for r in parts['a3_sft']} &
                                                      {r['group'] for r in parts['a3_rl']})
  put('dev.parquet', dev_rows)
  for bench, rows in tests.items():
    put(f'test/{bench}.parquet', rows)
  manifest = dict(manifest, schema=SCHEMA, domain=domain, sizes=sizes_out, files=files, variants=VARIANTS,
                  bucket_prefix=gcs(domain), salt=common.SALT, dev=len(dev_rows),
                  tests={b: len(v) for b, v in tests.items()},
                  ids_sha256=dict(train=_ids_sha(train_rows), dev=_ids_sha(dev_rows)))
  common.write_json(out / 'manifest.json', manifest)
  return manifest


def _ids_sha(rows):
  return hashlib.sha256('\n'.join(r['id'] for r in rows).encode()).hexdigest()


def lengths(rows, key):
  v = sorted(r[key] for r in rows)
  if not v:
    return {}
  return dict(mean=round(sum(v) / len(v), 1), p50=v[len(v) // 2], p95=v[int(len(v) * 0.95)], max=v[-1])


def image_tokens(w, h, protocol=None):
  """Tokens of one image of size w x h under the stage-0 protocol's image rule (cap at max_pixels, fit to the fixed
  grid, smart_resize): one per 32x32 block, without <|vision_start|>/<|vision_end|>."""
  import images  # pylint: disable=import-outside-toplevel  (stage0)
  p = (protocol or common.load_protocol())['image']
  cw, ch = images.capped_size(w, h, p['max_pixels'])
  g = images.grid_size(cw, ch, p.get('grid'))
  if g:
    cw, ch = g
  return images.qwen_image_tokens(cw, ch, p['processor'])
