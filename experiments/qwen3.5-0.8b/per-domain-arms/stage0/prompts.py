"""Prompt text per domain and the chat rendering for Qwen3.5-0.8B (post-trained), in its own chat template.

An item's `content` is a list of parts: {"type": "text", "text": ...} or {"type": "image", "ref": {...}}; `system` is
optional. render() turns an item into the exact prompt string the engine gets, with the model's chat template
(qwen35_chat_template.jinja, a byte copy of the pinned snapshot's chat_template.jinja; sha256 in protocol.json) and
enable_thinking per mode. Images are rendered as <|vision_start|><|image_pad|><|vision_end|>; vLLM expands each
<|image_pad|> to the image's tokens from the multi_modal_data passed beside the prompt.

The rendering follows transformers' apply_chat_template (a sandboxed Jinja environment with trim_blocks and
lstrip_blocks); serving_check.py compares the two on the host.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEMPLATE_PATH = HERE / 'qwen35_chat_template.jinja'

BOXED_SUFFIX = 'Please reason step by step, and put your final answer within \\boxed{}.'
MC_SUFFIX = 'Answer with the letter of the correct option within \\boxed{}.'

# olmOCR's build_no_anchoring_v4_yaml_prompt (allenai/olmocr @ f7cfe4c2, olmocr/prompts/prompts.py), verbatim,
# including its spelling "LateX".
OLMOCR_PROMPT = (
    "Attached is one page of a document that you must process. "
    "Just return the plain text representation of this document as if you were reading it naturally. Convert equations to LateX and tables to HTML.\n"
    "If there are any figures or charts, label them with the following markdown syntax ![Alt text describing the contents of the figure](page_startx_starty_width_height.png)\n"
    "Return your output as markdown, with a front matter section on top specifying values for the primary_language, is_rotation_valid, rotation_correction, is_table, and is_diagram parameters."
)

# PaperScorer (zlab-princeton/PaperScorer @ 94f11102, paperprep/src/paper_anonymizer/core/constants.py), verbatim.
PS_SYSTEM = 'You are an expert academic reviewer tasked with evaluating research papers.'
PS_ICLR_PROMPT = ('I am giving you a paper. I want to predict its acceptance outcome at ICLR.\n'
                  ' - Your answer will either be: \\boxed{Accept} or \\boxed{Reject}\n'
                  ' - Note: ICLR generally has a ~30% acceptance rate')
PS_JOIN = ''   # the release's reconstruction.py build_text_row: f"{prompt}{row['content']}" (content carries its own
#               leading whitespace); this rebuilds the training data of the released PaperScorer models


def text(t):
  return {'type': 'text', 'text': t}


def math_content(problem):
  return [text(f'{problem.strip()}\n\n{BOXED_SUFFIX}')]


def mc_content(question, options):
  letters = [chr(ord('A') + i) for i in range(len(options))]
  body = question.strip() + '\n\n' + '\n'.join(f'({l}) {o}' for l, o in zip(letters, options))
  return [text(f'{body}\n\n{MC_SUFFIX}')]


def image_question_content(image_ref, question, suffix=BOXED_SUFFIX):
  q = question.strip()
  if suffix and not q.endswith(suffix):
    q = f'{q}\n{suffix}'
  return [{'type': 'image', 'ref': image_ref}, text(q)]


def ocr_content(image_ref):
  return [{'type': 'image', 'ref': image_ref}, text(OLMOCR_PROMPT)]


def ps_text_content(paper_text):
  return [text(PS_ICLR_PROMPT + PS_JOIN + paper_text)]


def ps_vision_content(paper_content, page_refs):
  """PaperScorer-Vision content: title + abstract + one '<image>' placeholder per page; each placeholder becomes an
  image part, in order. The placeholder count must equal the number of pages given."""
  pieces = paper_content.split('<image>')
  if len(pieces) - 1 != len(page_refs):
    raise ValueError(f'{len(pieces) - 1} <image> placeholders for {len(page_refs)} pages')
  parts = [text(PS_ICLR_PROMPT + PS_JOIN + pieces[0])] if pieces[0] else [text(PS_ICLR_PROMPT + PS_JOIN)]
  for ref, after in zip(page_refs, pieces[1:]):
    parts.append({'type': 'image', 'ref': ref})
    if after:
      parts.append(text(after))
  return parts


_ENV = None


def _template():
  global _ENV  # pylint: disable=global-statement
  if _ENV is None:
    from jinja2.ext import loopcontrols  # pylint: disable=import-outside-toplevel
    from jinja2.sandbox import ImmutableSandboxedEnvironment  # pylint: disable=import-outside-toplevel

    def raise_exception(message):
      raise ValueError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols])
    env.globals['raise_exception'] = raise_exception
    _ENV = env.from_string(TEMPLATE_PATH.read_text())
  return _ENV


def messages(item):
  msgs = []
  if item.get('system'):
    msgs.append({'role': 'system', 'content': item['system']})
  parts = []
  for p in item['content']:
    if p['type'] == 'image':
      parts.append({'type': 'image'})
    elif p['type'] == 'text':
      parts.append({'type': 'text', 'text': p['text']})
    else:
      raise ValueError(f"unknown content part {p['type']!r}")
  msgs.append({'role': 'user', 'content': parts})
  return msgs


def render(item, enable_thinking):
  return _template().render(messages=messages(item), add_generation_prompt=True, enable_thinking=bool(enable_thinking))


def image_refs(item):
  return [p['ref'] for p in item['content'] if p['type'] == 'image']
