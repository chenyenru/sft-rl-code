"""Inputs and prompts of the KL-off RL-Zero GSM8K held-out eval (eval/manifest-v1.json), built on the controller.

The protocol is the one every earlier Gemma 4 GSM8K held-out eval used (KL-on RL-Zero step 233:
gemma4-grpo-stopturn4096-fp32-eval-20261003 and its labeled RL-prompt variant -rlprompt-20261003):
- load_datasets(): GSM8K main test (openai/gsm8k @ 740312ad, 1,319 rows, source order), hash-checked, as rows of
  {index, id, question, gold} where gold is the numeric answer after '####' of the reference solution.
- two prompt variants of the same rows (one "dataset" each):
    gsm8k-rlprompt   the user turn is the RL training system prompt, a blank line, then the question (the labeled
                     variant of the KL-on eval; the prompt this checkpoint was trained with)
    gsm8k-standard   the user turn is the question verbatim (the standard protocol)
- MATH-500 (manifest v2, user 2026-10-23 "RL prompt only"): HuggingFaceH4/MATH-500@6e4ed1a2, the normalized file of every
  earlier Gemma 4 MATH-500 eval (sha 98804825...), 500 rows in source order, under the RL training prompt only:
    math500-rlprompt RL_SYSTEM, a blank line, then the problem (no \\boxed suffix), as the KL-on
                     gemma4-grpo-stopturn4096-fp32-math500-rlprompt-20261004 and the step-153 eval's math500_rl key
- render(content): the SFT/training chat template (worker/chat-template.jinja, sha256 6dff0dcb..., the file the KL-on
  eval used) applied to one user turn with the generation prompt; it must equal
  '<bos><|turn>user\\n{content}<turn|>\\n<|turn>model\\n' exactly.
- build_prompts(): rendered prompts and token ids (tokenizer.json via the `tokenizers` library, no special tokens added).
  The TPU runner re-tokenizes with the runtime's transformers tokenizer and refuses any difference. Golds never leave
  the controller.
"""
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
TEMPLATE = EXPERIMENT / 'worker/chat-template.jinja'
TOKENIZER_DIR = Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma/data/tokenizer')
GSM8K_TEST = Path('/home/rebecca/gemma3-4b-gsm8k-test-eval-20260911/dataset/main/test-00000-of-00001.parquet')
GSM8K_TEST_SHA256 = 'ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59'
RENDERED = '<bos><|turn>user\n{content}<turn|>\n<|turn>model\n'
# gsm8k_rl_messages.json SYSTEM_PROMPT with the tags of rl_gsm8k_gemma4_26b_a4b_common.yml, as in the KL-on RL-prompt eval
RL_SYSTEM = ('You are given a math problem. Solve it carefully. Put your reasoning between <reasoning> and </reasoning>. '
             'Then put only the final numerical answer between <answer> and </answer>.')
MATH500 = Path('/home/rebecca/gemma4-cot6144-eval-20260919/math500.json')
MATH500_SHA256 = '9880482538148ef54375f787ae4abec50eacfa999dd5a8745dd9e64f5c2f0efa'
DATASETS = ('gsm8k-rlprompt', 'gsm8k-standard', 'math500-rlprompt')
BUDGET_CLASS = {'gsm8k-rlprompt': 'rlprompt', 'gsm8k-standard': 'standard', 'math500-rlprompt': 'math500rl'}
CLASS_DATASETS = {'rlprompt': ('gsm8k-rlprompt',), 'standard': ('gsm8k-standard',), 'math500rl': ('math500-rlprompt',)}
ROWS = 1319
MATH_ROWS = 500


def sha256_file(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gold_number(answer):
  """The numeric gold of a GSM8K reference solution: the last '####' number, commas removed, as str(Decimal(...)) -- what
  the KL-on eval's numeric() returns for a reference."""
  m = re.findall(r'####\s*(-?[\d,]+(?:\.\d+)?)', answer)
  assert m, answer[-80:]
  return str(Decimal(m[-1].replace(',', '')))


def load_rows():
  import pyarrow.parquet as pq
  assert sha256_file(GSM8K_TEST) == GSM8K_TEST_SHA256, 'GSM8K test file hash differs from the manifest'
  raw = pq.read_table(GSM8K_TEST).to_pylist()
  assert len(raw) == ROWS, len(raw)
  return [dict(index=i, id=f'gsm8k-test-{i:04d}', question=r['question'], gold=gold_number(r['answer']), reference=r['answer'])
          for i, r in enumerate(raw)]


def load_math500():
  assert sha256_file(MATH500) == MATH500_SHA256, 'MATH-500 normalized file hash differs from the manifest'
  raw = json.loads(MATH500.read_text())
  assert len(raw) == MATH_ROWS and [int(r['index']) for r in raw] == list(range(MATH_ROWS))
  return [dict(index=i, id=r['unique_id'], question=r['question'], gold=r['answer'], level=r['level'], subject=r['subject'])
          for i, r in enumerate(raw)]


def load_datasets():
  """{dataset: [{index, id, question, gold, ...}]}: the 1,319 GSM8K rows under each GSM8K prompt variant, and MATH-500."""
  rows = load_rows()
  return {'gsm8k-rlprompt': rows, 'gsm8k-standard': rows, 'math500-rlprompt': load_math500()}


def user_content(dataset, question):
  if dataset in ('gsm8k-rlprompt', 'math500-rlprompt'):
    return RL_SYSTEM + '\n\n' + question
  assert dataset == 'gsm8k-standard', dataset
  return question


def render(content):
  import jinja2
  env = jinja2.Environment(undefined=jinja2.StrictUndefined)

  def raise_exception(message):
    raise ValueError(message)
  env.globals['raise_exception'] = raise_exception
  text = env.from_string(TEMPLATE.read_text()).render(messages=[dict(role='user', content=content)], bos_token='<bos>',
                                                       add_generation_prompt=True)
  assert text == RENDERED.format(content=content), 'chat template render differs from the manifest form'
  return text


def tokenizer():
  from tokenizers import Tokenizer
  return Tokenizer.from_file(str(TOKENIZER_DIR / 'tokenizer.json'))


def build_prompts(datasets=None):
  """Deterministic prompts document (no golds) and its bytes."""
  datasets = datasets or load_datasets()
  tok = tokenizer()
  doc = dict(manifest='gemma4-26b-a4b-rlzero-beta0-gsm8k-eval', template_sha256=sha256_file(TEMPLATE),
             tokenizer_json_sha256=sha256_file(TOKENIZER_DIR / 'tokenizer.json'), datasets={})
  for ds in DATASETS:
    items = []
    for r in datasets[ds]:
      prompt = render(user_content(ds, r['question']))
      ids = tok.encode(prompt, add_special_tokens=False).ids
      assert ids[0] == 2 and ids.count(2) == 1, (ds, r['index'], 'expected exactly one leading <bos>')
      items.append(dict(index=r['index'], id=r['id'], prompt=prompt, prompt_ids=ids))
    doc['datasets'][ds] = items
  body = json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
  return doc, body
