"""Inputs of the base-scorer KL run over the RL-Zero step-233 behavior samples (eval/manifest-v1.json).

Prompts are those of the behavior sampling (rlzero-behavior-sampling, protocol v6; the code below is that run's protocol.py
unchanged, so the prompt ids staged here are byte-identical to the ones the samples were generated from). SETS lists what the
base model scores: the fork samples of both RL-Zero s233 checkpoints (4 keys each) and, for the self-check and the numerical
floor, the base model's own v6 samples (gsm8k, math500; old runtime, labeled cross-code).

Sampling-run protocol follows:

The protocol is the behavior sampling v6 of gemma4-behavior-sampling-east5-20261009 (manifest 2652159335ed...), unchanged:
- data: the normalized GSM8K test (sha eb8b5c1a...) and MATH-500 (sha 98804825...) files of every earlier Gemma 4 eval;
  the fixed 200 + 200 subset of that run (eval/subset.json, a verbatim copy, sha f263afa5...), in sorted index order;
- keys (the step-153 / v6 names): gsm8k and math500 (standard: the bare question; MATH-500 + the \\boxed suffix), gsm8k_rl
  and math500_rl (labeled RL-prompt variant: RL training system prompt, a blank line, the question);
- the SFT chat template (worker/chat-template.jinja, sha 6dff0dcb...), zero-shot, no system message;
- uid = {gsm8k: 1, math500: 2} * 100000 + dataset index, shared by the standard and RL variants and across checkpoints
  (common random numbers), as in v6.
build_prompts() renders and tokenizes (tokenizers library, no special tokens added); the TPU runner re-tokenizes with the
runtime transformers tokenizer and refuses any difference. Golds never leave the controller.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
TEMPLATE = EXPERIMENT / 'worker/chat-template.jinja'
SUBSET = HERE / 'subset.json'
SUBSET_SHA256 = 'f263afa5190007bc050280470a77b2da22b392363054d8212d0fd068815c32e6'
TOKENIZER_DIR = Path('/home/rebecca/gsm8k-distilled-6144-20260916/gemma/data/tokenizer')
DATA = {'gsm8k': (Path('/home/rebecca/gemma4-cot6144-eval-20260919/gsm8k.json'),
                  'eb8b5c1aca2d0e4fbc22c8dfc75de8830b5892e2e4efe81bcd628d6a93d4fff6'),
        'math500': (Path('/home/rebecca/gemma4-cot6144-eval-20260919/math500.json'),
                    '9880482538148ef54375f787ae4abec50eacfa999dd5a8745dd9e64f5c2f0efa')}
RENDERED = '<bos><|turn>user\n{content}<turn|>\n<|turn>model\n'
RL_SYSTEM = ('You are given a math problem. Solve it carefully. Put your reasoning between <reasoning> and </reasoning>. '
             'Then put only the final numerical answer between <answer> and </answer>.')
MATH_STD_SUFFIX = '\nPlease reason step by step, and put your final answer within \\boxed{}.'
DATASETS = ('gsm8k_rl', 'math500_rl', 'gsm8k', 'math500')   # the v6 rl0_233 key order (RL prompt first)
BASE = {'gsm8k': 'gsm8k', 'math500': 'math500', 'gsm8k_rl': 'gsm8k', 'math500_rl': 'math500'}
VARIANT = {'gsm8k': 'standard', 'math500': 'standard', 'gsm8k_rl': 'rl_training_system_prompt', 'math500_rl': 'rl_training_system_prompt'}
DATASET_CODE = {'gsm8k': 1, 'math500': 2}
BUDGET_CLASS = {ds: ds for ds in DATASETS}
CLASS_DATASETS = {ds: (ds,) for ds in DATASETS}
SAMPLES = 8
SEEDS = tuple(range(SAMPLES))


def sha256_file(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def subset():
  assert sha256_file(SUBSET) == SUBSET_SHA256, 'subset.json differs from the v6 subset'
  s = json.loads(SUBSET.read_text())
  for b in ('gsm8k', 'math500'):
    assert len(s[b]['indices']) == 200 and s[b]['indices'] == sorted(s[b]['indices'])
  return s


def uid(dataset, index):
  return DATASET_CODE[BASE[dataset]] * 100000 + int(index)


def load_datasets():
  """{key: [{index, subset_position, id, question, gold}]}: the subset rows, in sorted index order, per key."""
  s = subset()
  raw = {}
  for b, (path, want) in DATA.items():
    assert sha256_file(path) == want, f'{b}: normalized file hash differs from the manifest'
    raw[b] = json.loads(path.read_text())
  out = {}
  for ds in DATASETS:
    b = BASE[ds]
    out[ds] = [dict(index=i, subset_position=k, id=f'{b}-{i:04d}', question=raw[b][i]['question'], gold=raw[b][i]['answer'])
               for k, i in enumerate(s[b]['indices'])]
  return out


def user_content(dataset, question):
  if VARIANT[dataset] != 'standard':
    return RL_SYSTEM + '\n\n' + question
  return question + (MATH_STD_SUFFIX if BASE[dataset] == 'math500' else '')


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
  """Deterministic prompts document (no golds) and its bytes. Rows are keyed by dataset index."""
  datasets = datasets or load_datasets()
  tok = tokenizer()
  doc = dict(manifest='gemma4-26b-a4b-rlzero-behavior-sampling', template_sha256=sha256_file(TEMPLATE),
             tokenizer_json_sha256=sha256_file(TOKENIZER_DIR / 'tokenizer.json'), datasets={})
  for ds in DATASETS:
    items = []
    for r in datasets[ds]:
      prompt = render(user_content(ds, r['question']))
      ids = tok.encode(prompt, add_special_tokens=False).ids
      assert ids[0] == 2 and ids.count(2) == 1, (ds, r['index'], 'expected exactly one leading <bos>')
      items.append(dict(index=r['index'], subset_position=r['subset_position'], id=r['id'], uid=uid(ds, r['index']), prompt=prompt,
                        prompt_ids=ids))
    doc['datasets'][ds] = items
  body = json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
  return doc, body


# ---------------------------------------------------------------------------------------------------- scoring sets
SAMPLING_RUN = Path('/home/rebecca/gemma4-rlzero-behavior-sampling-20261023')
V6_RUN = Path('/home/rebecca/gemma4-behavior-sampling-east5-20261009')
V6_MANIFEST = '2652159335edb57dec2ce0459e4d8d830dd2c72c166d81da88f05f068803d43e'
GENERATORS = ('rl0b0_233', 'rl0_233')
FORK_SETS = tuple(f'{g}.{ds}' for g in GENERATORS for ds in DATASETS)
FLOOR_SETS = ('v6base.gsm8k', 'v6base.math500')
SETS = ('v6base.gsm8k',) + FORK_SETS + ('v6base.math500',)
SELF_CHECK_SET = 'v6base.gsm8k'


def set_dataset(set_key):
  return set_key.split('.', 1)[1]


def set_generator(set_key):
  return set_key.split('.', 1)[0]
