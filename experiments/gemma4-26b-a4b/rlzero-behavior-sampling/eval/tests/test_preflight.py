"""Preflight of the RL-Zero step-233 behavior sampling (run with the supervisor venv: pytest eval/tests)."""
import ast
import hashlib
import json
from pathlib import Path
import sys

EV = Path(__file__).resolve().parents[1]
REPO = EV.parents[3]
sys.path.insert(0, str(EV))
import protocol  # noqa: E402
import score  # noqa: E402

MANIFEST = json.loads((EV / 'manifest-v1.json').read_text())
V6 = Path('/home/rebecca/gemma4-behavior-sampling-east5-20261009')
RLVR = Path('/home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020/controller.py')
# protocol.prompt_hash of the v6 run's rl0_233 shards (npz meta_json, read 2026-10-23 from the us-east5 bucket)
V6_PROMPT_HASH = {'gsm8k_rl': 'd7dbcac25a460be3', 'math500_rl': '7e0994ea19657037', 'gsm8k': '1c1da75410a99630', 'math500': '1e6dce844b901dc0'}


def test_manifest_sha_file():
  assert hashlib.sha256((EV / 'manifest-v1.json').read_bytes()).hexdigest() == (EV / 'manifest-v1.sha256').read_text().split()[0]


def test_pins():
  for rel, want in MANIFEST['evaluator']['files'].items():
    assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == want, rel
  for rel, want in MANIFEST['evaluator']['maxtext_file_sha256'].items():
    assert hashlib.sha256((REPO / 'third_party/maxtext/src/maxtext' / rel).read_bytes()).hexdigest() == want, rel
  for path, want in MANIFEST['inputs_sha256'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == want, path


def test_prompts_are_v6():
  doc, body = protocol.build_prompts()
  assert hashlib.sha256(body).hexdigest() == MANIFEST['prompts']['sha256']
  for ds, want in V6_PROMPT_HASH.items():
    assert MANIFEST['datasets'][ds]['prompt_hash'].startswith(want), ds
  v6 = json.loads((V6 / 'manifest/protocol-v6.json').read_text())
  assert v6['prompt']['rl_system_prompt'] == protocol.RL_SYSTEM and v6['prompt']['math500_standard_suffix'] == protocol.MATH_STD_SUFFIX
  assert v6['subset']['sha256'] == protocol.SUBSET_SHA256 == hashlib.sha256((V6 / 'manifest/subset.json').read_bytes()).hexdigest()
  assert v6['decoding']['sample_seeds'] == MANIFEST['decoding']['sample_seeds'] and v6['decoding']['temperature'] == 1
  assert max(len(x['prompt_ids']) for d in doc['datasets'].values() for x in d) <= 2048


def test_fork_module_is_v6_patch():
  old = (V6 / 'behavior_sampling.py').read_text()
  new = (REPO / 'third_party/maxtext/src/maxtext/inference/behavior_sampling.py').read_text()
  body = lambda t: t[t.index('import functools'):].replace("PATCH_VERSION = 'behavior-sampling-v6-fork'  # method unchanged from v6; see the module docstring",
                                                           "PATCH_VERSION = 'behavior-sampling-v6'")
  assert body(old) == body(new)


def _fn(path, name):
  fn = next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.FunctionDef) and n.name == name)
  b = fn.body[1:] if isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], 'value', None), ast.Constant) else fn.body
  return [ast.dump(n) for n in b], ast.dump(fn.args)


def test_pool_choice_verbatim():
  assert _fn(EV / 'supervisor.py', 'pool_choice') == _fn(RLVR, 'pool_choice')


def test_units_uids_and_scoring():
  import supervisor  # pylint: disable=import-outside-toplevel
  for ds in protocol.DATASETS:
    u = supervisor.units(ds)
    assert len(u) == 100 and sum(len(x['indexes']) for x in u) == 200
  assert supervisor.units('gsm8k')[0]['indexes'] == [9, 11]
  assert protocol.uid('gsm8k_rl', 9) == protocol.uid('gsm8k', 9) == 100009 and protocol.uid('math500', 3) == 200003
  rows = protocol.load_datasets()
  g = rows['gsm8k'][0]
  r = score.score_row(dict(dataset='gsm8k', text='... #### ' + score.numeric(g['gold']), finish_reason='stop'), g['gold'])
  assert r['primary']['correct']
  m = rows['math500'][0]
  mv = score.MathVerify()
  try:
    std = score.score_row(dict(dataset='math500', text='so \\boxed{' + m['gold'] + '}', finish_reason='stop', generated_tokens=5), m['gold'], mv)
    rl = score.score_row(dict(dataset='math500_rl', text='<answer>' + m['gold'] + '</answer>', finish_reason='stop'), m['gold'], mv)
    rl_no_tag = score.score_row(dict(dataset='math500_rl', text='so \\boxed{' + m['gold'] + '}', finish_reason='stop'), m['gold'], mv)
  finally:
    mv.close()
  assert std['primary']['correct'] and rl['primary']['correct'] and rl_no_tag['primary']['correct']
  s = score.sampling_summary([dict(r, index=i // 8, sample=i % 8) for i, r in enumerate([std] * 8 + [dict(std, primary=dict(std['primary'], correct=False))] * 8)])
  assert s['pass_at_8'] == 1 and s['pass_at_1'] == 0.5 and s['questions'] == 2
