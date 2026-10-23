"""Preflight of the base-scorer KL run (run with the supervisor venv: pytest eval/tests)."""
import ast
import hashlib
import json
from pathlib import Path
import sys

EV = Path(__file__).resolve().parents[1]
REPO = EV.parents[3]
sys.path.insert(0, str(EV))
import protocol  # noqa: E402

MANIFEST = json.loads((EV / 'manifest-v1.json').read_text())
SAMPLING_EV = REPO / 'experiments/gemma4-26b-a4b/rlzero-behavior-sampling/eval'
RLVR = Path('/home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020/controller.py')


def test_manifest_sha_and_pins():
  assert hashlib.sha256((EV / 'manifest-v1.json').read_bytes()).hexdigest() == (EV / 'manifest-v1.sha256').read_text().split()[0]
  for rel, want in MANIFEST['evaluator']['files'].items():
    assert hashlib.sha256((REPO / rel).read_bytes()).hexdigest() == want, rel
  for rel, want in MANIFEST['evaluator']['maxtext_file_sha256'].items():
    assert hashlib.sha256((REPO / 'third_party/maxtext/src/maxtext' / rel).read_bytes()).hexdigest() == want, rel


def test_prompts_identical_to_sampling_run():
  _, body = protocol.build_prompts()
  smp = json.loads((SAMPLING_EV / 'manifest-v1.json').read_text())
  assert hashlib.sha256(body).hexdigest() == MANIFEST['prompts']['sha256'] == smp['prompts']['sha256']


def _fn(path, name):
  fn = next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.FunctionDef) and n.name == name)
  b = fn.body[1:] if isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], 'value', None), ast.Constant) else fn.body
  return [ast.dump(n) for n in b], ast.dump(fn.args)


def test_pool_choice_verbatim():
  assert _fn(EV / 'supervisor.py', 'pool_choice') == _fn(RLVR, 'pool_choice')


def test_units_and_kl_summary():
  import supervisor  # pylint: disable=import-outside-toplevel
  u = supervisor.units(protocol.SELF_CHECK_SET)
  assert u[0]['indexes'] == [9] and sum(len(x['indexes']) for x in u) == 200
  for s in protocol.FORK_SETS:
    assert sum(len(x['indexes']) for x in supervisor.units(s)) == 200
  rows = [dict(index=0, sample=0, tokens=10, sum_logp=-12.0, sum_logp_generator=-10.0, correct=True, stopped=True),
          dict(index=0, sample=1, tokens=30, sum_logp=-36.0, sum_logp_generator=-30.0, correct=False, stopped=False)]
  k = supervisor.kl_summary(rows)
  assert k['all']['kl_per_token'] == 0.2 and k['correct']['samples'] == 1 and k['truncated']['kl_per_token'] == 0.2


def test_v6_base_refs_are_same_region_and_complete():
  for ds in ('gsm8k', 'math500'):
    refs = [r for r in (json.loads(f.read_text()) for f in sorted((protocol.V6_RUN / 'results/base' / ds).glob('q*.ref.json'))) if 'uri' in r]
    assert {r['bucket'] for r in refs} == {'rebecca_east5'} and all(r['uri'].startswith('gs://rebecca_east5/') for r in refs)
    assert sorted(q for r in refs for q in r['indexes']) == protocol.subset()[ds]['indices']
    assert {r['manifest_hash'] for r in refs} == {protocol.V6_MANIFEST}
