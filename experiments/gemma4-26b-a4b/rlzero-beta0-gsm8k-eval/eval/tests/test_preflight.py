"""Preflight of the KL-off RL-Zero GSM8K eval (run on the controller with the supervisor's venv: pytest eval/tests)."""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys

EV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EV))
import protocol  # noqa: E402
import score  # noqa: E402

MANIFEST = json.loads((EV / 'manifest-v2.json').read_text())
RLVR = Path('/home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020/controller.py')
KL_ON_WORKER = Path('/home/rebecca/gemma4-grpo-stopturn4096-fp32-eval-rlprompt-20261003/worker.py')


def canon(v):
  return hashlib.sha256(json.dumps(v, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def test_manifest_sha_file():
  want = (EV / 'manifest-v2.sha256').read_text().split()[0]
  assert hashlib.sha256((EV / 'manifest-v2.json').read_bytes()).hexdigest() == want


def test_evaluator_files_and_inputs_pinned():
  repo = EV.parents[3]
  for rel, want in MANIFEST['evaluator']['files'].items():
    assert hashlib.sha256((repo / rel).read_bytes()).hexdigest() == want, rel
  for rel, want in MANIFEST['evaluator']['maxtext_file_sha256'].items():
    assert hashlib.sha256((repo / 'third_party/maxtext/src/maxtext' / rel).read_bytes()).hexdigest() == want, rel
  for path, want in MANIFEST['inputs_sha256'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == want, path


def test_prompts_match_manifest_and_kl_on_protocol():
  doc, body = protocol.build_prompts()
  assert hashlib.sha256(body).hexdigest() == MANIFEST['prompts']['sha256']
  # the KL-on standard eval recorded prompt_hash = canonical(list of rendered prompts)
  ref = json.loads(Path('/home/rebecca/gemma4-grpo-stopturn4096-fp32-eval-rlprompt-20261003/reference/gsm8k/protocol.json').read_text())
  assert canon([x['prompt'] for x in doc['datasets']['gsm8k-standard']]) == ref['prompt_hash']
  assert ref['template_sha256'] == MANIFEST['prompt']['template_sha256']
  rl = doc['datasets']['gsm8k-rlprompt'][0]['prompt']
  assert rl.startswith('<bos><|turn>user\nYou are given a math problem.') and rl.endswith('<turn|>\n<|turn>model\n')
  src = KL_ON_WORKER.read_text()
  assert f"RL_SYSTEM='{protocol.RL_SYSTEM}'" in src and "content=RL_SYSTEM+'\\n\\n'+x['question']" in src
  assert max(len(x['prompt_ids']) for ds in doc['datasets'].values() for x in ds) <= MANIFEST['engine']['max_prefill_predict_length']


def test_numeric_is_verbatim_from_kl_on_worker():
  src = KL_ON_WORKER.read_text()
  m = re.search(r"def numeric\(text\):\n matches=(.*)\n", src)
  assert m
  old_expr = m.group(1)
  ns = {}
  exec('import re\nfrom decimal import Decimal, InvalidOperation\ndef numeric(text):\n matches=' + old_expr +
       "\n try:return str(Decimal(matches[-1].replace(',',''))) if matches else None\n except InvalidOperation:return None\n", ns)
  samples = ['#### 1,234', 'so \\boxed{42}.', 'The answer is 7. Then 8', 'no number', '<answer>18</answer>', '#### -3.50', '1,2,3', '\\boxed{ 5 } #### 6']
  for s in samples:
    assert ns['numeric'](s) == score.numeric(s), s


def test_gold_and_scoring():
  rows = protocol.load_rows()
  assert len(rows) == 1319 and rows[0]['gold'] == '18'
  r = score.score_row(dict(text='<reasoning>16-3-4=9, 9*2=18</reasoning>\n<answer>18</answer>', finish_reason='stop'), '18')
  assert r['primary']['correct'] and r['diagnostics']['format_ok'] and r['diagnostics']['answer_tag_correct']
  r = score.score_row(dict(text='The answer is 18. The answer is 18. The answer is 1', finish_reason='length'), '18')
  assert not r['primary']['correct'] and r['diagnostics']['truncated']


def test_layouts_and_pdbs():
  for acc, lay in MANIFEST['engine']['layouts'].items():
    devices = lay['hosts'] * lay['local_devices']
    assert lay['fsdp'] * lay['ep'] * lay['tp'] == devices, acc
    for bc, pdbs in lay['pdbs'].items():
      for x in pdbs:
        batch = int(x * devices)
        assert batch == x * devices and batch % (lay['fsdp'] * lay['ep']) == 0, (acc, bc, x)
  assert set(MANIFEST['capacity']['pool_accelerators']) <= set(MANIFEST['engine']['layouts'])
  assert any('load_parameters_subtree=base' in o for o in MANIFEST['checkpoints'][0]['restore_overrides'])


def _function_body(path, name):
  tree = ast.parse(path.read_text())
  fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
  body = fn.body[1:] if isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], 'value', None), ast.Constant) else fn.body
  return [ast.dump(n) for n in body], ast.dump(fn.args)


def test_pool_choice_verbatim_from_rlvr_controller():
  assert _function_body(EV / 'supervisor.py', 'pool_choice') == _function_body(RLVR, 'pool_choice')


def test_pool_choice_top_priority():
  ns = {}
  src = (EV / 'supervisor.py').read_text()
  start = src.index('def pool_choice(')
  exec(src[start:src.index('# --- end verbatim')], dict(POOL_FRESH=1800), ns)
  pc = ns['pool_choice']
  pri = ['EVAL', 'SFT', 'A', 'B', 'C']
  ready = [('five:1', 'v6e-32'), ('v6e64', 'v6e-64')]
  alive = set(pri)
  intents = {'EVAL': dict(at=100, waiting=True, usable=['v6e-32'], skip=[]),
             'SFT': dict(at=100, waiting=True, usable=['v6e-32'], skip=[]),
             'B': dict(at=100, waiting=True, usable=['v6e-64', 'v6e-32'], skip=[])}
  assert pc('EVAL', pri, intents, ready, 200, alive) == 'five:1'
  assert pc('SFT', pri, intents, ready, 200, alive) is None          # the eval holds the v6e-32 back
  assert pc('B', pri, intents, ready, 200, alive) is None            # SFT (waiting, usable v6e-32) holds B back too
  intents['SFT']['waiting'] = False
  assert pc('B', pri, intents, [('v6e64', 'v6e-64')], 200, alive) == 'v6e64'  # the eval cannot use the v6e-64


def test_units_and_jobs():
  import supervisor  # noqa: F401  pylint: disable=import-outside-toplevel
  assert supervisor.MANIFEST['version'] == 2 and len(supervisor.units('math500rl')) == 63
  u = supervisor.units('rlprompt')
  assert len(u) == 165 and u[0]['indexes'] == list(range(8)) and u[-1]['indexes'] == list(range(1312, 1319))
  assert supervisor.inspection_unit('standard') == 'gsm8k-standard-0000'


def test_math500_rlprompt():
  rows = protocol.load_math500()
  assert len(rows) == 500 and rows[0]['gold'] == '\\left( 3, \\frac{\\pi}{2} \\right)'
  doc, _ = protocol.build_prompts()
  p0 = doc['datasets']['math500-rlprompt'][0]['prompt']
  assert p0 == protocol.render(protocol.RL_SYSTEM + '\n\n' + rows[0]['question']) and 'boxed' not in p0
  src = Path('/home/rebecca/gemma4-sft80-rlvr-step153-eval-20261004/worker.py').read_text()
  assert "_tags=re.findall(r'<answer>(.*?)</answer>',text,flags=re.S);scored=('$\\\\boxed{'+_tags[-1].strip()+'}$') if _tags else text" in src
  assert score.math_scored_text('x <answer> 5 </answer> y <answer>(3, \\frac{\\pi}{2})</answer>') == '$\\boxed{(3, \\frac{\\pi}{2})}$'
  assert hashlib.sha256(score.MATHVERIFY_WORKER.read_bytes()).hexdigest().startswith('4ecfefae')
  mv = score.MathVerify()
  try:
    good = score.score_row(dict(dataset='math500-rlprompt', text='<reasoning>r</reasoning><answer>\\left( 3, \\frac{\\pi}{2} \\right)</answer>', finish_reason='stop'), rows[0]['gold'], mv)
    bad = score.score_row(dict(dataset='math500-rlprompt', text='<answer>7</answer>', finish_reason='stop'), rows[0]['gold'], mv)
  finally:
    mv.close()
  assert good['primary']['correct'] and not bad['primary']['correct']
