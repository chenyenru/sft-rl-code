"""Tests of eval/visual_protocol.json: every file it names is the file on disk (sha256), it is what
build_visual_protocol.py would write today (so its chart files are what stage0-dev/driver.py stages for the checkpoint
auto-eval, and its cserve digest is current), and its settings are the ones chart-sft/ceval_run.py, chart-sft/cserve.sh,
chart-sft/profiles/eval.json and stage0-dev/host/common.sh actually use. CPU only, no network, no bucket.

    python3 -m unittest -v test_visual_protocol          (from this folder)
"""
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parents[2]
VISUAL = EXP / 'base-eval' / 'visual'
for p in (str(HERE), str(VISUAL), str(REPO / 'data' / 'prompts')):
  if p not in sys.path:
    sys.path.insert(0, p)
import build_visual_protocol as bvp  # noqa: E402  pylint: disable=wrong-import-position
import vcommon  # noqa: E402  pylint: disable=wrong-import-position

PROTOCOL = json.loads((HERE / 'visual_protocol.json').read_text())
# stage0/ (frozen) as it is before the transformers 5.15.1 serving fix: serve_run.py from before it, no compat module
STAGE0_BEFORE_COMPAT = {'host/serve_run.py': '7ae4a8de0bcd536abb25040c09f00b8047feafca6437b24bf3f545991d18d351',
                        'host/serve_score.py': 'b81dff7bb370235c77b113a4a1a1c08d5358731c9dc9bd519f1812a593dac9c2',
                        'host/serve.sh': 'f8bf9c92324675054fd33438c6603cce3b85ba65eb65578d91ced86bfe39704c',
                        'host/serve_gemma4_compat.py': None}


def sha(p):
  return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class _Resolve:
  """Evaluates the keyword values of a call in ceval_run.py / serve_run.py: literals, a.<arg> (from the argparse
  defaults, or what cserve.sh passes), fmt.EOS_ID, and local[:4] (the device list, a placeholder)."""

  def __init__(self, args, fmt_eos):
    self.args, self.eos = args, fmt_eos

  def __call__(self, node):
    if isinstance(node, ast.Constant):
      return node.value
    if isinstance(node, ast.Dict):
      return {self(k): self(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.List):
      return [self(x) for x in node.elts]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
      return -self(node.operand)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
      if node.value.id == 'a':
        return self.args.get(node.attr, f'<argument {node.attr}>')
      if node.value.id == 'fmt' and node.attr == 'EOS_ID':
        return self.eos
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == 'local':
      return ['DEVICES']
    if isinstance(node, ast.Name) and node.id == 'view_dir':   # the model view host/serve_gemma4_compat.py builds
      return '<model view>'
    raise ValueError(f'cannot resolve {ast.dump(node)[:120]}')


def argparse_defaults(tree):
  out = {}
  for n in ast.walk(tree):
    if isinstance(n, ast.Call) and getattr(n.func, 'attr', None) == 'add_argument' and n.args and isinstance(n.args[0], ast.Constant):
      for kw in n.keywords:
        if kw.arg == 'default':
          out[n.args[0].value.lstrip('-').replace('-', '_')] = ast.literal_eval(kw.value)
  return out


def calls(tree, name):
  return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, 'id', getattr(n.func, 'attr', None)) == name]


def kwargs_of(call, resolve):
  return {kw.arg: resolve(kw.value) for kw in call.keywords}


class ProtocolFiles(unittest.TestCase):
  def test_every_named_file_matches_its_sha256(self):
    bad = [n for n, f in {**PROTOCOL['files'], **PROTOCOL['runtime_files']}.items()
           if not (REPO / f['source']).is_file() or sha(REPO / f['source']) != f['sha256']]
    self.assertEqual(bad, [], 'files that no longer match the protocol: rebuild it (build_visual_protocol.py --write) and review')

  def test_protocol_is_what_the_builder_writes_today(self):
    # covers: the chart files are the auto-eval's staging today, the cserve digest, the visual files, the scorer lists
    self.assertEqual(bvp.render(bvp.build()), (HERE / 'visual_protocol.json').read_text(),
                     'visual_protocol.json is stale: build_visual_protocol.py --check shows the difference')

  def test_chart_files_are_the_auto_evals_and_cserve_digest(self):
    drv = bvp.driver_module()
    prof, staged, _bundle = bvp.auto_eval_staging()
    shas = {n: sha(p) for n, p in staged.items()}
    own = {n: s for n, s in shas.items() if n.startswith(drv.PKEY_FILES['cserve'])}
    self.assertEqual({n: PROTOCOL['files'][n]['sha256'] for n in own}, own)
    self.assertEqual(sorted(own), PROTOCOL['checkpoint_eval']['cserve_own_files'])
    common = bvp.common_sh_settings(staged['host/common.sh'])
    self.assertEqual(bvp.cserve_inputs(shas, prof['serve'], common)[1], PROTOCOL['checkpoint_eval']['cserve_inputs_sha256'])
    # the digest moves with every serving input cserve.sh reads: a ChartQA pin, the chip split, a bundle file
    base = bvp.cserve_inputs(shas, prof['serve'], common)[1]
    for change in (lambda s, c: c['chartqa'].update(sha256='0' * 64), lambda s, c: c['split_env'].update(TPU_VISIBLE_CHIPS='0'),
                   lambda s, c: s.update({'bundle/patches/tpu_inference.py': '0' * 64}),
                   lambda s, c: s.update({'chart/ceval_run.py': '0' * 64})):
      s2, c2 = dict(shas), json.loads(json.dumps(common))
      change(s2, c2)
      self.assertNotEqual(bvp.cserve_inputs(s2, prof['serve'], c2)[1], base)
    self.assertEqual(bvp.cserve_inputs(shas, dict(prof['serve'], hbm=0.9), common)[1] != base, True)
    # the auto-eval stages the stage0-dev copies of host/ and vero/; stage 0's own serve step uses identical files, except
    # that stage0/ is frozen until the user decides the stage-0 gate question: its serve_run.py may still be the one from
    # before the transformers 5.15.1 fix (host/serve_gemma4_compat.py), whose change waits as a diff, not applied
    for n in ('host/serve_run.py', 'host/serve_score.py', 'host/serve_gemma4_compat.py'):
      self.assertTrue(PROTOCOL['files'][n]['source'].endswith(f'stage0-dev/{n}'))
    shas0 = {n: sha(EXP / 'stage0' / n) if (EXP / 'stage0' / n).is_file() else None for n in STAGE0_BEFORE_COMPAT}
    after = {n: sha(EXP / 'stage0-dev' / n) for n in STAGE0_BEFORE_COMPAT}   # the diff applied: stage0-dev's files
    self.assertIn(shas0, (STAGE0_BEFORE_COMPAT, after), 'stage0/host serve files are neither all from before the compat fix '
                  'nor all stage0-dev\'s (a partly applied diff?)')

  def test_every_scorer_file_is_a_protocol_file(self):
    for name, b in PROTOCOL['benchmarks'].items():
      for f in b.get('scorer_files', []):
        self.assertIn(f, PROTOCOL['files'], name)
      if b['status'] == 'ready':
        self.assertTrue(b['scorer_files'], name)
        self.assertIn(b['path'], ('chart', 'visual'))
        self.assertTrue(b.get('files') or b.get('rows_file'), name)
      else:
        self.assertTrue(b.get('reason'), name)

  def test_vero_source_record(self):
    src = json.loads((VISUAL / 'vero_eval' / 'SOURCE.json').read_text())
    self.assertEqual(src['commit'], PROTOCOL['vero']['commit'])
    for rel, s in src['files'].items():
      self.assertEqual(sha(VISUAL / 'vero_eval' / rel), s, rel)
      self.assertEqual(PROTOCOL['files'][f'visual/vero_eval/{rel}']['sha256'], s)

  def test_stage_copies_every_file(self):
    with tempfile.TemporaryDirectory() as d:
      n = bvp.stage((HERE / 'visual_protocol.json').read_text(), Path(d) / 'root')
      self.assertEqual(n, len(PROTOCOL['files']))
      self.assertEqual(vcommon.verify_staged(PROTOCOL, Path(d) / 'root'), [])
      (Path(d) / 'root' / 'chart' / 'ceval_run.py').write_text('# edited\n')
      self.assertEqual(vcommon.verify_staged(PROTOCOL, Path(d) / 'root'), ['chart/ceval_run.py: sha256 differs from the protocol'])


class SettingsMatchTheCheckpointEval(unittest.TestCase):
  """The protocol's engine, decoding and serve settings against what the auto-eval's code runs."""

  @classmethod
  def setUpClass(cls):
    import shared_format  # pylint: disable=import-outside-toplevel,import-error
    cls.fmt = shared_format
    cls.ceval = ast.parse((EXP / 'chart-sft' / 'ceval_run.py').read_text())
    cls.serve = ast.parse((EXP / 'stage0-dev' / 'host' / 'serve_run.py').read_text())
    cls.profile = json.loads((EXP / 'chart-sft' / 'profiles' / 'eval.json').read_text())
    cls.cserve = (EXP / 'chart-sft' / 'cserve.sh').read_text()

  def resolver(self, tree):
    args = argparse_defaults(tree)
    args.update(max_num_seqs=self.profile['serve']['max_num_seqs'], hbm=self.profile['serve']['hbm'])   # cserve.sh passes them
    return _Resolve(args, self.fmt.EOS_ID)

  def test_engine_kwargs_are_ceval_runs(self):
    (llm,) = calls(self.ceval, 'LLM')
    got = kwargs_of(llm, self.resolver(self.ceval))
    got.pop('model')
    self.assertEqual(got, vcommon.engine_kwargs(PROTOCOL, ['DEVICES']))

  def test_stage0_serve_engine_is_the_same(self):
    (a,), (b,) = calls(self.ceval, 'LLM'), calls(self.serve, 'LLM')
    ka, kb = kwargs_of(a, self.resolver(self.ceval)), kwargs_of(b, self.resolver(self.serve))
    self.assertEqual(ka, kb, 'stage 0\'s serve step and the chart auto-eval build different engines')

  def test_every_engine_loads_the_model_view(self):
    """chart/ceval_run.py, host/serve_run.py and visual/vrun.py: prepare(model dir, out) once, before vLLM is imported,
    a failure is exit 4, and the one LLM(...) is built on its view."""
    for path in (EXP / 'chart-sft' / 'ceval_run.py', EXP / 'stage0-dev' / 'host' / 'serve_run.py', VISUAL / 'vrun.py'):
      src = path.read_text()
      tree = ast.parse(src)
      (llm,) = calls(tree, 'LLM')
      self.assertEqual(ast.unparse(next(k.value for k in llm.keywords if k.arg == 'model')), 'view_dir', path.name)
      (prep,) = calls(tree, 'prepare')
      self.assertEqual([ast.unparse(x) for x in prep.args[:2]], ['a.model_dir', 'out'], path.name)
      self.assertTrue(ast.unparse(prep.args[2]).endswith("/ 'snapshot.json'"), path.name)   # the staged snapshot pin
      self.assertLess(src.index('LLM(model=view_dir'), src.index('compat.engine_check(llm)'), path.name)
      self.assertIn('import serve_gemma4_compat as compat', src, path.name)
      self.assertLess(src.index('compat.prepare('), src.index('from vllm import LLM'), path.name)
      self.assertIn("view_dir = str(view)", src, path.name)
      block = src[src.index('compat.prepare('):src.index('view_dir = str(view)')]
      self.assertTrue('return 4' in block or "fail(4, 'model_class'" in block, path.name)
      self.assertIn('model_view=compat_record', src, path.name)
    # the protocol names the fix, and the module is a cserve file (its key and the inputs digest cover it)
    mv = PROTOCOL['engine']['model_view']
    self.assertIn('host/serve_gemma4_compat.py', PROTOCOL['files'])
    self.assertIn('host/serve_gemma4_compat.py', PROTOCOL['checkpoint_eval']['cserve_own_files'])
    self.assertEqual(mv['text'], dict(global_head_dim=512, num_global_key_value_heads=2, head_dim=256, num_key_value_heads=8))
    self.assertEqual(mv['base_config_sha256'], PROTOCOL['model']['check_files']['config.json'])
    self.assertEqual(sha(REPO / mv['base_view_reference']), mv['base_view_config_sha256'])
    for script, name in ((EXP / 'chart-sft' / 'cserve.sh', 'cserve.sh'), (EXP / 'stage0-dev' / 'host' / 'serve.sh', 'serve.sh')):
      self.assertIn('host/serve_gemma4_compat.py', script.read_text(), f'{name} checks the module is staged')
    # the base chart path's protocol check looks at the same staged names as the auto-eval's (vchart.staged_manifest)
    import vchart  # pylint: disable=import-outside-toplevel
    drv = bvp.driver_module()
    self.assertEqual(set(vchart.CSERVE_STAGED), set(drv.PKEY_FILES['cserve']) | {'snapshot.json', 'bundle/'} | set(bvp.SERVING_SETUP))

  def test_sampling_is_ceval_runs(self):
    sampled = [c for c in calls(self.ceval, 'SamplingParams') if any(k.arg == 'top_p' for k in c.keywords)]
    self.assertEqual(len(sampled), 1)
    self.assertEqual(kwargs_of(sampled[0], self.resolver(self.ceval)), vcommon.sampling_kwargs(PROTOCOL))
    s0 = [c for c in calls(self.serve, 'SamplingParams') if any(k.arg == 'top_p' for k in c.keywords)]
    self.assertEqual(kwargs_of(s0[0], self.resolver(self.serve)), vcommon.sampling_kwargs(PROTOCOL))

  def test_ceval_defaults_and_profile(self):
    d = argparse_defaults(self.ceval)
    self.assertEqual(d['max_tokens'], PROTOCOL['decoding']['max_tokens'])
    self.assertEqual(d['max_model_len'], PROTOCOL['engine']['max_model_len'])
    self.assertEqual(self.profile['serve'], PROTOCOL['layouts']['checkpoint_auto_eval']['serve'])
    self.assertEqual(PROTOCOL['engine']['max_num_seqs'], self.profile['serve']['max_num_seqs'])
    self.assertEqual(PROTOCOL['engine']['gpu_memory_utilization'], self.profile['serve']['hbm'])
    src = (EXP / 'chart-sft' / 'ceval_run.py').read_text()
    self.assertIn('WIDTH, HEIGHT = 960, 672', src)
    self.assertIn('Image.Resampling.BICUBIC', src)
    self.assertEqual(PROTOCOL['image']['size_wh'], [960, 672])
    self.assertEqual(PROTOCOL['image']['resample'], 'BICUBIC')
    self.assertIn(f"NATIVE = '{PROTOCOL['engine']['model_class']}'", src)

  def test_vchart_engine_command_is_cserves(self):
    import vchart  # pylint: disable=import-outside-toplevel
    block = self.cserve[self.cserve.index('"$S0_FILES/chart/ceval_run.py"'):]
    block = block[:block.index('> "$work/engine.log"')]
    want = sorted(set(re.findall(r'(--[a-z0-9-]+)', block)))
    argv = vchart.engine_argv(PROTOCOL, '/R', 'py', 'T', 'C', 'S', '/D', 'M', 'O')
    self.assertNotIn('--tp', want)   # cserve.sh keeps ceval_run.py's default, TP4; vchart passes the chip group's
    self.assertEqual(argv[argv.index('--tp') + 1], '4')
    self.assertEqual(sorted(a for a in argv if a.startswith('--') and a != '--tp'), want)
    argv8 = vchart.engine_argv(PROTOCOL, '/R', 'py', 'T', 'C', 'S', '/D', 'M', 'O', vcommon.engine_tp(PROTOCOL, 'all'))
    self.assertEqual(argv8[argv8.index('--tp') + 1], '8')
    self.assertNotIn('--max-tokens', want)
    self.assertNotIn('--max-model-len', want)
    for k, flag in (('max_num_seqs', '--max-num-seqs'), ('hbm', '--hbm'), ('dev_wait_s', '--dev-wait-s')):
      self.assertEqual(argv[argv.index(flag) + 1], str(self.profile['serve'][k]))
    self.assertIn('VLLM_ENABLE_V1_MULTIPROCESSING=0', self.cserve)
    self.assertIn('HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false', self.cserve)

  def test_chartqa_pin_is_the_auto_evals_and_stage0s(self):
    cq = PROTOCOL['benchmarks']['chartqa']
    want = dict(repo=cq['repo'], revision=cq['revision'], path=cq['files'][0]['path'], sha256=cq['files'][0]['sha256'])
    self.assertEqual(bvp.common_sh_settings(EXP / 'stage0-dev' / 'host' / 'common.sh')['chartqa'], want)
    self.assertEqual(PROTOCOL['checkpoint_eval']['common_sh']['chartqa'], want)
    serve_sh = (EXP / 'stage0-dev' / 'host' / 'serve.sh').read_text()   # stage 0's own serve step pins the same file
    for var, key in (('CHARTQA_REPO', 'repo'), ('CHARTQA_REV', 'revision'), ('CHARTQA_FILE', 'path'), ('CHARTQA_SHA', 'sha256')):
      self.assertIn(f'\n{var}={want[key]}\n', serve_sh)

  def test_common_sh_parser_refuses_ambiguous_assignments(self):
    src = (EXP / 'stage0-dev' / 'host' / 'common.sh').read_text()
    with tempfile.TemporaryDirectory() as d:
      p = Path(d) / 'common.sh'
      for text in (src + '\nS0_CHARTQA_SHA=' + '0' * 64 + '\n',                         # a later assignment wins in bash
                   src.replace('TPU_VISIBLE_CHIPS=0,1,2,3', 'TPU_VISIBLE_CHIPS=0,1,2,3 # chips'),   # a comment in the array
                   src + '\nS0_SPLIT_ENV+=(TPU_X=1)\n',
                   src + '\ndeclare -a S0_SPLIT_ENV+=(TPU_X=1)\n',
                   src + '\nS0_CHARTQA_REV+=suffix\n',
                   src + '\nS0_SPLIT_ENV[2]=TPU_VISIBLE_CHIPS=4,5,6,7\n',                       # an indexed write
                   src + '\nS0_CHARTQA_SHA[0]=' + '0' * 64 + '\n',
                   src + '\nS0_SPLIT_ENV[${#S0_SPLIT_ENV[0]} * 0 + 2]=TPU_VISIBLE_CHIPS=4,5,6,7\n',   # a nested subscript
                   src + '\ntrue; S0_CHARTQA_REPO=other/repo\n',
                   src.replace('CLOUD_TPU_TASK_ID=0', 'CLOUD_TPU_TASK_ID=0 TPU_VISIBLE_CHIPS=4,5,6,7'),   # a duplicate key
                   src.replace('TPU_VISIBLE_CHIPS=0,1,2,3', 'TPU_VISIBLE_CHIPS={0,1,2,3}'),               # brace expansion
                   src.replace('S0_CHARTQA_REV=9e63b7df1592a1c2158e735cc1725454aef0d6d9', 'S0_CHARTQA_REV=$REV')):
        p.write_text(text)
        with self.assertRaises(SystemExit):
          bvp.common_sh_settings(p)

  def test_auto_eval_split_env_and_chip_groups(self):
    common = (EXP / 'stage0-dev' / 'host' / 'common.sh').read_text()
    m = re.search(r'S0_SPLIT_ENV=\(([^)]*)\)', common, re.S)
    env = dict(kv.split('=', 1) for kv in m.group(1).split())
    self.assertEqual(env, PROTOCOL['layouts']['checkpoint_auto_eval']['env'])
    g0, g1 = vcommon.chip_env(PROTOCOL, 0), vcommon.chip_env(PROTOCOL, 1)
    for k in ('TPU_PROCESS_BOUNDS', 'TPU_CHIPS_PER_PROCESS_BOUNDS', 'CLOUD_TPU_TASK_ID'):
      self.assertEqual(g0[k], env[k])
      self.assertEqual(g1[k], env[k])
    self.assertEqual(g0['TPU_VISIBLE_CHIPS'], '0,1,2,3')
    self.assertEqual(g1['TPU_VISIBLE_CHIPS'], '4,5,6,7')
    self.assertNotEqual(g0['TPU_PROCESS_PORT'], g1['TPU_PROCESS_PORT'])
    self.assertEqual(g0['VLLM_ENABLE_V1_MULTIPROCESSING'], '0')
    ga = vcommon.chip_env(PROTOCOL, 'all')   # one TP8 engine over a v6e-8's 2x4 chips
    self.assertEqual((ga['TPU_VISIBLE_CHIPS'], ga['TPU_CHIPS_PER_PROCESS_BOUNDS'], ga['TPU_PROCESS_BOUNDS']), ('0,1,2,3,4,5,6,7', '2,4,1', '1,1,1'))
    self.assertEqual([vcommon.engine_tp(PROTOCOL, g) for g in (0, 1, 'all', None)], [4, 4, 8, 4])
    with self.assertRaises(ValueError):
      vcommon.engine_tp(PROTOCOL, 2)
    self.assertEqual(vcommon.engine_kwargs(PROTOCOL, [0], tp=8)['tensor_parallel_size'], 8)

  def test_system_prompt_is_the_shared_one(self):
    self.assertEqual(self.fmt.SYSTEM_PROMPT_PATH.name, 'shared_system_prompt.txt')
    self.assertEqual(PROTOCOL['prompt']['system_prompt'], 'prompts/shared_system_prompt.txt')
    self.assertEqual(sha(self.fmt.SYSTEM_PROMPT_PATH), PROTOCOL['files']['prompts/shared_system_prompt.txt']['sha256'])
    self.assertNotIn('prompts/vero_system_prompt.txt', PROTOCOL['files'])


if __name__ == '__main__':
  unittest.main()
