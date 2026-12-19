"""W&B of a profile's psft (user 2026-12-13 'launch all three now. remember to have wandb logging'), the OLMicro RL hosts'
pattern (experiments/olmicro/label-budget/rl/rl_host.sh, test_rl_host_wandb.py): worker 0's host/sft_run.py reads the
key object olmicro-secrets/wandb-api-key of the run's own regional bucket and puts it into its trainer's environment
alone; online only when that read succeeded, offline otherwise; one W&B run per train prefix (WANDB_RUN_ID from the run
name, the train key and the region, resume allow); the other workers offline without a key; the gate's sft step
exactly as before (offline, project vero26b-stage0). Runs sft_run.py's main() up to the trainer's start with a stand-in
gcloud, the W&B checks of worker/run_sft.py (cut from the file: it needs JAX) and psft.sh's W&B block under bash.
No cloud call, no TPU, no network. Controller python3 (not staged: test files sit outside host/ and worker/).

  python3 -I -m pytest -q test_psft_wandb.py        (from this directory)
"""
import ast
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
from unittest import mock

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
KEY = 'fake-wandb-key-0123456789abcdef'
GS = 'gs' + '://'
OUT = f'{GS}rebecca_central1/gemma4-26b-a4b-vero-chart-spatial/chart-sft/cs-lr1e-5/psft/5f8449513262'
URI = f'{GS}rebecca_central1/olmicro-secrets/wandb-api-key'
RUN_ID = 'cs-lr1e-5-5f8449513262-central1'
# the gate's trainer settings for W&B, as before this change (host/sft_run.py worker_env without a profile)
GATE_WANDB = dict(WANDB_MODE='offline', WANDB_SILENT='true', SFT_WANDB_PROJECT='vero26b-stage0')
GATE_KEYS = {'PYTHONUNBUFFERED', 'JAX_PLATFORMS', 'NEW_MODEL_DESIGN', 'TOKENIZERS_PARALLELISM', 'HF_HUB_OFFLINE',
             'TRANSFORMERS_OFFLINE', 'PYTHONPATH', 'WANDB_MODE', 'WANDB_SILENT', 'WANDB_DIR', 'SFT_WANDB_PROJECT', 'SFT_RUN_NAME',
             'SFT_DATA', 'SFT_RUN_DIR', 'SFT_LR', 'SFT_EPOCHS', 'SFT_TRAIN_ROWS', 'SFT_LAYOUT', 'SFT_CHECKPOINT_EVERY', 'SFT_KEEP',
             'SFT_SAVE_STEPS', 'SFT_MAXTEXT_OVERRIDES', 'SFT_MODEL_NAME', 'SFT_WORKER', 'SFT_RECIPE_PATH', 'SFT_PARQUET_REPORT',
             'SFT_MAX_UPDATES', 'SFT_LOG_HBM', 'SFT_BATCH_DIGEST', 'SFT_REQUIRE_IMAGES', 'SFT_VISION_ENCODER'}
QUIET = dict(WANDB_RESUME='allow', WANDB_INIT_TIMEOUT='60', WANDB_CONSOLE='off', WANDB_X_DISABLE_STATS='true',
             WANDB__DISABLE_STATS='true', WANDB__DISABLE_META='true', WANDB__SAVE_REQUIREMENTS='false')


def load_sft_run():
  spec = importlib.util.spec_from_file_location('s0wandb_sft_run', HERE / 'host' / 'sft_run.py')
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


run = load_sft_run()
RECIPE = json.loads((HERE / 'host' / 'sft_recipe.json').read_text())


def fake_gcloud(bindir, body):
  """A gcloud on PATH that logs its arguments to $CALLS and its environment's W&B variables to $GENV, then runs body."""
  bindir.mkdir(parents=True, exist_ok=True)
  g = bindir / 'gcloud'
  g.write_text('#!/bin/bash\necho "$*" >> "$CALLS"\nenv | grep -E "^(WANDB_|CLOUDSDK_CORE_LOG_HTTP)" | sort >> "$GENV"\n' + body + '\n')
  g.chmod(0o755)
  return g


class Tmp(unittest.TestCase):
  def setUp(self):
    self.tmp = Path(tempfile.mkdtemp(prefix='s0wandb-')).resolve()
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
    self.calls, self.genv = self.tmp / 'calls', self.tmp / 'genv'

  def gcloud(self, body):
    fake_gcloud(self.tmp / 'bin', body)
    env = {'PATH': f"{self.tmp / 'bin'}:/usr/bin:/bin", 'CALLS': str(self.calls), 'GENV': str(self.genv)}
    return mock.patch.dict(os.environ, env)

  def called(self):
    return self.calls.read_text() if self.calls.exists() else ''


# ---- the key read --------------------------------------------------------------------------------------------------------
class KeyReadCase(Tmp):
  def test_the_key_of_this_runs_own_bucket(self):
    with self.gcloud(f'printf "%s\\n" "{KEY}"'), mock.patch.dict(os.environ, {'WANDB_API_KEY': 'stale', 'WANDB_BASE_URL': 'http://x'}):
      self.assertEqual(run.read_wandb_key('rebecca_central1'), KEY)        # an uploaded file usually ends in a newline
    self.assertEqual(self.called().strip(), f'storage cat {URI}')         # this bucket's object, nothing else
    self.assertEqual(self.genv.read_text().strip(), 'CLOUDSDK_CORE_LOG_HTTP=false')   # no W&B variable reaches gcloud

  def test_no_key_otherwise(self):
    for body in ('echo "ERROR: NOT_FOUND" >&2; exit 1',                  # not uploaded, no access
                 'exit 0',                                               # empty object
                 'printf " \\n"',                                        # whitespace only
                 'read x; echo "$x"',                                    # a prompt: stdin is /dev/null
                 f'printf %s "{KEY}"; exit 1',                           # partial output, then a failure: never counts
                 'printf "abc\\001def"',                                 # a control character
                 'printf "abc\\377def"',                                 # not ASCII
                 'head -c 600 /dev/zero | tr "\\0" a',                   # far longer than a key
                 'echo "ERROR: invalid response from the server"',       # an error message on stdout, exit 0
                 'echo "fake-key-0123456789 abcdef"',                    # two tokens
                 'echo short'):                                          # too short to be a key
      with self.subTest(body=body), self.gcloud(body):
        self.assertEqual(run.read_wandb_key('rebecca_central1'), '')
    self.assertEqual(run.read_wandb_key(None), '')
    self.assertEqual(run.read_wandb_key(''), '')

  def test_a_hung_read_is_killed_with_its_group(self):
    with self.gcloud(f'(sleep 30; echo late) & sleep 30; printf %s "{KEY}"'):
      t0 = time.monotonic()
      self.assertEqual(run.read_wandb_key('rebecca_central1', timeout=1), '')
      self.assertLess(time.monotonic() - t0, 15)
    self.assertEqual(run.read_wandb_key.__defaults__, (60,))              # rl_host.sh: timeout 60

  def test_no_gcloud_is_no_key(self):
    with mock.patch.dict(os.environ, {'PATH': str(self.tmp / 'empty')}):
      self.assertEqual(run.read_wandb_key('rebecca_central1'), '')

  def test_the_bucket_is_the_runs_own_prefix(self):
    self.assertEqual(run.bucket_of(OUT), 'rebecca_central1')
    for bad in ('', 'rebecca_central1/x', f'{GS}rebecca_central1', f'{GS}rebecca_central1/', '/local/psft/x', f'{GS}A/x'):
      self.assertIsNone(run.bucket_of(bad), bad)

  def test_run_ids(self):
    self.assertEqual(run.wandb_run_id(RUN_ID), RUN_ID)
    self.assertEqual(run.wandb_run_id('a.b/c d'), 'a-b-c-d')                # rl_host.sh's sanitizing
    self.assertEqual(len(run.wandb_run_id('x' * 300)), 120)


# ---- sft_run.py main() up to the trainer's start -------------------------------------------------------------------------
class FakeTrainer:
  started = []

  def __init__(self, argv, env, cwd, log):
    self.argv, self.env, self.cwd, self.log = argv, dict(env), cwd, log
    FakeTrainer.started.append(self)

  def poll(self):
    return 0


class MainCase(Tmp):
  """sft_run.py main() with the role's bucket work replaced by one trainer start: what the trainer gets, what is
  printed, written and put on command lines."""

  def main(self, worker=0, wandb=True, launch='a-t1v-n-1111-20261213T100000Z-0a0b0c0d', slice_name='t1v-n-1111', out=OUT,
           project='vero26b-chart-sft', run_name=RUN_ID, step_name='psft'):
    work = self.tmp / f'work-{worker}-{launch}'
    work.mkdir(parents=True, exist_ok=True)
    recipe = run.derive_recipe(RECIPE, 1e-5, 1280, 4096, 20, 4, keep_extra=4, train_vision_encoder=True)
    (self.tmp / 'recipe.json').write_text(json.dumps(recipe))
    (self.tmp / 'report.json').write_text(json.dumps(dict(rows_out=61648)))
    args = ['run', '--recipe', str(self.tmp / 'recipe.json'), '--report', str(self.tmp / 'report.json'), '--acc', 'v6e-64',
            '--hosts', '16', '--chips', '64', '--worker', str(worker), '--slice', slice_name, '--launch', launch, '--run', 'cs-lr1e-5',
            '--out', out, '--files', '/f', '--work', str(work), '--py', '/py', '--maxtext', '/m', '--snapshot', '/s', '--data-dir', '/d',
            '--base-items', f'{GS}rebecca_central1/base/0/items', '--result', str(work / 'result'), '--step-name', step_name]
    if wandb:
      args += ['--wandb-project', project, '--wandb-run', run_name]

    def role_run(role):
      role.start(1)
      return ['role=trainer' if role.worker == 0 else 'role=worker']
    FakeTrainer.started = []
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.object(run, 'Trainer', FakeTrainer), mock.patch.object(run, 'clear_stale_trainers', return_value=[]), \
         mock.patch.object(run.Leader, 'run', role_run), mock.patch.object(run.Follower, 'run', role_run), \
         mock.patch.object(run.subprocess, 'run') as unlock, mock.patch.object(run.signal, 'signal'), \
         contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
      rc = run.main(args)
    self.assertEqual(rc, 0, (stdout.getvalue(), stderr.getvalue()))
    self.assertEqual(len(FakeTrainer.started), 1)
    unlock_env = unlock.call_args.kwargs['env']                            # the libtpu unlock: this process's environment
    self.assertFalse([k for k in unlock_env if k.startswith('WANDB_')], 'a W&B variable reached the libtpu unlock')
    files = {p: p.read_bytes() for p in work.rglob('*') if p.is_file()}
    return FakeTrainer.started[0], stdout.getvalue() + stderr.getvalue(), files

  def assert_nowhere(self, trainer, printed, files):
    self.assertNotIn(KEY, ' '.join(trainer.argv))
    self.assertNotIn(KEY, printed)
    self.assertNotIn(KEY, self.called())
    for path, data in files.items():
      self.assertNotIn(KEY.encode(), data, path)
    self.assertNotIn(KEY, '\n'.join(os.environ.values()))                # never in this process's own environment

  def test_worker_0_online_with_the_key_in_its_trainer_only(self):
    with self.gcloud(f'printf "%s\\n" "{KEY}"'), mock.patch.dict(os.environ, {'WANDB_API_KEY': 'stale', 'WANDB_PROJECT': 'other'}):
      trainer, printed, files = self.main(worker=0)
      self.assert_nowhere(trainer, printed, files)
    env = trainer.env
    self.assertEqual(env['WANDB_API_KEY'], KEY)
    self.assertEqual(self.called().strip(), f'storage cat {URI}')          # one read, this run's own bucket
    self.assertEqual((env['WANDB_MODE'], env['SFT_WANDB_PROJECT'], env['SFT_RUN_NAME'], env['WANDB_RUN_ID'], env['SFT_WANDB_ALLOW_ONLINE']),
                     ('online', 'vero26b-chart-sft', RUN_ID, RUN_ID, '1'))
    self.assertEqual({k: env[k] for k in QUIET}, QUIET)                   # rl_host.sh's: console, stats, metadata off
    self.assertNotIn('WANDB_PROJECT', env)                                 # nothing inherited redirects W&B
    self.assertIn(f'S0_PHASE step=psft phase=wandb mode=online project=vero26b-chart-sft run_id={RUN_ID}', printed)
    command = json.loads(next(d for p, d in files.items() if p.name == 'command-worker-0.json'))
    self.assertEqual(command['env']['WANDB_MODE'], 'online')
    self.assertNotIn('WANDB_API_KEY', command['env'])                     # the record of what was set, without the key

  def test_offline_when_the_key_cannot_be_read(self):
    for body in ('echo "ERROR: 403" >&2; exit 1', 'exit 0', f'printf %s "{KEY}"; exit 1'):
      with self.subTest(body=body), self.gcloud(body), mock.patch.dict(os.environ, {'WANDB_API_KEY': KEY}):
        trainer, printed, _ = self.main(worker=0)
        self.assertNotIn('WANDB_API_KEY', trainer.env)                    # an inherited key never rides along
        self.assertEqual((trainer.env['WANDB_MODE'], trainer.env['WANDB_RUN_ID']), ('offline', RUN_ID))
        self.assertIn('phase=wandb mode=offline', printed)
        self.assertNotIn('ERROR', printed)

  def test_the_other_workers_neither_read_nor_get_the_key(self):
    with self.gcloud(f'printf %s "{KEY}"'):
      for worker in (1, 15):
        trainer, printed, files = self.main(worker=worker)
        self.assert_nowhere(trainer, printed, files)
        self.assertNotIn('WANDB_API_KEY', trainer.env)
        self.assertEqual((trainer.env['WANDB_MODE'], trainer.env['WANDB_RUN_ID']), ('offline', RUN_ID))
    self.assertEqual(self.called(), '')                                    # no read at all

  def test_the_run_id_is_the_same_for_every_launch_of_the_train_prefix(self):
    with self.gcloud(f'printf %s "{KEY}"'):
      a, _, _ = self.main(launch='a-t1v-n-1111-20261213T100000Z-0a0b0c0d', slice_name='t1v-n-1111')
      b, _, _ = self.main(launch='a-t1v-n-9999-20261214T020000Z-77777777', slice_name='t1v-n-9999')   # a new slice after a preemption
    self.assertEqual((a.env['WANDB_RUN_ID'], a.env['WANDB_RESUME']), (b.env['WANDB_RUN_ID'], 'allow'))
    self.assertEqual(a.env['SFT_RUN_NAME'], b.env['SFT_RUN_NAME'])

  def test_a_bucket_that_is_not_the_outputs_is_never_read(self):
    with self.gcloud(f'printf %s "{KEY}"'):
      trainer, _, _ = self.main(worker=0, out='/local/psft/5f8449513262')
    self.assertEqual((trainer.env['WANDB_MODE'], self.called()), ('offline', ''))

  def test_the_gate_is_unchanged(self):
    inherited = {'WANDB_API_KEY': KEY, 'WANDB_MODE': 'online', 'SFT_WANDB_ALLOW_ONLINE': '1'}
    with self.gcloud(f'printf %s "{KEY}"'), mock.patch.dict(os.environ, inherited):
      trainer, printed, files = self.main(worker=0, wandb=False, step_name='sft')
      self.assertNotIn(KEY, printed)
    self.assertEqual(self.called(), '')                                    # no key read
    env = trainer.env
    self.assertEqual({k: env[k] for k in GATE_WANDB}, GATE_WANDB)
    self.assertEqual(env['SFT_RUN_NAME'], 'cs-lr1e-5-sft')
    self.assertNotIn('WANDB_API_KEY', env)                                 # an inherited key is not passed on
    self.assertFalse({k for k in env if k.startswith('WANDB_')} - {'WANDB_MODE', 'WANDB_SILENT', 'WANDB_DIR'})
    self.assertNotIn('SFT_WANDB_ALLOW_ONLINE', env)
    self.assertNotIn('phase=wandb', printed)
    command = json.loads(next(d for p, d in files.items() if p.name == 'command-worker-0.json'))
    self.assertEqual(set(command['env']), GATE_KEYS)                       # the gate's settings, no more and no fewer

  def test_worker_env_without_a_profile_is_the_gates(self):
    p = run.plan(RECIPE, 'v6e-64', 16, 64, 697)
    paths = dict(config='c', tokenizer='t', chat_template='j', train_files='f', base_items='b', out=OUT, jax_cache='x', worker='w',
                 maxtext='m', run_dir='r', data_dir='d', recipe='rp', report='rr')
    env = run.worker_env(RECIPE, p, paths, 0, 's0-x')
    self.assertEqual(set(env), GATE_KEYS)
    self.assertEqual((env['WANDB_MODE'], env['SFT_WANDB_PROJECT'], env['SFT_RUN_NAME'], env['WANDB_DIR']),
                     ('offline', 'vero26b-stage0', 's0-x-sft', 'r'))

  def test_bad_wandb_arguments_are_refused_before_anything_runs(self):
    for project, name, step in (('vero26b-stage0', RUN_ID, 'psft'), ('bad project', RUN_ID, 'psft'), ('vero26b-chart-sft', '', 'psft'),
                                ('', RUN_ID, 'psft'), ('vero26b-chart-sft', '...', 'psft'), ('vero26b-chart-sft', RUN_ID, 'sft')):
      with self.subTest(project=project, name=name, step=step), self.gcloud(f'printf %s "{KEY}"'), \
           contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
        self.main(project=project, run_name=name, step_name=step)
    self.assertEqual(self.called(), '')

  def test_the_gate_step_passes_no_wandb_option(self):
    self.assertNotIn('--wandb', (HERE / 'host' / 'sft.sh').read_text())
    self.assertIn('"${wandb_args[@]}"', (HERE / 'host' / 'psft.sh').read_text())


# ---- worker/run_sft.py: what the trainer accepts --------------------------------------------------------------------------
def worker_check():
  """stage0_wandb_mode and its constant, cut from worker/run_sft.py (the file itself imports JAX and MaxText)."""
  source = (HERE / 'worker' / 'run_sft.py').read_text()
  tree = ast.parse(source)
  keep = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name == 'stage0_wandb_mode')
          or (isinstance(n, ast.Assign) and any(getattr(t, 'id', '') == 'STAGE0_GATE_WANDB_PROJECT' for t in n.targets))]
  assert len(keep) == 2, keep
  scope = {}
  exec(compile(ast.Module(body=keep, type_ignores=[]), 'run_sft.py', 'exec'), scope)   # pylint: disable=exec-used
  return scope['stage0_wandb_mode']


def setup_block():
  """checked_setup's W&B lines, cut from worker/run_sft.py: (code, the function they call)."""
  lines = (HERE / 'worker' / 'run_sft.py').read_text().splitlines()
  a = next(i for i, l in enumerate(lines) if l.strip().startswith("if os.environ.get('SFT_WANDB_ALLOW_ONLINE') == '1':"))
  b = next(i for i, l in enumerate(lines) if i > a and l.strip() == "raise RuntimeError('W&B runs offline on the hosts; the controller syncs it')")
  return textwrap.dedent('\n'.join(lines[a:b + 1]))


class WorkerCase(unittest.TestCase):
  def setUp(self):
    self.check = worker_check()

  def setup_lines(self, env, process):
    """Runs checked_setup's W&B lines with this environment and JAX process index; returns what they printed."""
    printed = []
    scope = dict(os=types.SimpleNamespace(environ=env), jax=types.SimpleNamespace(process_index=lambda: process),
                 stage0_wandb_mode=self.check, print=lambda *a, **k: printed.append(' '.join(map(str, a))))
    exec(compile(setup_block(), 'run_sft.py', 'exec'), scope)   # pylint: disable=exec-used
    return printed

  def profile(self, **over):
    env = dict(WANDB_MODE='online', SFT_WANDB_ALLOW_ONLINE='1', SFT_WANDB_PROJECT='vero26b-chart-sft', WANDB_RUN_ID=RUN_ID,
               WANDB_RESUME='allow', WANDB_API_KEY=KEY)
    env.update(over)
    return {k: v for k, v in env.items() if v is not None}

  def test_the_gate_stays_offline(self):
    self.assertEqual(self.setup_lines(dict(GATE_WANDB), 0), [])            # as the source: nothing printed, nothing changed
    for mode in ('online', None, 'disabled'):
      env = {k: v for k, v in dict(GATE_WANDB, WANDB_MODE=mode, WANDB_API_KEY=KEY).items() if v is not None}
      with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, 'W&B runs offline on the hosts'):
        self.setup_lines(env, 0)
    with self.assertRaisesRegex(RuntimeError, 'SFT_WANDB_ALLOW_ONLINE'):
      self.check(dict(GATE_WANDB), 0)                                      # the profile check is never the gate's

  def test_the_profile_lines(self):
    env = self.profile()
    printed = self.setup_lines(env, 0)
    self.assertEqual(len(printed), 1)
    self.assertRegex(printed[0], rf'^SFT_WANDB mode=online project=vero26b-chart-sft run_id={RUN_ID} process=0 package=(yes|missing)$')
    self.assertNotIn(KEY, printed[0])
    printed = self.setup_lines(self.profile(), 5)
    self.assertTrue(printed[0].startswith('SFT_WANDB mode=offline ') and ' process=5 ' in printed[0])

  def test_online_on_process_0_with_the_key(self):
    env = self.profile()
    self.assertEqual(self.check(env, 0), 'online')
    self.assertEqual((env['WANDB_MODE'], env['WANDB_API_KEY']), ('online', KEY))

  def test_any_other_process_runs_offline_without_the_key(self):
    env = self.profile()
    self.assertEqual(self.check(env, 3), 'offline')
    self.assertEqual(env['WANDB_MODE'], 'offline')
    self.assertNotIn('WANDB_API_KEY', env)

  def test_online_without_a_key_runs_offline(self):
    env = self.profile(WANDB_API_KEY=None)
    self.assertEqual((self.check(env, 0), env['WANDB_MODE']), ('offline', 'offline'))
    env = self.profile(WANDB_API_KEY='')
    self.assertEqual((self.check(env, 0), env['WANDB_MODE']), ('offline', 'offline'))
    self.assertNotIn('WANDB_API_KEY', env)

  def test_offline_drops_a_key(self):
    env = self.profile(WANDB_MODE='offline')
    self.assertEqual(self.check(env, 0), 'offline')
    self.assertNotIn('WANDB_API_KEY', env)

  def test_a_profile_launch_that_is_not_as_sft_run_builds_it_is_refused(self):
    for over in (dict(SFT_WANDB_PROJECT='vero26b-stage0'), dict(SFT_WANDB_PROJECT=None), dict(WANDB_MODE='disabled'),
                 dict(WANDB_MODE=None), dict(WANDB_RUN_ID=None), dict(WANDB_RUN_ID=''), dict(WANDB_RESUME='never'),
                 dict(WANDB_RESUME=None)):
      with self.subTest(over=over), self.assertRaises(RuntimeError):
        self.check(self.profile(**over), 0)

  def test_the_check_runs_before_the_trainer_is_built(self):
    source = (HERE / 'worker' / 'run_sft.py').read_text()
    body = source[source.index('def checked_setup('):source.index('train_sft.setup_trainer_state = checked_setup')]
    self.assertIn(setup_block().strip().splitlines()[0], body)
    self.assertLess(body.index("raise RuntimeError('W&B runs offline on the hosts"), body.index('original_setup(mt_config'))
    self.assertEqual(source.count('stage0_wandb_mode(os.environ, jax.process_index())'), 1)
    # Tunix's MetricsLogger reads the project and the run name from these (W&B id and resume from WANDB_RUN_ID, WANDB_RESUME)
    self.assertIn("project_name=os.environ['SFT_WANDB_PROJECT'], run_name=os.environ['SFT_RUN_NAME']", source)


# ---- host/psft.sh's W&B block --------------------------------------------------------------------------------------------
def psft_block():
  lines = (HERE / 'host' / 'psft.sh').read_text().splitlines()
  a = next(i for i, l in enumerate(lines) if l.startswith('# ---- W&B'))
  b = next(i for i, l in enumerate(lines) if l.startswith('s0_phase phase=wandb '))
  return '\n'.join(lines[a:b + 1])


class PsftBlockCase(Tmp):
  def block(self, have='', install='exit 0', **env):
    """Runs the block with a stand-in runtime python (reports wandb `have`) and uv; returns (stdout, wandb_args, uv calls)."""
    bindir = self.tmp / 'rt'
    bindir.mkdir(exist_ok=True)
    py, uv = bindir / 'python', bindir / 'uv'
    # -I -c CODE PIN: the import check (0 when that version imports; $STATE: what the stand-in uv installed);
    # -I -c CODE: the installed packages, one name==version a line
    py.write_text('#!/bin/bash\n[ "$1 $2" = "-I -c" ] || exit 9\nif [ $# -ge 4 ]; then\n'
                  f'  v="{have}"; [ -f "$STATE" ] && v=$(cat "$STATE")\n  [ -n "$v" ] && [ "$v" = "$4" ]; exit\nfi\n'
                  'echo "numpy==1.26.4"\necho "maxtext==0.1.0"\n')
    uv.write_text('#!/bin/bash\necho "$*" >> "$UVCALLS"\n' + install + '\n')
    (self.tmp / 'state').unlink(missing_ok=True)
    py.chmod(0o755)
    uv.chmod(0o755)
    script = ('set -Euo pipefail\ns0_phase() { echo "S0_PHASE step=psft $*"; }\n'
              f'S0_PY={shlex.quote(str(py))}\nS0_UV={shlex.quote(str(uv))}\nwork={shlex.quote(str(self.tmp))}\n'
              + psft_block() + '\nprintf "ARGS %s\\n" "${wandb_args[@]}"\n')
    base = dict(PATH='/usr/bin:/bin', UVCALLS=str(self.tmp / 'uvcalls'), STATE=str(self.tmp / 'state'), S0_RUN='cs-lr1e-5',
                S0_TRAIN_KEY='5f8449513262',
                S0_BUCKET='rebecca_central1', S0_RUN_GROUP='chart-sft', S0_ATTEMPT='a-t1v-n-1111-20261213T100000Z-0a0b0c0d')
    p = subprocess.run(['bash', '-c', script], env=dict(base, **env), capture_output=True, text=True, timeout=60, check=False)
    self.assertEqual(p.returncode, 0, p.stderr)
    args = [l[5:] for l in p.stdout.splitlines() if l.startswith('ARGS ')]
    uvcalls = (self.tmp / 'uvcalls').read_text() if (self.tmp / 'uvcalls').exists() else ''
    (self.tmp / 'uvcalls').unlink(missing_ok=True)
    return p.stdout, args, uvcalls

  def test_the_arguments_name_one_run_per_train_prefix(self):
    out, args, _ = self.block(have='0.28.0')
    self.assertEqual(args, ['--wandb-project', 'vero26b-chart-sft', '--wandb-run', RUN_ID])
    self.assertIn('S0_PHASE step=psft phase=wandb package=present wandb=0.28.0', out)
    _, again, _ = self.block(have='0.28.0', S0_ATTEMPT='a-t1v-n-9999-20261214T020000Z-77777777')   # a later launch
    self.assertEqual(again, args)
    _, other, _ = self.block(have='0.28.0', S0_TRAIN_KEY='a29af463c064')     # another training: another W&B run
    self.assertEqual(other[3], 'cs-lr1e-5-a29af463c064-central1')
    _, gate, _ = self.block(have='0.28.0', S0_RUN_GROUP='stage0')             # never under the gate's group
    self.assertEqual(gate, [''])

  def test_wandb_is_installed_when_missing(self):
    installs = 'echo 0.28.0 > "$STATE"'
    out, args, calls = self.block(have='0.27.1', install=installs)
    self.assertIn('phase=wandb package=installed', out)
    constraints = self.tmp / 'wandb-constraints.txt'
    self.assertEqual(calls.split(), ['pip', 'install', '--python', str(self.tmp / 'rt' / 'python'), '-c', str(constraints), 'wandb==0.28.0'])
    self.assertEqual(constraints.read_text().split(), ['numpy==1.26.4', 'maxtext==0.1.0'])   # nothing installed may change
    self.assertEqual(len(args), 4)
    _, _, calls = self.block(have='0.28.0')
    self.assertEqual(calls, '')                                               # present: nothing installed
    # no network, a conflict with an installed package, or an install that does not import: W&B left out (the gate's
    # offline settings), the step goes on
    for install in ('exit 1', 'exit 0'):
      out, args, _ = self.block(have='', install=install)
      self.assertIn('phase=wandb package=unavailable', out)
      self.assertEqual(args, [''])

  def test_no_inherited_key_in_the_step(self):
    text = (HERE / 'host' / 'psft.sh').read_text()
    self.assertLess(text.index('unset WANDB_API_KEY'), text.index('s0_require_done'))
    self.assertNotIn('WANDB_API_KEY=', text)


if __name__ == '__main__':
  unittest.main()
