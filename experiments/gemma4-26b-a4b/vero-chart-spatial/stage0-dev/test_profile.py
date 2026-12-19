"""Local checks of the run-profile mechanics of the launcher (driver.py --profile; controller only: no TPU, no network, no
JAX, no bucket; system python3):

    python3 -m unittest -v test_profile          (from this directory; about a minute)

ProfileCase     loading and checking profiles (extends, refusals), the plan, the staged set, the keys (the data shared by
                the learning rates; psft's bucket prefix keyed by settings and the data pins, not code; the gate's keys
                untouched by the profile files), the steps' environment, the checkpoint notes (plan, progress, finished,
                reconciled; never another group's file; an unwritable index never raises) and their bucket paths.
CommonCase      host/common.sh: without a profile's variables every name and the data key are stage0/host/common.sh's;
                with them the chart prefix, caps and data root; s0_require_done against a stand-in bucket.
DriverCase      driver.main() with a profile in test_stage0's fake world (16 workers, us-central1): a training run whose
                psft step reports committed checkpoints (OUT_DIR/checkpoints.json), a restart that skips the recorded
                step and keeps the notes, the claim-end read (launch.json's group; no answer: unreconciled), an index
                that cannot be written (the claim is still stopped and released), a group change refused, RL-Zero
                state without "open" (waits), an eval run, the dry run, refused option mixes.
PdataCase       host/pdata.sh end to end on stand-in workers (test_stage0's stand-in gcloud and runtime): one build shared
                by workers and runs, the lease (live: wait; stale: take over), disk, prerequisite, marker and row checks.
SftProfileCase  host/sft_run.py without the deliberate stop: the derived recipe, the plan, a run to the end with every
                checkpoint recorded create-once and named in the phase lines, an ordinary restore after a preemption,
                the stall watchdog, a follower.
HostCase        the dispatcher finds a profile's chart/ step; psft, pexport and cserve refuse a worker without a runtime;
                pexport's checkpoint checks (not_yet, checkpoint_missing, infra=1 for a failed Storage call).
"""
import contextlib
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time as real_time
import unittest
from unittest import mock

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import driver as d  # noqa: E402  pylint: disable=wrong-import-position
import test_stage0 as t0  # noqa: E402  pylint: disable=wrong-import-position
import test_stage0_steps as t1  # noqa: E402  pylint: disable=wrong-import-position
sys.path.insert(0, str(HERE.parent / 'chart-sft'))
import ceval_tasks as ct  # noqa: E402  pylint: disable=wrong-import-position

pd, rl_driver = d.pd, d.rl_driver
EXP = HERE.parent
PROFILES = EXP / 'chart-sft' / 'profiles'
run = t1.run   # host/sft_run.py
GS = 'gs' + '://'


def ckpts_reply(run_name, committed, mpu=1):
  """Worker 0's reply to the claim-end read as s0_host.sh ckpts prints it (parts of 200 updates, then the summary)."""
  ups = [int(u) for u in committed.split('/')] if committed not in ('', 'none') else []
  parts = [ups[i:i + 200] for i in range(0, len(ups), 200)]
  lines = [f"S0_CKPTS_PART {i} committed={'/'.join(map(str, part))}" for i, part in enumerate(parts, 1)]
  sha = hashlib.sha256('/'.join(map(str, ups)).encode()).hexdigest()[:16]
  lines.append(f'S0_CKPTS run={run_name} parts={len(parts)} count={len(ups)} sha={sha}' + (f' mpu={mpu}' if ups else '') + ' end=1')
  return '\n'.join(lines)


def visual_protocol_for(files, serve, common=None, schema='vero-visual-protocol-v1'):
  """A visual protocol (eval/visual_protocol.json's fields the cserve check reads) naming exactly these staged files
  ([(name, path)]): the cserve-own files and the snapshot pin, the bundle, the serve setting, the host/common.sh
  settings (default: the staged host/common.sh's) and the cserve inputs digest over them."""
  shas = {n: d.sha256_file(src) for n, src in files if n != d.PROTOCOL_NAME}
  own = sorted(n for n in shas if n.startswith(d.PKEY_FILES['cserve']))
  common = common or dict(ct.common_settings((HERE / 'host' / 'common.sh').read_text()), env_overridable=['S0_CHARTQA_SHA'])
  return dict(schema=schema, files={n: dict(sha256=shas[n], source=n) for n in own + ['snapshot.json']},
              runtime_files={n: dict(sha256=s, source=n) for n, s in shas.items() if n.startswith('bundle/')},
              checkpoint_eval=dict(cserve_own_files=own, serve=serve, common_sh=common,
                                   cserve_inputs_sha256=ct.cserve_digest(shas, serve, common)))


def write(path, data):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(data) if not isinstance(data, str) else data)
  return path


class Tmp(unittest.TestCase):
  def setUp(self):
    self.tmp = Path(tempfile.mkdtemp(prefix='s0prof-')).resolve()
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

  def profile(self, name='p.json', **over):
    """A train profile over the real train-base.json, staging a small rows file and a stand-in bundle (pinned by its
    sha256, as train-base.json pins the 2a training bundle)."""
    rows = self.tmp / 'train-rows.parquet'
    rows.write_bytes(b'chart train rows: the driver only hashes them')
    bundle = self.tmp / 'gate-bundle'
    sha = t0.fake_bundle(bundle)
    data = {'extends': str(PROFILES / 'train-base.json'), 'run': 'cs-test', 'sft': {'learning_rate': 1e-5},
            'stage': {'rows/train-rows.parquet': str(rows)}, 'bundle_from': str(bundle), 'bundle_sha256': sha}
    data.update(over)
    return write(self.tmp / name, data)

  def eval_profile(self, name='e.json', **over):
    bundle = self.tmp / 'gate-bundle'
    t0.fake_bundle(bundle)
    ev = dict(label='cs-test-u00482', train_run='cs-test', train_group='chart-sft', train_key='0123456789ab', update=482, step=482,
              ckpt=f'{GS}rebecca_central1/{d.EXP_NAME}/chart-sft/cs-test/psft/0123456789ab/train/checkpoints/482', lr=1e-5)
    ev.update(over.pop('eval', {}))
    data = {'extends': str(PROFILES / 'eval.json'), 'run': 'ce-cs-test-u00482', 'eval': ev, 'bundle_from': str(bundle)}
    data.update(over)
    return write(self.tmp / name, data)


class ProfileCase(Tmp):
  def test_the_chart_profiles_load_and_differ_only_in_the_learning_rate(self):
    profs = {lr: d.check_profile(d.load_profile(PROFILES / f'train-lr{lr}.json')) for lr in ('5e-6', '1e-5', '3e-5')}
    for lr, p in profs.items():
      self.assertEqual((p['plan'], p['group'], p['region'], p['acc'], p['run']),
                       (['setup', 'pdata', 'psft'], 'chart-sft', 'us-central1', 'v6e-64', f'cs-lr{lr}'))
      self.assertEqual(p['sft']['learning_rate'], float(lr))
      self.assertEqual(p['data'], dict(tag='chart', max_prompt_tokens=1280, max_response_tokens=4096, min_rows=60000, num_shards=16,
                                       exclude='chartqa', min_disk_gb=60, min_ram_gb=100))
      # user 2026-12-13 'Launch training now': the gate run's sft and export, not its serve (which failed twice)
      self.assertEqual((p['sft']['checkpoints_per_epoch'], p['base_tag'], p['require_done']),
                       (4, 'mt09e0f343078e', 'stage0/s0-us-central1-v6e-64:sft:export'))
      self.assertEqual(p['stage'], {'rows/train-rows.parquet': (EXP / 'runs/chart-sft/train-rows.parquet').resolve()})
      self.assertEqual(p['chain'][0], str((PROFILES / 'train-base.json').resolve()))
      # user 2026-12-13 "no we want to train vision encoder": the sweep trains the encoder, on the 2a training bundle
      # (the gate's tree plus the per-block vision remat), pinned by its sha256; never the gate run's own bundle
      self.assertIs(p['sft']['train_vision_encoder'], True)
      self.assertRegex(p['bundle_sha256'], r'^[0-9a-f]{64}$')
      self.assertEqual(p['bundle_from'], (EXP / 'runs/chart-sft/train-bundle').resolve())
      self.assertNotEqual(p['bundle_sha256'][:12], p['base_tag'][2:])      # the base stays the gate's conversion
    strip = lambda p: {k: v for k, v in p.items() if k not in ('run', 'sft', 'chain')}  # noqa: E731
    self.assertEqual(strip(profs['5e-6']), strip(profs['3e-5']))
    self.assertEqual({k: v for k, v in profs['5e-6']['sft'].items() if k != 'learning_rate'},
                     {k: v for k, v in profs['3e-5']['sft'].items() if k != 'learning_rate'})
    ev = d.check_profile(d.load_profile(self.eval_profile()))
    self.assertEqual((ev['plan'], ev['group']), (['setup', 'pexport', 'cserve'], 'chart-sft-eval'))
    self.assertIn('chart/cserve.sh', ev['stage'])
    self.assertTrue(all(p.is_file() for p in ev['stage'].values()), ev['stage'])
    real_eval = d.check_profile(d.load_profile(PROFILES / 'eval.json') | {'eval': dict(
        label='x-u00482', train_run='x', train_group='chart-sft', train_key='0123456789ab', update=482, step=482,
        ckpt=f'{GS}rebecca_central1/{d.EXP_NAME}/chart-sft/x/psft/0123456789ab/train/checkpoints/482')})
    self.assertEqual(real_eval['bundle_from'], (EXP / 'runs/stage0/s0-us-central1-v6e-64/bundle').resolve())   # serving: the gate's

  def test_refusals(self):
    base = json.loads((PROFILES / 'train-base.json').read_text())
    cases = [({'bogus': 1}, 'unknown keys'), ({'steps': 'setup,sft'}, "gate's"), ({'group': 'stage0'}, 'group'),
             ({'data': dict(base['data'], num_shards=8)}, 'multiple of 16'), ({'data': dict(base['data'], tag='gate')}, 'gate'),
             ({'sft': {'learning_rate': None}}, 'sft.learning_rate'), ({'sft': {'learning_rate': -1}}, 'positive'),
             ({'sft': {'learning_rate': 1e-5, 'checkpoints_per_epoch': 'four'}}, 'not a int'),
             ({'stage': {'../escape.parquet': 'x'}}, 'stage name'), ({'rows_file': 'rows/other.parquet'}, 'rows_file'),
             ({'require_done': 'stage0/run'}, 'require_done'), ({'data': dict(base['data'], exclude='mathvista')}, 'exclude'),
             ({'base_tag': 'a b'}, 'base_tag'),
             ({'sft': {'learning_rate': 1e-5, 'train_vision_encoder': 'yes'}}, 'not true or false'),
             ({'sft': {'learning_rate': 1e-5, 'train_vision_encoder': 1}}, 'not true or false'),
             ({'bundle_sha256': 'abc'}, 'bundle_sha256'),
             ({'bundle_sha256': None}, 'needs bundle_sha256')]   # a trained encoder runs only on a pinned bundle
    for over, why in cases:
      path = self.profile(**over)
      with self.assertRaises(ValueError, msg=over) as e:
        d.check_profile(d.load_profile(path))
      self.assertIn(why, str(e.exception), over)
    loop = write(self.tmp / 'loop.json', {'extends': 'loop.json'})
    with self.assertRaisesRegex(ValueError, 'extends itself'):
      d.load_profile(loop)
    # an eval profile needs its checkpoint, and the checkpoint must be the training run's own path
    with self.assertRaisesRegex(ValueError, 'eval.label'):
      d.check_profile(d.load_profile(PROFILES / 'eval.json'))
    bad = self.eval_profile(eval={'ckpt': f'{GS}rebecca_central1/elsewhere/482'})
    with self.assertRaisesRegex(ValueError, 'eval.ckpt'):
      d.check_profile(d.load_profile(bad))
    bad = self.eval_profile(eval={'train_key': 'xyz'})
    with self.assertRaisesRegex(ValueError, 'train_key'):
      d.check_profile(d.load_profile(bad))

  def test_plan_and_staged_set(self):
    self.assertEqual(d.plan_steps(['psft']), ['setup', 'pdata', 'psft'])
    self.assertEqual(d.plan_steps(['cserve']), ['setup', 'pexport', 'cserve'])
    self.assertEqual(d.plan_steps(['serve']), list(d.STEPS))                   # the gate's plan is what it was
    with self.assertRaises(ValueError):
      d.plan_steps(['train'])
    self.assertEqual((d.scope_of('psft'), d.scope_of('pexport'), d.scope_of('cserve'), d.scope_of('sft')), ('all', 'w0', 'all', 'all'))
    self.assertTrue(d.per_claim('pdata') and not d.per_claim('psft') and d.per_claim('data'))
    prof = d.check_profile(d.load_profile(self.profile()))
    names = [n for n, _ in d.stage_files(d.DEFAULT_ROWS, self.tmp / 'gate-bundle', prof)]
    self.assertIn('rows/train-rows.parquet', names)
    self.assertNotIn('rows/gate-rows.parquet', names)                        # the profile's rows take the gate rows' place
    self.assertTrue({'host/pdata.sh', 'host/psft.sh', 'host/pexport.sh', 'host/pdata_check.py'} <= set(names))
    self.assertEqual(len(names), len(set(names)))
    ev = d.check_profile(d.load_profile(self.eval_profile()))
    names = [n for n, _ in d.stage_files(d.DEFAULT_ROWS, None, ev)]
    for must in ('rows/dev-rows.parquet', 'chart/cserve.sh', 'chart/ceval_run.py', 'chart/ceval_tasks.py', 'chart/dev_images.py',
                 'chart/dev_score.py', 'chart/vero_chart_reward.py'):
      self.assertIn(must, names)
    self.assertFalse([n for n in names if n.startswith('chart/test_') or 'auto_eval' in n])   # controller-only files stay home
    self.assertEqual(d.parse_step_max('', True)['psft'], 72 * 3600)
    self.assertEqual(set(d.parse_step_max('')), set(d.STEPS))                  # the gate's limits table is unchanged
    with self.assertRaises(ValueError):
      d.parse_step_max('psft=1')                                              # not without a profile

  def keys(self, prof, **changed):
    names = d.stage_files(d.DEFAULT_ROWS, self.tmp / 'gate-bundle', prof)
    shas = {n: 'x' + n for n, _ in names}
    shas.update(changed)
    return d.profile_keys(shas, 'ab' * 32, 'mt09e0f343078e', 'v6e-64', prof)

  def test_keys(self):
    t0.fake_bundle(self.tmp / 'gate-bundle')
    profs = {lr: d.check_profile(d.load_profile(self.profile(f'{lr}.json', sft={'learning_rate': lr}))) for lr in (5e-6, 1e-5, 3e-5)}
    keys = {lr: self.keys(p) for lr, p in profs.items()}
    self.assertEqual(len({k['pdata'] for k in keys.values()}), 1)              # one data build for the three learning rates
    self.assertEqual(len({k['train'] for k in keys.values()}), 3)              # three training prefixes
    self.assertEqual(len({k['psft'] for k in keys.values()}), 3)
    k = keys[1e-5]
    p = profs[1e-5]
    changed = lambda **c: {s for s, v in self.keys(p, **c).items() if v != k[s]}  # noqa: E731
    # code: the step's key changes, the training prefix does not (a fixed launcher resumes the same checkpoints)
    self.assertEqual(changed(**{'host/sft_run.py': 'y'}), {'psft'})
    self.assertEqual(changed(**{'worker/run_sft.py': 'y'}), {'psft'})
    self.assertEqual(changed(**{'host/common.sh': 'y'}), {'pdata', 'psft', 'pexport', 'cserve'})
    # what training means: the recipe and the data move the prefix too
    self.assertEqual(changed(**{'host/sft_recipe.json': 'y'}), {'train', 'psft'})
    self.assertEqual(changed(**{'rows/train-rows.parquet': 'y'}), {'pdata', 'train', 'psft'})
    self.assertEqual(changed(**{'build_sft_parquet.py': 'y'}), {'pdata', 'train', 'psft', 'cserve'})
    self.assertEqual(changed(**{'host/export_check.py': 'y'}), {'base_export', 'pexport', 'cserve'})
    other = self.keys(dict(p, data=dict(p['data'], num_shards=32)))
    self.assertTrue(other['pdata'] != k['pdata'] and other['train'] != k['train'])
    # settings that leave the trained weights alone never move the prefix (Codex 2026-12-06): watchdogs, the checkpoint
    # period, keep, the floors and the host checks; the step's own key still sees them
    for section, over in [('sft', dict(stall_s=7200)), ('sft', dict(first_step_s=20000)), ('data', dict(min_rows=50000)),
                          ('data', dict(min_disk_gb=70)), ('data', dict(min_ram_gb=200)), ('data', dict(tag='chart2'))]:
      moved = self.keys(dict(p, **{section: dict(p[section], **over)}))
      self.assertEqual(moved['train'], k['train'], over)
    # what decides which checkpoints are saved and kept under the prefix does move it (Codex 2026-12-06, second pass)
    for over in (dict(checkpoints_per_epoch=8), dict(keep_extra=9), dict(min_updates=1000), dict(max_updates=1900)):
      self.assertNotEqual(self.keys(dict(p, sft=dict(p['sft'], **over)))['train'], k['train'], over)
    self.assertNotEqual(self.keys(dict(p, sft=dict(p['sft'], stall_s=7200)))['psft'], k['psft'])
    self.assertNotEqual(self.keys(dict(p, sft=dict(p['sft'], learning_rate=2e-5)))['train'], k['train'])
    # whether the vision encoder trains is what training means (user 2026-12-13): it moves the prefix; false is the
    # gate's frozen encoder, the same prefix as leaving it out (check_profile drops it)
    self.assertIs(p['sft']['train_vision_encoder'], True)
    frozen = {kk: v for kk, v in p['sft'].items() if kk != 'train_vision_encoder'}
    self.assertNotEqual(self.keys(dict(p, sft=frozen))['train'], k['train'])
    as_false = d.check_profile(d.load_profile(self.profile('f.json', sft={'learning_rate': 1e-5, 'train_vision_encoder': False})))
    self.assertNotIn('train_vision_encoder', as_false['sft'])
    self.assertEqual(self.keys(as_false)['train'], self.keys(dict(p, sft=frozen))['train'])
    as_null = d.check_profile(d.load_profile(self.profile('n.json', sft={'learning_rate': 1e-5, 'train_vision_encoder': None})))
    self.assertEqual(self.keys(as_null)['train'], self.keys(as_false)['train'])
    # the bundle (code) never moves the prefix, its pin included
    self.assertEqual(self.keys(dict(p, bundle_sha256='0' * 64))['train'], k['train'])
    self.assertNotEqual(self.keys(dict(p, data=dict(p['data'], max_response_tokens=8192)))['train'], k['train'])
    # what the worker's data key reads beyond the staged files (Codex c20261206-184847): the tokenizer pin and the excluded
    # ChartQA test parquet's pin move the prefix; without the exclusion the test parquet's pin does not
    names = d.stage_files(d.DEFAULT_ROWS, self.tmp / 'gate-bundle', p)
    shas, pins = {n: 'x' + n for n, _ in names}, d.data_pins()
    self.assertEqual(pins['chartqa'], '165263505f2998aba65d819b44be832edecd92d676fee2c030645f784cd55d06')
    pk = lambda prof, **pin: d.profile_keys(shas, 'ab' * 32, 'mt09e0f343078e', 'v6e-64', prof, pins=dict(pins, **pin))  # noqa: E731
    self.assertEqual(pk(p), k)
    self.assertEqual({s for s, v in pk(p, tokenizer='0' * 64).items() if v != k[s]}, {'train', 'psft'})
    self.assertEqual({s for s, v in pk(p, chartqa='0' * 64).items() if v != k[s]}, {'train', 'psft'})
    whole = dict(p, data={kk: v for kk, v in p['data'].items() if kk != 'exclude'})
    self.assertEqual(pk(whole, chartqa='0' * 64)['train'], pk(whole)['train'])
    self.assertNotEqual(pk(whole, tokenizer='0' * 64)['train'], pk(whole)['train'])
    ev = d.check_profile(d.load_profile(self.eval_profile()))
    ek = self.keys(ev)
    echanged = lambda **c: {s for s, v in self.keys(ev, **c).items() if v != ek[s]}  # noqa: E731
    self.assertEqual(echanged(**{'chart/ceval_run.py': 'y'}), {'cserve'})
    self.assertEqual(echanged(**{'rows/dev-rows.parquet': 'y'}), {'cserve'})
    self.assertEqual(echanged(**{'host/pexport.sh': 'y'}), {'base_export', 'pexport', 'cserve'})
    # the visual protocol: staged with every cserve run, in cserve's key and no other step's
    self.assertIn((d.PROTOCOL_NAME, d.VISUAL_PROTOCOL), d.stage_files(d.DEFAULT_ROWS, self.tmp / 'gate-bundle', ev))
    self.assertNotIn(d.PROTOCOL_NAME, [n for n, _ in d.stage_files(d.DEFAULT_ROWS, self.tmp / 'gate-bundle', p)])
    self.assertNotIn(d.PROTOCOL_NAME, [n for n, _ in d.stage_files(d.DEFAULT_ROWS, self.tmp / 'gate-bundle', {'stage': {}})])
    self.assertEqual(echanged(**{d.PROTOCOL_NAME: 'y'}), {'cserve'})
    # what inference and scoring read is in the eval's key (Codex 2026-12-06): the prompt and template, the dev rule
    for name in ('prompts/shared_format.py', 'prompts/chat_template.jinja', 'prompts/shared_system_prompt.txt', 'build_sft_parquet.py'):
      self.assertIn('cserve', echanged(**{name: 'y'}), name)
      self.assertNotIn('pexport', echanged(**{name: 'y'}), name)
    self.assertEqual(d.profile_keys({n: 'x' + n for n, _ in d.stage_files(d.DEFAULT_ROWS, None, ev)}, 'cd' * 32, 'mt09e0f343078e',
                                    'v6e-64', ev)['base_export'] != ek['base_export'], True)   # another MaxText: another base export

  def test_recover_only_is_never_blocked_by_the_eval_plan_checks(self):
    # Codex c20261206-200603: a recovery stops and releases whatever an earlier eval profile said
    ev = self.eval_profile('old.json', eval=dict(planned='482/964'))     # a plan without the step rule
    with self.assertRaises(ValueError):
      d.check_profile(d.load_profile(ev))
    self.assertEqual(d.check_profile(d.load_profile(ev), recover_only=True)['eval']['planned'], '482/964')
    unpinned = self.profile('unpinned.json', bundle_sha256=None)                # a trained encoder without its bundle pin
    with self.assertRaisesRegex(ValueError, 'needs bundle_sha256'):
      d.check_profile(d.load_profile(unpinned))
    self.assertIs(d.check_profile(d.load_profile(unpinned), recover_only=True)['sft']['train_vision_encoder'], True)
    malformed = self.profile('malformed.json', bundle_sha256='not-a-sha')   # Codex c20261213-002741: never blocks a recovery
    with self.assertRaisesRegex(ValueError, 'bundle_sha256'):
      d.check_profile(d.load_profile(malformed))
    self.assertEqual(d.check_profile(d.load_profile(malformed), recover_only=True)['bundle_sha256'], 'not-a-sha')
    # and result.txt is read with replacement wherever the driver parses it (recorded_line too)
    out = self.tmp / 'out'
    out.mkdir()
    (out / 'result.txt').write_bytes(b'S0_DONE step=setup \xff\nS0_DONE step=psft n=1 key=0123456789ab\n')
    with mock.patch.object(d, 'CTX', d.Context(out=out)):
      self.assertEqual(d.recorded_line('psft', '0123456789ab'), 'S0_DONE step=psft n=1 key=0123456789ab')

  def test_the_gates_keys_ignore_the_profile_files(self):
    rows = self.tmp / 'gate.parquet'
    rows.write_bytes(b'gate')
    shas = {n: 'x' + n for n, _ in d.stage_files(rows)}
    base = d.step_keys(shas, 'ab' * 32, 'mt-x', 'v6e-64', 'float32', 0.03)
    for name in ('host/pdata.sh', 'host/psft.sh', 'host/pexport.sh', 'host/pdata_check.py', 'chart/cserve.sh'):
      self.assertEqual(d.step_keys(dict(shas, **{name: 'changed'}), 'ab' * 32, 'mt-x', 'v6e-64', 'float32', 0.03), base, name)

  def test_environment_of_the_steps(self):
    prof = d.check_profile(d.load_profile(self.profile()))
    ctx = d.Context(run='cs-test', bucket='rebecca_central1', acc='v6e-64', hosts=16, chips=64, mt_sha='m', base_tag='mt09e0f343078e',
                    keys=dict({s: f'{i:012x}' for i, s in enumerate(d.ALL_STEPS)}, train='aaaaaaaaaaaa', base_export='bbbbbbbbbbbb'),
                    profile=prof, group='chart-sft', step_max=d.parse_step_max('pdata=8,psft=72', True))
    ctx.prof_env = d.profile_env(prof, ctx)
    env = dict(e.split('=', 1) for e in d.host_env(ctx, 'psft'))
    self.assertEqual({k: env[k] for k in ('S0_RUN_GROUP', 'S0_ROWS_FILE', 'S0_MAX_PROMPT_TOKENS', 'S0_MAX_RESPONSE_TOKENS',
                                           'S0_MIN_ROWS', 'S0_DATA_TAG', 'S0_DATA_NUM_SHARDS', 'S0_DATA_EXCLUDE', 'S0_SFT_LR',
                                           'S0_SFT_CKPT_PER_EPOCH', 'S0_SFT_MIN_UPDATES', 'S0_SFT_KEEP_EXTRA', 'S0_TRAIN_KEY',
                                           'S0_REQUIRE_DONE', 'S0_STEP_KEY')},
                     dict(S0_RUN_GROUP='chart-sft', S0_ROWS_FILE='rows/train-rows.parquet', S0_MAX_PROMPT_TOKENS='1280',
                          S0_MAX_RESPONSE_TOKENS='4096', S0_MIN_ROWS='60000', S0_DATA_TAG='chart', S0_DATA_NUM_SHARDS='16',
                          S0_DATA_EXCLUDE='chartqa', S0_SFT_LR='1e-05', S0_SFT_CKPT_PER_EPOCH='4', S0_SFT_MIN_UPDATES='1875',
                          S0_SFT_KEEP_EXTRA='4', S0_TRAIN_KEY='aaaaaaaaaaaa',
                          S0_REQUIRE_DONE='stage0/s0-us-central1-v6e-64:sft:export', S0_STEP_KEY=ctx.keys['psft']))
    self.assertEqual(env['S0_SFT_TRAIN_VISION'], '1')                         # host/psft.sh: --train-vision-encoder
    frozen = d.check_profile(d.load_profile(self.profile('frozen.json', sft={'learning_rate': 1e-5, 'train_vision_encoder': False})))
    self.assertFalse([e for e in d.profile_env(frozen, ctx) if e.startswith('S0_SFT_TRAIN_VISION')])
    self.assertIn(f"psft:{ctx.keys['psft']}", env['S0_KEYS'])
    for kv in d.host_env(ctx, 'psft'):   # what remote_s0.sh run lets through
      self.assertRegex(kv, r'^S0_[A-Z0-9_]+=[A-Za-z0-9._:/=-]*$')
    gate = d.Context(run='r', bucket='b', acc='v5p-32', hosts=4, chips=16, mt_sha='m', base_tag='t', keys={s: 'k' * 12 for s in d.STEPS})
    self.assertFalse([e for e in d.host_env(gate, 'sft') if e.startswith(('S0_RUN_GROUP', 'S0_SFT_', 'S0_DATA_'))])

  def test_checkpoint_notes(self):
    out = self.tmp / 'out'
    out.mkdir()
    ctx = d.Context(out=out, run='cs-test', region='us-central1', acc='v6e-64', bucket='rebecca_central1', group='chart-sft',
                    keys={'train': '0123456789ab'}, profile={'sft': {'learning_rate': 1e-5}})
    with mock.patch.object(pd, 'OUT', out):
      self.assertEqual(d.note_checkpoints(ctx, 'psft', 'running: 0 of 16 done; S0_PHASE step=psft phase=train committed=none mpu=1 end=1'), [])
      self.assertEqual(d.note_checkpoints(ctx, 'sft', 'S0_PHASE step=sft committed=482 mpu=1 end=1'), [])   # the gate's step: never
      # a line a read may have cut (no end marker, no step key at its end) gives no list (Codex c20261206-194652)
      self.assertEqual(d.note_checkpoints(ctx, 'psft', 'running: 0 of 16 done; S0_PHASE step=psft phase=train update=500 of=1926 '
                                                       'loss=0.5 sec=6.1 committed=482 mpu=1'), [])
      self.assertEqual(d.note_checkpoints(ctx, 'psft', 'S0_FAIL step=psft reason=bucket detail=x committed=482/964/19'), [])
      self.assertEqual(d.note_checkpoints(ctx, 'psft', 'running: 0 of 16 done; S0_PHASE step=psft phase=train update=500 of=1926 '
                                                       'loss=0.5 sec=6.1 committed=482 mpu=1 end=1'), [482])
      self.assertEqual(d.note_checkpoints(ctx, 'psft', 'S0_PHASE step=psft committed=482 mpu=1 end=1'), [])   # once
      rec = json.loads((out / 'checkpoints.json').read_text())
      self.assertEqual((rec['progress'], rec.get('finished'), rec.get('planned'), rec.get('reconciled')), (500, None, None, None))
      self.assertEqual(d.note_checkpoints(ctx, 'psft', 'running: 0 of 16 done; S0_PHASE step=psft phase=train update=990 of=1926 '
                                                       'committed=long mpu=1 planned=482/964/1446/1926 end=1'), [])   # a list too long: ignored
      rec = json.loads((out / 'checkpoints.json').read_text())
      self.assertEqual((rec['progress'], rec['planned'], sorted(rec['committed'])), (990, [482, 964, 1446, 1926], ['482']))
      self.assertEqual(d.note_checkpoints(ctx, 'psft', 'S0_PHASE step=psft update=10 of=1926 committed=482 mpu=1 end=1'), [])
      self.assertEqual(json.loads((out / 'checkpoints.json').read_text())['progress'], 990)   # never backwards
      self.assertEqual(d.note_checkpoints(ctx, 'psft', 'S0_DONE step=psft updates=1926 mpu=1 committed=482/964/1446/1926 '
                                                       'planned=482/964/1446/1926 key=0123456789ab workers=16'), [964, 1446, 1926])
      self.assertEqual(d.note_checkpoints(ctx, 'psft', '', reconciled=False), [])
      rec = json.loads((out / 'checkpoints.json').read_text())
      self.assertEqual((rec['progress'], rec['finished'], rec['reconciled']), (1926, True, False))
      d.note_checkpoints(ctx, 'psft', 'committed=482/964/1446/1926 mpu=1 end=1', reconciled=True)
      self.assertTrue(json.loads((out / 'checkpoints.json').read_text())['reconciled'])
      # a read that lists fewer removes nothing (merged: a partial read never wipes the list, Codex c20261206-200603);
      # an entry that is not a planned checkpoint at step update x mpu goes (it could only come from a damaged line)
      d.note_checkpoints(ctx, 'psft', 'committed=482 mpu=1 end=1', reconciled=True)
      self.assertEqual(sorted(int(u) for u in json.loads((out / 'checkpoints.json').read_text())['committed']), [482, 964, 1446, 1926])
      rec = json.loads((out / 'checkpoints.json').read_text())
      rec['committed']['19'] = dict(update=19, step=19, path=rec['ckpt_root'] + '/19', seen='t')
      rec['committed']['964']['step'] = 1928
      (out / 'checkpoints.json').write_text(json.dumps(rec))
      d.note_checkpoints(ctx, 'psft', 'S0_PHASE step=psft update=1926 end=1')
      self.assertEqual(sorted(int(u) for u in json.loads((out / 'checkpoints.json').read_text())['committed']), [482, 1446, 1926])
      self.assertIn('update 19 is not a planned checkpoint', (out / 'driver.log').read_text())
      d.note_checkpoints(ctx, 'psft', 'committed=482/964/1446/1926 mpu=1 end=1', reconciled=True)   # the read brings 964 back
      # Codex c20261206-201841, in one call: a stale local 482 -> 964 row and a read that confirms 482 at mpu 1
      rec = json.loads((out / 'checkpoints.json').read_text())
      rec['committed']['482'].update(step=964, path=rec['ckpt_root'] + '/964')
      (out / 'checkpoints.json').write_text(json.dumps(rec))
      d.note_checkpoints(ctx, 'psft', 'committed=482/964/1446/1926 mpu=1 end=1', reconciled=True)
      got = json.loads((out / 'checkpoints.json').read_text())
      self.assertEqual((got['committed']['482']['step'], got['committed']['482']['path'], got['reconciled']),
                       (482, rec['ckpt_root'] + '/482', True))
      self.assertEqual(sorted(int(u) for u in json.loads((out / 'checkpoints.json').read_text())['committed']), [482, 964, 1446, 1926])
      # a file of another group (or run, or train key) is never added to
      before = (out / 'checkpoints.json').read_text()
      other = d.Context(out=out, run='cs-test', region='us-central1', acc='v6e-64', bucket='rebecca_central1', group='chart-sft-b',
                        keys={'train': '0123456789ab'}, profile={})
      self.assertEqual(d.note_checkpoints(other, 'psft', 'S0_DONE step=psft committed=2000 mpu=1 key=0123456789ab'), [])
      self.assertEqual((out / 'checkpoints.json').read_text(), before)
      # an index that cannot be written: logged, never raised (the claim's stop and release must not stop on it)
      orig = Path.write_text
      def full(path, *a, **kw):
        if path.name.startswith('.checkpoints.json.'):
          raise OSError(28, 'No space left on device')
        return orig(path, *a, **kw)
      with mock.patch.object(Path, 'write_text', full):
        self.assertEqual(d.note_checkpoints(ctx, 'psft', 'S0_DONE step=psft committed=482/964/1446/1926/2000 planned=2000 mpu=1 '
                                                         'key=0123456789ab'), [2000])
      self.assertEqual((out / 'checkpoints.json').read_text(), before)
      self.assertIn('ALERT', (out / 'driver.log').read_text())
    rec = json.loads((out / 'checkpoints.json').read_text())
    root = f'{GS}rebecca_central1/{d.EXP_NAME}/chart-sft/cs-test/psft/0123456789ab/train/checkpoints'
    self.assertEqual((rec['run'], rec['group'], rec['train_key'], rec['lr'], rec['ckpt_root'], rec['mpu']),
                     ('cs-test', 'chart-sft', '0123456789ab', 1e-5, root, 1))
    self.assertEqual({u: (c['update'], c['step'], c['path']) for u, c in rec['committed'].items()},
                     {str(u): (u, u, f'{root}/{u}') for u in (482, 964, 1446, 1926)})
    # the path is the one host/psft.sh builds: common.sh's run prefix, /psft/<train key>/train/checkpoints
    got = subprocess.run(['bash', '-c', f'S0_ROOT=/nonexistent S0_BUCKET=rebecca_central1 S0_RUN=cs-test S0_RUN_GROUP=chart-sft '
                                        f'. "{HERE}/host/common.sh"; echo "$S0_RUN_PREFIX/psft/0123456789ab/train/checkpoints"'],
                         capture_output=True, text=True, check=False)
    self.assertEqual(got.stdout.strip(), root, got.stderr)


class CommonCase(Tmp):
  VARS = ('S0_RUN_PREFIX', 'S0_STATE_PREFIX', 'S0_DATA_KEY', 'S0_DATA_ROOT', 'S0_DATA_MARKER', 'S0_DATA_DIR', 'S0_ROWS',
          'S0_MAX_PROMPT_TOKENS', 'S0_MAX_RESPONSE_TOKENS', 'S0_MAX_TARGET_LENGTH', 'S0_MIN_ROWS', 'S0_BASE_ROOT', 'S0_ROWS_SHA')

  def staged(self, common):
    files = self.tmp / 'files'
    shutil.rmtree(files, ignore_errors=True)
    for name, src in [('host/common.sh', common), ('build_sft_parquet.py', d.BUILDER), ('snapshot.json', HERE / 'snapshot-24548b62.json'),
                      *((f'prompts/{n}', d.REPO / 'data/prompts' / n) for n in d.PROMPTS)]:
      (files / name).parent.mkdir(parents=True, exist_ok=True)
      shutil.copyfile(src, files / name)
    for name, data in (('rows/gate-rows.parquet', b'gate rows'), ('rows/train-rows.parquet', b'chart rows')):
      (files / name).parent.mkdir(parents=True, exist_ok=True)
      (files / name).write_bytes(data)
    return files

  def names(self, common, **env):
    files = self.staged(common)
    show = '; '.join(f'echo "{v}=${{{v}}}"' for v in self.VARS)
    p = subprocess.run(['bash', '-c', f'. "{files}/host/common.sh"; {show}'], capture_output=True, text=True, check=False,
                       env=dict(os.environ, S0_ROOT=str(self.tmp / 'root'), S0_RUN='r1', S0_BUCKET='rebecca_central1', S0_BASE_TAG='t', **env))
    self.assertEqual(p.returncode, 0, p.stderr)
    return dict(l.split('=', 1) for l in p.stdout.splitlines())

  def test_without_profile_variables_every_name_is_stage0s(self):
    original = EXP / 'stage0' / 'host' / 'common.sh'
    if not original.is_file():
      self.skipTest('no stage0/host/common.sh to compare with')
    mine, theirs = self.names(HERE / 'host' / 'common.sh'), self.names(original)
    self.assertEqual(mine, theirs)
    self.assertEqual((mine['S0_MAX_TARGET_LENGTH'], mine['S0_MIN_ROWS']), ('19456', '640'))
    self.assertIn('/stage0/r1', mine['S0_RUN_PREFIX'])
    self.assertIn('/data/gate-', mine['S0_DATA_ROOT'])

  def test_profile_variables(self):
    chart = dict(S0_RUN_GROUP='chart-sft', S0_ROWS_FILE='rows/train-rows.parquet', S0_MAX_PROMPT_TOKENS='1280',
                 S0_MAX_RESPONSE_TOKENS='4096', S0_MIN_ROWS='60000', S0_DATA_TAG='chart', S0_DATA_NUM_SHARDS='16', S0_DATA_EXCLUDE='chartqa')
    got = self.names(HERE / 'host' / 'common.sh', **chart)
    self.assertEqual(got['S0_RUN_PREFIX'], f'{GS}rebecca_central1/{d.EXP_NAME}/chart-sft/r1')
    self.assertEqual(got['S0_STATE_PREFIX'], got['S0_RUN_PREFIX'] + '/state')
    self.assertEqual((got['S0_MAX_TARGET_LENGTH'], got['S0_MIN_ROWS']), ('5376', '60000'))
    self.assertTrue(got['S0_ROWS'].endswith('/files/rows/train-rows.parquet'))
    self.assertRegex(got['S0_DATA_ROOT'], r'/data/chart-[0-9a-f]{12}-[0-9a-f]{12}$')
    plain = self.names(HERE / 'host' / 'common.sh', **dict(chart, S0_DATA_NUM_SHARDS='', S0_DATA_EXCLUDE=''))
    self.assertEqual(plain['S0_DATA_KEY'][:12], got['S0_DATA_KEY'][:12])       # the same rows file
    self.assertNotEqual(plain['S0_DATA_KEY'], got['S0_DATA_KEY'])              # the shards and the excluded test set count
    other = self.names(HERE / 'host' / 'common.sh', **dict(chart, S0_DATA_NUM_SHARDS='32'))
    self.assertNotEqual(other['S0_DATA_KEY'], got['S0_DATA_KEY'])
    # values a step could be steered by are neutralised, never expanded
    bad = self.names(HERE / 'host' / 'common.sh', S0_RUN_GROUP='../x', S0_ROWS_FILE='../../etc/passwd', S0_MAX_PROMPT_TOKENS='$(id)',
                     S0_DATA_TAG='a/b')
    self.assertIn('/GROUP-NOT-VALID/r1', bad['S0_RUN_PREFIX'])
    self.assertTrue(bad['S0_ROWS'].endswith('rows/NOT-A-ROWS-FILE.parquet'))
    self.assertEqual(bad['S0_MAX_PROMPT_TOKENS'], '1')
    self.assertIn('/data/TAG-NOT-VALID-', bad['S0_DATA_ROOT'])

  def test_make_room_touches_only_the_profile_cache(self):
    files = self.staged(HERE / 'host' / 'common.sh')
    root = self.tmp / 'root'
    env = dict(os.environ, S0_ROOT=str(root), S0_RUN='ce-b', S0_BUCKET='rebecca_central1', S0_RUN_GROUP='chart-sft-eval',
               S0_DATA_TAG='chart', S0_ROWS_FILE='rows/train-rows.parquet')
    show = subprocess.run(['bash', '-c', f'. "{files}/host/common.sh"; echo "$S0_SNAPSHOT"; echo "$S0_DATA_DIR"; echo "$S0_CACHE"'],
                          capture_output=True, text=True, env=env, check=False).stdout.split()
    snap, data, cache = map(Path, show)
    self.assertEqual((snap.parent.parent, cache), (root / 'cache', root / 'cache'))   # shared by every run of a profile
    # never touched: another run's files (the live gate's included), this step's data, anything outside the cache
    keep = [root / 'runs/ce-a/work/cserve/model/w.safetensors', root / 'runs/s0-us-central1-v6e-64/work/serve/model-base/w.safetensors',
            root / 'runs/s0-us-central1-v6e-64/work/snapshot/gemma-4-26B-A4B-24548b62/model-1.safetensors',
            root / 'runs/s0-us-central1-v6e-64/work/data/gate-x/train-00000.parquet', root / 'runs/ce-b/work/cserve/x',
            data / 'train-00000.parquet', root / 'runtime/rt/venv/bin/python']
    gone = [root / 'cache/build/a-old/train-00000.parquet', root / 'cache/serve-model/w.safetensors',
            root / 'cache/export-scratch/shard.safetensors', root / 'cache/data/chart-old/train-00000.parquet']
    for f in keep + gone + [snap / 'model-1.safetensors', snap / 'tokenizer.json']:
      f.parent.mkdir(parents=True, exist_ok=True)
      f.write_text('x')

    def room(*args, **extra):
      return subprocess.run(['bash', '-c', f'. "{files}/host/common.sh"; s0_make_room {" ".join(args)}; echo "rc=$?"'],
                            capture_output=True, text=True, env=dict(env, **extra), check=False).stdout.strip().splitlines()
    self.assertEqual(room('0'), ['rc=0'])                                     # room enough: nothing touched
    self.assertTrue(all(f.exists() for f in gone))
    out = room('100000000', 'keep-snapshot')                                  # never enough: every cache entry goes
    self.assertEqual(out[-1], 'rc=1')
    self.assertFalse([f for f in gone if f.exists()], out)
    self.assertTrue(all(f.exists() for f in keep), out)
    self.assertTrue((snap / 'model-1.safetensors').exists())                  # kept for a step that needs it
    self.assertEqual(room('100000000')[-2:], [f'removed {snap}/*.safetensors', 'rc=1'])
    self.assertTrue((snap / 'tokenizer.json').exists() and not (snap / 'model-1.safetensors').exists())
    self.assertTrue(all(f.exists() for f in keep))
    # a run the profile names as finished (evict_runs) may give up its downloads, never its logs; the run itself never
    out = room('100000000', S0_EVICT_RUNS='s0-us-central1-v6e-64:ce-b')
    self.assertFalse((root / 'runs/s0-us-central1-v6e-64/work/snapshot/gemma-4-26B-A4B-24548b62/model-1.safetensors').exists())
    self.assertFalse((root / 'runs/s0-us-central1-v6e-64/work/serve/model-base').exists())
    self.assertTrue((root / 'runs/ce-b/work/cserve/x').exists() and (root / 'runs/ce-a/work/cserve/model/w.safetensors').exists())
    # the gate itself (no profile group) only checks
    gate = room('100000000', S0_RUN_GROUP='', S0_RUN='s0-x')
    self.assertEqual(gate, ['rc=1'])
    self.assertTrue((root / 'runs/ce-a/work/cserve/model/w.safetensors').exists())

  def test_a_failure_line_can_carry_the_committed_checkpoints(self):
    files = self.staged(HERE / 'host' / 'common.sh')
    run_ = lambda extra: subprocess.run(  # noqa: E731
        ['bash', '-c', f'. "{files}/host/common.sh"; S0_STEP=psft S0_FAIL_EXTRA="$X" s0_fail final_unverified "no proof here"'],
        capture_output=True, text=True, check=False, env=dict(os.environ, S0_ROOT=str(self.tmp / 'root'), S0_RUN='r1', X=extra))
    p = run_('committed=482/964/1446/1926 mpu=1 bad token=$(id) x=y;z')
    self.assertEqual(p.returncode, 1)
    line = p.stdout.strip()
    self.assertEqual(line, 'S0_FAIL step=psft reason=final_unverified detail=no_proof_here committed=482/964/1446/1926 mpu=1')
    r = d.parse_result(line)
    self.assertEqual((r['reason'], r['committed'], r['mpu']), ('final_unverified', '482/964/1446/1926', '1'))
    self.assertEqual(run_('').stdout.strip(), 'S0_FAIL step=psft reason=final_unverified detail=no_proof_here')   # as before

  def test_require_done(self):
    files = self.staged(HERE / 'host' / 'common.sh')
    bin_dir = t0.write_scripts(self.tmp / 'bin', {'gcloud': t0.FAKE_GCLOUD})
    buckets = self.tmp / 'buckets'

    def check(req):
      p = subprocess.run(['bash', '-c', f'. "{files}/host/common.sh"; s0_require_done; echo "rc=$?"'], capture_output=True, text=True,
                         check=False, env=dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", S0_ROOT=str(self.tmp / 'root'), S0_RUN='r1',
                                               S0_BUCKET='rebecca_central1', FAKE_BUCKETS=str(buckets), S0_REQUIRE_DONE=req))
      return p.stdout.strip().splitlines()[-1], p.stdout + p.stderr
    self.assertEqual(check('')[0], 'rc=0')
    req = 'stage0/s0-us-central1-v6e-64:sft:export'   # train-base.json's (user 2026-12-13: serve no longer required)
    rc, text = check(req)
    self.assertEqual(rc, 'rc=1')
    self.assertIn('has no recorded sft step', text)
    state = buckets / 'rebecca_central1' / d.EXP_NAME / 'stage0' / 's0-us-central1-v6e-64' / 'state'
    state.mkdir(parents=True)
    (state / 'sft-0123456789ab.line').write_text('S0_DONE')
    rc, text = check(req)
    self.assertEqual(rc, 'rc=1')
    self.assertIn('no recorded export step', text)
    (state / 'export-0123456789ab.line').write_text('S0_DONE')
    self.assertEqual(check(req)[0], 'rc=0')                                 # recorded under any key, serve absent
    rc, text = check(f'{req}:serve')                                        # a step that is named is still required
    self.assertEqual(rc, 'rc=1')
    self.assertIn('no recorded serve step', text)
    (state / 'serve-ba9876543210.line').write_text('S0_DONE')
    self.assertEqual(check(f'{req}:serve')[0], 'rc=0')
    self.assertEqual(check('stage0/bad name:sft')[0], 'rc=2')


class ChartWorld(t0.World):
  """test_stage0's fake world, whose psft step reports committed checkpoints as host/sft_run.py does: in its phase lines
  while it runs and in its result line."""

  def __init__(self, *a, phase_committed='482', done_committed='482/964/1446/1926', ckpts_committed=None, **kw):
    super().__init__(*a, **kw)
    self.phase_committed, self.done_committed, self.ckpts_committed, self.envs = phase_committed, done_committed, ckpts_committed, []
    self.ckpts_reads = []

  def run_group(self, cmd, timeout, env=None):
    self.envs.append((cmd[2], (env or {}).get('S0_RUN_GROUP')))
    if cmd[2] == 'ckpts':                     # worker 0 lists psft's committed-checkpoint records (s0_host.sh ckpts)
      _, run_name, bucket, key = cmd[4:]
      self.ckpts_reads.append((run_name, bucket, key))
      self.calls.append(('remote', 0, 'ckpts'))
      # the records in the bucket: what the run committed (its result line's list) unless a test says otherwise
      have = self.ckpts_committed if self.ckpts_committed is not None else (self.done_committed or self.phase_committed)
      return 0, ckpts_reply(run_name, have), ''
    rc, out, err = super().run_group(cmd, timeout, env)
    if self.done_committed is None:
      return rc, out, err
    if cmd[2] == 'status' and cmd[4] == 'psft' and out.startswith('running:'):
      out = (f'running: 0 of {self.hosts} done; S0_PHASE step=psft phase=train launch=1 part=post update=500 of=1926 loss=0.5 '
             f'sec=6.1 committed={self.phase_committed} mpu=1 end=1')
    if cmd[2] == 'lines' and cmd[4] == 'psft':
      out = out.replace('S0_DONE step=psft n=1', f'S0_DONE step=psft n=1 mpu=1 committed={self.done_committed}')
      key = self.launches('psft')[-1][4].get('S0_STEP_KEY', 'none') if self.launches('psft') else 'none'
      out = re.sub(r'(S0_FAIL step=psft reason=\S+)(.*)$', rf'\1 detail=x committed={self.done_committed} mpu=1\2 key={key}', out,
                   flags=re.M)
    return rc, out, err


class DriverCase(Tmp):
  UNCAPPED = ('--cap', 'inf', '--max-wait-h', 'inf')

  def setUp(self):
    super().setUp()
    self.an = self.tmp / 'analysis'
    self.an.mkdir()
    (self.an / 'claim_slot.py').write_text('raise SystemExit("the tests never run this")\n')
    self.saved = (sys.argv[:], pd.OUT, d.CTX)
    self.addCleanup(self.restore)
    self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))

  def restore(self):
    sys.argv[:], pd.OUT, d.CTX = self.saved

  def world(self, **kw):
    return ChartWorld(self.an, hosts=16, acc='v6e-64', zones=('us-central1-b',), **kw)

  def drive(self, world, out, *args):
    world.out = out
    gc.collect()

    def bundle(directory, rebuild=False, tree=None):   # pylint: disable=unused-argument
      have = d.bundle_sha(directory)
      assert have, 'the profile seeds the bundle; the driver never builds one'
      return have
    no_shell = mock.Mock(side_effect=AssertionError('a real command was issued'))
    with contextlib.ExitStack() as stack:
      for target, new in [('time.time', world.time), ('time.sleep', world.sleep), ('subprocess.Popen', no_shell),
                          ('subprocess.run', no_shell), ('subprocess.call', no_shell), ('os.system', no_shell)]:
        stack.enter_context(mock.patch(target, new))
      for obj, name, new in [(pd, 'AN', self.an), (pd, 'run', world.run), (rl_driver, 'run_group', world.run_group),
                             (d, 'build_bundle', bundle), (d, 'LOCK_DIR', self.tmp / 'locks')]:
        stack.enter_context(mock.patch.object(obj, name, new))
      stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
      try:
        return d.main([str(out), *args])
      except SystemExit as e:
        return e.code

  def test_a_training_run_records_its_committed_checkpoints(self):
    out, w = self.tmp / 'out', self.world(durations={'psft': 600})
    code = self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED)
    self.assertEqual(code, 0, (out / 'driver.log').read_text())
    self.assertEqual([l[1] for l in w.launched], ['setup', 'pdata', 'psft'])
    launch = json.loads((out / 'launch.json').read_text())
    keys = launch['keys']
    self.assertEqual((launch['run'], launch['region'], launch['acc'], launch['steps']), ('cs-test', 'us-central1', 'v6e-64',
                                                                                         ['setup', 'pdata', 'psft']))
    self.assertEqual(launch['profile']['group'], 'chart-sft')
    self.assertEqual(launch['maxtext_tarball_sha256'], d.bundle_sha(self.tmp / 'gate-bundle'))   # the gate's bundle, copied
    self.assertEqual(launch['base_tag'], 'mt09e0f343078e')                     # the gate's base, never another conversion
    env = w.launches('psft')[0][4]
    self.assertEqual((env['S0_STEP_KEY'], env['S0_TRAIN_KEY'], env['S0_RUN_GROUP'], env['S0_SFT_LR'], env['S0_BASE_TAG'],
                      env['S0_STEP_LIMIT_S']), (keys['psft'], keys['train'], 'chart-sft', '1e-05', 'mt09e0f343078e', str(72 * 3600)))
    self.assertEqual(w.launches('pdata')[0][2], 'all')
    rec = json.loads((out / 'checkpoints.json').read_text())
    root = f"{GS}rebecca_central1/{d.EXP_NAME}/chart-sft/cs-test/psft/{keys['train']}/train/checkpoints"
    self.assertEqual(sorted(int(u) for u in rec['committed']), [482, 964, 1446, 1926])
    self.assertEqual(rec['committed']['482']['path'], f'{root}/482')
    self.assertEqual((rec['ckpt_root'], rec['lr'], rec['train_key']), (root, 1e-5, keys['train']))
    self.assertIn('psft checkpoints committed: update 482', (out / 'driver.log').read_text())
    # the record and state reads look under the profile's group
    self.assertTrue(all(g == 'chart-sft' for op, g in w.envs if op in ('record', 'state')), w.envs)
    self.assertIn(f"psft-{keys['psft']}", w.bucket)
    self.assertNotIn(f"pdata-{keys['pdata']}", w.bucket)                     # per claim: never recorded

  def test_a_restart_skips_the_recorded_step_and_keeps_the_notes(self):
    out, w = self.tmp / 'out', self.world(done_committed='482/964')
    prof = self.profile()
    self.assertEqual(self.drive(w, out, '--profile', str(prof), *self.UNCAPPED), 0)
    keys = json.loads((out / 'launch.json').read_text())['keys']
    (out / 'checkpoints.json').unlink()
    (out / 'result.txt').unlink()           # as if this machine lost them: the stored line is read back from the bucket
    w.bucket[f"psft-{keys['psft']}"] = f"S0_DONE step=psft n=1 mpu=1 committed=482/964/1446/1926 key={keys['psft']}"
    w2 = self.world()
    w2.bucket = w.bucket
    self.assertEqual(self.drive(w2, out, '--profile', str(prof), *self.UNCAPPED), 0)
    self.assertEqual([l[1] for l in w2.launched], ['setup', 'pdata'])
    rec = json.loads((out / 'checkpoints.json').read_text())
    self.assertEqual(sorted(int(u) for u in rec['committed']), [482, 964, 1446, 1926])

  def test_a_failed_training_still_records_its_checkpoints(self):
    # e.g. final_unverified after a preemption between the last commit and the end acknowledgements, with every phase
    # line that named update 1926 missed: the failure line itself names the committed checkpoints
    out, w = self.tmp / 'out', self.world(phase_committed='none', fail={'psft': (0, 'final_unverified')})
    self.assertEqual(self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED), 1)
    rec = json.loads((out / 'checkpoints.json').read_text())
    self.assertEqual(sorted(int(u) for u in rec['committed']), [482, 964, 1446, 1926])
    self.assertIn('reason=final_unverified', (out / 'result.txt').read_text())

  def test_recover_only_ends_an_open_claim_and_claims_nothing(self):
    out, w = self.tmp / 'out', self.world()
    prof = str(self.profile())
    self.assertEqual(self.drive(w, out, '--profile', prof, *self.UNCAPPED, '--recover-only'), 0)   # nothing open: nothing done
    self.assertEqual(w.claims, [])
    # an intent left by a driver that died while its claim helper ran: Jobman is asked, finds none, the entry is cleared
    (out / 'state.json').write_text(json.dumps(dict(chip_hours=1.0, claims=1, open=dict(
        name='vero-s0-us-central1-v6e-64-20261207T000000Z-1-abcd', chips=64, t0=1_800_000_000.0, phase='claiming', receipt_sha=None))))
    self.assertEqual(self.drive(w, out, '--profile', prof, *self.UNCAPPED, '--recover-only'), 0)
    self.assertIsNone(json.loads((out / 'state.json').read_text())['open'])
    self.assertTrue(any(c[0] == 'jobman_check.py' and c[1] == 'named' for c in w.helper_calls), w.helper_calls)
    self.assertEqual((w.claims, w.launched), ([], []))
    # a claim Jobman still lists under that name and no receipt: left open, exit 6 (a person must close it)
    (out / 'state.json').write_text(json.dumps(dict(chip_hours=1.0, claims=1, open=dict(
        name='vero-s0-us-central1-v6e-64-20261207T000000Z-2-abcd', chips=64, t0=1_800_000_000.0, phase='claiming', receipt_sha=None))))
    w.named_open = ('vero-s0-us-central1-v6e-64-20261207T000000Z-2-abcd',)
    self.assertEqual(self.drive(w, out, '--profile', prof, *self.UNCAPPED, '--recover-only'), 6)
    self.assertEqual(json.loads((out / 'state.json').read_text())['open']['phase'], 'orphan')

  def test_the_claim_end_reads_the_committed_checkpoints(self):
    # no line of the run named a checkpoint (folds hid worker 0's): the read at the claim's end finds all four
    out, w = self.tmp / 'out', self.world(phase_committed='none', done_committed=None, ckpts_committed='482/964/1446/1926')
    self.assertEqual(self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED), 0)
    keys = json.loads((out / 'launch.json').read_text())['keys']
    self.assertEqual(w.ckpts_reads, [('cs-test', 'rebecca_central1', keys['train'])])
    self.assertEqual(sorted(int(u) for u in json.loads((out / 'checkpoints.json').read_text())['committed']), [482, 964, 1446, 1926])
    self.assertLess(w.envs.index(('ckpts', 'chart-sft')), w.envs.index(('stop', 'chart-sft')))   # before the stop
    # on a recovery the inputs are not built yet: the earlier start's staged set and train key are used (launch.json)
    ctx = d.Context(out=out, run='cs-test', region='us-central1', acc='v6e-64', bucket='rebecca_central1', group='chart-sft',
                    plan=['setup', 'pdata', 'psft'], profile={'sft': {'learning_rate': 1e-5}})
    sent = []

    class Sl:   # pylint: disable=too-few-public-methods
      name = 'claim'

      answer = ckpts_reply('cs-test', '482/964/1446/1926/2000')

      def send(self, *args, timeout, group=None):   # pylint: disable=unused-argument
        sent.append(args + (group,))
        if isinstance(self.answer, Exception):
          raise self.answer
        return 0, self.answer, ''
    sl = Sl()
    with mock.patch.object(pd, 'OUT', out):
      d.discover_checkpoints(ctx, sl)
    launch = json.loads((out / 'launch.json').read_text())
    self.assertEqual(sent, [('ckpts', launch['stage_files'], 'cs-test', 'rebecca_central1', keys['train'], 'chart-sft')])
    rec = json.loads((out / 'checkpoints.json').read_text())
    self.assertIn('2000', rec['committed'])
    self.assertIs(rec['reconciled'], True)
    # the group is the earlier start's (launch.json), whatever this call's context says
    ctx.group = 'chart-sft-other'
    sl.answer = 'S0_CKPTS_FAIL HTTPError 503'
    with mock.patch.object(pd, 'OUT', out):
      d.discover_checkpoints(ctx, sl)
    self.assertEqual(sent[-1][-1], 'chart-sft')
    self.assertIs(json.loads((out / 'checkpoints.json').read_text())['reconciled'], False)   # no answer: unreconciled
    ctx.group = 'chart-sft'
    with mock.patch.object(pd, 'OUT', out):
      sl.answer = ckpts_reply('cs-test', '482')
      d.discover_checkpoints(ctx, sl)
      self.assertIs(json.loads((out / 'checkpoints.json').read_text())['reconciled'], True)
      sl.answer = RuntimeError('ssh died')
      d.discover_checkpoints(ctx, sl)                                       # never raises
      self.assertIs(json.loads((out / 'checkpoints.json').read_text())['reconciled'], False)
      d.note_checkpoints(ctx, 'psft', 'S0_CKPTS run=cs-test committed=482 mpu=1', keys['train'], 'chart-sft', reconciled=True)
      d.unreconciled(ctx, 'the slice is gone')                              # finish(): a slice gone before the read
      self.assertIs(json.loads((out / 'checkpoints.json').read_text())['reconciled'], False)
    self.assertIn('the read of the committed checkpoints at the claim end failed', (out / 'driver.log').read_text())
    self.assertIn('the slice is gone', (out / 'driver.log').read_text())

  def test_a_preempted_claim_leaves_the_index_unreconciled_until_the_next_read(self):
    out, w = self.tmp / 'out', self.world(durations={'psft': 3000}, preempt={1: 2500}, phase_committed='none')
    marks = []
    real = d.note_checkpoints

    def spy(ctx, step, line, train_key=None, group=None, reconciled=None):
      if reconciled is not None:
        marks.append(reconciled)
      return real(ctx, step, line, train_key, group, reconciled)
    with mock.patch.object(d, 'note_checkpoints', spy):
      self.assertEqual(self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED), 0, (out / 'driver.log').read_text())
    self.assertGreaterEqual(len(w.claims), 2)
    self.assertIn('is gone before the claim-end read', (out / 'driver.log').read_text())
    self.assertEqual((marks[0], marks[-1]), (False, True))                  # the gone slice, then the last claim's read
    # each claim's psft start marks it unreconciled (Codex c20261206-193010): claim 1 start and gone, claim 2 start
    self.assertGreaterEqual(marks.count(False), 3)
    self.assertIn('starts psft', (out / 'driver.log').read_text())
    self.assertIs(json.loads((out / 'checkpoints.json').read_text())['reconciled'], True)

  def test_an_unwritable_checkpoint_index_never_keeps_a_claim_open(self):
    # Codex c20261206-184847: the claim's stop and release happen whatever the index write does
    out, w = self.tmp / 'out', self.world()
    orig = Path.write_text

    def full(path, *a, **kw):
      if path.name.startswith('.checkpoints.json.'):
        raise OSError(28, 'No space left on device')
      return orig(path, *a, **kw)
    with mock.patch.object(Path, 'write_text', full):
      self.assertEqual(self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED), 0)
    self.assertFalse((out / 'checkpoints.json').exists())
    self.assertEqual(len(w.claims), 1)
    self.assertEqual(w.releases, [1])
    self.assertIsNone(json.loads((out / 'state.json').read_text())['open'])
    self.assertTrue(w.ops(1, 'stop'))
    self.assertIn('could not be written', (out / 'driver.log').read_text())

  def test_a_group_change_in_the_same_out_dir_is_refused(self):
    out, w = self.tmp / 'out', self.world()
    self.assertEqual(self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED), 0)
    n = len(w.claims)
    self.assertEqual(self.drive(w, out, '--profile', str(self.profile('g.json', group='chart-sft-b')), *self.UNCAPPED), 2)
    self.assertEqual(len(w.claims), n)
    self.assertEqual(json.loads((out / 'run.json').read_text())['group'], 'chart-sft')
    # an index of another group in a fresh OUT_DIR (copied by hand, say) is refused too
    out2 = self.tmp / 'out2'
    out2.mkdir()
    rec = json.loads((out / 'checkpoints.json').read_text())
    (out2 / 'checkpoints.json').write_text(json.dumps(dict(rec, group='chart-sft-b')))
    self.assertEqual(self.drive(self.world(), out2, '--profile', str(self.profile()), *self.UNCAPPED), 2)
    self.assertIn('Use a new run name and OUT_DIR', (out2 / 'driver.log').read_text())

  def test_the_train_key_is_bound_in_run_json(self):
    # Codex c20261206-193010: an LR change in an existing OUT_DIR is refused whether or not checkpoints.json exists
    out, w = self.tmp / 'out', self.world()
    self.assertEqual(self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED), 0)
    keys = json.loads((out / 'launch.json').read_text())['keys']
    self.assertEqual(json.loads((out / 'run.json').read_text())['train_key'], keys['train'])
    (out / 'checkpoints.json').unlink()
    n = len(w.claims)
    self.assertEqual(self.drive(w, out, '--profile', str(self.profile('lr.json', sft={'learning_rate': 3e-5})), *self.UNCAPPED), 2)
    self.assertEqual(len(w.claims), n)
    self.assertIn('(run.json)', (out / 'driver.log').read_text())
    # a start's replay of result.txt takes only lines of the current psft key (another key's line is another start's)
    (out / 'result.txt').write_text(f"S0_DONE step=psft n=1 mpu=1 committed=482/964 key={keys['psft']}\n"
                                    'S0_DONE step=psft n=1 mpu=1 committed=1446/2000 key=ffffffffffff\n'
                                    'S0_FAIL step=psft reason=x committed=3000 mpu=1\n')
    self.assertEqual(self.drive(self.world(), out, '--profile', str(self.profile()), *self.UNCAPPED), 0)
    committed = json.loads((out / 'checkpoints.json').read_text())['committed']
    self.assertTrue({'482', '964'} <= set(committed))
    self.assertFalse({'2000', '3000'} & set(committed))

  def test_recover_only_ignores_a_run_json_without_group(self):
    # Codex c20261206-193010: a run.json written before the group binding never keeps a recovery from ending a claim
    out = self.tmp / 'out'
    out.mkdir()
    (out / 'run.json').write_text(json.dumps(dict(run='cs-test', region='us-central1', acc='v6e-64', bucket='rebecca_central1')))
    (out / 'state.json').write_text(json.dumps(dict(chip_hours=1.0, claims=1, open=dict(
        name='vero-s0-us-central1-v6e-64-20261207T000000Z-1-abcd', chips=64, t0=1_800_000_000.0, phase='claiming', receipt_sha=None))))
    w = self.world()
    self.assertEqual(self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED, '--recover-only'), 0)
    self.assertIsNone(json.loads((out / 'state.json').read_text())['open'])
    self.assertEqual(self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED), 2)   # a start still binds it

  def test_an_index_defect_never_interrupts_training(self):
    # Codex c20261206-193010: a non-dict index is an unreadable one; a note that raises never stops the step
    out = self.tmp / 'out'
    out.mkdir()
    (out / 'checkpoints.json').write_text('[]')
    ctx = d.Context(out=out, run='cs-test', region='us-central1', acc='v6e-64', bucket='rebecca_central1', group='chart-sft',
                    keys={'train': '0123456789ab'}, profile={})
    with mock.patch.object(pd, 'OUT', out):
      self.assertEqual(d.note_checkpoints(ctx, 'psft', 'S0_PHASE step=psft committed=482 mpu=1 end=1'), [482])
    self.assertIn('482', json.loads((out / 'checkpoints.json').read_text())['committed'])
    (out / 'checkpoints.json').write_text('[]')
    self.assertEqual(self.drive(self.world(), out, '--profile', str(self.profile()), *self.UNCAPPED), 2)   # a start: refused
    out2, w = self.tmp / 'out2', self.world()
    with mock.patch.object(d, 'note_checkpoints', side_effect=RuntimeError('index defect')):
      self.assertEqual(self.drive(w, out2, '--profile', str(self.profile()), *self.UNCAPPED), 0, (out2 / 'driver.log').read_text())
    self.assertEqual([l[1] for l in w.launched], ['setup', 'pdata', 'psft'])
    self.assertEqual(w.releases, [1])
    self.assertIn('checkpoints.json note failed', (out2 / 'driver.log').read_text())

  def test_the_out_dir_format(self):
    # Codex c20261206-194652: a start refuses an OUT_DIR of another (or no) format; --recover-only works on any format
    out, w = self.tmp / 'out', self.world()
    self.assertEqual(self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED), 0)
    have = json.loads((out / 'run.json').read_text())
    self.assertEqual(have['format'], d.RUN_FORMAT)
    for old in (None, d.RUN_FORMAT - 1):
      (out / 'run.json').write_text(json.dumps({k: v for k, v in dict(have, format=old).items() if v is not None}))
      n = len(w.claims)
      self.assertEqual(self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED), 2)
      self.assertEqual(len(w.claims), n)
    (out / 'state.json').write_text(json.dumps(dict(chip_hours=1.0, claims=1, open=dict(
        name='vero-s0-us-central1-v6e-64-20261207T000000Z-1-abcd', chips=64, t0=1_800_000_000.0, phase='claiming', receipt_sha=None))))
    self.assertEqual(self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED, '--recover-only'), 0)
    self.assertIsNone(json.loads((out / 'state.json').read_text())['open'])
    # an earlier format's staged s0_host.sh answers the claim-end read in one line: taken on a recovery only
    keys = json.loads((out / 'launch.json').read_text())['keys']
    ctx = d.Context(out=out, run='cs-test', region='us-central1', acc='v6e-64', bucket='rebecca_central1', group='chart-sft',
                    plan=['setup', 'pdata', 'psft'], profile={'sft': {'learning_rate': 1e-5}})

    class Sl:   # pylint: disable=too-few-public-methods
      name = 'claim'

      def send(self, *args, timeout, group=None):   # pylint: disable=unused-argument
        return 0, 'S0_CKPTS run=cs-test committed=482/964/1446/1926/2000 mpu=1', ''
    with mock.patch.object(pd, 'OUT', out):
      d.discover_checkpoints(ctx, Sl())
      self.assertIs(json.loads((out / 'checkpoints.json').read_text())['reconciled'], False)   # a start: never
      ctx.recover_only = True
      d.discover_checkpoints(ctx, Sl())
    rec = json.loads((out / 'checkpoints.json').read_text())
    self.assertEqual((rec['reconciled'], '2000' in rec['committed'], rec['train_key']), (True, True, keys['train']))

  def test_a_result_txt_with_invalid_utf8_never_aborts_the_start(self):
    out, w = self.tmp / 'out', self.world()
    self.assertEqual(self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED), 0)
    keys = json.loads((out / 'launch.json').read_text())['keys']
    (out / 'result.txt').write_bytes(b'S0_DONE step=setup \xff\xfe\n' +
                                     f"S0_DONE step=psft n=1 mpu=1 committed=482/964/1446/1926 key={keys['psft']}\n".encode())
    (out / 'checkpoints.json').unlink()
    self.assertEqual(self.drive(self.world(), out, '--profile', str(self.profile()), *self.UNCAPPED), 0)
    self.assertEqual(sorted(int(u) for u in json.loads((out / 'checkpoints.json').read_text())['committed']), [482, 964, 1446, 1926])

  def test_rl_zero_state_without_open_counts_as_waiting(self):
    # Codex c20261206-184847: a live RL-Zero driver whose state.json lacks "open" ({} included) waits (fail closed)
    for state in ({}, [], {'chip_hours': 1.0}, {'open': None}):
      rlz = self.tmp / 'rlz'
      rlz.mkdir(exist_ok=True)
      (rlz / 'state.json').write_text(json.dumps(state))
      with mock.patch.object(d, 'rl_driver_out', side_effect=lambda pid: str(rlz)):
        self.assertTrue(d.rl_waiting([str(rlz)]), state)
    (rlz / 'state.json').write_text(json.dumps({'open': {'name': 'c'}}))
    with mock.patch.object(d, 'rl_driver_out', side_effect=lambda pid: str(rlz)):
      self.assertFalse(d.rl_waiting([str(rlz)]))

  def test_a_changed_train_key_is_refused_and_never_mixed(self):
    out, w = self.tmp / 'out', self.world()
    self.assertEqual(self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED), 0)
    before = (out / 'checkpoints.json').read_text()
    # the same run name and OUT_DIR with a setting that changes what is trained or kept: refused before anything is claimed
    n = len(w.claims)
    code = self.drive(w, out, '--profile', str(self.profile('p2.json', sft={'learning_rate': 1e-5, 'checkpoints_per_epoch': 2})),
                      *self.UNCAPPED)
    self.assertEqual(code, 2)
    self.assertEqual(len(w.claims), n)
    self.assertIn('Use a new run name and OUT_DIR', (out / 'driver.log').read_text())
    self.assertEqual((out / 'checkpoints.json').read_text(), before)
    # and a note of another key is never merged into the file
    ctx = d.Context(out=out, run='cs-test', region='us-central1', acc='v6e-64', bucket='rebecca_central1', group='chart-sft',
                    keys={'train': 'ffffffffffff'}, profile={})
    with mock.patch.object(pd, 'OUT', out):
      self.assertEqual(d.note_checkpoints(ctx, 'psft', 'S0_DONE step=psft committed=482 mpu=1 key=0123456789ab'), [])
    self.assertEqual((out / 'checkpoints.json').read_text(), before)

  def test_profile_runs_yield_to_rl_zero(self):
    # user 2026-12-07 'rl-zero should come ahead of Vero': a chart run (v6e-64) claims nothing while an RL-Zero driver waits
    out, w = self.tmp / 'out', self.world()
    answers = iter([True, True])
    with mock.patch.object(d, 'rl_waiting', side_effect=lambda outs: next(answers, False)) as waiting:
      self.assertEqual(self.drive(w, out, '--profile', str(self.profile()), *self.UNCAPPED), 0)
    self.assertGreaterEqual(waiting.call_count, 3)
    self.assertEqual([Path(o).name for o in waiting.call_args_list[0][0][0]], list(d.YIELD_TO))
    log = (out / 'driver.log').read_text()
    self.assertIn('yielding to OLMicro RL-Zero', log)
    self.assertLess(log.index('yielding to OLMicro RL-Zero'), log.index('claimed '))   # no claim while it waited
    with mock.patch.object(d, 'rl_waiting', side_effect=AssertionError('asked')):      # --yield-to '' turns it off
      self.assertEqual(self.drive(self.world(), self.tmp / 'out2', '--profile', str(self.profile('q.json', run='cs-test2')),
                                  *self.UNCAPPED, '--yield-to', ''), 0)

  def matching_protocol(self, prof_path):
    """A visual protocol that names what the driver stages for this eval profile (patched in as d.VISUAL_PROTOCOL)."""
    prof = d.check_profile(d.load_profile(prof_path))
    path = self.tmp / 'visual_protocol.json'
    path.write_text(json.dumps(visual_protocol_for(d.stage_files(None, self.tmp / 'gate-bundle', prof), prof.get('serve') or {})))
    return path

  def test_an_eval_run(self):
    out, w = self.tmp / 'eval', self.world()
    prof = self.eval_profile()
    # a stale protocol (Codex c20261206-203202): refused before any claim, with a result line the watcher fails loudly
    stale = json.loads(self.matching_protocol(prof).read_text())
    stale['files']['chart/ceval_run.py']['sha256'] = '0' * 64
    (self.tmp / 'stale.json').write_text(json.dumps(stale))
    with mock.patch.object(d, 'VISUAL_PROTOCOL', self.tmp / 'stale.json'):
      self.assertEqual(self.drive(w, out, '--profile', str(prof), *self.UNCAPPED), 2)
    self.assertEqual(w.claims, [])
    self.assertRegex((out / 'result.txt').read_text(), r'S0_FAIL step=cserve reason=protocol_stale detail=\S*chart/ceval_run\.py')
    with mock.patch.object(d, 'VISUAL_PROTOCOL', self.matching_protocol(prof)):
      self.assertEqual(self.drive(w, out, '--profile', str(prof), *self.UNCAPPED), 0)
    self.assertEqual([(l[1], l[2]) for l in w.launched], [('setup', 'all'), ('pexport', 'w0'), ('cserve', 'all')])
    env = w.launches('cserve')[0][4]
    keys = json.loads((out / 'launch.json').read_text())['keys']
    self.assertEqual((env['S0_RUN_GROUP'], env['S0_EVAL_UPDATE'], env['S0_EVAL_STEP'], env['S0_EVAL_TRAIN_KEY'], env['S0_EVAL_LR'],
                      env['S0_BASE_EXPORT_KEY'], env['S0_CSERVE_MAX_SEQS']),
                     ('chart-sft-eval', '482', '482', '0123456789ab', '1e-05', keys['base_export'], '16'))
    self.assertIn(f"pexport:{keys['pexport']}", env['S0_KEYS'])
    self.assertFalse((out / 'checkpoints.json').exists())

  def test_dry_run_and_refused_mixes(self):
    out = self.tmp / 'dry'
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), mock.patch.object(d, 'LOCK_DIR', self.tmp / 'locks'), \
         mock.patch('subprocess.run', mock.Mock(side_effect=AssertionError('a command ran'))):
      code = d.main([str(out), '--profile', str(self.profile()), *self.UNCAPPED, '--dry-run'])
    text = buf.getvalue()
    self.assertEqual(code, 0, text)
    self.assertFalse(out.exists())                                            # nothing created
    self.assertIn('steps: setup, pdata, psft', text)
    self.assertIn('S0_SFT_LR=1e-05', text)
    self.assertIn('psft checkpoints: ' + GS + 'rebecca_central1/', text)
    self.assertIn('step psft (every worker', text)
    for extra in (['--rows', str(self.tmp / 'x')], ['--steps', 'setup'], ['--acc', 'v5p-32'], ['--run', 'other'], ['--rebuild-bundle']):
      err = io.StringIO()
      with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as e:
        d.main([str(out), '--profile', str(self.profile()), *self.UNCAPPED, *extra, '--dry-run'])
      self.assertEqual(e.exception.code, 2, extra)
    err = io.StringIO()
    with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as e:   # the profile steps need a profile
      d.main([str(out), '--steps', 'psft', *self.UNCAPPED, '--dry-run'])
    self.assertEqual(e.exception.code, 2)
    self.assertIn('only under a --profile', err.getvalue())
    # the bundle pin (bundle_sha256): a bundle_from holding another MaxText tarball stops the dry run and the start,
    # before anything is staged or claimed
    other = self.profile('other.json', bundle_sha256='0' * 64)
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err), \
         mock.patch.object(d, 'LOCK_DIR', self.tmp / 'locks'):
      self.assertEqual(d.main([str(out), '--profile', str(other), *self.UNCAPPED, '--dry-run']), 2)
    self.assertIn('the profile pins 000000000000 (bundle_sha256)', err.getvalue())
    self.assertFalse(out.exists())
    w = self.world()
    self.assertEqual(self.drive(w, self.tmp / 'pinned', '--profile', str(other), *self.UNCAPPED), 2)
    self.assertIn('the profile pins 000000000000', (self.tmp / 'pinned' / 'driver.log').read_text())
    self.assertEqual((w.claims, w.remote), ([], []))                         # nothing claimed, nothing sent
    # a bundle_from that is not built yet (Codex c20261213-002741): the dry run stops as the start would
    unbuilt = self.profile('unbuilt.json', bundle_from=str(self.tmp / 'no-bundle'))
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err), \
         mock.patch.object(d, 'LOCK_DIR', self.tmp / 'locks'):
      self.assertEqual(d.main([str(self.tmp / 'dry2'), '--profile', str(unbuilt), *self.UNCAPPED, '--dry-run']), 2)
    self.assertIn('is not a complete bundle', err.getvalue())


# ---- host/pdata.sh on stand-in workers --------------------------------------------------------------------------------------
PDATA_PY = r'''
case " $* " in
  *hf_hub_download*)   # -I -c SCRIPT REPO FILE REV LOCAL_DIR
    echo "$*" >> "$FAKE_PY_LOG"
    if [ -n "${FAKE_HF_FAIL:-}" ]; then echo "$FAKE_HF_FAIL"; exit 1; fi
    mkdir -p "$(dirname "$7/$5")"; printf 'chartqa test parquet stand-in' > "$7/$5"; exit 0;;
  *build_sft_parquet.py*--num-shards*)
    echo "$*" >> "$FAKE_PY_LOG"
    mkdir -p "$6"
    python3 - "$@" << 'PY'
import hashlib, json, os, sys
a = sys.argv[1:]
rows, out = a[2], a[5]
opt = {a[i]: a[i + 1] for i in range(6, len(a) - 1, 2)}
n, per = int(opt['--num-shards']), int(os.environ.get('FAKE_PER_SHARD', '3853'))
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
shards = []
for s in range(n):
    f = f'{out}/train-{s:05d}.parquet'
    open(f, 'wb').write(f'shard {s} '.encode() * 1000)
    shards.append(dict(path=os.path.basename(f), rows=per, sha256=sha(f)))
report = dict(rows_in=61748, rows_out=n * per, text_only=False, kept_by_source={}, max_prompt_tokens=1116, max_response_tokens=4051,
              max_total_tokens=4971, caps=dict(prompt=int(opt['--max-prompt-tokens']), response=int(opt['--max-response-tokens'])),
              dropped={'target: several boxes in the answer': 95, 'trimmed for equal shards': 4, 'matches the test set': 1},
              rows_sha256=sha(rows), system_prompt_sha256='0' * 64, shards=shards, num_shards=n, rows_per_shard=per)
if '--exclude-test' in opt:
    report['exclude_test'] = dict(path=opt['--exclude-test'], sha256=sha(opt['--exclude-test']), rows=2500, matched_image=1,
                                  matched_question=0, matched_both=0, rows_dropped=1)
json.dump(report, open(f'{out}/report.json', 'w'))
print(json.dumps({k: v for k, v in report.items() if k != 'shards'}))
if os.environ.get('FAKE_TAKEOVER'):   # another worker takes the next lease generation while this one builds
    t = int(os.environ.get('FAKE_TAKEOVER_T', '1'))   # its start: 1 is long stale, now is live
    open(os.environ['FAKE_TAKEOVER'], 'w').write(json.dumps({'attempt': 'a-t1v-n-other-x', 'host': 'y', 't': t}))
sys.exit(2 if n * per < int(opt['--min-rows']) else 0)
PY
    exit $?;;
esac
'''


class PdataCase(unittest.TestCase):
  RUN = 'cs-lr1e-5'

  def setUp(self):
    self.tmp = Path(tempfile.mkdtemp(prefix='s0pdata-')).resolve()
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
    rows = self.tmp / 'train-rows.parquet'
    rows.write_bytes(b'chart train rows')
    self.mt_sha = t0.fake_bundle(self.tmp / 'bundle')
    prof = {'stage': {'rows/train-rows.parquet': rows}}
    files = d.stage_files(None, self.tmp / 'bundle', prof)
    text, h, _ = d.manifest(files)
    self.home = self.tmp / 'home'
    self.root = self.home / 'vero-s0'
    self.staged = t0.unpack(d.build_stage(self.tmp / 'out', files, text, h), self.root / 'files' / h)
    bin_dir = t0.write_scripts(self.tmp / 'bin', {
        'curl': 'echo "projects/1/zones/us-central1-b"', 'hostname': 'echo "${FAKE_HOST:-t1v-n-fake0001-w-0}"',
        'ls': 'if [ "$*" = /dev/vfio ]; then printf "%s\\n" 0 1 2 3; else exec /bin/ls "$@"; fi', 'gcloud': t0.FAKE_GCLOUD})
    t0.write_scripts(self.tmp / 'py', {'python': PDATA_PY + t0.FAKE_PYTHON})
    t0.write_scripts(self.home / '.local' / 'bin', {'uv': 'echo "$*" >> "$FAKE_UV_LOG"; exit 0'})
    self.chartqa_sha = __import__('hashlib').sha256(b'chartqa test parquet stand-in').hexdigest()
    self.env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", HOME=str(self.home), S0_RT_BASE=str(self.root / 'runtime'),
                    FAKE_PYTHON_SRC=str(self.tmp / 'py' / 'python'), FAKE_BUCKETS=str(self.tmp / 'buckets'),
                    FAKE_PY_LOG=str(self.tmp / 'python.log'), FAKE_UV_LOG=str(self.tmp / 'uv.log'), S0_RUN=self.RUN, S0_BUCKET='rebecca_central1', S0_ACC='v6e-64',
                    S0_HOSTS='16', S0_CHIPS='64', S0_MT_SHA=self.mt_sha, S0_BASE_TAG='mt09e0f343078e', S0_RUN_GROUP='chart-sft',
                    S0_ROWS_FILE='rows/train-rows.parquet', S0_MAX_PROMPT_TOKENS='1280', S0_MAX_RESPONSE_TOKENS='4096',
                    S0_MIN_ROWS='60000', S0_DATA_TAG='chart', S0_DATA_NUM_SHARDS='16', S0_DATA_EXCLUDE='chartqa',
                    S0_CHARTQA_SHA=self.chartqa_sha, S0_DATA_MIN_DISK_GB='1', S0_DATA_MIN_RAM_GB='1', S0_DATA_POLL_S='1')
    self.bucket = self.tmp / 'buckets' / 'rebecca_central1'
    p = subprocess.run(['bash', str(self.staged / 's0_host.sh'), 'setup'], capture_output=True, text=True, env=self.env, timeout=120,
                       check=False)
    self.assertIn('S0_DONE step=setup', p.stdout, p.stdout + p.stderr)

  def step(self, **env):
    p = subprocess.run(['bash', str(self.staged / 's0_host.sh'), 'pdata'], capture_output=True, text=True, env=dict(self.env, **env),
                       timeout=180, check=False)
    lines = p.stdout.strip().splitlines()
    self.assertEqual(sum(l.startswith(('S0_DONE', 'S0_FAIL')) for l in lines), 1, p.stdout + p.stderr)
    return d.parse_result(lines[-1]), lines

  def builds(self):
    log = self.tmp / 'python.log'
    return [l for l in log.read_text().splitlines() if 'build_sft_parquet.py' in l] if log.exists() else []

  def data_root(self):
    roots = list((self.bucket / d.EXP_NAME / 'data').glob('chart-*'))
    self.assertEqual(len(roots), 1, roots)
    return roots[0]

  def test_one_build_shared_by_workers_and_runs(self):
    r, lines = self.step()
    self.assertEqual((r['status'], r['role'], r['rows_out'], r['shards'], r['num_shards'], r['rows_per_shard'], r['test_rows_dropped']),
                     ('DONE', 'builder', '61648', '16', '16', '3853', '1'), lines)
    self.assertRegex(r['dir'], rf'^{GS}rebecca_central1/{d.EXP_NAME}/data/chart-[0-9a-f]{{12}}-[0-9a-f]{{12}}/a-t1v-n-fake0001-')
    call = self.builds()
    self.assertEqual(len(call), 1)
    for arg in ('--max-prompt-tokens 1280 --max-response-tokens 4096 --min-rows 60000 --num-shards 16 --exclude-test ',
                '/rows/train-rows.parquet '):
      self.assertIn(arg, call[0])
    root = self.data_root()
    marker = json.loads((root / 'DATA.json').read_text())
    self.assertEqual(len(marker['shard_bytes']), 16)
    self.assertTrue(marker['attempt'].startswith('a-t1v-n-fake0001-'))
    self.assertEqual((marker['lease'], r['lease']), (1, '1'))
    self.assertEqual(sorted(p.name for p in (root / 'lease').iterdir()), ['LEASE-1.json', 'end-1'])   # generation 1, released
    self.assertEqual(json.loads((root / 'lease' / 'LEASE-1.json').read_text())['attempt'], marker['attempt'])
    local = self.root / 'cache' / 'data' / root.name                       # one copy per worker, whatever the run
    self.assertEqual(len(list(local.glob('train-*.parquet'))), 16)
    self.assertEqual(list((self.root / 'cache' / 'build').iterdir()), [])   # the build became the local copy
    # another worker of the run, and another run (another learning rate: the same data key), read it: built once
    other, _ = self.step(FAKE_HOST='t1v-n-fake0001-w-9', S0_ROOT=str(self.tmp / 'w9'))
    self.assertEqual((other['status'], other['role'], other['dir'], other['rows_per_shard']), ('DONE', 'existing', r['dir'], '3853'))
    again, _ = self.step(S0_RUN='cs-lr3e-5', S0_ROOT=str(self.tmp / 'run2'), S0_SFT_LR='3e-05')
    self.assertEqual((again['role'], again['dir']), ('existing', r['dir']))
    self.assertEqual(len(self.builds()), 1)
    self.assertEqual(len(list((self.tmp / 'run2' / 'cache' / 'data' / root.name).glob('train-*.parquet'))), 16)
    same, _ = self.step(S0_RUN='cs-lr5e-6')                                  # another run on the same worker: the same copy
    self.assertEqual((same['role'], same['dir']), ('existing', r['dir']))
    self.assertEqual(sorted(p.name for p in (self.root / 'cache' / 'data').iterdir()), [root.name])
    self.assertFalse((self.root / 'runs' / 'cs-lr5e-6' / 'work' / 'data').exists())
    # a marker of another shard count is refused, not used
    bad = dict(marker, report=dict(marker['report'], num_shards=15))
    (root / 'DATA.json').write_text(json.dumps(bad))
    r3, _ = self.step(S0_ROOT=str(self.tmp / 'w3'), FAKE_HOST='t1v-n-fake0001-w-3')
    self.assertEqual((r3['status'], r3['reason']), ('FAIL', 'data_marker'))
    self.assertIn('wants_16', r3['detail'])

  def lease_dir(self):
    """The data root's lease/ prefix in the stand-in bucket, found by one build (then the bucket and runs are emptied)."""
    r, _ = self.step()
    self.assertEqual(r['role'], 'builder')
    data_root = r['dir'].split(f'{d.EXP_NAME}/')[1].rsplit('/', 1)[0]
    shutil.rmtree(self.bucket)
    shutil.rmtree(self.root / 'runs')
    shutil.rmtree(self.root / 'cache' / 'data')
    lease = self.bucket / d.EXP_NAME / data_root / 'lease'
    lease.mkdir(parents=True)
    return lease

  def test_the_lease(self):
    lease = self.lease_dir()
    now = int(real_time.time())
    other = {'attempt': 'a-t1v-n-other-20261207T000000Z-abcdef01', 'host': 'x', 't': now - 5}
    (lease / 'LEASE-1.json').write_text(json.dumps(other))
    # another builder's live lease: worker 0 waits for its DATA.json and builds nothing itself (here: until its limit)
    r, lines = self.step(S0_DATA_WAIT_S='3')
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'data_wait'), lines)
    self.assertTrue(any('phase=wait_for_builder lease=1 builder=a-t1v-n-other-' in l for l in lines), lines)
    self.assertEqual(len(self.builds()), 1)                                   # still only the build that found the root
    self.assertEqual(sorted(p.name for p in lease.iterdir()), ['LEASE-1.json'])
    # its heartbeats keep it live past its start time
    (lease / 'LEASE-1.json').write_text(json.dumps(dict(other, t=now - 5000)))
    (lease / f'hb-1-{now - 1}').write_text('x')
    r, _ = self.step(S0_DATA_WAIT_S='2')
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'data_wait'))
    # gone stale (no start or heartbeat within the stale limit): generation 2 is taken, by exactly one worker
    r, lines = self.step(S0_DATA_LEASE_STALE_S='2', S0_DATA_WAIT_S='30')
    self.assertEqual((r['status'], r['role'], r['lease']), ('DONE', 'builder', '2'), lines)
    self.assertEqual(sorted(p.name for p in lease.iterdir() if not p.name.startswith('hb-')), ['LEASE-1.json', 'LEASE-2.json', 'end-2'])
    self.assertEqual(len(self.builds()), 2)

  def test_a_released_lease_and_a_lost_one(self):
    lease = self.lease_dir()
    now = int(real_time.time())
    (lease / 'LEASE-1.json').write_text(json.dumps({'attempt': 'a-x', 'host': 'x', 't': now}))
    (lease / 'end-1').write_text('x')                                         # its builder exited (failed): free at once
    stale_build = self.root / 'cache' / 'build' / 'a-earlier'                 # what an attempt cut short left on this worker
    stale_build.mkdir(parents=True)
    (stale_build / 'train-00000.parquet').write_text('38 GB, in truth')
    # taken over while building by a live successor: publishes nothing, releases its generation and keeps contesting:
    # here it waits for the successor until its own limit
    r, lines = self.step(FAKE_TAKEOVER=str(lease / 'LEASE-3.json'), FAKE_TAKEOVER_T=str(now), S0_DATA_WAIT_S='2')
    self.assertFalse(stale_build.exists())                                    # cleared before the build
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'data_wait'), lines)
    self.assertTrue(any('phase=lease_lost lease=2 newest=3' in l for l in lines), lines)
    self.assertTrue(any('phase=wait_for_builder lease=3 builder=a-t1v-n-other-x' in l for l in lines), lines)
    self.assertFalse(list(self.bucket.rglob('DATA.json')))                   # nothing published
    self.assertFalse(list((lease.parent).glob('a-*')))                        # nothing uploaded either (fenced before upload)
    self.assertIn('end-2', [p.name for p in lease.iterdir()])                 # released when it was taken over
    self.assertEqual(len(self.builds()), 2)

  def test_a_lost_builder_takes_over_from_a_successor_that_died(self):
    lease = self.lease_dir()
    # taken over by a successor that then went silent (its start long stale): the first builder contests the next
    # generation, wins it and publishes the build it already has, under that generation's own prefix
    r, lines = self.step(FAKE_TAKEOVER=str(lease / 'LEASE-2.json'), S0_DATA_LEASE_STALE_S='60')
    self.assertEqual((r['status'], r['role'], r['lease']), ('DONE', 'builder', '3'), lines)
    self.assertTrue(any('phase=lease_lost lease=1 newest=2' in l for l in lines), lines)
    self.assertEqual(len(self.builds()), 2)                                   # built once in this step (one earlier, to find the root)
    self.assertRegex(r['dir'], r'/a-t1v-n-fake0001-[0-9TZ]+-[0-9a-f]{8}-g3$')
    self.assertEqual(sorted(p.name for p in lease.iterdir()), ['LEASE-1.json', 'LEASE-2.json', 'LEASE-3.json', 'end-1', 'end-3'])

  def test_lease_reading(self):
    pc = t0.load('pdata_check')
    T = 1_800_000_000
    top = {'attempt': 'a-x', 'host': 'h', 't': T + 900}
    self.assertEqual(pc.top_generation([]), 0)
    self.assertEqual(pc.lease_state([], None, T + 1000, 60), ('take', 1))
    self.assertEqual(pc.lease_state(['LEASE-1.json'], top, T + 1000, 60), ('take', 2))               # 100 s old: stale
    self.assertEqual(pc.lease_state(['LEASE-1.json', f'hb-1-{T + 990}'], top, T + 1000, 60), ('live', 1, 'a-x', 10))
    self.assertEqual(pc.lease_state(['LEASE-1.json', f'hb-2-{T + 990}'], top, T + 1000, 60), ('take', 2))   # another generation's beat
    self.assertEqual(pc.lease_state(['LEASE-1.json', 'LEASE-2.json', 'end-1'], dict(top, t=T + 995), T + 1000, 60),
                     ('live', 2, 'a-x', 5))                                                               # the newest counts
    self.assertEqual(pc.lease_state(['LEASE-2.json', 'end-2', 'junk', 'LEASE-x.json'], top, T + 1000, 60), ('take', 3))   # released
    self.assertEqual(pc.top_generation(pc.names_of([f'{GS}b/x/lease/LEASE-7.json', 'LEASE-12.json\n'])), 12)
    with self.assertRaisesRegex(ValueError, 'start time'):
      pc.lease_state(['LEASE-1.json'], {'attempt': 'a'}, T, 60)
    rep = dict(num_shards=16, rows_per_shard=10, shards=[dict(rows=10)] * 16, dropped={'trimmed for equal shards': 3},
               exclude_test=dict(sha256='ab' * 32, rows_dropped=2, matched_image=1, matched_question=1))
    self.assertEqual(pc.check_build(rep, 16, 'ab' * 32)[:3], ['num_shards=16', 'rows_per_shard=10', 'trimmed=3'])
    for bad, why in [(dict(rep, num_shards=8), 'wants'), (dict(rep, shards=[dict(rows=10)] * 15 + [dict(rows=9)]), 'unequal'),
                     (dict(rep, exclude_test=None), 'no test set')]:
      with self.assertRaisesRegex(ValueError, why):
        pc.check_build(bad, 16, 'ab' * 32)
    with self.assertRaisesRegex(ValueError, 'does not name'):
      pc.check_build(rep, 16, '-')

  def test_refusals(self):
    snap = self.root / 'cache' / 'snapshot' / 'gemma-4-26B-A4B-24548b62'   # weights an export left on this worker
    snap.mkdir(parents=True)
    (snap / 'model-00001-of-00012.safetensors').write_text('weights')
    (snap / 'tokenizer.json').write_text('tokenizer')
    r, _ = self.step(S0_DATA_MIN_DISK_GB='100000000')
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'data_disk'))
    self.assertNotIn('infra', r)
    self.assertFalse((snap / 'model-00001-of-00012.safetensors').exists())  # never built beside a snapshot's weights
    self.assertTrue((snap / 'tokenizer.json').exists())                     # (the tokenizer the build needs stays)
    self.assertFalse(list(self.bucket.rglob('LEASE-*')))                     # no lease taken by a host that cannot build
    r, _ = self.step(S0_REQUIRE_DONE='stage0/s0-us-central1-v6e-64:sft:export:serve')
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'prerequisite_missing'))
    self.assertIn('no_recorded_sft', r['detail'])
    r, _ = self.step(S0_CHARTQA_SHA='0' * 64)
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'exclude_sha256'))
    fresh = lambda n: str(self.tmp / f'fresh{n}')  # noqa: E731   (no test parquet left by an earlier launch on this worker)
    r, _ = self.step(FAKE_HF_FAIL='requests.exceptions.ReadTimeout: read timed out', S0_ROOT=fresh(1))
    self.assertEqual((r['status'], r['reason'], r['infra']), ('FAIL', 'exclude_download', '1'))
    r, _ = self.step(FAKE_HF_FAIL='huggingface_hub.errors.EntryNotFoundError: 404 Client Error', S0_ROOT=fresh(2))
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'exclude_missing'))
    r, _ = self.step(FAKE_PER_SHARD='3000', S0_ROOT=fresh(3))                 # 48,000 rows survive: under the 60,000 floor
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'too_few_rows'))
    self.assertEqual(list(self.bucket.rglob('DATA.json')), [])
    r, _ = self.step(S0_DATA_NUM_SHARDS='')
    self.assertEqual((r['status'], r['reason']), ('FAIL', 'no_profile'))
    state = self.bucket / d.EXP_NAME / 'stage0' / 's0-us-central1-v6e-64' / 'state'
    state.mkdir(parents=True)
    for s in ('sft', 'export', 'serve'):
      (state / f'{s}-0123456789ab.line').write_text('S0_DONE')
    r, _ = self.step(S0_REQUIRE_DONE='stage0/s0-us-central1-v6e-64:sft:export:serve')
    self.assertEqual((r['status'], r['role']), ('DONE', 'builder'))


# ---- host/sft_run.py without the deliberate stop -----------------------------------------------------------------------------
POUT = f'{GS}rebecca_central1/{d.EXP_NAME}/chart-sft/cs-test/psft/0123456789ab'
PCKPT = f'{POUT}/train/checkpoints'


def commit(bucket, step):
  with bucket.lock:
    for name in ('model_params/a', 'optimizer_state/a', '_CHECKPOINT_METADATA', 'commit_success.txt'):
      bucket.objects[f'{PCKPT}/{step}/{name}'] = 'x'


def profile_recipe(**kw):
  args = dict(lr=1e-5, max_prompt=1280, max_response=4096, min_updates=20, checkpoints_per_epoch=4, keep_extra=4)
  args.update(kw)
  return run.derive_recipe(t1.RECIPE, **args)


class SftProfileCase(unittest.TestCase):
  ATTEMPT, SLICE = '20261207T100000Z-bbbbbb', 't1v-n-2222'

  def test_the_recipe_is_the_gates_but_for_what_the_profile_changes(self):
    r3 = profile_recipe(lr=3e-5)
    changed = sorted(k for k in set(r3) | set(t1.RECIPE) if r3.get(k) != t1.RECIPE.get(k))
    self.assertEqual(changed, sorted(['learning_rate', 'max_prompt_tokens', 'max_response_tokens', 'max_length', 'lr_schedule', 'gate',
                                      'title', 'status', 'experiment', 'maxtext_args', 'derived_from']))
    diff = [(a, b) for a, b in zip(t1.RECIPE['maxtext_args'], r3['maxtext_args']) if a != b]
    self.assertEqual(diff, [('learning_rate=1e-5', 'learning_rate=3e-05'), ('max_target_length=19456', 'max_target_length=5376')])
    r = profile_recipe()
    self.assertEqual((r['max_length'], r['learning_rate'], r['gate']['deliberate_resume']), (5376, 1e-5, False))
    self.assertEqual((r['layouts'], r['precision'], r['adam']), (t1.RECIPE['layouts'], t1.RECIPE['precision'], t1.RECIPE['adam']))
    with self.assertRaises(run.Fail):
      profile_recipe(lr=0)
    # the chart numbers: 61,648 rows -> 1,926 updates of 32, a checkpoint every 482 (a quarter epoch) and at the end
    p = run.plan(r, 'v6e-64', 16, 64, 61648)
    self.assertEqual((p['updates'], p['checkpoint_every'], p['checkpoint_updates'], p['keep'], p['mpu'], p['deliberate']),
                     (1926, 482, [482, 964, 1446, 1926], 8, 1, False))
    self.assertEqual((p['tw_inflation'], p['max_length'], p['steps']), (32 * 5376, 5376, 1926))
    with self.assertRaises(run.Fail):
      run.plan(profile_recipe(min_updates=1875), 'v6e-64', 16, 64, 59000)    # under the floor: refused
    gate = run.plan(t1.RECIPE, 'v6e-64', 16, 64, 697)
    self.assertNotIn('deliberate', gate)                                      # the gate's plan (and its hash) is what it was
    paths = dict(config='c', tokenizer='t', chat_template='j', train_files='f', base_items='b', out=POUT, jax_cache='x', worker='w',
                 maxtext='m', run_dir='r', data_dir='d', recipe='rp', report='rr')
    args = run.maxtext_argv(r, p, paths)
    self.assertIn('max_target_length=5376', args)
    self.assertIn('checkpoint_period=482', args)
    self.assertIn('learning_rate=1e-05', args)
    env = run.worker_env(r, p, paths, 0, 'cs-test')
    self.assertEqual((env['SFT_KEEP'], env['SFT_CHECKPOINT_EVERY'], env['SFT_LR']), ('8', '482', '1e-05'))
    self.assertEqual((p['vision_encoder'], env['SFT_VISION_ENCODER']), ('frozen', 'frozen'))   # the gate recipe's encoder
    self.assertEqual(run.worker_env(t1.RECIPE, gate, paths, 0, 's0-x')['SFT_VISION_ENCODER'], 'frozen')

  def test_a_trained_vision_encoder_recipe(self):
    # user 2026-12-13 "no we want to train vision encoder": the gate recipe with the stop_gradient off and the encoder's
    # per-block remat added, one learning rate for both; nothing else differs from the frozen profile recipe
    frozen, r = profile_recipe(), profile_recipe(train_vision_encoder=True)
    self.assertEqual(sorted(k for k in set(r) | set(frozen) if r.get(k) != frozen.get(k)),
                     ['derived_from', 'maxtext_args', 'title', 'vision_encoder_note'])
    self.assertEqual([(a, b) for a, b in zip(frozen['maxtext_args'], r['maxtext_args']) if a != b],
                     [('freeze_vision_encoder_params=true', 'freeze_vision_encoder_params=false')])
    self.assertEqual(r['maxtext_args'][len(frozen['maxtext_args']):], ['remat_policy_for_vit=full'])
    self.assertEqual(set(r['derived_from']['changed']) - set(frozen['derived_from']['changed']),
                     {'maxtext_args:freeze_vision_encoder_params', 'maxtext_args:remat_policy_for_vit', 'vision_encoder_note'})
    self.assertEqual((r['learning_rate'], r['adam'], r['layouts']), (frozen['learning_rate'], frozen['adam'], frozen['layouts']))
    self.assertEqual((run.vision_mode(r), run.vision_mode(frozen), run.vision_mode(t1.RECIPE)), ('trained', 'frozen', 'frozen'))
    p = run.plan(r, 'v6e-64', 16, 64, 61648)
    self.assertEqual(p['vision_encoder'], 'trained')
    self.assertNotEqual(run.plan_id(p), run.plan_id(run.plan(frozen, 'v6e-64', 16, 64, 61648)))   # the workers agree on it
    paths = dict(config='c', tokenizer='t', chat_template='j', train_files='f', base_items='b', out=POUT, jax_cache='x', worker='w',
                 maxtext='m', run_dir='r', data_dir='d', recipe='rp', report='rr')
    args = dict(a.split('=', 1) for a in run.maxtext_argv(r, p, paths)[1:])
    self.assertEqual((args['freeze_vision_encoder_params'], args['remat_policy_for_vit']), ('false', 'full'))
    self.assertEqual(run.worker_env(r, p, paths, 0, 'cs-test')['SFT_VISION_ENCODER'], 'trained')
    # a base recipe that is not the frozen gate's, or sets the encoder's remat itself, is refused
    for bad in (dict(t1.RECIPE, maxtext_args=[a for a in t1.RECIPE['maxtext_args'] if not a.startswith('freeze_vision')]),
                dict(t1.RECIPE, maxtext_args=[*t1.RECIPE['maxtext_args'], 'remat_policy_for_vit=minimal']),
                dict(t1.RECIPE, maxtext_args=[*t1.RECIPE['maxtext_args'], 'freeze_vision_encoder_params=false'])):
      with self.assertRaises(run.Fail):
        run.derive_recipe(bad, 1e-5, 1280, 4096, 20, 4, train_vision_encoder=True)
    # the command line psft.sh runs
    base = Path(tempfile.mkdtemp(prefix='s0recipe-')) / 'r.json'
    self.addCleanup(shutil.rmtree, base.parent, ignore_errors=True)
    base.write_text(json.dumps(t1.RECIPE))
    cli = lambda *extra: subprocess.run([sys.executable, '-I', str(HERE / 'host/sft_run.py'), 'recipe', str(base), '--lr', '1e-05',  # noqa: E731
                                         '--max-prompt', '1280', '--max-response', '4096', '--min-updates', '20',
                                         '--checkpoints-per-epoch', '4', '--keep-extra', '4', *extra],
                                        capture_output=True, text=True, check=True).stdout
    self.assertEqual(json.loads(cli('--train-vision-encoder')), profile_recipe(train_vision_encoder=True))
    self.assertEqual(json.loads(cli()), profile_recipe())

  def leader(self, bucket, trainers, p, attempt=None, stall_s=run.STALL_S, first_step_s=run.FIRST_STEP_S, phases=None):
    queue, clock = list(trainers), [1_800_000_000.0]

    def start(n):   # pylint: disable=unused-argument
      t = queue.pop(0)
      t.clock = lambda: clock[0]
      return t

    def sleep(s):
      clock[0] += s

    def played(url, text):   # the other workers acknowledge the end
      m = re.search(r'/ctl/[^/]+/end-(\d+)\.json$', url)
      if m:
        for k in range(1, p['hosts']):
          bucket.objects[f"{url.rsplit('/', 1)[0]}/finished-{m.group(1)}-w{k}.json"] = json.dumps(dict(worker=k, rc=0)) + '\n'
    bucket.on_put = played
    say = (lambda *a, **k: phases.append(a[0])) if phases is not None else (lambda *a, **k: None)
    role = run.Leader(p, t1.PLAN_ID, POUT, attempt or self.ATTEMPT, self.SLICE, 0, bucket, start, sleep=sleep, now=lambda: clock[0],
                      say=say, wall=lambda: clock[0], extra=['preflight=ok'], step_name='psft', stall_s=stall_s,
                      first_step_s=first_step_s)
    for k in range(1, p['hosts']):
      bucket.objects[f'{role.ctl}/ready-w{k}.json'] = json.dumps(dict(plan_id=t1.PLAN_ID, worker=k)) + '\n'
    return role

  def plan(self):
    return run.plan(profile_recipe(), 'v6e-64', 16, 64, 640)   # 20 updates, a checkpoint every 5: 5, 10, 15, 20

  def test_a_run_to_the_end_records_every_checkpoint(self):
    p, bucket, phases = self.plan(), t1.FakeBucket(), []
    self.assertEqual(p['checkpoint_updates'], [5, 10, 15, 20])
    kw = dict(updates=20, mpu=1)
    trainer = t1.FakeTrainer([(t1.trainer_log(0, range(1, 4), **kw), None, None),
                              (t1.trainer_log(0, range(1, 7), **kw), None, lambda: commit(bucket, 5)),
                              (t1.trainer_log(0, range(1, 12), **kw), None, lambda: commit(bucket, 10)),
                              (t1.trainer_log(0, range(1, 17), **kw), None, lambda: commit(bucket, 15)),
                              (t1.trainer_log(0, range(1, 21), **kw), 0, lambda: commit(bucket, 20))])
    with mock.patch.object(run, 'CKPT_POLL_S', 0):
      tokens = self.leader(bucket, [trainer], p, phases=phases).run()
    self.assertFalse([k for k in bucket.objects if re.search(r'/(STOP|STOPPED|RESUMED)', k)])   # no deliberate stop anywhere
    for u in (5, 10, 15, 20):
      rec = json.loads(bucket.objects[f'{POUT}/committed/u{u:05d}.json'])
      self.assertEqual((rec['update'], rec['step'], rec['path'], rec['plan_id'], rec['mpu']), (u, u, f'{PCKPT}/{u}', t1.PLAN_ID, 1))
    self.assertEqual(t1.token(tokens, 'committed'), '5/10/15/20')
    self.assertEqual((t1.token(tokens, 'updates'), t1.token(tokens, 'mpu'), t1.token(tokens, 'lr'), t1.token(tokens, 'max_length'),
                      t1.token(tokens, 'checkpoint_every')), ('20', '1', '1e-05', '5376', '5'))
    self.assertFalse([t for t in tokens if t.startswith(('stop_', 'resume_', 'restored_update'))])
    self.assertNotIn('checkpoints_missing', ' '.join(tokens))
    self.assertEqual(json.loads(bucket.objects[f'{POUT}/DONE.json'])['plan_id'], t1.PLAN_ID)
    seen = [l for l in phases if 'committed=' in l]
    self.assertTrue(all(l.startswith('S0_PHASE step=psft ') and ' mpu=1' in l for l in seen), seen)
    self.assertTrue(any('committed=5/10 ' in l for l in seen), seen)          # named while it runs, for the driver
    go = json.loads(next(v for k, v in bucket.objects.items() if k.endswith('/go-1.json')))
    self.assertEqual((go['phase'], go['expect_restore']), ('post', 0))
    # the plan pexport trusts for a checkpoint without its record (Codex c20261206-200603): create-once, train prefix
    plan = json.loads(bucket.objects[f'{POUT}/PLAN.json'])
    self.assertEqual((plan['mpu'], plan['planned'], plan['updates'], plan['train_key']), (1, [5, 10, 15, 20], 20, POUT.rsplit('/', 1)[1]))
    other = t1.FakeBucket()
    other.objects[f'{POUT}/PLAN.json'] = json.dumps(dict(plan, planned=[4, 8, 12, 16, 20])) + '\n'
    commit(other, 5)                                                         # committed, its record never written
    role = self.leader(other, [], p)
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'plan_record')                     # one train prefix, one plan
    # the rejected launch writes no record at all, its failure line included (Codex c20261206-201841): the original
    # plan's launch can still record update 5 under its own plan
    self.assertEqual(run.committed_tokens(role), ['committed=none', 'mpu=1', 'planned=5/10/15/20'])
    self.assertFalse([k for k in other.objects if '/committed/' in k])
    self.assertTrue(any('/fail-0-' in k for k in other.objects))             # the workers are told

  def test_after_a_preemption_the_next_launch_restores_the_latest_checkpoint(self):
    p, bucket = self.plan(), t1.FakeBucket()
    kw = dict(updates=20, mpu=1)
    first = t1.FakeTrainer([(t1.trainer_log(0, range(1, 7), **kw), None, lambda: commit(bucket, 5)),
                            (t1.trainer_log(0, range(1, 12), **kw), None, lambda: commit(bucket, 10))])
    role = self.leader(bucket, [first], p)
    with mock.patch.object(run, 'CKPT_POLL_S', 0):
      with self.assertRaises(run.Fail):        # the slice is lost here: the stand-in ends the launch with a stall
        role.stall_s = 30
        role.run()
    bucket.objects = {k: v for k, v in bucket.objects.items() if '/fail-' not in k}   # (a lost slice leaves no failure marker)
    self.assertEqual(sorted(k.rsplit('/', 1)[1] for k in bucket.objects if '/committed/' in k), ['u00005.json', 'u00010.json'])
    second = t1.FakeTrainer([(t1.trainer_log(10, [], loaded=0, **kw), None, None),
                             (t1.trainer_log(10, range(11, 16), **kw), None, lambda: commit(bucket, 15)),
                             (t1.trainer_log(10, range(11, 21), **kw), 0, lambda: commit(bucket, 20))])
    with mock.patch.object(run, 'CKPT_POLL_S', 0):
      tokens = self.leader(bucket, [second], p, attempt='20261207T120000Z-cccccc').run()
    self.assertEqual(t1.token(tokens, 'committed'), '5/10/15/20')
    self.assertEqual(t1.token(tokens, 'loss_first'), '1.9900')               # update 1, recorded by the lost launch
    launch = json.loads(next(v for k, v in bucket.objects.items() if '/launches/20261207T120000Z-cccccc-1.json' in k))
    self.assertEqual(launch['restored_update'], 10)

  def test_a_launch_that_cannot_finish_records_every_committed_checkpoint_first(self):
    # the final checkpoint committed, the end acknowledgements lost with the slice: the next launch fails final_unverified,
    # but only after every committed checkpoint is recorded, and its failure line names them (sft_run.committed_tokens)
    p, bucket, phases = self.plan(), t1.FakeBucket(), []
    for s in (5, 10, 15, 20):
      commit(bucket, s)
    role = self.leader(bucket, [], p, phases=phases)
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'final_unverified')
    self.assertEqual(sorted(k.rsplit('/', 1)[1] for k in bucket.objects if '/committed/' in k),
                     ['u00005.json', 'u00010.json', 'u00015.json', 'u00020.json'])
    self.assertIn('S0_PHASE step=psft phase=checkpoints committed=5/10/15/20 mpu=1 planned=5/10/15/20 end=1', phases)
    self.assertEqual(run.committed_tokens(role), ['committed=5/10/15/20', 'mpu=1', 'planned=5/10/15/20'])
    gate = run.Leader(run.plan(t1.RECIPE, 'v6e-64', 16, 64, 697), t1.PLAN_ID, t1.OUT, 'a', 's', 0, t1.FakeBucket(), None)
    self.assertEqual(run.committed_tokens(gate), [])                         # the gate's failure lines are what they were
    # nothing committed yet: the failure line still names the plan
    fresh = self.leader(t1.FakeBucket(), [], p)
    self.assertEqual(run.committed_tokens(fresh), ['committed=none', 'mpu=1', 'planned=5/10/15/20'])

  def test_an_update_list_the_status_read_would_cut_is_not_shown(self):
    # a cut list names a wrong update (482/96...): it is replaced by 'long', which the driver's parser passes over
    phases = []
    role = self.leader(t1.FakeBucket(), [], self.plan(), phases=phases)
    role.phase(phase='train', update=7, committed='5', mpu=1, planned='5/10/15/20')
    many = '/'.join(str(u) for u in range(1000, 1100))
    role.phase(phase='train', update=7, committed='5', mpu=1, planned=many)
    role.phase(phase='train', update=7, committed='/'.join(str(u) for u in range(1000, 1030)), mpu=1,
               planned='/'.join(str(u) for u in range(2000, 2030)))
    self.assertEqual(phases[0], 'S0_PHASE step=psft phase=train update=7 committed=5 mpu=1 planned=5/10/15/20 end=1')
    self.assertEqual(phases[1], 'S0_PHASE step=psft phase=train update=7 committed=5 mpu=1 planned=long end=1')
    self.assertIn('committed=long', phases[2])
    self.assertIn('planned=long', phases[2])
    self.assertTrue(all(len(l) <= run.PHASE_MAX for l in phases), [len(l) for l in phases])
    self.assertIsNone(d.PLANNED.search(phases[1]))
    self.assertIsNone(d.COMMITTED.search(phases[2]))
    # the result tokens alike (the DONE line keeps 400 characters a token, a failure's extra tokens 200)
    self.assertEqual(run.list_token('checkpoints', range(1000, 1100), 400), 'checkpoints=long')
    self.assertEqual(run.list_token('checkpoints', [5, 10], 400), 'checkpoints=5/10')
    self.assertIn("list_token('checkpoints', done, 400)", (HERE / 'host' / 'sft_run.py').read_text())

  def test_a_launch_that_passes_the_plan_check_accepts_the_others_records(self):
    # Codex c20261206-203202: the identity of PLAN.json and of a committed record is the train prefix and schedule, so a
    # revision that changes plan_id only (a recipe title) resumes from the original launch's records and result
    p, bucket = self.plan(), t1.FakeBucket()
    commit(bucket, 5)
    key = POUT.rsplit('/', 1)[1]
    plan = dict(mpu=1, planned=[5, 10, 15, 20], updates=20, train_key=key, plan_id='a' * 16)
    bucket.objects[f'{POUT}/PLAN.json'] = json.dumps(dict(plan, vision_encoder='trained')) + '\n'
    bucket.objects[f'{POUT}/committed/u00005.json'] = json.dumps(dict(update=5, step=5, path=f'{PCKPT}/5', plan_id='a' * 16, mpu=1)) + '\n'
    role = self.leader(bucket, [], p)
    with self.assertRaises(run.Fail) as e:                                    # a frozen launch on a trained encoder's prefix
      role.write_plan()
    self.assertEqual(e.exception.reason, 'plan_record')
    bucket.objects[f'{POUT}/PLAN.json'] = json.dumps(dict(plan, vision_encoder='frozen')) + '\n'
    role.write_plan()
    role.plan_checked = True
    self.assertEqual(role.record_committed(force=True), [5])
    bucket.objects[f'{POUT}/committed/u00005.json'] = json.dumps(dict(update=5, step=10, path=f'{PCKPT}/5', mpu=1)) + '\n'
    role.recorded_ckpts.clear()
    with self.assertRaises(run.Fail):
      role.record_committed(force=True)                                      # another checkpoint under that name: refused
    bucket.objects[f'{POUT}/DONE.json'] = json.dumps(dict(tokens=['x=1'], plan_id='a' * 16, plan=dict(
        mpu=1, checkpoint_updates=[5, 10, 15, 20], updates=20))) + '\n'
    self.assertEqual(role.stored_done(), ['x=1'])                           # the same schedule's result
    bucket.objects[f'{POUT}/DONE.json'] = json.dumps(dict(tokens=['x=1'], plan_id='a' * 16, plan=dict(
        mpu=1, checkpoint_updates=[4, 8, 12, 16, 20], updates=20))) + '\n'
    with self.assertRaises(run.Fail):
      role.stored_done()

  def test_the_stall_watchdog(self):
    p = self.plan()
    kw = dict(updates=20, mpu=1)
    for frames, limits, why in [([(t1.trainer_log(0, range(1, 4), **kw), None, None)], dict(stall_s=100), 'after trainer step 3'),
                                ([(t1.trainer_log(0, [], loaded=0, **kw), None, None)], dict(first_step_s=200), 'after launch 1 started')]:
      bucket = t1.FakeBucket()
      with self.assertRaises(run.Fail) as e:
        self.leader(bucket, [t1.FakeTrainer(frames)], p, **limits).run()
      self.assertEqual(e.exception.reason, 'trainer_stalled')
      self.assertIn(why, e.exception.detail)
      self.assertTrue(any('/fail-' in k for k in bucket.objects))            # the other workers stop too

  def test_a_follower_trains_to_the_end(self):
    p, bucket = self.plan(), t1.FakeBucket()
    kw = dict(updates=20, mpu=1)
    clock = [1_800_000_000.0]
    ctl = f'{POUT}/ctl/{self.ATTEMPT}-{self.SLICE}'
    bucket.objects[f'{ctl}/go-1.json'] = json.dumps(dict(plan_id=t1.PLAN_ID, phase='post', expect_restore=0)) + '\n'
    trainer = t1.FakeTrainer([(t1.trainer_log(0, range(1, 10), **kw), None, None),
                              (t1.trainer_log(0, range(1, 21), **kw), 0, lambda: bucket.objects.update(
                                  {f'{ctl}/end-1.json': json.dumps(dict(steps=20)) + '\n'}))])
    trainer.clock = lambda: clock[0]
    f = run.Follower(p, t1.PLAN_ID, POUT, self.ATTEMPT, self.SLICE, 3, bucket, lambda n: trainer, sleep=lambda s: clock.__setitem__(0, clock[0] + s),
                     now=lambda: clock[0], say=lambda *a, **k: None, wall=lambda: clock[0], step_name='psft')
    self.assertEqual(f.run(), ['role=worker', 'worker=3', 'launches=1', 'restored_update=0'])
    self.assertIn(f'{ctl}/finished-1-w3.json', bucket.objects)


# The runtime's python for host/pexport.sh: each export call leaves what the real program would (the snapshot's files,
# the converted weights in the bucket, the check records and the verdict tokens).
PEXPORT_PYTHON = r'''
import json, os, sys
from pathlib import Path
a = [x for x in sys.argv[1:] if x not in ('-I', '-u')]
loc = lambda u: Path(os.environ['FAKE_BUCKETS']) / u.split('//', 1)[1]
name = Path(a[0]).name if a else ''
if os.environ.get('FAKE_PY_LOG'):   # every call, for the tests to read back (one JSON list per line)
    with open(os.environ['FAKE_PY_LOG'], 'a') as f:
        f.write(json.dumps([name] + a[1:]) + '\n')
if name == 'snapshot.py':
    d = Path(a[2]); d.mkdir(parents=True, exist_ok=True)
    for n in ('config.json', 'generation_config.json', 'processor_config.json', 'tokenizer.json', 'tokenizer_config.json'):
        (d / n).write_text('{}')
    print('SNAPSHOT_READY stand-in')
elif name == 'export_check.py':
    cmd = a[1]
    if cmd == 'index':
        Path(a[3]).write_text('{}')
    elif cmd == 'shard':
        if len(a) == 10 and not Path(a[9]).is_file():
            sys.exit(96)   # the tower it is to compare with must be there
        with open(a[7], 'a') as f:
            f.write(json.dumps(dict(shard=a[4], tower=len(a) == 10)) + '\n')
        for ext in ('bin', 'json'):   # what the real check keeps of the projector
            (Path(a[8]) / f'projector-{a[2]}.{ext}').write_text('{}')
    elif cmd == 'exported-index':
        print(a[2] + '_index_entries=1')
    elif cmd == 'config':
        Path(a[4]).write_text('{}')
        print('config_diff_keys=0')
    elif cmd == 'verdict':
        print({'trained': 'vision_same=1 lm_changed=1',
               'vision': 'vision_fp32_changed=1/1 vision_export_exact=1/1 vision_bf16_changed=1/1 lm_changed=1/1 vision_stored=f32/bf16'}
              .get(a[2], 'tensors=1'))
        if a[2] == 'vision' and not (Path(a[6]).is_file() and Path(a[7]).is_file()):
            sys.exit(95)
    elif cmd == 'projector':
        print('proj_fp32_changed=1')
    elif cmd == 'tower-fingerprint':
        if not Path(a[2]).is_file():
            sys.exit(94)
        Path(a[4]).write_text('{"tower": "' + Path(a[2]).name + '"}')
        print('tower_tensors=1 tower_stored=f32')
    else:
        sys.exit(97)
elif name == 'export_projector.py':
    Path(a[2]).write_text('projector')
    if '--tower' in a:
        Path(a[a.index('--tower') + 1]).write_text('tower')
elif a[:2] == ['-m', 'maxtext.checkpoint_conversion.to_huggingface']:
    w = loc(next(x.split('=', 1)[1] for x in a if x.startswith('base_output_directory=')))
    w.mkdir(parents=True, exist_ok=True)
    for n in ('model-00001-of-00001.safetensors', 'model.safetensors.index.json', 'config.json'):
        (w / n).write_text('{}')
else:
    sys.exit(97)
'''

# gcloud storage on a directory (FAKE_BUCKETS): objects describe, cat, ls (a prefix, or one glob in the last part), cp
# (local or bucket sources, create-once under the precondition). FAKE_FAIL=<op> makes that op fail as Storage would.
DIR_GCLOUD = r'''
import os, shutil, sys
from pathlib import Path
a = sys.argv[1:]
loc = lambda u: Path(os.environ['FAKE_BUCKETS']) / u.split('//', 1)[1]
remote = lambda u: u.startswith('gs:')
def err(msg):
    sys.stderr.write(f'ERROR: (gcloud.storage.{a[1]}) {msg}\n')
    sys.exit(1)
if a[:1] != ['storage']:
    sys.exit(3)
if os.environ.get('FAKE_FAIL') == a[1]:
    err('HTTPError 503: Backend Error')
if os.environ.get('FAKE_FAIL_MATCH') and a[1] == 'cat' and any(os.environ['FAKE_FAIL_MATCH'] in u for u in a[2:]):
    err('not found: 404')   # one object of a listing gone or unreadable
if a[1] == 'objects':
    if not loc(a[3]).is_file():
        err(f'{a[3]} not found: 404')
    print(a[3])
elif a[1] == 'cat':   # one or more objects, in order
    if not all(loc(u).is_file() for u in a[2:]):
        err('One or more URLs matched no objects.')
    with open(os.environ.get('FAKE_CAT_LOG', os.devnull), 'a') as f:
        f.write(f'{len(a) - 2}\n')
    sys.stdout.write(''.join(loc(u).read_text() for u in a[2:]))
elif a[1] == 'ls':
    u = a[2]
    if '*' in u.rsplit('/', 1)[1]:
        base, pat = u.rsplit('/', 1)
        hits = sorted(f.name for f in loc(base).glob(pat) if f.is_file()) if loc(base).is_dir() else []
        if not hits:
            err('One or more URLs matched no objects.')
        print('\n'.join(f'{base}/{n}' for n in hits))
    else:
        d = loc(u.rstrip('/'))
        if not d.is_dir() or not any(d.iterdir()):
            err('One or more URLs matched no objects.')
        print('\n'.join(u.rstrip('/') + '/' + f.name + ('/' if f.is_dir() else '') for f in sorted(d.iterdir())))
elif a[1] == 'cp':
    args, once = a[2:], False
    if args[0] == '--if-generation-match=0':
        args, once = args[1:], True
    *srcs, dst = args
    for s in srcs:
        f = loc(s) if remote(s) else Path(s)
        if not f.is_file():
            err(f'The following URLs matched no objects or files: {s}')
        if remote(dst):
            out = loc(dst) / f.name if dst.endswith('/') else loc(dst)
        else:
            out = Path(dst) / f.name if dst.endswith('/') or Path(dst).is_dir() else Path(dst)
        if once and out.exists():
            err('HTTPError 412: At least one of the pre-conditions you specified did not hold.')
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, out)
else:
    sys.exit(3)
'''


class HostCase(unittest.TestCase):
  def test_the_committed_checkpoint_read(self):
    tmp = Path(tempfile.mkdtemp(prefix='s0ckpts-')).resolve()
    self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    files = d.stage_files(d.DEFAULT_ROWS)
    text, h, _ = d.manifest(files)
    dest = t0.unpack(d.build_stage(tmp / 'out', files, text, h), tmp / 'vero-s0' / 'files' / h)
    buckets = tmp / 'buckets'
    bin_dir = t0.write_scripts(tmp / 'bin', {'curl': 'echo "projects/1/zones/us-central1-b"', 'hostname': 'echo t1v-n-abcd-w-0'})
    (bin_dir / 'gcloud').write_text(f'#!{sys.executable} -I\n' + DIR_GCLOUD)
    (bin_dir / 'gcloud').chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", S0_ROOT=str(tmp / 'vero-s0'), S0_RUN='cs-x', S0_BUCKET='rebecca_central1',
               S0_RUN_GROUP='chart-sft', FAKE_BUCKETS=str(buckets))
    reply = lambda *a, **e: subprocess.run(['bash', str(dest / 's0_host.sh'), 'ckpts', *a], capture_output=True, text=True,  # noqa: E731
                                           env=dict(env, **e), timeout=60, check=False).stdout
    ask = lambda *a: reply(*a).strip().splitlines()[-1]  # noqa: E731
    self.assertEqual(reply('0123456789ab').strip(), ckpts_reply('cs-x', 'none'))
    self.assertEqual(d.parse_ckpts(reply('0123456789ab'), 'cs-x'), ([], None))
    rec = buckets / 'rebecca_central1' / d.EXP_NAME / 'chart-sft' / 'cs-x' / 'psft' / '0123456789ab' / 'committed'
    rec.mkdir(parents=True)
    root = f'{GS}rebecca_central1/{d.EXP_NAME}/chart-sft/cs-x/psft/0123456789ab'
    for u in (964, 482):
      (rec / f'u{u:05d}.json').write_text(json.dumps(dict(update=u, step=u, mpu=1, path=f'{root}/train/checkpoints/{u}')) + '\n')
    out = reply('0123456789ab')
    self.assertEqual(out.strip(), ckpts_reply('cs-x', '482/964'))
    self.assertEqual(d.parse_ckpts(out, 'cs-x'), ([482, 964], 1))
    self.assertIsNone(d.parse_ckpts(out, 'cs-y'))                           # another run's reply
    # Codex c20261206-200603: a listing or one read that fails is a failure, never an empty or partial list
    for bad in (dict(FAKE_FAIL='ls'), dict(FAKE_FAIL='cat'), dict(FAKE_FAIL_MATCH='u00964')):
      out = reply('0123456789ab', **bad)
      self.assertTrue(out.strip().splitlines()[-1].startswith('S0_CKPTS_FAIL'), (bad, out))
      self.assertIsNone(d.parse_ckpts(out, 'cs-x'))
    # a long list (Codex c20261206-193010): chunked whatever its length, taken only whole
    for u in range(1000, 1450):
      (rec / f'u{u:05d}.json').write_text(json.dumps(dict(update=u, step=u, mpu=1, path=f'{root}/train/checkpoints/{u}')) + '\n')
    out = reply('0123456789ab')
    lines = out.strip().splitlines()
    self.assertEqual(len(lines), 4)                                         # 452 updates: three parts and the summary
    self.assertTrue(all(len(l) <= 1600 for l in lines))                     # what remote_s0.sh keeps of a line
    self.assertEqual(d.parse_ckpts(out, 'cs-x'), ([482, 964] + list(range(1000, 1450)), 1))
    cats = tmp / 'cats.log'
    reply('0123456789ab', FAKE_CAT_LOG=str(cats))
    self.assertEqual([int(n) for n in cats.read_text().split()], [1] * 452)   # one object a call (16 at a time)
    # a zero-byte or unparseable record is a failed read (Codex c20261206-201841)
    (rec / 'u01449.json').write_text('')
    self.assertTrue(reply('0123456789ab').strip().splitlines()[-1].startswith('S0_CKPTS_FAIL'))
    (rec / 'u01449.json').write_text('{not json\n')
    self.assertTrue(reply('0123456789ab').strip().splitlines()[-1].startswith('S0_CKPTS_FAIL'))
    # Codex c20261206-203202: an empty record plus another holding two records must fail, not pass a total count
    (rec / 'u01449.json').write_text('')
    keep = (rec / 'u01448.json').read_text()
    (rec / 'u01448.json').write_text(keep + json.dumps(dict(update=1449, step=1449, mpu=1, path=f'{root}/train/checkpoints/1449')) + '\n')
    self.assertTrue(reply('0123456789ab').strip().splitlines()[-1].startswith('S0_CKPTS_FAIL'))
    (rec / 'u01448.json').write_text(json.dumps(dict(update=1449, step=1449, mpu=1, path=f'{root}/train/checkpoints/1449')) + '\n')
    (rec / 'u01449.json').write_text(keep)
    self.assertTrue(reply('0123456789ab').strip().splitlines()[-1].startswith('S0_CKPTS_FAIL'))   # records under the wrong names
    (rec / 'u01448.json').write_text(keep)
    (rec / 'u01449.json').write_text(json.dumps(dict(update=1449, step=1449, mpu=1, path=f'{root}/train/checkpoints/1449')) + '\n')
    self.assertIsNone(d.parse_ckpts('\n'.join(lines[1:]), 'cs-x'))           # a part lost (remote_s0.sh keeps the last 64 lines)
    self.assertIsNone(d.parse_ckpts('\n'.join(lines[:-1]), 'cs-x'))          # no summary, no end sentinel
    self.assertIsNone(d.parse_ckpts('\n'.join(lines[:-1] + [lines[-1][:-6]]), 'cs-x'))   # the summary cut
    self.assertIsNone(d.parse_ckpts('\n'.join([lines[0][:900]] + lines[1:]), 'cs-x'))   # a part cut: count and hash differ
    for u in range(1000, 1450):
      (rec / f'u{u:05d}.json').unlink()
    (rec / 'u01446.json').write_text(json.dumps(dict(update=1446, step=1446, mpu=1, path=f'{root}/train/checkpoints/9')) + '\n')
    self.assertTrue(ask('0123456789ab').startswith('S0_CKPTS_FAIL'))         # a record of another path is never passed on
    self.assertEqual(ask('xyz'), 'S0_CKPTS_FAIL bad_key')

  def test_the_export_checkpoint_checks(self):
    # Codex c20261206-184847: no record yet -> not_yet; a Storage call that failed -> infra=1; a listing that answered
    # without the checkpoint's committed objects -> checkpoint_missing (the watcher retries both last ones boundedly).
    # c20261206-193010 / 194652: a planned checkpoint without its record, committed under the run's own prefix at step
    # update x mpu, is taken (record=absent) and exported to EXPORT.json, with no record uploaded (never a stale one)
    tmp = Path(tempfile.mkdtemp(prefix='s0pexp-')).resolve()
    self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    ckpt = f'{GS}rebecca_central1/{d.EXP_NAME}/chart-sft/x/psft/0123456789ab/train/checkpoints/482'
    ev = d.check_profile(d.load_profile(PROFILES / 'eval.json') | {'eval': dict(
        label='x-0123ab-u00482', train_run='x', train_group='chart-sft', train_key='0123456789ab', update=482, step=482, ckpt=ckpt)})
    files = d.stage_files(None, None, ev)
    text, h, _ = d.manifest(files)
    root = tmp / 'vero-s0'
    dest = t0.unpack(d.build_stage(tmp / 'out', files, text, h), root / 'files' / h)
    buckets = tmp / 'buckets'
    py = root / 'runtime' / 'rt' / 'venv' / 'bin' / 'python'
    py.parent.mkdir(parents=True)
    (root / 'runtime' / 'src' / 'maxtext').mkdir(parents=True)
    py.write_text(f'#!{sys.executable} -I\n' + PEXPORT_PYTHON)
    py.chmod(0o755)
    gcloud = tmp / 'bin' / 'gcloud'
    gcloud.parent.mkdir()
    gcloud.write_text(f'#!{sys.executable} -I\n' + DIR_GCLOUD)
    gcloud.chmod(0o755)
    bin_dir = t0.write_scripts(tmp / 'bin', {'curl': 'echo "projects/1/zones/us-central1-b"', 'hostname': 'echo t1v-n-abcd-w-0'})
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", S0_ROOT=str(root), S0_RUN='ce-x', S0_BUCKET='rebecca_central1',
               S0_ACC='v6e-64', S0_HOSTS='16', S0_CHIPS='64', S0_RUN_GROUP='chart-sft-eval', S0_ATTEMPT='att000001', S0_STEP='pexport',
               S0_STEP_KEY='aaaaaaaaaaaa', S0_BASE_EXPORT_KEY='bbbbbbbbbbbb', S0_BASE_TAG='mt09e0f343078e', S0_EVAL_TRAIN_GROUP='chart-sft',
               S0_EVAL_TRAIN_RUN='x', S0_EVAL_TRAIN_KEY='0123456789ab', S0_EVAL_UPDATE='482', S0_EVAL_STEP='482', S0_EVAL_CKPT=ckpt,
               S0_EXPORT_MIN_FREE_GB='0', FAKE_BUCKETS=str(buckets))
    loc = lambda u: buckets / u.split('//', 1)[1]  # noqa: E731
    names = subprocess.run(['bash', '-c', f'. "{dest}/host/common.sh"; printf "%s\\n" "$S0_BASE_SETTINGS" "$S0_BASE_ROOT" '
                            '"$S0_EXP_PREFIX" "$S0_RUN_PREFIX" "$S0_HOME" "$S0_CACHE"'], env=env, capture_output=True, text=True, check=True)
    settings, base_root, exp_prefix, run_prefix, home, cache = names.stdout.splitlines()
    scratch = Path(cache) / 'export-scratch'   # where the checkpoint towers are dumped (cleared by the next export)

    def step(**extra):
      p = subprocess.run(['bash', str(dest / 'host' / 'pexport.sh')], capture_output=True, text=True, env=dict(env, **extra),
                         timeout=120, check=False)
      line = [l for l in p.stdout.splitlines() if l.startswith('S0_FAIL') or l.startswith('S0_DONE')]
      self.assertTrue(line, (p.stdout, p.stderr))
      return line[-1]
    train = buckets / 'rebecca_central1' / d.EXP_NAME / 'chart-sft' / 'x' / 'psft' / '0123456789ab'
    self.assertRegex(step(), r'^S0_FAIL step=pexport reason=not_yet detail=')
    (train / 'committed').mkdir(parents=True)
    (train / 'committed' / 'u00482.json').write_text(json.dumps(dict(update=482, step=482, mpu=1, path=ckpt)) + '\n')
    self.assertRegex(step(FAKE_FAIL='cp'), r'^S0_FAIL step=pexport reason=checkpoint_record_read infra=1 ')
    # the training run's PLAN.json is always read (it says whether the vision encoder trained): none yet, not_yet
    self.assertRegex(step(), r'^S0_FAIL step=pexport reason=not_yet detail=.*but_no_PLAN\.json')
    plan = dict(mpu=1, planned=[482, 964, 1446, 1926], updates=1926, train_key='0123456789ab')
    (train / 'PLAN.json').write_text(json.dumps(plan))                     # a plan that does not say: refused, never guessed
    self.assertRegex(step(), r'^S0_FAIL step=pexport reason=plan_mismatch detail=PLAN\.json_names_no_vision_encoder')
    (train / 'PLAN.json').write_text(json.dumps(dict(plan, vision_encoder='frozen', train_key='ba9876543210')))
    self.assertRegex(step(), r'^S0_FAIL step=pexport reason=plan_mismatch detail=PLAN\.json_is_train_key_ba9876543210')
    (train / 'PLAN.json').write_text(json.dumps(dict(plan, vision_encoder='frozen')))
    self.assertRegex(step(), r'^S0_FAIL step=pexport reason=checkpoint_missing ')            # listed: no such checkpoint
    self.assertRegex(step(FAKE_FAIL='ls'), r'^S0_FAIL step=pexport reason=checkpoint_list infra=1 ')
    c = train / 'train' / 'checkpoints' / '482'
    (c / 'model_params').mkdir(parents=True)
    (c / 'model_params' / 'x').write_text('x')
    (c / '_CHECKPOINT_METADATA').write_text('{"step": 482}')
    self.assertRegex(step(), r'^S0_FAIL step=pexport reason=checkpoint_missing detail=.*commit_success\.txt')   # not committed yet
    (c / 'commit_success.txt').write_text('ok')
    self.assertRegex(step(FAKE_FAIL='cat'), r'^S0_FAIL step=pexport reason=checkpoint_read infra=1 ')
    self.assertIn('reason=base_missing', step())   # the checkpoint checks pass; the step goes on to the base
    # the step rule (Codex c20261206-194652): step = update x mpu, from the profile and in the record
    self.assertRegex(step(S0_EVAL_MPU='2'), r'^S0_FAIL step=pexport reason=bad_profile ')
    (train / 'committed' / 'u00482.json').write_text(json.dumps(dict(update=482, step=482, mpu=2, path=ckpt)) + '\n')
    self.assertRegex(step(), r'^S0_FAIL step=pexport reason=checkpoint_record ')
    (train / 'committed' / 'u00482.json').write_text(json.dumps(dict(update=482, step=482, mpu=1, path=ckpt)) + '\n')
    # the base (converted, CONVERTED.json) and its shared export, as the gate and the first eval leave them
    items = f'{base_root}/att0/0/items'
    (tmp / 'measure.json').write_text(json.dumps(dict(wall_s=1, rss_peak_gb=1, host_used_peak_gb=1, mem_total_gb=1)))
    marker = subprocess.run([sys.executable, '-I', str(dest / 'host' / 'base_marker.py'), 'make', str(dest / 'snapshot.json'), items,
                             'ab' * 32, str(tmp / 'measure.json'), 'host', settings], capture_output=True, text=True, check=True).stdout
    loc(base_root).mkdir(parents=True)
    (loc(base_root) / 'CONVERTED.json').write_text(marker)
    loc(items).mkdir(parents=True)
    (loc(items) / '_CHECKPOINT_METADATA').write_text('{}')
    (loc(items).parent / 'commit_success.txt').write_text('ok')
    broot = f'{exp_prefix}/base-export/mt09e0f343078e-bbbbbbbbbbbb'
    loc(f'{broot}/att0/checks').mkdir(parents=True)
    for n in ('base.jsonl', 'projector-base-ckpt.safetensors', 'projector-base.bin', 'projector-base.json', 'config-diff-base.json',
              'index-base.out', 'verdict-base.out'):
      (loc(f'{broot}/att0/checks') / n).write_text('base_index_entries=1\n' if n == 'index-base.out' else '{}\n')
    (loc(broot) / 'BASE_EXPORT.json').write_text(json.dumps(dict(dir=f'{broot}/att0', checks=f'{broot}/att0/checks')))
    # a shared base export without the base checkpoint's tower fingerprint (an earlier export code's) is never used
    self.assertRegex(step(), r'^S0_FAIL step=pexport reason=base_export detail=the_base_check_records')
    (loc(f'{broot}/att0/checks') / 'tower-base.json').write_text('{}\n')

    def exported(key):
      rec = json.loads((loc(f'{run_prefix}/pexport/{key}') / 'EXPORT.json').read_text())
      return rec, sorted(f.name for f in loc(f"{rec['dir']}/checks").iterdir())
    calls = tmp / 'py.log'

    def logged():
      out = [json.loads(l) for l in calls.read_text().splitlines()] if calls.exists() else []
      calls.unlink(missing_ok=True)
      return out
    done = step(FAKE_PY_LOG=str(calls))                    # record present: the whole export, EXPORT.json written
    self.assertTrue(done.startswith('S0_DONE step=pexport '), done)
    self.assertIn(' record=present ', f'{done} ')
    self.assertIn(' vision_encoder=frozen ', f'{done} ')
    self.assertIn(' vision_same=1 ', f'{done} ')
    rec, checks = exported('aaaaaaaaaaaa')
    self.assertIn('record=present', rec['tokens'])
    self.assertIn('committed.json', checks)
    self.assertEqual(json.loads((loc(f"{rec['dir']}/checks") / 'committed.json').read_text())['update'], 482)
    self.assertIn('plan.json', checks)
    self.assertNotIn('tower-trained.json', checks)
    log = logged()   # a frozen encoder: no tower read, no tower comparison, the frozen verdict
    self.assertFalse([c for c in log if '--tower' in c])
    self.assertEqual([c[2] for c in log if c[:2] == ['export_check.py', 'verdict']], ['base', 'trained'])   # (the shared base re-checked)
    self.assertIn(['--require', 'float32'], [c[i:i + 2] for c in log if c[0] == 'export_projector.py' for i in range(len(c))])
    # a trained encoder (PLAN.json vision_encoder=trained): the trained checkpoint's tower is read as stored before the
    # export (float32 required), every trained shard is compared with it, the vision verdict decides, and the trained
    # tower's fingerprint is kept with the checks
    (train / 'PLAN.json').write_text(json.dumps(dict(plan, vision_encoder='trained')))
    work = Path(home) / 'work' / 'pexport'
    done = step(S0_STEP_KEY='eeeeeeeeeeee', FAKE_PY_LOG=str(calls))
    self.assertTrue(done.startswith('S0_DONE step=pexport '), done)
    self.assertIn(' vision_encoder=trained ', f'{done} ')
    self.assertIn(' vision_fp32_changed=1/1 vision_export_exact=1/1 ', f'{done} ')
    rec, checks = exported('eeeeeeeeeeee')
    self.assertIn('tower-trained.json', checks)
    self.assertEqual(json.loads((loc(f"{rec['dir']}/checks") / 'tower-trained.json').read_text()), {'tower': 'tower-trained-ckpt.safetensors'})
    log = logged()
    reads = [c for c in log if c[0] == 'export_projector.py']
    self.assertEqual(len(reads), 1)
    self.assertTrue(set(['--require', 'float32', '--tower', str(scratch / 'tower-trained-ckpt.safetensors'),
                         '--index', str(work / 'snapshot-index.json')]) <= set(reads[0]), reads)
    first_shard = next(i for i, c in enumerate(log) if c[:2] == ['export_check.py', 'shard'])
    self.assertLess(log.index(reads[0]), first_shard)                        # read before the shards are checked
    shards = [c for c in log if c[:3] == ['export_check.py', 'shard', 'trained']]
    self.assertTrue(shards and all(c[-1] == str(scratch / 'tower-trained-ckpt.safetensors') for c in shards), shards)
    vis = [c for c in log if c[:2] == ['export_check.py', 'verdict']]
    self.assertEqual([c[2] for c in vis], ['base', 'vision'])
    self.assertEqual(vis[1][-2:], [str(work / 'tower-trained.json'), str(work / 'tower-base.json')])
    self.assertFalse((scratch / 'tower-trained-ckpt.safetensors').exists())  # the 2.3 GB copy is not kept
    # the base export made here: its projector read takes the base checkpoint's tower too, kept only as a fingerprint
    made = dict(S0_STEP_KEY='ffffffffffff', S0_BASE_EXPORT_KEY='999999999999', S0_MT_SHA='09e0f343078e' + '0' * 52, FAKE_PY_LOG=str(calls))
    done = step(**made)
    self.assertTrue(done.startswith('S0_DONE step=pexport ') and ' base_export=made ' in done, done)
    nbroot = f'{exp_prefix}/base-export/mt09e0f343078e-999999999999'
    marker = json.loads((loc(nbroot) / 'BASE_EXPORT.json').read_text())
    self.assertEqual(json.loads((loc(marker['checks']) / 'tower-base.json').read_text()), {'tower': 'tower-base-ckpt.safetensors'})
    log = logged()
    base_read = [c for c in log if c[0] == 'export_projector.py' and '--require' not in c]
    self.assertEqual(len(base_read), 1)
    self.assertIn('--tower', base_read[0])
    self.assertFalse([c for c in log if c[:3] == ['export_check.py', 'shard', 'base'] and len(c) == 10])   # never against a tower
    self.assertFalse((scratch / 'tower-base-ckpt.safetensors').exists())
    # a dump a failed export left behind goes with the next export's scratch, whatever eval run that is
    scratch.mkdir(parents=True, exist_ok=True)
    (scratch / 'tower-trained-ckpt.safetensors').write_text('stale')
    self.assertIn(' result=stored', step(S0_STEP_KEY='ffffffffffff', S0_BASE_EXPORT_KEY='999999999999') + ' ')   # (stored: no scratch)
    self.assertRegex(step(S0_STEP_KEY='abababababab', S0_RUN='ce-y'), r'^S0_DONE step=pexport ')
    self.assertFalse((scratch / 'tower-trained-ckpt.safetensors').exists())
    (train / 'PLAN.json').write_text(json.dumps(dict(plan, vision_encoder='frozen')))
    # no record (worker 0 died between Orbax's commit and its record): a checkpoint of the training run's own plan
    # (PLAN.json under the train prefix, Codex c20261206-200603) is taken, record=absent, and no record is uploaded,
    # not even a stale local one an earlier eval left on this worker
    (train / 'committed' / 'u00482.json').unlink()
    (train / 'PLAN.json').unlink()
    absent = dict(S0_STEP_KEY='cccccccccccc')
    self.assertRegex(step(**absent), r'^S0_FAIL step=pexport reason=not_yet detail=.*no_record.*no_PLAN\.json')   # no plan record yet
    plan = dict(mpu=1, planned=[964, 1446, 1926], updates=1926, train_key='0123456789ab', vision_encoder='frozen')
    (train / 'PLAN.json').write_text(json.dumps(plan))
    self.assertRegex(step(**absent), r'^S0_FAIL step=pexport reason=plan_mismatch detail=update_482_is_not_in')
    (train / 'PLAN.json').write_text(json.dumps(dict(plan, planned=[482, 964, 1446, 1926])))
    # the profile's own step rule is not enough: update 482 at step 964 (mpu 2) against the plan's mpu 1
    c964 = train / 'train' / 'checkpoints' / '964'
    shutil.copytree(c, c964)
    ckpt964 = ckpt.rsplit('/', 1)[0] + '/964'
    self.assertRegex(step(**absent, S0_EVAL_STEP='964', S0_EVAL_CKPT=ckpt964, S0_EVAL_MPU='2'),
                     r"^S0_FAIL step=pexport reason=plan_mismatch detail=step_964_is_not_update_482_x_the_plan's_mpu_1")
    self.assertRegex(step(**absent, S0_EVAL_MPU='3'), r'^S0_FAIL step=pexport reason=bad_profile ')
    (work / 'committed.json').write_text(json.dumps(dict(update=999, step=999, path='stale')) + '\n')
    done = step(**absent, S0_EVAL_MPU='1')
    self.assertTrue(done.startswith('S0_DONE step=pexport '), done)
    self.assertIn(' record=absent ', f'{done} ')
    rec, checks = exported('cccccccccccc')
    self.assertIn('record=absent', rec['tokens'])
    self.assertNotIn('committed.json', checks)
    self.assertFalse((work / 'committed.json').exists())
    # in neither place: not_yet
    other = dict(S0_STEP_KEY='dddddddddddd', S0_EVAL_MPU='1')
    (c / 'commit_success.txt').unlink()
    self.assertRegex(step(**other), r'^S0_FAIL step=pexport reason=not_yet detail=.*record_absent')
    shutil.rmtree(c)
    self.assertRegex(step(**other), r'^S0_FAIL step=pexport reason=not_yet ')

  def test_the_dispatcher_runs_profile_steps(self):
    tmp = Path(tempfile.mkdtemp(prefix='s0phost-')).resolve()
    self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    ev = d.check_profile(d.load_profile(PROFILES / 'eval.json') | {'eval': dict(
        label='x-u00001', train_run='x', train_group='chart-sft', train_key='0123456789ab', update=1, step=1,
        ckpt=f'{GS}rebecca_central1/{d.EXP_NAME}/chart-sft/x/psft/0123456789ab/train/checkpoints/1')})
    files = d.stage_files(None, None, ev)
    text, h, _ = d.manifest(files)
    dest = t0.unpack(d.build_stage(tmp / 'out', files, text, h), tmp / 'vero-s0' / 'files' / h)
    bin_dir = t0.write_scripts(tmp / 'bin', {'curl': 'echo "projects/1/zones/us-central1-b"', 'hostname': 'echo t1v-n-abcd-w-0',
                                             'gcloud': 'echo "unexpected gcloud $*" >&2; exit 1'})
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", S0_ROOT=str(tmp / 'vero-s0'), S0_RUN='ce-x', S0_BUCKET='rebecca_central1',
               S0_ACC='v6e-64', S0_HOSTS='16', S0_CHIPS='64', S0_RUN_GROUP='chart-sft-eval', S0_ATTEMPT='att000001')
    for step in ('pdata', 'psft', 'pexport', 'cserve'):
      p = subprocess.run(['bash', str(dest / 's0_host.sh'), step], capture_output=True, text=True, env=env, timeout=60, check=False)
      last = p.stdout.strip().splitlines()[-1]
      self.assertTrue(last.startswith(f'S0_FAIL step={step} reason=no_runtime'), (step, p.stdout, p.stderr))
    p = subprocess.run(['bash', str(dest / 's0_host.sh'), 'nostep'], capture_output=True, text=True, env=env, timeout=60, check=False)
    self.assertEqual(p.stdout.strip().splitlines()[-1], 'S0_FAIL step=nostep reason=unknown_step')
    for script in [*(HERE / 'host').glob('p*.sh'), EXP / 'chart-sft' / 'cserve.sh']:
      found = re.findall(r'\bsetsid\b|start_new_session|\bnohup\b|\bdisown\b', script.read_text())
      self.assertEqual(found, [], script)                                    # the stop finds a step by its session
      self.assertNotRegex(script.read_text(), r'gcloud storage (rm|mv)\b')
      self.assertEqual(subprocess.run(['bash', '-n', str(script)], check=False).returncode, 0, script)
    for py in (HERE / 'host' / 'pdata_check.py', HERE / 'host' / 'sft_run.py'):
      compile(py.read_text(), str(py), 'exec')


if __name__ == '__main__':
  unittest.main()
