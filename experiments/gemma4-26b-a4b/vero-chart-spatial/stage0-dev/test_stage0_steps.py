"""Local checks for the stage-0 steps sft, export and serve (controller only: no TPU, no network, no JAX):

    python3 -m unittest -v test_stage0_steps          (from this directory; a few seconds)

PlanCase     host/sft_run.py: the layout per accelerator, the update count, the plan hash, MaxText's arguments, the
             worker's environment, and the recipe against what the overlay worker asserts.
LogCase      reading a trainer log: restored update, microbatch lines, digests, image checks, chip memory; failure reasons.
ResumeCase   the deliberate stop and resume, run for real with a dictionary as the bucket and scripted trainers: a fresh
             run (with a checkpoint save in progress), a stop intent that was never executed (the publication gap), an
             executed stop followed by a preemption, a later checkpoint already committed, data that differs after the
             resume (digest, total_weights, the parquet's count), missing acknowledgements, plan disagreement, two
             leaders, a finished but unrecorded run, a save cut short, out of memory, the other workers' side.
TogetherCase the real Leader and the real Followers against each other, one thread per worker, with every worker's
             trainer in lockstep (4 workers, 16 workers on v6e-64, one worker's data differing, one worker's plan).
WorkerCase   the overlay worker's opt-in batch report (image assertion, digest) and the preflight's batch check, on numpy.
ProcessCase  sft_run.py's bucket wrapper against a stand-in `gcloud` (a directory as the bucket), a trainer stopped with
             its children, a stale trainer of an earlier launch, a refused plan. Nothing reaches a real bucket.
ExportCase   host/export_check.py on small safetensors files written here: coverage, shapes and dtypes, non-finite
             values, the exported index, the base round trip in bf16 steps, vision tower unchanged, language model
             changed, the projector gates.
ServeCase    host/serve_score.py: the 32 + 32 question choice, the 282-token expansion, the image evidence, Vero's rule
             and the shared format on sample completions (math_verify is replaced by a number parser when it is not
             installed here).
FilesCase    the staged file set and the step keys carry worker/ and vero/; the overlay worker only adds to its source;
             the vendored files have the recorded hashes; every shell script parses.
"""
import ast
import difflib
import fnmatch
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
E4B_WORKER = REPO / 'experiments/gemma4-e4b/openr1-sftrl/sft/worker'
RECIPE = json.loads((HERE / 'host' / 'sft_recipe.json').read_text())


def load(name):
  spec = importlib.util.spec_from_file_location(f's0steps_{name}', HERE / 'host' / f'{name}.py')
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


run = load('sft_run')
OUT = 'gs://rebecca_east5/gemma4-26b-a4b-vero-chart-spatial/stage0/s0-us-east5-v5p-32/sft/0123456789ab'
CKPT = f'{OUT}/train/checkpoints'
PLAN_ID = 'plan-of-this-test'
W = lambda s: 5000 + 7 * s  # noqa: E731   total_weights of trainer step s
D = lambda m: hashlib.sha256(f'microbatch-{m}'.encode()).hexdigest()  # noqa: E731   this worker's digest of microbatch m


# ---- a bucket and trainers for the bookkeeping tests ----------------------------------------------------------------------
class FakeBucket:
  """Objects in a dictionary; the calls of sft_run.Bucket, logged in `calls` as (op, url). on_put(url, text) lets a test
  play the other workers."""

  def __init__(self, objects=None):
    self.objects, self.on_put, self.lock = dict(objects or {}), None, threading.RLock()   # TogetherCase: one thread per worker
    self.calls = []

  def cat(self, url):
    with self.lock:
      self.calls.append(('cat', url))
      hit = [self.objects[k] for k in sorted(self.objects) if fnmatch.fnmatchcase(k, url)]
    return ''.join(hit) if hit else None

  def ls(self, pattern):
    with self.lock:
      self.calls.append(('ls', pattern))
      if pattern.endswith('/'):
        rest = {k[len(pattern):] for k in self.objects if k.startswith(pattern)}
        return sorted({pattern + (r.split('/', 1)[0] + '/' if '/' in r else r) for r in rest})
      return sorted(k for k in self.objects if fnmatch.fnmatchcase(k, pattern))

  def put_once(self, url, text):
    with self.lock:
      self.calls.append(('put', url))
      if url in self.objects:
        return False
      self.objects[url] = text
      if self.on_put:
        self.on_put(url, text)
      return True

  def du(self, url):
    with self.lock:
      return sum(len(v) for k, v in self.objects.items() if k.startswith(url + '/')) + (1 << 30)

  def json(self, name):
    return json.loads(self.objects[f'{OUT}/{name}'])

  def has(self, name):
    return f'{OUT}/{name}' in self.objects

  def partial(self, step):
    """A checkpoint save in progress: objects under the step, no commit record yet."""
    with self.lock:
      for name in ('model_params/a', 'optimizer_state/a'):
        self.objects[f'{CKPT}/{step}/{name}'] = 'x'

  def commit(self, step):
    with self.lock:
      self.partial(step)
      for name in ('_CHECKPOINT_METADATA', 'commit_success.txt'):
        self.objects[f'{CKPT}/{step}/{name}'] = 'x'

  def ctl(self):
    return sorted(k.rsplit('/', 1)[1] for k in self.objects if '/ctl/' in k)


class FakeTrainer:
  """frames: [(log text so far, exit code or None, effect or None)], one per poll; the last one stays. kill() answers
  `gone` (whether the process group is gone afterwards); a killed trainer's log stays as it was and it reads as ended."""

  def __init__(self, frames, gone=True):
    self.frames, self.i, self.killed, self.gone = frames, -1, False, gone
    self.clock, self.ended_at = None, None   # leader() / follower() set the clock: the exit time is read on it

  def stamp(self):
    if self.ended_at is None and self.clock is not None:
      self.ended_at = self.clock()

  def poll(self):
    if self.killed:
      rc = self.frames[max(self.i, 0)][1]
      return -15 if rc is None and self.gone else rc
    if self.i < len(self.frames) - 1:
      self.i += 1
      if self.frames[self.i][2]:
        self.frames[self.i][2]()
    if self.frames[self.i][1] is not None:
      self.stamp()                           # it ended between the last poll and this one: now, at the latest
    return self.frames[self.i][1]

  def ended(self):
    return self.ended_at

  def text(self):
    return self.frames[max(self.i, 0)][0]

  def kill(self, wait=0):   # pylint: disable=unused-argument
    if not self.killed and self.frames[max(self.i, 0)][1] is None:
      self.stamp()
    self.killed = True
    return self.gone


def trainer_log(restored, steps, updates=21, mpu=2, weights=W, digest=D, skip=True, images=True, loaded=None, extra='',
                counted=None, no_image_at=(), no_digest_at=()):
  """A worker log as run_sft.py and MaxText write it: setup, the data skip, per loaded microbatch the image check and the
  digest line (with this worker's loss-counted targets: `counted(m)`, by default all of the step's total_weights), per
  finished microbatch MaxText's line and, one microbatch late, the worker's own."""
  steps = list(steps)
  first = restored * mpu + 1
  loaded = min(updates * mpu, (max(steps) if steps else first - 1) + 2) if loaded is None else loaded
  counted = counted or weights
  lines = ['I1206 10:00:00.1 139 config.py:1] Config param steps: 42',
           f'SFT_SETUP_COMPLETE restored_optimizer_step={restored} updates={updates} mpu={mpu} lr=1e-05 recipe_hash=abc']
  if skip:                                     # skip=False: the worker never says how many microbatches it skipped
    lines.append(f'SFT_DATA_RESUMED skipped_microbatches={restored * mpu}')
  for m in range(first, loaded + 1):           # loaded=0: restored, nothing loaded yet
    if m < first + mpu:
      lines.append(f'SFT_EOS_CHECK ok microbatch={m - first + 1}/{mpu} rows=4')
    if images and m not in no_image_at:        # the overlay worker checks the images of EVERY batch
      lines.append(f'SFT_IMAGE_CHECK ok microbatch={m} rows=4 real=4 shape=4x1x672x960x3')
    if m not in no_digest_at:
      lines.append(f'SFT_BATCH_DIGEST microbatch={m} rows=4 weights={counted(m)} images=4 sha256={digest(m)}')
  for s in steps:
    loss = 2.0 - 0.01 * s
    # the microbatch line that follows a checkpoint save (every 10 updates) carries the save's time
    lines.append(f'I1206 10:00:00.1 139 max_logging.py:35] completed step: {s}, seconds: {40.0 if s % (10 * mpu) else 340.0:.3f}, '
                 f'TFLOP/s/device: 1.000, Tokens/s/device: 2.000, total_weights: {weights(s)}, loss: {loss:.3f}, '
                 f'lm_loss: 0.000, perplexity: 0.000, moe_lb_loss: 0.001000')
    # the worker's own line: written one microbatch late, when the trainer's step count (s + 1) closes an update, with
    # microbatch s's loss. Factor 2: update u's first microbatch. Factor 1: the PREVIOUS update's loss under the new number
    if (s + 1) % mpu == 0 and (s + 1) // mpu <= updates:
      u = (s + 1) // mpu
      lines.append(f'optimizer_step={u}/{updates} loss={loss + 0.00012345}')
      lines.append(f'SFT_HBM update={u} in_use_gb=50.00/50.10/50.20/50.30 peak_gb={60 + u / 10:.2f}/61.00/60.50/na '
                   'limit_gb=95.74/95.74/95.74/95.74')
    if s == updates * mpu:               # the trainer's closing flush prints the last update once more
      lines.append(f'optimizer_step={updates}/{updates} loss={loss + 0.00012345}')
  return '\n'.join(lines) + '\n' + extra


def plan(acc='v5p-32', rows=697):
  hosts, chips = {'v5p-32': (4, 16), 'v6e-32': (8, 32), 'v6e-64': (16, 64)}[acc]
  return run.plan(RECIPE, acc, hosts, chips, rows)


def first_launch(bucket, p, restored=0, weights=W):
  """The launch that ends in the deliberate stop: the checkpoint's save in progress (no stop, even with the next
  microbatch loaded), then committed with the next microbatch loaded (the stop), then blocked there (the other workers
  stopped theirs first: no collective can complete). Worker 0's digest lines count all of a step's real targets (the
  other workers in leader() count none)."""
  c, m = p['ckpt_step'], p['mpu']
  kw = dict(updates=p['updates'], mpu=m, weights=weights, counted=lambda s: weights(s) - p['tw_inflation'])
  start = restored * m + 1
  if restored:   # an ordinary restore from the checkpoint: its first loaded microbatch is the one after it
    return FakeTrainer([(trainer_log(restored, [], **kw), None, None), (trainer_log(restored, [c + 1], **kw), None, None),
                        (trainer_log(restored, range(c + 1, c + 4), **kw), None, None)])
  return FakeTrainer([(trainer_log(0, range(start, c - 1), **kw), None, None),
                      (trainer_log(0, range(start, c), **kw), None, lambda: bucket.partial(c)),
                      (trainer_log(0, range(start, c + 1), **kw), None, lambda: bucket.commit(c)),
                      (trainer_log(0, range(start, c + 1), **kw), None, None), (trainer_log(0, range(start, c + 1), **kw), None, None)])


def resume_launch(bucket, p, weights=W, digest=D, restored=None, skip=True):
  """The relaunch: restored (no skip line yet), the first microbatches reloaded, then to the end."""
  c, m, n = p['ckpt_step'], p['mpu'], p['steps']
  r = p['ckpt_update'] if restored is None else restored
  kw = dict(updates=p['updates'], mpu=m, weights=weights, digest=digest, counted=lambda s: weights(s) - p['tw_inflation'])
  later = [u * m for u in p['checkpoint_updates'] if u * m > r * m]
  return FakeTrainer([(trainer_log(r, [], skip=False, loaded=0, **kw), None, None),
                      (trainer_log(r, range(r * m + 1, r * m + 4), skip=skip, **kw), None, None),
                      (trainer_log(r, range(r * m + 1, n + 1), skip=skip, **kw), 0, lambda: [bucket.commit(s) for s in later])])


ATTEMPT, SLICE = '20261206T100000Z-aaaaaa', 't1v-n-1111'


def leader(bucket, trainers, p=None, expected=None, attempt=ATTEMPT, slice_name=SLICE, acks=('stopped', 'resumed', 'finished'),
           ready_plan=PLAN_ID, post=None, stop_ack=None, no_digest=()):
  """A Leader whose launches take the given FakeTrainers in order, with the other workers played by the bucket's on_put:
  they acknowledge a stop ('stopped': durable digests of the two microbatches after the checkpoint, then the
  acknowledgement that their trainer ended after the marker and its group is gone, changed by `stop_ack[k]`), write
  their comparison after a resume go ('resumed'), acknowledge the end ('finished')."""
  p = p or plan()
  queue, clock = list(trainers), [1_800_000_000.0]
  others = range(1, p['hosts'])

  def start(n):   # pylint: disable=unused-argument
    t = queue.pop(0)
    t.clock = lambda: clock[0]
    return t

  def sleep(seconds):
    clock[0] += seconds

  def played(url, text):
    name, ctl = url.rsplit('/', 1)[1], url.rsplit('/', 1)[0]
    m = re.fullmatch(r'(go|stop|end)-(\d+)\.json', name)
    if '/ctl/' not in url or not m:
      return
    kind, n, rec = m.group(1), m.group(2), json.loads(text)
    for k in others:
      if kind == 'stop' and 'stopped' in acks:
        after = range(p['ckpt_step'] + 1, p['ckpt_step'] + 3) if k not in no_digest else ()   # aborted before its first digest
        bucket.objects[f"{OUT}/stop-{rec['seq']}/pre-w{k}.json"] = json.dumps(dict(
            worker=k, seq=rec['seq'], launch=attempt, digests={str(s): D(s) for s in after}, weights={str(s): 0 for s in after})) + '\n'
        bucket.objects[f'{ctl}/stopped-{n}-w{k}.json'] = json.dumps(dict(dict(
            worker=k, seq=rec['seq'], ended_before_marker=False, killed=True, group_gone=True, rc=-15, ended_at=clock[0] + 1,
            marker_at=rec.get('marker_at')), **((stop_ack or {}).get(k) or {}))) + '\n'
      if kind == 'go' and 'resume_of' in rec and 'resumed' in acks:
        override = dict(compared=0, matched=0) if k in no_digest else (post or {}).get(k)
        bucket.objects[post_url(rec['resume_of'], attempt, n, k)] = post_record(p, k, rec['resume_of'], override, attempt, n, slice_name)
      if kind == 'end' and 'finished' in acks:
        bucket.objects[f'{ctl}/finished-{n}-w{k}.json'] = json.dumps(dict(worker=k, rc=0)) + '\n'
  bucket.on_put = played
  role = run.Leader(p, PLAN_ID, OUT, attempt, slice_name, 0, bucket, start, sleep=sleep, now=lambda: clock[0], say=lambda *a, **k: None,
                    wall=lambda: clock[0], expected=expected, extra=['preflight=ok'])
  for k in others:
    bucket.objects[f'{role.ctl}/ready-w{k}.json'] = json.dumps(dict(plan_id=ready_plan, worker=k)) + '\n'
  return role


def post_url(seq, attempt, n, k):
  return f'{OUT}/stop-{seq}/post-{attempt}-{n}-w{k}.json'


def post_record(p, k, seq, override=None, attempt=ATTEMPT, n=2, slice_name=SLICE):
  """Worker k's comparison in the relaunch after stop `seq` (stop-<seq>/post-<attempt>-<n>-w<k>.json) as a follower writes it."""
  return json.dumps(dict(dict(worker=k, seq=seq, restored_update=p['ckpt_update'], skipped_microbatches=p['ckpt_step'], compared=2,
                              matched=2, differ=[], launch=attempt, n=int(n), slice=slice_name), **(override or {}))) + '\n'


def token(tokens, key):
  return next(t.split('=', 1)[1] for t in tokens if t.startswith(key + '='))


class PlanCase(unittest.TestCase):
  def test_layout_is_chosen_by_the_accelerator(self):
    p = plan('v5p-32')
    self.assertEqual((p['layout'], p['micro'], p['mpu'], p['load_rows'], p['placeholder_rows'], p['tw_inflation'], p['real_hosts']),
                     ('fsdp16-pdbs1', 16, 2, 16, 0, 0, 4))
    q = plan('v6e-32')
    self.assertEqual((q['layout'], q['micro'], q['mpu'], q['load_rows'], q['placeholder_rows'], q['tw_inflation'], q['real_hosts'],
                      q['rows_per_host']), ('fsdp16-tp2-pdbs0.5', 16, 2, 32, 16, 16 * 19456, 4, 4))
    self.assertEqual(q['layout_json']['extra_args'], ['allow_split_physical_axes=true'])
    self.assertEqual((q['layout_json']['ici_fsdp_parallelism'], q['layout_json']['ici_tensor_parallelism']), (16, 2))
    self.assertEqual((p['layout_json']['ici_fsdp_parallelism'], p['layout_json']['ici_tensor_parallelism'],
                      p['layout_json']['per_device_batch_size'], p['layout_json']['extra_args']), (16, 1, 1.0, []))
    # v6e-64: fsdp32 x tp2 (never tp4: the model has 2 KV heads), 64 rows loaded, 32 trained = the global batch, so the
    # MultiSteps factor is 1: the update-10 checkpoint is trainer step 10, and 32 placeholder rows inflate total_weights
    r = plan('v6e-64')
    self.assertEqual((r['layout'], r['micro'], r['mpu'], r['load_rows'], r['placeholder_rows'], r['tw_inflation'], r['real_hosts'],
                      r['rows_per_host']), ('fsdp32-tp2-pdbs0.5', 32, 1, 64, 32, 32 * 19456, 8, 4))
    self.assertEqual((r['layout_json']['ici_fsdp_parallelism'], r['layout_json']['ici_tensor_parallelism'],
                      r['layout_json']['per_device_batch_size'], r['layout_json']['extra_args']),
                     (32, 2, 0.5, ['allow_split_physical_axes=true']))
    self.assertEqual((r['updates'], r['steps'], r['ckpt_update'], r['ckpt_step'], r['checkpoint_updates']), (21, 21, 10, 10, [10, 20, 21]))
    for layout in RECIPE['layouts'].values():      # every layout: tp at most 2, fsdp x tp = the chips, 16 or 32 rows trained
      self.assertLessEqual(layout['ici_tensor_parallelism'], 2)
      self.assertEqual(layout['ici_fsdp_parallelism'] * layout['ici_tensor_parallelism'], layout['devices'])
      self.assertEqual(RECIPE['global_batch_size'] % int(layout['per_device_batch_size'] * layout['devices']), 0)
    with self.assertRaises(run.Fail) as e:
      run.plan(RECIPE, 'v5p-64', 8, 32, 697)
    self.assertEqual(e.exception.reason, 'no_layout')
    with self.assertRaises(run.Fail) as e:   # the layout's worker and chip counts must be the slice's
      run.plan(RECIPE, 'v5p-32', 8, 32, 697)
    self.assertEqual(e.exception.reason, 'layout_mismatch')

  def test_update_count_and_checkpoints(self):
    p = plan()
    self.assertEqual((p['updates'], p['steps'], p['ckpt_update'], p['ckpt_step'], p['image_size']), (21, 42, 10, 20, [672, 960]))
    self.assertEqual((p['checkpoint_updates'], p['keep']), ([10, 20, 21], 3))     # every checkpoint is kept
    self.assertEqual(plan(rows=640)['updates'], 20)
    self.assertEqual(plan(rows=640)['checkpoint_updates'], [10, 20])
    self.assertEqual(plan(rows=704)['updates'], 22)
    self.assertEqual(run.plan(RECIPE, 'v5p-32', 4, 16, 697, max_updates='20')['updates'], 20)
    for rows, cap in ((639, None), (697, '19')):
      with self.assertRaises(run.Fail) as e:
        run.plan(RECIPE, 'v5p-32', 4, 16, rows, cap)
      self.assertEqual(e.exception.reason, 'too_few_rows')
    bad = dict(RECIPE, gate=dict(RECIPE['gate'], checkpoint_every=15))   # the stop is made between two checkpoints
    with self.assertRaises(run.Fail) as e:
      run.plan(bad, 'v5p-32', 4, 16, 697)
    self.assertEqual(e.exception.reason, 'bad_gate')

  def test_plan_hash_is_what_workers_agree_on(self):
    a = run.plan_id(plan(), 'recipe-sha', 'report-sha', 'gs://b/base/0/items')
    self.assertEqual(a, run.plan_id(plan(), 'recipe-sha', 'report-sha', 'gs://b/base/0/items'))
    self.assertRegex(a, r'^[0-9a-f]{24}$')
    capped = run.plan(RECIPE, 'v5p-32', 4, 16, 697, max_updates='20')     # a worker that inherited another update limit
    others = [run.plan_id(capped, 'recipe-sha', 'report-sha', 'gs://b/base/0/items'), run.plan_id(plan(rows=704), 'recipe-sha', 'report-sha', 'gs://b/base/0/items'),
              run.plan_id(plan(), 'other', 'report-sha', 'gs://b/base/0/items'), run.plan_id(plan(), 'recipe-sha', 'report-sha', 'gs://b/other/0/items')]
    self.assertEqual(len({a, *others}), 5)

  def test_plan_command(self):
    with tempfile.TemporaryDirectory() as tmp:
      report = Path(tmp) / 'report.json'
      report.write_text(json.dumps(dict(rows_out=697)))
      ok = subprocess.run([sys.executable, '-I', str(HERE / 'host/sft_run.py'), 'plan', str(HERE / 'host/sft_recipe.json'),
                           str(report), 'v6e-64', '16', '64', ''], capture_output=True, text=True, check=False)
      self.assertEqual(ok.returncode, 0, ok.stderr)
      self.assertEqual((json.loads(ok.stdout)['updates'], json.loads(ok.stdout)['load_rows'], json.loads(ok.stdout)['mpu']), (21, 64, 1))
      no = subprocess.run([sys.executable, '-I', str(HERE / 'host/sft_run.py'), 'plan', str(HERE / 'host/sft_recipe.json'),
                           str(report), 'v4-8', '1', '4'], capture_output=True, text=True, check=False)
      self.assertEqual((no.returncode, no.stdout.split()[0]), (2, 'no_layout'))

  def test_maxtext_arguments(self):
    paths = dict(config='/m/sft.yml', tokenizer='/snap', chat_template='/f/prompts/chat_template.jinja',
                 train_files='/d/train-*.parquet', base_items='gs://b/base/a/0/items', out=OUT, jax_cache='/w/jax',
                 worker='/f/worker', maxtext='/m', run_dir='/w/run', data_dir='/d', recipe='/f/host/sft_recipe.json',
                 report='/d/report.json')
    for acc in ('v5p-32', 'v6e-32', 'v6e-64'):
      p = plan(acc)
      argv = run.maxtext_argv(RECIPE, p, paths)
      self.assertEqual(argv[0], '/m/sft.yml')
      args = dict(a.split('=', 1) for a in argv[1:])
      self.assertEqual(len(args), len(argv) - 1, 'an argument is given twice')
      # trainer steps and the checkpoint period count microbatches: updates x the MultiSteps factor (1 on v6e-64)
      self.assertEqual((args['steps'], args['checkpoint_period'], args['ici_fsdp_parallelism']),
                       ('21', '10', '32') if acc == 'v6e-64' else ('42', '20', '16'))
      want = dict(learning_rate_schedule_steps='21', gradient_clipping_threshold='0.0',
                  gradient_accumulation_steps='1', max_target_length='19456', use_multimodal='true',
                  sft_multimodal_preformatted='true', max_num_images_per_example='1', attention='flash', weight_dtype='float32',
                  mu_dtype='bfloat16', dtype='bfloat16', adam_weight_decay='0.0', learning_rate='1e-05',
                  learning_rate_final_fraction='1.0', warmup_steps_fraction='0.0', hf_path='parquet', train_image_column='image',
                  train_data_columns='[prompt,response]', load_parameters_path='gs://b/base/a/0/items', run_name='train',
                  base_output_directory=OUT, async_checkpointing='false', model_name='gemma4-26b', freeze_vision_encoder_params='true',
                  checkpoint_storage_use_ocdbt='false', tokenizer_type='huggingface', hf_train_files='/d/train-*.parquet')
      for k, v in want.items():
        self.assertEqual(args[k], v, (acc, k))
      self.assertEqual(args['per_device_batch_size'], '1.0' if acc == 'v5p-32' else '0.5')
      self.assertEqual(args['ici_tensor_parallelism'], '1' if acc == 'v5p-32' else '2')
      self.assertEqual(args.get('allow_split_physical_axes'), None if acc == 'v5p-32' else 'true')
      env = run.worker_env(RECIPE, p, paths, 3, 's0-x')
      layout = json.loads(env['SFT_LAYOUT'])
      micro = int(layout['per_device_batch_size'] * layout['devices'])                 # run_sft.py MICRO
      self.assertEqual((micro, RECIPE['global_batch_size'] // micro), (32, 1) if acc == 'v6e-64' else (16, 2))   # and its MPU
      self.assertEqual((layout['processes'], layout['devices']), (p['hosts'], p['chips']))
      self.assertEqual((env['SFT_TRAIN_ROWS'], env['SFT_MAX_UPDATES'], env['SFT_KEEP'], env['SFT_CHECKPOINT_EVERY'], env['SFT_WORKER'],
                        env['SFT_MODEL_NAME'], env['SFT_PARQUET_REPORT'], env['WANDB_MODE'], env['JAX_PLATFORMS'], float(env['SFT_LR']),
                        env['SFT_REQUIRE_IMAGES'], env['SFT_BATCH_DIGEST']),
                       ('697', '21', '3', '10', '3', 'gemma4-26b', '/d/report.json', 'offline', 'tpu', 1e-5, '672x960', '1'))
      self.assertEqual(env['SFT_VISION_ENCODER'], 'frozen')                  # the gate's encoder, checked by the worker
      self.assertTrue(env['PYTHONPATH'].startswith('/f/worker:'))

  def test_recipe_is_what_the_worker_asserts(self):
    args = dict(a.split('=', 1) for a in RECIPE['maxtext_args'])
    self.assertEqual((RECIPE['global_batch_size'], RECIPE['max_length'], RECIPE['packing'], RECIPE['max_epochs']), (32, 19456, False, 1))
    self.assertEqual(RECIPE['precision'], dict(dtype='bfloat16', weight_dtype='float32', mu_dtype='bfloat16'))
    for k in ('dtype', 'weight_dtype', 'mu_dtype'):
      self.assertEqual(args[k], RECIPE['precision'][k])
    self.assertEqual((RECIPE['adam']['weight_decay'], float(args['adam_weight_decay'])), (0.0, 0.0))
    self.assertEqual((float(args['learning_rate']), RECIPE['learning_rate'], args['lr_schedule_type']), (1e-5, 1e-5, 'cosine'))
    self.assertEqual((args['packing'], args['max_target_length'], args['sft_train_on_completion_only']), ('false', '19456', 'true'))
    self.assertEqual(RECIPE['max_prompt_tokens'] + RECIPE['max_response_tokens'], RECIPE['max_length'])
    self.assertNotIn('per_device_batch_size', args)   # the layout's, from the launcher
    self.assertNotIn('stop_after_update', RECIPE['gate'])


class LogCase(unittest.TestCase):
  def test_parse_and_records(self):
    log = run.parse_log(trainer_log(10, range(21, 26)))
    self.assertEqual(log['setup'], dict(restored=10, updates=21, mpu=2))
    self.assertEqual(log['skipped'], 20)
    self.assertEqual(sorted(log['steps']), [21, 22, 23, 24, 25])
    self.assertEqual(log['steps'][24], dict(seconds=40.0, total_weights=5168, loss=1.76))   # not lm_loss, not moe_lb_loss
    self.assertEqual(sorted(log['updates']), [11, 12, 13])
    self.assertAlmostEqual(log['updates'][11], 1.79012345)
    self.assertEqual(log['hbm'][12]['peak'], [61.2, 61.0, 60.5, None])
    self.assertEqual(sorted(log['digests']), [21, 22, 23, 24, 25, 26, 27])          # two microbatches loaded ahead
    self.assertEqual(log['digests'][23], dict(rows=4, weights=W(23), images=4, sha256=D(23)))
    self.assertEqual(log['image_checks'], set(range(21, 28)))                          # one per loaded microbatch
    self.assertEqual(run.parse_log(trainer_log(10, [21], images=False))['image_checks'], set())
    # a line the trainer is still writing (no newline yet) is not read: "completed step: 2" of 26, "microbatch=2" of 28
    cut = trainer_log(10, range(21, 26)) + 'I1206 max_logging.py:35] completed step: 2'
    self.assertEqual(sorted(run.parse_log(cut)['steps']), [21, 22, 23, 24, 25])
    self.assertNotIn(2, run.parse_log(trainer_log(10, [21]) + 'SFT_IMAGE_CHECK ok microbatch=2')['image_checks'])
    recs = run.update_records(log, plan(), 10)
    self.assertEqual(sorted(recs), [11, 12])                                # update 13 lacks its second microbatch
    self.assertEqual((recs[11]['first_of_launch'], recs[12]['first_of_launch']), (True, False))
    self.assertEqual(sorted(recs[12]['steps']), ['23', '24'])
    self.assertAlmostEqual(recs[12]['loss'], (1.77 + 1.76) / 2)             # the mean of the update's microbatch lines
    self.assertAlmostEqual(recs[12]['worker_loss'], 1.77012345)             # the worker's line: its first microbatch
    # MultiSteps factor 1 (v6e-64): a trainer step is an update, and the worker's line for update u carries the loss
    # of update u - 1, so the record's loss comes from the microbatch line
    one = run.parse_log(trainer_log(10, range(11, 14), mpu=1))
    self.assertEqual(one['setup'], dict(restored=10, updates=21, mpu=1))
    recs = run.update_records(one, plan('v6e-64'), 10)
    self.assertEqual(sorted(recs), [11, 12, 13])
    self.assertEqual((sorted(recs[12]['steps']), recs[11]['first_of_launch'], recs[12]['first_of_launch']), (['12'], True, False))
    self.assertAlmostEqual(recs[12]['loss'], 1.88)
    self.assertAlmostEqual(recs[12]['worker_loss'], 1.89012345)             # update 11's
    self.assertIsNone(recs[11]['worker_loss'])
    self.assertEqual(run.parse_log('nothing yet\n'), dict(setup=None, skipped=None, steps={}, updates={}, hbm={}, digests={}, image_checks=set()))
    # the last update is printed twice (the worker's closing flush): the later line stands
    twice = run.parse_log(trainer_log(10, [41, 42]) + 'optimizer_step=21/21 loss=1.5\n')
    self.assertEqual(twice['updates'][21], 1.5)

  def test_failure_reasons(self):
    oom = trainer_log(0, [1]) + ('Traceback (most recent call last):\njaxlib.xla_extension.XlaRuntimeError: RESOURCE_EXHAUSTED: '
                                 'XLA:TPU compile permanent error. Ran out of memory in memory space hbm. Used 34.5G of 31.25G hbm.\n')
    reason, detail = run.classify_failure(oom, 1)
    self.assertEqual(reason, 'oom')
    self.assertIn('RESOURCE_EXHAUSTED', detail)
    self.assertEqual(run.classify_failure('ValueError: total_hbm_used_gb=131.2 exceeds total_hbm_limit_cap_gb=125.0\n', 1)[0], 'oom')
    for line in ('RuntimeError: Nonfinite SFT loss', 'I1206 max_logging.py] Aborting training due to NaN loss.',
                 'I1206 max_logging.py] Aborting training due to Inf loss.'):    # the worker's own check, and MaxText's two
      self.assertEqual(run.classify_failure(trainer_log(0, [1, 2]) + line + '\n', 1)[0], 'nonfinite_loss', line)
    reason, detail = run.classify_failure('x\nValueError: SFT images check: the batch has no images array (keys [inputs])\n', 1)
    self.assertEqual(reason, 'images_missing')
    self.assertIn('no images array', detail)
    reason, detail = run.classify_failure('x\nValueError: per_device_batch_size=1.0, expected 0.5\n', 1)
    self.assertEqual((reason, detail), ('trainer_failed', 'rc 1: ValueError: per_device_batch_size=1.0, expected 0.5'))
    self.assertEqual(run.classify_failure('', -9), ('trainer_failed', 'rc -9: '))


class ResumeCase(unittest.TestCase):
  def fresh(self, bucket, p=None, **kw):
    """Launch 1 from the base to the deliberate stop, launch 2 (the resume) from the checkpoint to the end."""
    p = p or plan()
    post = {k: kw.pop(k) for k in ('weights', 'digest', 'restored', 'skip') if k in kw}
    t1, t2 = first_launch(bucket, p), resume_launch(bucket, p, **post)
    return leader(bucket, [t1, t2], p=p, **kw), t1, t2

  def test_fresh_run_stops_at_the_checkpoint_and_resumes_from_it(self):
    bucket = FakeBucket()
    role, t1, t2 = self.fresh(bucket, expected=[W(s) for s in range(1, 43)])
    tokens = role.run()
    # no stop while the checkpoint's save was in progress (frame 1); the stop at the first poll that saw it committed
    # (frame 2); worker 0's own trainer stopped last (frame 3: it had been polled once more while the others stopped theirs)
    self.assertTrue(t1.killed and t1.i == 3 and not t2.killed)
    intent, stopped, resumed = bucket.json('STOP-1.json'), bucket.json('STOPPED-1.json'), bucket.json('RESUMED.json')
    # the stop number was reserved before the trainers started, so the stop itself needed no bucket call before it
    self.assertEqual((intent['seq'], intent['checkpoint_update'], intent['committed_steps'], intent['launch'], intent['reserved']),
                     (1, 10, [], ATTEMPT, True))
    names = [(op, url.rsplit('/', 1)[1]) for op, url in bucket.calls]
    at = names.index(('put', 'stop-1.json'))
    self.assertEqual(bucket.calls[at - 1], ('ls', f'{CKPT}/*/commit_success.txt'))   # the call right before it: the commit seen
    self.assertLess(names.index(('put', 'STOP-1.json')), names.index(('put', 'go-1.json')))
    self.assertEqual((stopped['seq'], stopped['logged_step'], stopped['loaded_microbatch'], stopped['workers'], stopped['total_weights'],
                      stopped['digest_weights']), (1, 20, 22, 4, {}, {'21': W(21), '22': W(22)}))
    self.assertEqual({k: (a['ended_before_marker'], a['group_gone']) for k, a in stopped['acks'].items()},
                     {str(k): (False, True) for k in range(4)})
    self.assertTrue(stopped['acks']['0']['killed'] and stopped['committed_at_marker'] == [20])
    self.assertEqual(json.loads(next(v for k, v in bucket.objects.items() if k.endswith('/stop-1.json')))['committed_steps'], [20])
    self.assertEqual((resumed['stop_seq'], resumed['restored_update'], resumed['skipped_microbatches'], resumed['workers'],
                      resumed['digest_compared'], resumed['digest_matched'], resumed['launch'], resumed['n']), (1, 10, 20, 4, 8, 8, ATTEMPT, 2))
    self.assertEqual(sorted(bucket.json('stop-1/pre-w0.json')['digests']), ['21', '22'])   # what worker 0 had loaded
    own = json.loads(bucket.objects[post_url(1, ATTEMPT, 2, 0)])
    self.assertEqual((own['compared'], own['matched'], own['launch'], own['n'], own['slice']), (2, 2, ATTEMPT, 2, SLICE))
    for must in ('go-1.json', 'stop-1.json', 'go-2.json', 'end-2.json', 'stopped-1-w3.json', 'finished-2-w3.json'):
      self.assertIn(must, bucket.ctl())
    self.assertNotIn('stop-2.json', bucket.ctl())                                # exactly one deliberate stop
    go1, go2 = (json.loads(v) for k, v in sorted(bucket.objects.items()) if k.endswith(('go-1.json', 'go-2.json')))
    self.assertEqual((go1['phase'], go1['plan_id'], 'resume_of' in go1, go1['stop_seq'], go2['phase'], go2['resume_of']),
                     ('pre', PLAN_ID, False, 1, 'resume', 1))
    records = sorted(k.rsplit('/', 1)[1] for k in bucket.objects if '/records/' in k)
    self.assertEqual(records, [f'post-u{u:05d}.json' for u in range(11, 22)] + [f'pre-u{u:05d}.json' for u in range(1, 11)])
    for key, want in (('role', 'trainer'), ('updates', '21'), ('rows', '697'), ('stop_seq', '1'), ('stop_update', '11'),
                      ('restored_update', '10'), ('resume_skipped_mb', '20'), ('resume_tw_match', '2/2'),
                      ('resume_digest_match', '8/8'), ('resume_workers', '4'), ('tw_inflation', '0'), ('tw_data_match', '42/42'),
                      ('layout', 'fsdp16-pdbs1'), ('micro_batch', '16'), ('mpu', '2'), ('ckpt', f'{CKPT}/42'),
                      ('checkpoints', '20/40/42'), ('launches', '2'), ('acc', 'v5p-32'), ('preflight', 'ok'),
                      ('loss_first', '1.9850'), ('loss_last', '1.5850'), ('sec_per_update', '80.0'), ('ckpt_save_s', '300'),
                      ('hbm_limit_gb', '95.7/95.7/95.7/95.7'), ('hbm_peak_gb', '62.1/61.0/60.5/na')):
      self.assertEqual(token(tokens, key), want, key)
    self.assertTrue(all(re.fullmatch(r'[A-Za-z0-9_]+=\S+', t) for t in tokens), tokens)
    self.assertLess(len(' '.join(tokens)), 1300)                               # the dispatcher cuts a line at 1,500
    done = bucket.json('DONE.json')
    self.assertEqual((done['final_checkpoint'], done['plan_id']), (f'{CKPT}/42', PLAN_ID))
    # a later attempt finds the stored result and starts nothing; a launch that computed another plan refuses it
    again = leader(bucket, [], attempt='20261206T120000Z-bbbbbb', slice_name='t1v-n-2222')
    self.assertEqual(again.run()[-1], 'result=stored')
    other = leader(bucket, [], attempt='20261206T130000Z-cccccc')
    other.plan_id = 'another-plan'
    with self.assertRaises(run.Fail) as e:
      other.run()
    self.assertEqual(e.exception.reason, 'stored_result_other_plan')

  def test_a_stop_intent_that_was_never_executed_counts_for_nothing(self):
    # the publication gap: the first slice reserved stop 1 (STOP-1.json), maybe even issued it, and was lost before every
    # worker acknowledged it. The next attempt's restore from update 10 is an ordinary one, NOT the deliberate resume: it
    # reserves stop 2, which is made and executed.
    bucket = FakeBucket({f'{OUT}/STOP-1.json': json.dumps(dict(seq=1, checkpoint_update=10)) + '\n',
                         f'{OUT}/records/pre-u00001.json': json.dumps(dict(update=1, phase='pre', loss=1.985, first_of_launch=True, hbm=None, steps={
                             '1': dict(seconds=900.0, total_weights=W(1), loss=1.99), '2': dict(seconds=40.0, total_weights=W(2), loss=1.98)})) + '\n'})
    bucket.commit(20)
    p = plan()
    t1, t2 = first_launch(bucket, p, restored=10), resume_launch(bucket, p)
    role = leader(bucket, [t1, t2])
    tokens = role.run()
    self.assertTrue(t1.killed)
    self.assertFalse(bucket.has('STOPPED-1.json'))
    self.assertEqual((bucket.json('STOPPED-2.json')['seq'], bucket.json('RESUMED.json')['stop_seq'], bucket.json('STOP-2.json')['launch']),
                     (2, 2, ATTEMPT))
    go1 = json.loads(next(v for k, v in bucket.objects.items() if k.endswith('go-1.json')))
    self.assertEqual((go1['phase'], 'resume_of' in go1), ('pre', False))         # the preemption's restore was not counted
    self.assertEqual((token(tokens, 'stop_seq'), token(tokens, 'restored_update'), token(tokens, 'launches')), ('2', '10', '2'))

  def test_a_save_cut_short_by_a_lost_slice_is_not_a_checkpoint(self):
    # the first slice was lost while update 10's checkpoint was being written: its prefix holds objects but no commit
    # record. The next launch starts from the base again (Orbax replaces an uncommitted prefix when the step is saved
    # again) and the run goes on as a fresh one.
    bucket = FakeBucket()
    bucket.partial(20)
    role, _, _ = self.fresh(bucket)
    tokens = role.run()
    go1 = json.loads(next(v for k, v in bucket.objects.items() if k.endswith('go-1.json')))
    self.assertEqual((go1['expect_restore'], go1['phase']), (0, 'pre'))
    self.assertEqual((token(tokens, 'restored_update'), token(tokens, 'stop_seq'), token(tokens, 'checkpoints')), ('10', '1', '20/40/42'))
    # a trainer that restores from the unfinished save anyway is refused
    bucket = FakeBucket()
    bucket.partial(20)
    with self.assertRaises(run.Fail) as e:
      leader(bucket, [FakeTrainer([(trainer_log(10, [], skip=False, loaded=0), None, None)])]).run()
    self.assertEqual(e.exception.reason, 'restore_mismatch')
    # the same at the end: the slice is lost while the LAST checkpoint is written. That is not a finished run: the next
    # attempt restores update 20, trains the last update again and only then makes the result.
    bucket = FakeBucket()
    role, _, _ = self.fresh(bucket)
    role.run()
    for name in ('DONE.json', 'train/checkpoints/42/commit_success.txt', 'train/checkpoints/42/_CHECKPOINT_METADATA'):
      del bucket.objects[f'{OUT}/{name}']
    last = FakeTrainer([(trainer_log(20, [], skip=False, loaded=0), None, None),
                        (trainer_log(20, range(41, 43)), 0, lambda: bucket.commit(42))])
    later = leader(bucket, [last], attempt='20261206T170000Z-999999', slice_name='t1v-n-9999')
    tokens = later.run()
    go1 = json.loads(next(v for k, v in bucket.objects.items() if k.endswith('go-1.json') and later.ctl in k))
    self.assertEqual((go1['expect_restore'], go1['phase']), (20, 'post'))
    self.assertNotIn('finished=from_records', tokens)
    self.assertEqual((token(tokens, 'launches'), token(tokens, 'restored_update'), token(tokens, 'checkpoints')), ('3', '10', '20/40/42'))

  def test_an_executed_stop_followed_by_a_preemption_owes_only_the_resume(self):
    bucket = FakeBucket()
    role, t1, _ = self.fresh(bucket)
    self.assertEqual(role.one_launch(1), 'stopped')   # the first slice executes the stop (every worker acknowledged), then is lost
    self.assertTrue(t1.killed and bucket.has('STOPPED-1.json') and not bucket.has('RESUMED.json'))
    later = leader(bucket, [resume_launch(bucket, plan())], attempt='20261206T130000Z-cccccc', slice_name='t1v-n-3333')
    tokens = later.run()
    self.assertEqual((bucket.json('RESUMED.json')['slice'], bucket.json('RESUMED.json')['skipped_microbatches']), ('t1v-n-3333', 20))
    self.assertEqual((token(tokens, 'restored_update'), token(tokens, 'resume_tw_match'), token(tokens, 'launches'), token(tokens, 'stop_seq')),
                     ('10', '2/2', '2', '1'))
    self.assertEqual(token(tokens, 'loss_first'), '1.9850')                    # from the first slice's record in the bucket
    self.assertFalse(bucket.has('STOP-2.json'))                                # no second stop

  def test_a_later_checkpoint_committed_before_the_resume_fails(self):
    bucket = FakeBucket()
    role, _, _ = self.fresh(bucket)
    role.one_launch(1)
    bucket.commit(40)                                # as if the stop had landed after update 20's save
    later = leader(bucket, [], attempt='20261206T130000Z-cccccc', slice_name='t1v-n-3333')
    with self.assertRaises(run.Fail) as e:
      later.run()
    self.assertEqual(e.exception.reason, 'resume_restored_20')
    self.assertFalse(bucket.has('RESUMED.json'))
    self.assertTrue(any('fail-0-w0.json' in k and later.ctl in k for k in bucket.objects))   # waiting workers stop on it
    # the same in the launch itself: the relaunch restores something else than update 10
    bucket = FakeBucket()
    role, _, t2 = self.fresh(bucket, restored=0)
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertIn(e.exception.reason, ('restore_mismatch', 'resume_restored_0'))
    self.assertTrue(t2.killed and not bucket.has('RESUMED.json') and not bucket.has('DONE.json'))
    # and with no stop executed at all, a later checkpoint means no resume can restore update 10 any more
    bucket = FakeBucket()
    bucket.commit(20)
    bucket.commit(40)
    with self.assertRaises(run.Fail) as e:
      leader(bucket, []).run()
    self.assertEqual(e.exception.reason, 'later_checkpoint_committed')

  def test_other_data_after_the_resume_fails(self):
    # this worker's digest of a reloaded microbatch differs (same token count, other rows or images)
    bucket = FakeBucket()
    role, _, t2 = self.fresh(bucket, digest=lambda m: D(m) if m != 22 else 'f' * 64)
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'resume_data_differs')
    self.assertIn('[22]', e.exception.detail)
    self.assertTrue(t2.killed and not bucket.has('RESUMED.json'))
    self.assertEqual(json.loads(bucket.objects[post_url(1, ATTEMPT, 2, 0)])['differ'], [22])
    # another worker's comparison failed, or compared nothing
    for bad in (dict(matched=1, differ=[22]), dict(matched=0, differ=[21, 22]), dict(skipped_microbatches=0)):
      bucket = FakeBucket()
      role, _, _ = self.fresh(bucket, post={2: bad})
      with self.assertRaises(run.Fail) as e:
        role.run()
      self.assertEqual(e.exception.reason, 'resume_data_differs', bad)
      self.assertFalse(bucket.has('RESUMED.json'))
    # the workers' own count of microbatch 21's targets before the stop and MaxText's after the resume differ
    bucket = FakeBucket()
    role, _, _ = self.fresh(bucket, weights=lambda s: W(s) + (1 if s == 21 else 0))
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'resume_data_differs')
    self.assertIn(f'21:{W(21)}!={W(21) + 1}', e.exception.detail)
    # a logged total_weights is not the parquet rows' count for that microbatch
    bucket = FakeBucket()
    role, _, _ = self.fresh(bucket, expected=[W(s) + (3 if s == 30 else 0) for s in range(1, 43)])
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'data_count_differs')
    self.assertIn(f'30:{W(30)}!={W(30) + 3}+0', e.exception.detail)
    self.assertFalse(bucket.has('DONE.json'))

  def test_the_resume_needs_a_positive_skip_count(self):
    bucket = FakeBucket()
    role, _, t2 = self.fresh(bucket, skip=False)     # the trainer loads and trains without reporting what it skipped
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'resume_data_skip')
    self.assertTrue(t2.killed and not bucket.has('RESUMED.json'))
    p = plan()
    resumed = dict(stop_seq=1, restored_update=10, skipped_microbatches=None, workers=4, digest_compared=12, digest_matched=12)
    rec = lambda u, first=False: dict(update=u, loss=1.0, first_of_launch=first, hbm=None, steps={  # noqa: E731
        str(2 * u - 1): dict(seconds=30.0, total_weights=100, loss=1.0), str(2 * u): dict(seconds=32.0, total_weights=101, loss=1.0)})
    pre, post = {u: rec(u, u == 1) for u in range(1, 11)}, {u: rec(u, u == 11) for u in range(11, 22)}
    stopped = dict(seq=1, logged_step=21, total_weights={'21': 100})
    with self.assertRaises(run.Fail) as e:
      run.summarize(p, pre, post, stopped, resumed)
    self.assertEqual(e.exception.reason, 'resume_data_skip')

  def test_missing_acknowledgements_end_at_a_deadline(self):
    bucket = FakeBucket()
    role, t1, _ = self.fresh(bucket, acks=('finished',))     # the other workers never acknowledge the stop
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'workers_not_stopped')
    self.assertIn('stopped-1-w1.json', e.exception.detail)
    self.assertTrue(t1.killed and bucket.has('STOP-1.json') and not bucket.has('STOPPED-1.json'))   # reserved, not executed
    bucket = FakeBucket()
    role, _, _ = self.fresh(bucket, acks=('stopped', 'resumed'))   # ... or the end
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'workers_not_finished')
    self.assertFalse(bucket.has('DONE.json'))                 # no result without every worker's acknowledgement
    # ... or their comparisons after the resume: worker 0's trainer has ended, the wait still has a deadline
    bucket = FakeBucket()
    role, _, _ = self.fresh(bucket, acks=('stopped', 'finished'))
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'workers_not_resumed')
    self.assertIn(f'post-{ATTEMPT}-2-w*', e.exception.detail)
    self.assertTrue(post_url(1, ATTEMPT, 2, 0) in bucket.objects and not bucket.has('RESUMED.json') and not bucket.has('DONE.json'))
    self.assertFalse(any(k.endswith('end-2.json') for k in bucket.objects))   # no end was announced without them

  def test_deadlines_count_elapsed_time_not_sleeps(self):
    # a bucket that answers slowly: every call costs 400 s of wall time while a sleep is short; the waits still end on time
    p = plan()
    for role_kind in ('follower', 'leader'):
      clock = [0.0]
      slow = FakeBucket()
      for op in ('ls', 'cat'):
        real = getattr(slow, op)
        setattr(slow, op, lambda url, real=real: (clock.__setitem__(0, clock[0] + 400), real(url))[1])
      sleeps = []
      if role_kind == 'follower':
        role = run.Follower(p, PLAN_ID, OUT, 'a1', 's', 2, slow, lambda n: self.fail('no go was given'),
                            sleep=sleeps.append, now=lambda: clock[0], say=lambda *a, **k: None)
        why, limit = 'no_go', run.GO_WAIT_S
      else:
        role = run.Leader(p, PLAN_ID, OUT, 'a1', 's', 0, slow, lambda n: self.fail('started'), sleep=sleeps.append,
                          now=lambda: clock[0], say=lambda *a, **k: None)
        why, limit = 'workers_not_ready', run.READY_WAIT_S
      with self.assertRaises(run.Fail) as e:
        role.run()
      self.assertEqual(e.exception.reason, why)
      self.assertLess(sum(sleeps), limit / 4)            # what the sleeps add up to is far below the limit
      self.assertLess(clock[0], limit + 3000)            # but the elapsed time ended the wait

  def test_followers_that_aborted_before_their_first_digest(self):
    # workers 2 and 3 aborted (a peer was stopped) before their first microbatch after the checkpoint: they have nothing
    # to compare, the others are compared, and the stop is clean. Worker 0 must always have its digest.
    bucket = FakeBucket()
    role, _, _ = self.fresh(bucket, no_digest=(2, 3), stop_ack={2: dict(killed=False, rc=1), 3: dict(killed=False, rc=1)},
                            expected=[W(s) for s in range(1, 43)])
    tokens = role.run()
    for key, want in (('resume_digest_workers', '2/4'), ('resume_digest_match', '4/4'), ('resume_tw_match', '0/0'),
                      ('resume_workers', '4'), ('tw_data_match', '42/42'), ('restored_update', '10')):
      self.assertEqual(token(tokens, key), want, key)
    stopped, resumed = bucket.json('STOPPED-1.json'), bucket.json('RESUMED.json')
    self.assertEqual((stopped['digest_workers'], stopped['digest_weights'], resumed['digest_workers']), ([0, 1], {}, 2))
    # a compared digest that differs still fails
    bucket = FakeBucket()
    role, _, _ = self.fresh(bucket, no_digest=(3,), post={1: dict(matched=1, differ=[21])})
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'resume_data_differs')
    # worker 0 without a digest before the stop: nothing for it to compare is a failure
    bucket = FakeBucket({f'{OUT}/stop-1/pre-w0.json': json.dumps(dict(worker=0, seq=1, digests={}, weights={})) + '\n'})
    zero = leader(bucket, [])
    with self.assertRaises(run.Fail) as e:
      zero.resume_record(1, run.parse_log(trainer_log(10, range(21, 24))), None, 2)
    self.assertEqual(e.exception.reason, 'resume_data_unchecked')

  def test_comparisons_that_arrive_after_worker_0s_trainer_ended_are_waited_for(self):
    # the other workers' post-resume records reach the bucket only after worker 0's trainer has exited 0: worker 0 keeps
    # polling (up to ACK_WAIT_S) instead of failing the step at the very end
    bucket, p = FakeBucket(), plan()
    role, _, t2 = self.fresh(bucket, acks=('stopped', 'finished'), expected=[W(s) for s in range(1, 43)])
    polls, sleep = [], role.sleep

    def late(seconds):
      sleep(seconds)
      if t2.i == len(t2.frames) - 1:        # the poll before this one already saw the trainer's exit code 0
        polls.append(len([k for k in bucket.objects if '/stop-1/post-' in k]))
        for k in range(1, p['hosts']):
          bucket.objects.setdefault(post_url(1, ATTEMPT, 2, k), post_record(p, k, 1))
    role.sleep = late
    tokens = role.run()
    self.assertEqual(polls[0], 1)                       # only worker 0's own record when its trainer had already ended
    self.assertEqual((token(tokens, 'resume_digest_match'), token(tokens, 'resume_workers')), ('8/8', '4'))
    self.assertTrue(bucket.has('RESUMED.json') and bucket.has('DONE.json'))

  def test_resume_evidence_comes_from_one_launch(self):
    # attempt A executed the stop, started the resume, three workers wrote their comparison, and A was lost. Attempt B's
    # resume must not count A's records: B publishes RESUMED.json only from a complete set of its own launch's records
    bucket, p = FakeBucket(), plan()
    role, _, _ = self.fresh(bucket)
    self.assertEqual(role.one_launch(1), 'stopped')
    a = '20261206T110000Z-a0a0a0'
    for k in range(1, 4):
      bucket.objects[post_url(1, a, 1, k)] = post_record(p, k, 1, attempt=a, n=1, slice_name='t1v-n-aaaa')
    after_a = dict(bucket.objects)               # the state B and C each find
    b = '20261206T120000Z-b0b0b0'
    # B's own path, but a record that names another launch (copied, or written by a stale process): not counted either
    bucket.objects[post_url(1, b, 1, 3)] = post_record(p, 3, 1, attempt=a, n=1, slice_name='t1v-n-aaaa')
    later = leader(bucket, [resume_launch(bucket, p)], attempt=b, slice_name='t1v-n-bbbb', acks=('finished',))
    with self.assertRaises(run.Fail) as e:
      later.run()
    self.assertEqual(e.exception.reason, 'workers_not_resumed')
    self.assertFalse(bucket.has('RESUMED.json'))
    # with B's own complete set it passes, and RESUMED.json names B's launch
    bucket2 = FakeBucket(after_a)
    c = '20261206T130000Z-c0c0c0'
    tokens = leader(bucket2, [resume_launch(bucket2, p)], attempt=c, slice_name='t1v-n-cccc').run()
    self.assertEqual((bucket2.json('RESUMED.json')['launch'], bucket2.json('RESUMED.json')['records']), (c, f'{OUT}/stop-1/post-{c}-1-w*.json'))
    self.assertEqual(token(tokens, 'resume_digest_match'), '8/8')

  def test_workers_must_agree_on_the_plan(self):
    bucket = FakeBucket()
    role, t1, _ = self.fresh(bucket, ready_plan='a-plan-with-20-updates')
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'plan_mismatch')
    self.assertEqual(t1.i, -1)                                # no trainer was started
    self.assertNotIn('go-1.json', bucket.ctl())
    # the other side: a worker whose plan is not the go record's refuses to start
    ctl = f'{OUT}/ctl/a1-s'
    bucket = FakeBucket({f'{ctl}/go-1.json': json.dumps(dict(plan_id='worker-0-plan', phase='pre')) + '\n'})
    follower = run.Follower(plan(), PLAN_ID, OUT, 'a1', 's', 2, bucket, lambda n: self.fail('started a trainer'), sleep=lambda s: None,
                            now=lambda: 0.0, say=lambda *a, **k: None)
    with self.assertRaises(run.Fail) as e:
      follower.run()
    self.assertEqual(e.exception.reason, 'plan_mismatch')
    self.assertEqual(json.loads(bucket.objects[f'{ctl}/ready-w2.json'])['plan_id'], PLAN_ID)
    self.assertIn(f'{ctl}/fail-1-w2.json', bucket.objects)

  def test_only_the_creator_of_the_stop_object_issues_the_stop(self):
    # another launch of this run takes stop number 1 between this launch's look and its reservation: this launch starts
    # no trainer and issues no stop
    bucket = FakeBucket()
    t1 = first_launch(bucket, plan())
    role = leader(bucket, [t1])
    put = bucket.put_once

    def racing(url, text):
      if url.endswith('/STOP-1.json'):
        bucket.objects.setdefault(url, '{"seq": 1, "launch": "other"}\n')
      return put(url, text)
    bucket.put_once = racing
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'another_leader')
    self.assertEqual(t1.i, -1)                                # no trainer was started
    self.assertFalse(any(n.startswith(('go-', 'stop-')) for n in bucket.ctl()))
    self.assertFalse(bucket.has('STOPPED-1.json'))

  def test_what_makes_a_clean_stop(self):
    # a worker's trainer that ended BEFORE the marker was written (crash or exit) makes the stop unclean; one that ended
    # by itself after it, with any exit code, is part of a clean stop; a process group that survives fails
    for ack, reason in ((dict(ended_before_marker=True, killed=False, rc=1), 'stop_unclean'),
                        (dict(group_gone=False), 'trainer_not_stopped')):
      bucket = FakeBucket()
      role, t1, t2 = self.fresh(bucket, stop_ack={2: ack})
      with self.assertRaises(run.Fail) as e:
        role.run()
      self.assertEqual(e.exception.reason, reason, ack)
      self.assertIn('workers [2]', e.exception.detail)
      self.assertTrue(t1.killed and t2.i == -1 and bucket.has('STOP-1.json') and not bucket.has('STOPPED-1.json'))
    bucket = FakeBucket()
    role, _, _ = self.fresh(bucket, stop_ack={2: dict(killed=False, rc=1), 3: dict(killed=False, rc=-6)})   # aborted after the marker
    tokens = role.run()
    self.assertEqual((token(tokens, 'stop_seq'), token(tokens, 'restored_update')), ('1', '10'))
    self.assertEqual((bucket.json('STOPPED-1.json')['acks']['2']['rc'], bucket.json('STOPPED-1.json')['acks']['2']['killed']), (1, False))
    # worker 0's own trainer: ending first, by itself, right after the marker (while the others stop theirs) is fine
    p = plan()
    bucket = FakeBucket()
    first = first_launch(bucket, p)
    text, _, effect = first.frames[3]
    first.frames[3] = (text + 'jaxlib.xla_extension.XlaRuntimeError: INTERNAL: peer went away\n', 1, effect)
    tokens = leader(bucket, [first, resume_launch(bucket, p)]).run()
    own = bucket.json('STOPPED-1.json')['acks']['0']
    self.assertEqual((own['ended_before_marker'], own['killed'], own['rc']), (False, False, 1))
    self.assertEqual(token(tokens, 'restored_update'), '10')
    # ... but its process group surviving the kill is not
    bucket = FakeBucket()
    stuck = first_launch(bucket, p)
    stuck.gone = False
    with self.assertRaises(run.Fail) as e:
      leader(bucket, [stuck]).run()
    self.assertEqual(e.exception.reason, 'trainer_not_stopped')
    self.assertFalse(bucket.has('STOPPED-1.json'))
    # a checkpoint later than update 10 committed before every trainer had stopped: not a clean stop either
    bucket = FakeBucket()
    role, _, _ = self.fresh(bucket)
    played = bucket.on_put
    bucket.on_put = lambda url, text: (played(url, text), url.endswith('/stop-1.json') and bucket.commit(40))
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'later_checkpoint_committed')
    self.assertFalse(bucket.has('STOPPED-1.json'))

  def test_a_finished_run_whose_result_was_not_recorded(self):
    bucket = FakeBucket()
    role, _, _ = self.fresh(bucket, expected=[W(s) for s in range(1, 43)])
    first = role.run()
    del bucket.objects[f'{OUT}/DONE.json']           # the slice was lost after the last checkpoint, before the result
    lost = dict(bucket.objects)
    later = leader(bucket, [], expected=[W(s) for s in range(1, 43)], attempt='20261206T140000Z-dddddd', slice_name='t1v-n-4444')
    tokens = later.run()                              # no trainer is started: the queue is empty
    self.assertIn('finished=from_records', tokens)
    self.assertEqual(token(tokens, 'finished_by'), f'{ATTEMPT}-{SLICE}/2')    # the launch whose workers all finished
    self.assertEqual({t for t in first if not t.startswith('wall_s=')}, {t for t in tokens if not t.startswith(('wall_s=', 'finished'))})
    self.assertTrue(any(k.endswith('end-0.json') and later.ctl in k for k in bucket.objects))
    self.assertEqual(bucket.json('DONE.json')['slice'], 't1v-n-4444')
    # no proof, no result: the last update's record is missing; a worker's finished record is missing or not rc 0; only
    # a recovery's own end-0 / finished-0 (from a slice that trained nothing) is there
    ctl = f'{OUT}/ctl/{ATTEMPT}-{SLICE}'
    cases = [({k: v for k, v in lost.items() if not k.endswith('post-u00021.json')}, 'post-u00021.json'),
             ({k: v for k, v in lost.items() if k != f'{ctl}/finished-2-w1.json'}, '2of3'),
             (dict(lost, **{f'{ctl}/finished-2-w3.json': json.dumps(dict(worker=3, rc=1)) + '\n'}), '2of3'),
             (dict({k: v for k, v in lost.items() if k != f'{ctl}/end-2.json'},
                   **{f'{OUT}/ctl/r-s/end-0.json': json.dumps(dict(steps=42, finished_earlier=True)) + '\n'},
                   **{f'{OUT}/ctl/r-s/finished-0-w{k}.json': json.dumps(dict(worker=k, rc=None)) + '\n' for k in range(1, 4)}), 'none')]
    for objects, why in cases:
      b = FakeBucket(objects)
      with self.assertRaises(run.Fail) as e:
        leader(b, [], attempt='20261206T150000Z-eeeeee').run()
      self.assertEqual(e.exception.reason, 'final_unverified')
      self.assertIn(why, e.exception.detail)
      self.assertFalse(b.has('DONE.json'))

  def test_v6e_64_counts_in_updates_because_its_multisteps_factor_is_1(self):
    p = plan('v6e-64')
    inflate = lambda s: 9000 + 11 * s + p['tw_inflation']  # noqa: E731
    bucket = FakeBucket()
    t1, t2 = first_launch(bucket, p, weights=inflate), resume_launch(bucket, p, weights=inflate)
    role = leader(bucket, [t1, t2], p=p, expected=[9000 + 11 * s for s in range(1, 22)])
    tokens = role.run()
    self.assertTrue(t1.killed and t1.i == 3)                                   # the update-10 checkpoint is trainer step 10
    stopped, resumed = bucket.json('STOPPED-1.json'), bucket.json('RESUMED.json')
    self.assertEqual((stopped['checkpoint_update'], stopped['checkpoint_step'], stopped['logged_step'], stopped['total_weights'],
                      stopped['digest_weights']), (10, 10, 10, {}, {'11': 9000 + 11 * 11, '12': 9000 + 11 * 12}))
    self.assertEqual((resumed['restored_update'], resumed['restored_microbatches'], resumed['skipped_microbatches'], resumed['workers']),
                     (10, 10, 10, 16))
    for key, want in (('updates', '21'), ('mpu', '1'), ('micro_batch', '32'), ('load_rows', '64'), ('layout', 'fsdp32-tp2-pdbs0.5'),
                      ('stop_update', '12'), ('restored_update', '10'), ('resume_skipped_mb', '10'), ('resume_tw_match', '2/2'),
                      ('resume_digest_match', '32/32'), ('resume_workers', '16'), ('tw_inflation', '622592'),
                      ('tw_data_match', '21/21'), ('ckpt', f'{CKPT}/21'), ('checkpoints', '10/20/21'), ('acc', 'v6e-64'),
                      ('loss_first', '1.9900'), ('loss_last', '1.7900'), ('sec_per_update', '40.0'), ('ckpt_save_s', '300')):
      self.assertEqual(token(tokens, key), want, key)
    self.assertEqual(len([k for k in bucket.objects if '/ready-w' in k]), 15)  # sixteen workers
    # a deliberate resume that comes back at trainer step 20 is update 20 here (refused); on a factor-2 layout trainer
    # step 20 IS update 10
    bucket = FakeBucket()
    role = leader(bucket, [first_launch(bucket, p, weights=inflate)], p=p)
    role.one_launch(1)
    bucket.commit(20)
    with self.assertRaises(run.Fail) as e:
      leader(bucket, [], p=p, attempt='a2').run()
    self.assertEqual(e.exception.reason, 'resume_restored_20')

  def test_v6e_32_placeholder_rows_inflate_total_weights_by_a_constant(self):
    p = plan('v6e-32')
    inflate = lambda s: W(s) + p['tw_inflation']  # noqa: E731
    bucket = FakeBucket()
    role = leader(bucket, [first_launch(bucket, p, weights=inflate), resume_launch(bucket, p, weights=inflate)], p=p,
                  expected=[W(s) for s in range(1, 43)])
    tokens = role.run()
    self.assertEqual((token(tokens, 'tw_inflation'), token(tokens, 'tw_data_match'), token(tokens, 'resume_tw_match'), token(tokens, 'load_rows'),
                      token(tokens, 'resume_workers')), ('311296', '42/42', '2/2', '32', '8'))

  def test_out_of_memory_is_reported_as_such(self):
    bucket = FakeBucket()
    oom = trainer_log(0, []) + 'jaxlib.xla_extension.XlaRuntimeError: RESOURCE_EXHAUSTED: Ran out of memory in memory space hbm\n'
    role = leader(bucket, [FakeTrainer([(trainer_log(0, []), None, None), (oom, 1, None)])])
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'oom')
    self.assertIn('worker_0', e.exception.detail)
    # another worker's out-of-memory report wins over this worker's own "peer went away" failure
    bucket = FakeBucket()
    role = leader(bucket, [FakeTrainer([(trainer_log(0, []), None, None), ('RuntimeError: UNAVAILABLE: peer closed\n', 1, None)])])
    bucket.objects[f'{role.ctl}/fail-1-w3.json'] = json.dumps(dict(reason='oom', detail='rc 1: RESOURCE_EXHAUSTED hbm', worker=3)) + '\n'
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual((e.exception.reason, e.exception.detail), ('oom', 'worker_3: rc 1: RESOURCE_EXHAUSTED hbm'))

  def test_training_without_images_or_without_the_stop_fails(self):
    bucket = FakeBucket()   # the overlay worker's image assertion did not run: no SFT_IMAGE_CHECK line
    role = leader(bucket, [FakeTrainer([(trainer_log(0, range(1, 5), images=False), None, None)])])
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'image_check_missing')
    bucket = FakeBucket()   # it ran on the first batches, then a later microbatch was loaded without it
    role = leader(bucket, [FakeTrainer([(trainer_log(0, range(1, 6)), None, None), (trainer_log(0, range(1, 9), no_image_at=(9,)), None, None)])])
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'image_check_missing')
    self.assertIn('[9]', e.exception.detail)
    bucket = FakeBucket()   # a completed microbatch whose image check AND digest lines are both missing
    role = leader(bucket, [FakeTrainer([(trainer_log(0, range(1, 6)), None, None),
                                        (trainer_log(0, range(1, 10), loaded=9, no_image_at=(9,), no_digest_at=(9,)), None, None)])])
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'image_check_missing')
    self.assertIn('[9]', e.exception.detail)
    bucket = FakeBucket()   # the update-10 checkpoint never commits (its save stays partial): no stop, and no result
    role = leader(bucket, [FakeTrainer([(trainer_log(0, range(1, 30)), None, lambda: bucket.partial(20)),
                                        (trainer_log(0, range(1, 43)), 0, lambda: bucket.commit(42))])])
    with self.assertRaises(run.Fail) as e:
      role.run()
    self.assertEqual(e.exception.reason, 'no_deliberate_resume')
    self.assertFalse(bucket.has('STOPPED-1.json') or 'stop-1.json' in bucket.ctl())

  def test_the_final_log_snapshots_are_image_checked_too(self):
    # worker 0's last read of its trainer after the stop holds a loaded microbatch without its image-check line
    p, c = plan(), plan()['ckpt_step']
    bucket = FakeBucket()
    t1 = first_launch(bucket, p)
    t1.frames[3] = (trainer_log(0, range(1, c + 2), loaded=c + 3, no_image_at=(c + 3,)), None, None)
    with self.assertRaises(run.Fail) as e:
      leader(bucket, [t1]).run()
    self.assertEqual(e.exception.reason, 'image_check_missing')
    self.assertIn(f'[{c + 3}]', e.exception.detail)
    self.assertFalse(bucket.has('STOPPED-1.json'))
    # a follower's last read after the stop marker
    ctl = f'{OUT}/ctl/a1-s'
    bucket = FakeBucket({f'{ctl}/go-1.json': json.dumps(dict(plan_id=PLAN_ID, phase='pre')) + '\n'})
    put = lambda name, **rec: bucket.objects.__setitem__(f'{ctl}/{name}', json.dumps(rec) + '\n')  # noqa: E731
    late = FakeTrainer([(trainer_log(0, range(1, 21), loaded=21), None, lambda: put('stop-1.json', seq=1, marker_at=0.0)),
                        (trainer_log(0, range(1, 22), loaded=23, no_image_at=(23,)), None, None)])
    with self.assertRaises(run.Fail) as e:
      self.follower(bucket, [late]).run()
    self.assertEqual(e.exception.reason, 'image_check_missing')
    self.assertNotIn(f'{ctl}/stopped-1-w2.json', bucket.objects)          # nothing acknowledged as a clean stop
    # a follower's last read at the end, after its trainer exited 0
    bucket = FakeBucket({f'{ctl}/go-1.json': json.dumps(dict(plan_id=PLAN_ID, phase='post')) + '\n'})
    put = lambda name, **rec: bucket.objects.__setitem__(f'{ctl}/{name}', json.dumps(rec) + '\n')  # noqa: E731
    ending = FakeTrainer([(trainer_log(20, [41], loaded=41), None, lambda: put('end-1.json', steps=42)),
                          (trainer_log(20, [41, 42], loaded=42, no_image_at=(42,)), 0, None)])
    with self.assertRaises(run.Fail) as e:
      self.follower(bucket, [ending]).run()
    self.assertEqual(e.exception.reason, 'image_check_missing')
    self.assertIn('[42]', e.exception.detail)
    self.assertNotIn(f'{ctl}/finished-1-w2.json', bucket.objects)

  def follower(self, bucket, trainers, worker=2, clock=None):
    clock = clock if clock is not None else [0.0]
    queue = list(trainers)
    def start(n):   # pylint: disable=unused-argument
      t = queue.pop(0)
      t.clock = lambda: clock[0]
      return t
    return run.Follower(plan(), PLAN_ID, OUT, 'a1', 's', worker, bucket, start, sleep=lambda s: clock.__setitem__(0, clock[0] + s),
                        now=lambda: clock[0], say=lambda *a, **k: None, wall=lambda: clock[0])

  def test_the_other_workers_follow_worker_0(self):
    ctl = f'{OUT}/ctl/a1-s'
    bucket = FakeBucket({f'{ctl}/go-1.json': json.dumps(dict(plan_id=PLAN_ID, phase='pre')) + '\n'})
    put = lambda name, **rec: bucket.objects.__setitem__(f'{ctl}/{name}', json.dumps(rec) + '\n')  # noqa: E731
    t1 = FakeTrainer([(trainer_log(0, [1]), None, None),
                      (trainer_log(0, range(1, 22)), None, lambda: (put('stop-1.json', seq=1), put('go-2.json', plan_id=PLAN_ID, phase='resume', resume_of=1)))])
    t2 = FakeTrainer([(trainer_log(10, [], skip=False, loaded=0), None, None), (trainer_log(10, range(21, 30)), None, None),
                      (trainer_log(10, range(21, 43)), 0, lambda: put('end-2.json', steps=42))])
    tokens = self.follower(bucket, [t1, t2]).run()
    self.assertEqual(tokens, ['role=worker', 'worker=2', 'launches=2', 'restored_update=10'])
    self.assertTrue(t1.killed and not t2.killed)
    pre, post = bucket.json('stop-1/pre-w2.json'), bucket.json('stop-1/post-a1-2-w2.json')
    self.assertEqual(sorted(pre['digests']), ['21', '22', '23'])                # durable, before the acknowledgement
    self.assertEqual(pre['weights'], {str(m): W(m) for m in (21, 22, 23)})      # this worker's own target counts
    self.assertEqual((post['restored_update'], post['skipped_microbatches'], post['compared'], post['matched'], post['launch'], post['n']),
                     (10, 20, 3, 3, 'a1', 2))
    ack = json.loads(bucket.objects[f'{ctl}/stopped-1-w2.json'])
    self.assertEqual((ack['ended_before_marker'], ack['alive_when_seen'], ack['killed'], ack['group_gone'], ack['seq']), (False, True, True, True, 1))
    for must in ('ready-w2.json', 'stopped-1-w2.json', 'finished-2-w2.json'):
      self.assertIn(f'{ctl}/{must}', bucket.objects)
    # the stop comes before this worker's trainer has loaded the first microbatch after the checkpoint: it waits for it
    bucket = FakeBucket({f'{ctl}/go-1.json': json.dumps(dict(plan_id=PLAN_ID, phase='pre')) + '\n'})
    put = lambda name, **rec: bucket.objects.__setitem__(f'{ctl}/{name}', json.dumps(rec) + '\n')  # noqa: E731
    slow = FakeTrainer([(trainer_log(0, range(1, 19), loaded=20), None, lambda: put('stop-1.json', seq=1)),
                        (trainer_log(0, range(1, 19), loaded=20), None, None), (trainer_log(0, range(1, 20), loaded=21), None, None),
                        (trainer_log(0, range(1, 20), loaded=21), None, lambda: put('fail-1-w0.json', reason='test_over', worker=0))])
    with self.assertRaises(run.Fail) as e:           # (the test ends the worker with a failure marker while it waits for go-2)
      self.follower(bucket, [slow]).run()
    self.assertEqual(e.exception.reason, 'test_over')
    self.assertEqual(sorted(bucket.json('stop-1/pre-w2.json')['digests']), ['21'])
    self.assertTrue(json.loads(bucket.objects[f'{ctl}/stopped-1-w2.json'])['killed'])
    # a trainer that ends by itself (non-zero exit: a peer was stopped) right after the marker: a clean stop for this
    # worker, acknowledged as such, and no failure of its own
    bucket = FakeBucket({f'{ctl}/go-1.json': json.dumps(dict(plan_id=PLAN_ID, phase='pre')) + '\n'})
    put = lambda name, **rec: bucket.objects.__setitem__(f'{ctl}/{name}', json.dumps(rec) + '\n')  # noqa: E731
    text = trainer_log(0, range(1, 22)) + 'RuntimeError: UNAVAILABLE: the coordination service went away\n'
    aborted = FakeTrainer([(text, None, lambda: put('stop-1.json', seq=1, marker_at=4.0)),
                           (text, 1, lambda: put('fail-1-w0.json', reason='test_over', worker=0))])
    with self.assertRaises(run.Fail) as e:           # (the test ends the worker with a failure marker while it waits for go-2)
      self.follower(bucket, [aborted]).run()
    self.assertEqual(e.exception.reason, 'test_over')
    ack = json.loads(bucket.objects[f'{ctl}/stopped-1-w2.json'])
    self.assertEqual((ack['ended_before_marker'], ack['alive_when_seen'], ack['killed'], ack['group_gone'], ack['rc']), (False, False, False, True, 1))
    self.assertGreaterEqual(ack['ended_at'], ack['marker_at'])
    self.assertNotIn(f'{ctl}/fail-1-w2.json', bucket.objects)
    self.assertEqual(sorted(bucket.json('stop-1/pre-w2.json')['digests']), ['21', '22', '23'])
    # a trainer that had ended BEFORE the marker was written (cleanly, or by crashing), though its worker sees both in
    # one poll: acknowledged durably as such, and the worker fails the step instead of counting it as stopped
    for rc, reason in ((0, 'stop_unclean'), (1, 'stop_unclean'), (1, 'oom')):
      bucket = FakeBucket({f'{ctl}/go-1.json': json.dumps(dict(plan_id=PLAN_ID, phase='pre')) + '\n'})
      put = lambda name, **rec: bucket.objects.__setitem__(f'{ctl}/{name}', json.dumps(rec) + '\n')  # noqa: E731
      text = trainer_log(0, range(1, 22)) + ('RESOURCE_EXHAUSTED: hbm\n' if reason == 'oom' else 'RuntimeError: UNAVAILABLE: peer\n')
      late_marker = lambda: put('stop-1.json', seq=1, marker_at=1000.0)  # noqa: E731   written long after the exit
      ended = FakeTrainer([(text, None, late_marker), (text, rc, None)])
      if rc == 0:
        ended = FakeTrainer([(text, 0, None), (text, 0, late_marker)])
      with self.assertRaises(run.Fail) as e:
        self.follower(bucket, [ended]).run()
      self.assertEqual(e.exception.reason, reason, rc)
      ack = json.loads(bucket.objects[f'{ctl}/stopped-1-w2.json'])
      self.assertEqual((ack['ended_before_marker'], ack['rc']), (True, rc))
      self.assertLess(ack['ended_at'], ack['marker_at'])
      self.assertTrue(bucket.has('stop-1/pre-w2.json'))
      self.assertEqual(json.loads(bucket.objects[f'{ctl}/fail-1-w2.json'])['reason'], reason)
    # its own data differs after the resume: this worker fails the step for everyone
    bucket = FakeBucket({f'{ctl}/go-1.json': json.dumps(dict(plan_id=PLAN_ID, phase='resume', resume_of=1)) + '\n',
                         f'{OUT}/stop-1/pre-w2.json': json.dumps(dict(worker=2, seq=1, digests={'21': D(21), '22': 'e' * 64})) + '\n'})
    with self.assertRaises(run.Fail) as e:
      self.follower(bucket, [FakeTrainer([(trainer_log(10, range(21, 30)), None, None)])]).run()
    self.assertEqual(e.exception.reason, 'resume_data_differs')
    self.assertEqual(json.loads(bucket.objects[f'{ctl}/fail-1-w2.json'])['reason'], 'resume_data_differs')
    # a trainer that dies with no stop marker is this worker's failure at once; worker 0's marker stops a waiting worker
    bucket = FakeBucket({f'{ctl}/go-1.json': json.dumps(dict(plan_id=PLAN_ID, phase='pre')) + '\n'})
    with self.assertRaises(run.Fail) as e:
      self.follower(bucket, [FakeTrainer([('AssertionError: (16, 32)\n', 1, None)])], worker=1).run()
    self.assertEqual((e.exception.reason, e.exception.detail), ('trainer_failed', 'worker_1: rc 1: AssertionError: (16, 32)'))
    self.assertNotIn(f'{ctl}/stopped-1-w1.json', bucket.objects)
    bucket = FakeBucket({f'{ctl}/fail-0-w0.json': json.dumps(dict(reason='preflight', detail='row 3: <eos>', worker=0)) + '\n'})
    with self.assertRaises(run.Fail) as e:
      self.follower(bucket, [], worker=1).run()
    self.assertEqual(e.exception.reason, 'preflight')
    # worker 0 found the last checkpoint committed: nothing to run, but the end is acknowledged
    bucket = FakeBucket({f'{ctl}/end-0.json': '{}\n'})
    self.assertEqual(self.follower(bucket, [], worker=3).run(), ['role=worker', 'worker=3', 'training=finished_earlier'])
    self.assertIn(f'{ctl}/finished-0-w3.json', bucket.objects)
    # a clean exit with no word from worker 0 ends at a deadline, not never
    bucket = FakeBucket({f'{ctl}/go-1.json': json.dumps(dict(plan_id=PLAN_ID, phase='post')) + '\n'})
    with self.assertRaises(run.Fail) as e:
      self.follower(bucket, [FakeTrainer([(trainer_log(20, range(41, 43)), 0, None)])]).run()
    self.assertEqual(e.exception.reason, 'no_verdict')

  def test_summary_refuses_what_the_gate_forbids(self):
    p = plan()
    rec = lambda u, loss=1.0, tw=100, first=False: dict(update=u, loss=loss, first_of_launch=first, hbm=None, steps={  # noqa: E731
        str(2 * u - 1): dict(seconds=30.0, total_weights=tw, loss=loss), str(2 * u): dict(seconds=32.0, total_weights=tw + 1, loss=loss)})
    pre = {u: rec(u, first=u == 1) for u in range(1, 12)}
    post = {u: rec(u, first=u == 11) for u in range(11, 22)}
    stopped = dict(seq=1, logged_step=23, total_weights={'21': 100, '22': 101, '23': 100})
    resumed = dict(stop_seq=1, restored_update=10, skipped_microbatches=20, workers=4, digest_compared=12, digest_matched=12)
    tokens = run.summarize(p, pre, post, stopped, resumed)
    self.assertEqual((token(tokens, 'sec_per_update'), token(tokens, 'resume_tw_match'), token(tokens, 'hbm_peak_gb'), token(tokens, 'tw_data_match'),
                      token(tokens, 'stop_update')), ('62.0', '3/3', 'not_logged', 'na', '12'))
    with self.assertRaises(run.Fail) as e:
      run.summarize(p, {**pre, 3: rec(3, loss=float('nan'))}, post, stopped, resumed)
    self.assertEqual(e.exception.reason, 'nonfinite_loss')
    cases = [(dict(resumed, restored_update=0), 'resume_restored_0'), (dict(resumed, restored_update=20), 'resume_restored_20'),
             (dict(resumed, skipped_microbatches=0), 'resume_data_skip'), (dict(resumed, workers=3), 'resume_data_unchecked'),
             (dict(resumed, digest_compared=0, digest_matched=0), 'resume_data_unchecked'),
             (dict(resumed, digest_matched=11), 'resume_data_unchecked'), (dict(resumed, stop_seq=2), 'no_deliberate_resume'), (None, 'no_deliberate_resume')]
    for bad, reason in cases:
      with self.assertRaises(run.Fail) as e:
        run.summarize(p, pre, post, stopped, bad)
      self.assertEqual(e.exception.reason, reason, bad)
    with self.assertRaises(run.Fail) as e:           # no executed stop on record
      run.summarize(p, pre, post, None, resumed)
    self.assertEqual(e.exception.reason, 'no_deliberate_resume')
    with self.assertRaises(run.Fail) as e:
      run.summarize(p, {}, {u: rec(u) for u in range(11, 21)}, stopped, resumed)
    self.assertEqual(e.exception.reason, 'records_missing')
    # nothing to compare across the resume (0/0) is a failure, not a pass, when every worker had a digest before the stop
    with self.assertRaises(run.Fail) as e:
      run.summarize(p, {u: rec(u) for u in range(1, 11)}, post, dict(seq=1, logged_step=20, total_weights={}), resumed)
    self.assertEqual(e.exception.reason, 'resume_data_unchecked')
    # ... but when some aborted before their first digest the workers' sum cannot be made: 0/0 is reported
    tokens = run.summarize(p, {u: rec(u) for u in range(1, 11)}, post, dict(seq=1, logged_step=20, total_weights={}),
                           dict(resumed, digest_workers=1, digest_compared=2, digest_matched=2))
    self.assertEqual((token(tokens, 'resume_tw_match'), token(tokens, 'resume_digest_workers')), ('0/0', '1/4'))
    # an update the stop cut short is compared through STOPPED-<seq>.json
    with self.assertRaises(run.Fail) as e:
      run.summarize(p, {u: rec(u) for u in range(1, 11)}, post, dict(seq=1, logged_step=21, total_weights={'21': 99}), resumed)
    self.assertIn('21:99!=100', e.exception.detail)


class World:
  """Every worker's trainer of a launch in lockstep, as multi-controller JAX runs them: a trainer step runs only when
  every worker's trainer has started and has shown its log at the current step, all are at the same step and none has
  been killed (a killed peer blocks the others, alive, in the collective). The line of a step is logged one step late;
  a checkpoint is committed in the bucket right after its step, and the next microbatch is loaded at once. Worker 0's
  digest lines count all of a step's real targets, the others' none. abort=True: as in a real multi-host JAX job, once
  one trainer is stopped every other one aborts by itself (exit 1) at its next look, instead of blocking. Exit times are
  wall-clock time (time.time()), as the roles' stop marker is."""

  def __init__(self, bucket, p, digest=None, weights=W, abort=False, lagging=()):
    self.bucket, self.p, self.weights, self.lock, self.launches = bucket, p, weights, threading.Lock(), {}
    self.abort, self.lagging = abort, set(lagging)   # lagging: in launch 1 these load nothing after the update-10 save
    self.digest = digest or (lambda worker, n, m: hashlib.sha256(f'{worker}-{m}'.encode()).hexdigest())

  def start(self, worker, n):
    with self.lock:
      if n not in self.launches:
        done = [int(u.split('/')[-2]) for u in self.bucket.ls(f'{CKPT}/*/commit_success.txt')]
        self.launches[n] = dict(first=max(done, default=0), ran=max(done, default=0), members=set(), killed=set(), seen={}, aborted=set())
      self.launches[n]['members'].add(worker)
    return WorldTrainer(self, worker, n)


class WorldTrainer:
  def __init__(self, world, worker, n):
    self.world, self.worker, self.n, self.state, self.ended_at = world, worker, n, world.launches[n], None

  def ended(self):
    return self.ended_at

  def poll(self):
    w, s, p = self.world, self.state, self.world.p
    with w.lock:
      if self.worker in s['killed']:
        return -15
      if self.worker in s['aborted']:
        return 1
      if w.abort and s['killed']:              # a peer was stopped: this one aborts by itself
        s['aborted'].add(self.worker)
        self.ended_at = time.time()
        return 1
      together = len(s['members']) == p['hosts'] and not s['killed']
      if self.worker == 0 and together and s['ran'] < p['steps'] and all(s['seen'].get(k) == s['ran'] for k in s['members']):
        s['ran'] += 1
        if s['ran'] in [u * p['mpu'] for u in p['checkpoint_updates']]:
          w.bucket.commit(s['ran'])
      return 0 if s['ran'] == p['steps'] else None

  def text(self):
    w, s, p = self.world, self.state, self.world.p
    with w.lock:
      s['seen'][self.worker] = s['ran']
      ran, together = s['ran'], len(s['members']) == p['hosts']
    kw = dict(updates=p['updates'], mpu=p['mpu'], weights=w.weights, digest=lambda m: w.digest(self.worker, self.n, m),
              counted=lambda m: w.weights(m) - p['tw_inflation'] if self.worker == 0 else 0)
    if not together:     # restored; the first step waits for every worker
      return trainer_log(s['first'] // p['mpu'], [], skip=False, loaded=0, **kw)
    behind = self.n == 1 and self.worker in w.lagging and ran >= p['ckpt_step']
    loaded = min(p['ckpt_step'] if behind else ran + 1, p['steps'])
    return trainer_log(s['first'] // p['mpu'], range(s['first'] + 1, ran + (ran == p['steps'])), loaded=loaded, **kw)

  def kill(self, wait=0):   # pylint: disable=unused-argument
    with self.world.lock:
      if self.worker not in self.state['killed'] | self.state['aborted']:
        self.ended_at = time.time()
        self.state['killed'].add(self.worker)
    return True


def together(p, digest=None, plan_ids=None, weights=W, expected=None, bucket=None, attempt='20261206T100000Z-aaaaaa', abort=False,
             lagging=()):
  """Worker 0's Leader and every other worker's Follower, each in a thread of its own, against one bucket and one
  World. Returns (bucket, world, {worker: result tokens or the exception})."""
  bucket = bucket if bucket is not None else FakeBucket()
  world, results, gave_up = World(bucket, p, digest, weights, abort, lagging), {}, threading.Event()

  def work(k):
    clock = [1_800_000_000.0]

    def sleep(seconds):      # the role's own clock moves by what it asked for; the thread yields for a moment
      if gave_up.is_set():
        raise TimeoutError('the test gave up')
      clock[0] += seconds
      time.sleep(0.0005)
    more = dict(expected=expected, extra=['preflight=ok']) if k == 0 else {}
    role = (run.Leader if k == 0 else run.Follower)(
        p, (plan_ids or {}).get(k, PLAN_ID), OUT, attempt, 't1v-n-1111', k, bucket, lambda n: world.start(k, n),
        sleep=sleep, now=lambda: clock[0], say=lambda *a, **kv: None, **more)
    try:
      results[k] = role.run()
    except Exception as e:  # pylint: disable=broad-except
      results[k] = e
  threads = [threading.Thread(target=work, args=(k,), daemon=True) for k in range(p['hosts'])]
  for t in threads:
    t.start()
  for t in threads:
    t.join(timeout=60)
  gave_up.set()
  for t in threads:
    t.join(timeout=10)
  return bucket, world, results


class TogetherCase(unittest.TestCase):
  """The real Leader and the real Followers against each other (ResumeCase scripts the other workers' answers)."""

  def reasons(self, results):
    self.assertTrue(all(isinstance(r, run.Fail) for r in results.values()), results)
    return {r.reason for r in results.values()}

  def test_four_workers_stop_resume_and_finish(self):
    p = plan()
    bucket, world, results = together(p, expected=[W(s) for s in range(1, p['steps'] + 1)])
    self.assertIsInstance(results[0], list, results)
    # the stop came with the trainers right at the checkpoint: microbatch 21 loaded, update 10's last line not yet logged
    # (so 40 of 42 lines are checked against the parquet), and microbatch 21's targets as the workers counted them
    for key, want in (('stop_seq', '1'), ('stop_update', '11'), ('restored_update', '10'), ('resume_skipped_mb', '20'),
                      ('resume_tw_match', '1/1'), ('resume_digest_match', '4/4'), ('resume_workers', '4'),
                      ('tw_data_match', '40/40'), ('launches', '2'), ('checkpoints', '20/40/42'), ('updates', '21')):
      self.assertEqual(token(results[0], key), want, key)
    for k in range(1, 4):
      self.assertEqual(results[k], ['role=worker', f'worker={k}', 'launches=2', 'restored_update=10'])
    self.assertEqual((world.launches[1]['ran'], world.launches[1]['killed'], world.launches[2]['first']), (20, {0, 1, 2, 3}, 20))
    stopped = bucket.json('STOPPED-1.json')
    self.assertEqual((stopped['logged_step'], stopped['loaded_microbatch'], stopped['workers'], stopped['digest_weights']), (19, 21, 4, {'21': W(21)}))
    self.assertTrue(all(a['ended_before_marker'] is False and a['group_gone'] for a in stopped['acks'].values()) and len(stopped['acks']) == 4)
    for k in range(4):     # every worker's own durable records of the stop and of its comparison
      self.assertEqual(sorted(bucket.json(f'stop-1/pre-w{k}.json')['digests']), ['21'])
      post = json.loads(bucket.objects[post_url(1, ATTEMPT, 2, k)])
      self.assertEqual((post['restored_update'], post['skipped_microbatches'], post['compared'], post['matched'], post['launch']),
                       (10, 20, 1, 1, ATTEMPT))
    for must in [f'{kind}-w{k}.json' for kind in ('ready', 'stopped-1', 'finished-2') for k in range(1, 4)]:
      self.assertIn(must, bucket.ctl())
    self.assertEqual(bucket.json('DONE.json')['plan_id'], PLAN_ID)

  def test_trainers_that_abort_once_a_peer_is_stopped_make_a_clean_stop(self):
    # the real multi-host case: the first trainer stopped makes every other one abort by itself (exit 1), worker 0's
    # included, often before its own worker gets to it. They all ended after the marker: a clean stop
    p = plan()
    bucket, world, results = together(p, expected=[W(s) for s in range(1, p['steps'] + 1)], abort=True)
    self.assertIsInstance(results[0], list, results)
    acks = bucket.json('STOPPED-1.json')['acks']
    self.assertEqual(len(acks), 4)
    self.assertTrue(all(a['ended_before_marker'] is False and a['group_gone'] for a in acks.values()), acks)
    self.assertTrue(any(a['killed'] is False and a['rc'] == 1 for a in acks.values()), acks)   # at least one aborted by itself
    self.assertTrue(world.launches[1]['aborted'])
    for key, want in (('stop_seq', '1'), ('restored_update', '10'), ('resume_digest_match', '4/4'), ('checkpoints', '20/40/42')):
      self.assertEqual(token(results[0], key), want, key)
    self.assertEqual([results[k][2:] for k in range(1, 4)], [['launches=2', 'restored_update=10']] * 3)

  def test_sixteen_workers_most_aborting_before_their_first_digest(self):
    # v6e-64: the update-10 save returns on workers 0 and 1 first; worker 1 stops its trainer, and the 14 others abort
    # before they load microbatch 11 (no digest). The stop is clean; worker 0 and worker 1 are compared after the resume
    p = plan('v6e-64')
    bucket, _, results = together(p, weights=lambda s: W(s) + p['tw_inflation'], expected=[W(s) for s in range(1, p['steps'] + 1)],
                                  abort=True, lagging=range(2, 16))
    self.assertIsInstance(results[0], list, results)
    for key, want in (('stop_seq', '1'), ('restored_update', '10'), ('resume_digest_workers', '2/16'), ('resume_digest_match', '2/2'),
                      ('resume_tw_match', '0/0'), ('resume_workers', '16'), ('checkpoints', '10/20/21')):
      self.assertEqual(token(results[0], key), want, key)
    stopped = bucket.json('STOPPED-1.json')
    self.assertEqual((stopped['digest_workers'], stopped['digest_weights']), ([0, 1], {}))
    self.assertTrue(all(a['ended_before_marker'] is False and a['group_gone'] for a in stopped['acks'].values()))
    self.assertEqual(sum(1 for k in range(16) if not bucket.json(f'stop-1/pre-w{k}.json')['digests']), 14)

  def test_sixteen_workers_on_v6e_64(self):
    p = plan('v6e-64')
    _, world, results = together(p, weights=lambda s: W(s) + p['tw_inflation'], expected=[W(s) for s in range(1, p['steps'] + 1)])
    self.assertIsInstance(results[0], list, results)
    for key, want in (('stop_seq', '1'), ('stop_update', '11'), ('restored_update', '10'), ('resume_skipped_mb', '10'),
                      ('resume_tw_match', '1/1'), ('resume_digest_match', '16/16'), ('resume_workers', '16'),
                      ('tw_inflation', '622592'), ('tw_data_match', '20/20'), ('checkpoints', '10/20/21')):
      self.assertEqual(token(results[0], key), want, key)
    self.assertEqual({tuple(results[k][2:]) for k in range(1, 16)}, {('launches=2', 'restored_update=10')})
    self.assertEqual(world.launches[1]['ran'], 10)        # stopped right at the update-10 checkpoint: ten updates before the next

  def test_one_workers_other_data_fails_every_worker_alike(self):
    # worker 2 reloads microbatch 21 with other content after the resume (same token count: only its digest shows it)
    sha = lambda text: hashlib.sha256(text.encode()).hexdigest()  # noqa: E731
    bucket, _, results = together(plan(), digest=lambda worker, n, m: sha(f'{worker}-{m}-{n if (worker, m) == (2, 21) else 0}'))
    self.assertEqual(self.reasons(results), {'resume_data_differs'})
    self.assertEqual(json.loads(bucket.objects[post_url(1, ATTEMPT, 2, 2)])['differ'], [21])
    self.assertTrue(bucket.has('STOPPED-1.json') and not bucket.has('RESUMED.json') and not bucket.has('DONE.json'))

  def test_a_worker_with_another_plan_stops_everyone_before_any_trainer(self):
    bucket, world, results = together(plan(), plan_ids={3: 'a-plan-with-20-updates'})
    self.assertEqual(self.reasons(results), {'plan_mismatch'})
    self.assertEqual(world.launches, {})
    self.assertFalse(any(name.startswith('go-') for name in bucket.ctl()))

  def test_a_finished_run_whose_result_was_lost_is_finished_from_the_records(self):
    # the slice was lost after the last checkpoint committed and before DONE.json, but after every worker of the launch
    # that trained the last update acknowledged its end: the next attempt starts no trainer and makes the result from
    # those records; its own workers are only told there is nothing to run
    p = plan()
    expected = [W(s) for s in range(1, p['steps'] + 1)]
    bucket, _, first = together(p, expected=expected)
    self.assertIsInstance(first[0], list, first)
    del bucket.objects[f'{OUT}/DONE.json']
    _, world, again = together(p, expected=expected, bucket=bucket, attempt='20261206T140000Z-dddddd')
    self.assertIsInstance(again[0], list, again)
    self.assertEqual(world.launches, {})                                         # nothing trained
    self.assertIn('finished=from_records', again[0])
    self.assertEqual(token(again[0], 'finished_by'), f'{ATTEMPT}-{SLICE}/2')
    self.assertEqual({t for t in first[0] if not t.startswith('wall_s=')},
                     {t for t in again[0] if not t.startswith(('wall_s=', 'finished'))})
    for k in range(1, p['hosts']):
      self.assertEqual(again[k], ['role=worker', f'worker={k}', 'training=finished_earlier'])
      self.assertTrue(any(key.endswith(f'/ctl/20261206T140000Z-dddddd-t1v-n-1111/finished-0-w{k}.json') for key in bucket.objects))
    self.assertTrue(bucket.has('DONE.json'))


def worker_functions(require='4x6', digest=True):
  """The overlay worker's stage-0 batch functions, taken out of worker/run_sft.py (the file itself needs JAX to import)."""
  source = (HERE / 'worker/run_sft.py').read_text()
  wanted = [n for n in ast.parse(source).body if (isinstance(n, ast.FunctionDef) and n.name in ('stage0_host_array', 'stage0_batch_report'))
            or (isinstance(n, ast.Assign) and [getattr(t, 'id', '') for t in n.targets] == ['STAGE0_DIGEST_KEYS'])]
  out = io.StringIO()
  space = dict(os=os, hashlib=hashlib, REQUIRE_IMAGES=require, BATCH_DIGEST=digest, print=lambda *a, **k: out.write(' '.join(map(str, a)) + '\n'))
  exec(compile(ast.Module(body=wanted, type_ignores=[]), 'worker/run_sft.py', 'exec'), space)   # pylint: disable=exec-used
  return space['stage0_batch_report'], out


class VisionEncoderSettingCase(unittest.TestCase):
  """The overlay worker's SFT_VISION_ENCODER checks (worker/run_sft.py needs JAX to import: its module-level check is
  taken out and run here; the resolved-config check is read from the source)."""

  def check(self, env, args):
    source = (HERE / 'worker/run_sft.py').read_text()
    nodes = [n for n in ast.parse(source).body
             if (isinstance(n, ast.Assign) and [getattr(t, 'id', '') for t in n.targets] == ['VISION_ENCODER'])
             or (isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == 'VISION_ENCODER')]
    self.assertEqual(len(nodes), 2)
    space = dict(os=types.SimpleNamespace(environ=env), ARGS=args)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'worker/run_sft.py', 'exec'), space)   # pylint: disable=exec-used
    return space['VISION_ENCODER']

  def test_the_worker_trains_the_encoder_only_as_the_recipe_says(self):
    frozen, trained = {'freeze_vision_encoder_params': 'true'}, {'freeze_vision_encoder_params': 'false', 'remat_policy_for_vit': 'full'}
    self.assertIsNone(self.check({}, {}))                                     # not set (the E4B launchers): no check
    self.assertEqual(self.check({'SFT_VISION_ENCODER': 'frozen'}, frozen), 'frozen')
    self.assertEqual(self.check({'SFT_VISION_ENCODER': 'trained'}, trained), 'trained')
    for env, args in (('trained', frozen), ('frozen', trained), ('trained', dict(trained, remat_policy_for_vit='none')),
                      ('trained', {'freeze_vision_encoder_params': 'false'}), ('yes', trained), ('frozen', {})):
      with self.assertRaises(AssertionError, msg=(env, args)):
        self.check({'SFT_VISION_ENCODER': env}, args)
    source = (HERE / 'worker/run_sft.py').read_text()
    for must in ("mt_config.freeze_vision_encoder_params is not (VISION_ENCODER == 'frozen')",
                 "mt_config.remat_policy_for_vit != ARGS['remat_policy_for_vit']", "hasattr(gemma4_vision, 'vit_remat_policy')",
                 'gemma4_vision.vit_remat_policy(mt_config.remat_policy_for_vit)'):
      self.assertIn(must, source)
    head = source[:source.index('"""')]
    self.assertIn('SFT_VISION_ENCODER', head)                                 # listed among the opt-ins


class WorkerCase(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    try:
      import numpy  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    except ImportError as e:
      raise unittest.SkipTest('numpy is not installed here') from e
    sys.path.insert(0, str(HERE / 'worker'))
    cls.addClassCleanup(sys.path.remove, str(HERE / 'worker'))

  def batch(self, rows=4, real=(True, True, True, True), images=True):
    import numpy as np  # pylint: disable=import-outside-toplevel
    inputs = np.zeros((rows, 8), dtype=np.int32)
    inputs[:, :6] = [2, 9, 9, 7, 8, 1]
    targets = np.zeros((rows, 8), dtype=np.int32)
    targets[:, 2:5] = [7, 8, 1]
    seg = np.zeros((rows, 8), dtype=np.int32)
    seg[:, 2:5] = 1
    for i, is_real in enumerate(real):
      if not is_real:                       # a placeholder row of a host that loads no data
        seg[i], inputs[i], targets[i] = -1, 0, 0
    b = dict(inputs=inputs, targets=targets, targets_segmentation=seg)
    if images:
      b['images'] = np.full((rows, 1, 4, 6, 3), 0.5, dtype=np.float32)
      for i, is_real in enumerate(real):
        if not is_real:
          b['images'][i] = 0.0
    return b

  def test_batches_must_carry_real_images(self):
    report, out = worker_functions()
    report(self.batch(), 21)
    lines = out.getvalue().splitlines()
    self.assertEqual(lines[0], 'SFT_IMAGE_CHECK ok microbatch=21 rows=4 real=4 shape=4x1x4x6x3')
    self.assertRegex(lines[1], r'^SFT_BATCH_DIGEST microbatch=21 rows=4 weights=12 images=4 sha256=[0-9a-f]{64}$')
    parsed = run.parse_log(out.getvalue())
    self.assertEqual((parsed['image_checks'], parsed['digests'][21]['weights']), ({21}, 12))
    report, out = worker_functions()                 # two real rows, two placeholder rows with zero images: fine
    report(self.batch(real=(True, True, False, False)), 1)
    self.assertIn('rows=4 real=2', out.getvalue().splitlines()[0])
    for bad, why in ((self.batch(images=False), 'no images array'), (dict(self.batch(), images=self.batch()['images'][:, :, :3]), 'images are'),
                     (dict(self.batch(), images=self.batch()['images'].astype('float64')), 'float64')):
      report, _ = worker_functions()
      with self.assertRaises(ValueError) as e:
        report(bad, 30)                              # any microbatch, not only the first update's
      self.assertIn('SFT images check', str(e.exception))
      self.assertIn(why, str(e.exception))
    blank = self.batch()
    blank['images'][2] = 0.0                         # a real row whose image is all zero
    report, _ = worker_functions()
    with self.assertRaises(ValueError) as e:
      report(blank, 41)
    self.assertIn('real rows [2]', str(e.exception))
    report, out = worker_functions()                 # every microbatch: the assertion line, then the digest
    for m in (5, 6):
      report(self.batch(), m)
    self.assertEqual([l.split()[0] for l in out.getvalue().splitlines()], ['SFT_IMAGE_CHECK', 'SFT_BATCH_DIGEST'] * 2)
    self.assertEqual(run.parse_log(out.getvalue())['image_checks'], {5, 6})

  def test_the_digest_sees_tokens_and_pixels(self):
    def sha(batch):
      report, out = worker_functions(require=None)
      report(batch, 3)
      return out.getvalue().split('sha256=')[1].strip()
    import numpy as np  # pylint: disable=import-outside-toplevel

    def full():                                      # with the position and segmentation arrays the pipeline also gives
      b = self.batch()
      b.update(inputs_position=np.tile(np.arange(8, dtype=np.int32), (4, 1)), targets_position=np.tile(np.arange(8, dtype=np.int32), (4, 1)),
               inputs_segmentation=(b['inputs'] != 0).astype(np.int32))
      return b
    base = sha(full())
    self.assertEqual(base, sha(full()))
    pixel = full()
    pixel['images'][1, 0, 2, 3, 1] += 0.25            # same token counts, another image
    token_ = full()
    token_['inputs'][0, 1] = 5
    mask = full()                                     # the loss mask moved to other target positions, same weight count
    mask['targets_segmentation'][0, 2:5], mask['targets_segmentation'][0, 3:6] = 0, 1
    pos = full()
    pos['inputs_position'][2] = pos['inputs_position'][2][::-1]
    seg = full()
    seg['inputs_segmentation'][3, 0] = 2
    self.assertEqual(int((mask['targets_segmentation'] > 0).sum()), int((full()['targets_segmentation'] > 0).sum()))
    self.assertEqual(len({base, sha(pixel), sha(token_), sha(mask), sha(pos), sha(seg), sha(self.batch(images=False))}), 7)

  def test_preflight_batch_check_never_lets_a_bad_batch_pass(self):
    import numpy as np  # pylint: disable=import-outside-toplevel
    pre = load('sft_preflight')
    small = dict(rows_per_host=4, real_hosts=4, max_length=400)
    rows = [dict(id=f'row{i}', prompt=pre.expand([2, 30 + i, pre.IMAGE_ID, 40]), response=[50, 60 + i, 1]) for i in range(16)]

    def batch():
      inputs = np.zeros((4, 400), dtype=np.int32)
      targets, seg = np.zeros((4, 400), dtype=np.int32), np.zeros((4, 400), dtype=np.int32)
      for j in range(4):
        row = rows[4 * j]                             # worker 0 of four loading hosts: file rows 0, 4, 8, 12
        full, n = row['prompt'] + row['response'], len(row['prompt'])
        inputs[j, :len(full)] = full
        targets[j, n - 1:len(full) - 1] = row['response']
        seg[j, n - 1:len(full) - 1] = 1
      return dict(inputs=inputs, targets=targets, targets_segmentation=seg,
                  images=np.full((4, 1, pre.HEIGHT, pre.WIDTH, 3), 0.25, dtype=np.float32))
    self.assertEqual(pre.check_batch(batch(), small, rows, True, str(HERE / 'worker')), ('4x1x672x960x3', 4))
    b = batch()
    del b['images']
    cases = [(b, 'no images array')]
    b = batch()
    b['images'] = b['images'][:, :, :100]
    cases.append((b, 'pipeline images are'))
    b = batch()
    b['images'] = b['images'].astype(np.float64)
    cases.append((b, 'float64'))
    b = batch()
    b['images'][3] = 0.0
    cases.append((b, 'all-zero image'))
    b = batch()
    b['inputs'][1, 1] = 99
    cases.append((b, 'is not file row 4'))
    b = batch()
    b['targets_segmentation'][0, 300] = 1
    cases.append((b, 'targets'))
    for bad, why in cases:
      with self.assertRaises(pre.Mismatch) as e:
        pre.check_batch(bad, small, rows, True, str(HERE / 'worker'))
      self.assertIn(why, str(e.exception))
    # once a batch exists, any exception while reading it is a finding too (never "pipeline unavailable")
    source = (HERE / 'host/sft_preflight.py').read_text()
    after = source[source.index('raw = next(iter(it))'):source.index('def check_batch')]
    self.assertIn('except Exception as e:', after)
    self.assertIn('raise Mismatch(', after)
    self.assertEqual(pre.expected_total_weights([3] * 70, 16, 5), [48, 48, 48, 48])


FAKE_GCLOUD = r"""#!/usr/bin/env bash
# test stand-in: a directory as the bucket (gs://b/x -> $FAKE_STORE/b/x), its answers worded as gcloud's
[ "$1" = storage ] || exit 9
shift; op=$1; shift
path() { echo "$FAKE_STORE/${1#gs://}"; }
none() { echo "ERROR: (gcloud.storage.$op) The following URLs matched no objects or files:" >&2; echo "$1" >&2; exit 1; }
case $op in
  cat) [ -n "${FAKE_BROKEN:-}" ] && { echo "ERROR: 503 backend error" >&2; exit 1; }
       f=$(compgen -G "$(path "$1")") || none "$1"; cat $f;;
  ls) pattern=$(path "$1"); case $1 in */) pattern="$pattern*";; esac
      f=$(compgen -G "$pattern") || none "$1"
      for x in $f; do if [ -d "$x" ]; then echo "gs://${x#"$FAKE_STORE"/}/"; else echo "gs://${x#"$FAKE_STORE"/}"; fi; done;;
  cp) [ "$1" = --if-generation-match=0 ] || exit 9
      d=$(path "$3")
      if [ -e "$d" ]; then echo "ERROR: HTTPError 412: At least one of the pre-conditions you specified did not hold." >&2; exit 1; fi
      mkdir -p "$(dirname "$d")" && cp "$2" "$d";;
  du) [ "$1" = -s ] || exit 9; echo "$(du -sb "$(path "$2")" | cut -f1)  $2";;
  *) exit 9;;
esac
"""


class ProcessCase(unittest.TestCase):
  def setUp(self):
    self.tmp = Path(tempfile.mkdtemp(prefix='s0proc-'))
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

  def test_bucket_wrapper_reads_the_tool_answers(self):
    store, bin_dir = self.tmp / 'store', self.tmp / 'bin'
    store.mkdir()
    bin_dir.mkdir()
    (bin_dir / 'gcloud').write_text(FAKE_GCLOUD)
    (bin_dir / 'gcloud').chmod(0o755)
    old_path = os.environ['PATH']
    os.environ.update(PATH=f'{bin_dir}:{old_path}', FAKE_STORE=str(store))
    self.addCleanup(os.environ.update, dict(PATH=old_path))
    self.addCleanup(os.environ.pop, 'FAKE_STORE', None)
    self.addCleanup(os.environ.pop, 'FAKE_BROKEN', None)
    b, root = run.Bucket(tries=2, pause=0), 'gs://b/run'
    self.assertIsNone(b.cat(f'{root}/STOP-1.json'))
    self.assertEqual(b.ls(f'{root}/ctl/'), [])
    self.assertTrue(b.put_once(f'{root}/STOP-1.json', '{"a": 1}\n'))
    self.assertFalse(b.put_once(f'{root}/STOP-1.json', '{"a": 2}\n'))           # create-once: the first stays
    self.assertEqual(json.loads(b.cat(f'{root}/STOP-1.json')), {'a': 1})
    for u in (2, 1):
      b.put_once(f'{root}/records/pre-u{u:05d}.json', json.dumps(dict(update=u)) + '\n')
    self.assertEqual([json.loads(l)['update'] for l in b.cat(f'{root}/records/*.json').splitlines()], [1, 2])
    b.put_once(f'{root}/train/checkpoints/20/commit_success.txt', 'x')
    b.put_once(f'{root}/train/checkpoints/20/model_params/a', 'x' * 100)
    b.put_once(f'{root}/train/checkpoints/40/model_params/a', 'x')              # a save in progress: no commit record
    self.assertEqual(b.ls(f'{root}/train/checkpoints/*/commit_success.txt'), [f'{root}/train/checkpoints/20/commit_success.txt'])
    self.assertEqual(sorted(u.rstrip('/').rsplit('/', 1)[1] for u in b.ls(f'{root}/train/checkpoints/20/')),
                     ['commit_success.txt', 'model_params'])
    self.assertEqual(sorted(u.rstrip('/').rsplit('/', 1)[1] for u in b.ls(f'{root}/')), ['STOP-1.json', 'records', 'train'])
    self.assertGreaterEqual(b.du(f'{root}/train/checkpoints/20'), 101)
    os.environ['FAKE_BROKEN'] = '1'
    with self.assertRaises(run.BucketError):                                   # any other failure is an error, never "absent"
      b.cat(f'{root}/STOP-1.json')

  def test_trainer_is_stopped_with_its_children(self):
    log, child = self.tmp / 'worker.log', self.tmp / 'child.pid'
    code = ('import subprocess, sys, time; p = subprocess.Popen(["sleep", "300"]); open(sys.argv[1], "w").write(str(p.pid)); '
            'time.sleep(300)')
    t = run.Trainer([sys.executable, '-c', code, str(child)], dict(os.environ), str(self.tmp), log)
    self.addCleanup(run.ACTIVE.clear)
    self.assertIn(t, run.ACTIVE)
    for _ in range(100):
      if child.exists() and child.read_text():
        break
      time.sleep(0.1)
    pid = int(child.read_text())
    self.assertIsNone(t.poll())
    self.assertEqual(os.getpgid(pid), t.proc.pid)                              # a process group of its own ...
    self.assertEqual(os.getsid(pid), os.getsid(0))                             # ... in the step's session
    t0 = time.time()
    self.assertIsNone(t.ended())                                               # still running: no exit time
    self.assertTrue(t.kill(wait=10))                                           # it confirms the group is gone
    self.assertIsNotNone(t.poll())
    self.assertTrue(t0 <= t.ended() <= time.time())                            # its exit time, on this machine's clock
    time.sleep(0.3)
    with self.assertRaises(ProcessLookupError):
      os.kill(pid, 0)                                                          # the grandchild went with it

  def test_a_kill_that_leaves_the_group_says_so(self):
    t = run.Trainer([sys.executable, '-c', 'import time; time.sleep(300)'], dict(os.environ), str(self.tmp), self.tmp / 'w.log')
    self.addCleanup(run.ACTIVE.clear)
    self.addCleanup(lambda: (t.proc.kill(), t.proc.wait(timeout=5)))
    real_killpg = os.killpg
    with mock.patch.object(run.os, 'killpg', side_effect=lambda pid, sig: real_killpg(pid, 0)), mock.patch.object(run.time, 'sleep'):
      self.assertFalse(t.kill(wait=2))                                         # signals that never land: the group is still there
    self.assertIsNone(t.poll())

  def test_a_trainer_of_an_earlier_launch_is_stopped_before_a_new_one_starts(self):
    # found by its command line alone: the worker script and base_output_directory=<this step's checkpoint prefix>
    out = f'gs://rebecca_east5/test-{os.getpid()}/stage0/s0-test/sft/0123456789ab'
    sleeper = [sys.executable, '-c', 'import time; time.sleep(300)']
    stale = subprocess.Popen(sleeper + ['/x/files/abc/worker/run_sft.py', '/m/sft.yml', f'base_output_directory={out}', 'steps=42'])
    wrapper = subprocess.Popen(sleeper + ['/x/files/abc/worker/tracked.py', '--log', '/w/l', '--', '/py', '-u',
                                          '/x/files/abc/worker/run_sft.py', f'base_output_directory={out}'])
    other = subprocess.Popen(sleeper + ['/x/files/abc/worker/run_sft.py', f'base_output_directory={out}-another-run'])
    named = subprocess.Popen(sleeper + ['/x/files/abc/not_a_worker.py', f'base_output_directory={out}'])

    def reap():
      for p in (stale, wrapper, other, named):
        if p.poll() is None:
          p.kill()
        p.wait(timeout=5)
    self.addCleanup(reap)
    for _ in range(50):
      if len(run.stale_trainers(out)) == 2:
        break
      time.sleep(0.1)
    self.assertEqual(run.stale_trainers(out), sorted([stale.pid, wrapper.pid]))
    self.assertEqual(run.clear_stale_trainers(out, wait=5), sorted([stale.pid, wrapper.pid]))
    self.assertIsNotNone(stale.wait(timeout=5))
    self.assertIsNotNone(wrapper.wait(timeout=5))
    self.assertIsNone(other.poll())                                            # another prefix's trainer is never touched
    self.assertIsNone(named.poll())                                            # nor a process that is not a trainer
    self.assertEqual(run.clear_stale_trainers(out, wait=1), [])
    with mock.patch.object(run, 'stale_trainers', return_value=[4242]), mock.patch.object(run.os, 'kill'), \
         mock.patch.object(run.time, 'sleep'), self.assertRaises(run.Fail) as e:
      run.clear_stale_trainers(out, wait=1)                                    # one that does not die
    self.assertEqual(e.exception.reason, 'stale_trainer')
    source = (HERE / 'host/sft_run.py').read_text()                            # no process's environment is read
    self.assertNotIn("'environ'", source)
    self.assertNotIn('/environ', source)

  def test_a_refused_plan_is_the_steps_failure_line(self):
    report = self.tmp / 'report.json'
    report.write_text(json.dumps(dict(rows_out=697)))
    args = ['--recipe', str(HERE / 'host/sft_recipe.json'), '--report', str(report), '--acc', 'v5p-64', '--hosts', '8', '--chips', '32',
            '--worker', '0', '--slice', 's', '--launch', 'a1', '--run', 'r', '--out', OUT, '--files', str(HERE), '--work', str(self.tmp),
            '--py', sys.executable, '--maxtext', '/m', '--snapshot', '/s', '--data-dir', '/d', '--base-items', 'none',
            '--result', str(self.tmp / 'result')]
    p = subprocess.run([sys.executable, '-I', str(HERE / 'host/sft_run.py'), 'run', *args], capture_output=True, text=True, check=False)
    self.assertEqual(p.returncode, 1, p.stderr)
    self.assertEqual((self.tmp / 'result.status').read_text().strip(), 'fail')
    self.assertEqual((self.tmp / 'result.tokens').read_text().splitlines()[0], 'no_layout')


class ExportProjectorCase(unittest.TestCase):
  """host/export_projector.py end to end on small Orbax checkpoints of a two-block tower: the projector and every tower
  leaf restored as stored (an NNX-style tree with `value` leaves in float32 and OCDBT; an items-style tree in bf16
  without), written in HF names and orientation; the refusals (another stored dtype under --require, a leaf missing,
  a snapshot name no leaf maps to). Needs JAX and Orbax, as the TPU runtime venv has them: skipped elsewhere."""
  LAYERS = 2

  @classmethod
  def setUpClass(cls):
    try:
      import jax  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
      import orbax.checkpoint  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
      import ml_dtypes  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    except ImportError as e:
      raise unittest.SkipTest(f'JAX and Orbax are not installed here: {e}') from e
    cls.x = load('export_check')

  def setUp(self):
    import numpy as np  # pylint: disable=import-outside-toplevel
    self.np = np
    self.tmp = Path(tempfile.mkdtemp(prefix='s0proj-'))
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
    rng = np.random.default_rng(1)
    shapes = {('vision_entry', 'input_projection', 'kernel'): (12, 4), ('vision_entry', 'pos_emb_param'): (5, 2, 4),
              ('std_scale',): (4,), ('std_bias',): (4,)}
    for i in range(self.LAYERS):
      for k in self.x.TOWER_LAYER:
        shapes[(f'layer_{i}',) + k] = {'query': (4, 2, 2), 'key': (4, 2, 2), 'value': (4, 2, 2), 'out': (2, 2, 4), 'query_norm': (2,),
                                       'key_norm': (2,), 'wi_0': (4, 6), 'wi_1': (4, 6), 'wo': (6, 4)}.get(k[-2], (4,))
    self.tower = {k: rng.normal(size=s).astype(np.float32) for k, s in shapes.items()}
    self.projector = rng.normal(size=(4, 3)).astype(np.float32)
    self.index = {self.x.PROJECTOR: dict(dtype='BF16', shape=[3, 4], file='m'), 'model.language_model.norm.weight': dict(dtype='BF16', shape=[4], file='m')}
    for k, v in self.tower.items():   # the HF (snapshot) shapes: kernels [out, in]; q/k/v [in, heads, head_dim], o [heads, head_dim, out]
      name, kind = self.x.tower_map(('vision_encoder', self.x.TOWER_ENCODER) + k)
      s = v.shape
      if kind == 'kernel':
        shape = (int(np.prod(s[1:])), s[0]) if k[-2] in ('query', 'key', 'value') else (s[-1], int(np.prod(s[:-1])))
      elif kind == 'transpose':
        shape = s[::-1]
      elif kind == 'swap01':
        shape = (s[1], s[0]) + s[2:]
      else:
        shape = s
      self.index[name] = dict(dtype='BF16', shape=list(shape), file='m')
    (self.tmp / 'index.json').write_text(json.dumps(self.index))

  def save(self, name, style, dtype, ocdbt, drop=None, tower_dtype=None):
    import ml_dtypes  # pylint: disable=import-outside-toplevel
    from orbax import checkpoint as ocp  # pylint: disable=import-outside-toplevel
    cast = lambda v, dt: v.astype(ml_dtypes.bfloat16) if dt == 'bfloat16' else v.astype(self.np.float32)  # noqa: E731
    root = {}
    enc = root.setdefault('vision_encoder', {})
    leaves = [(('Gemma4VisionProjector_0', 'projection', 'kernel'), cast(self.projector, dtype))]
    leaves += [((self.x.TOWER_ENCODER,) + k, cast(v, tower_dtype or dtype)) for k, v in self.tower.items() if k != drop]
    leaves.append(((self.x.TOWER_ENCODER, 'rngs', 'count'), self.np.zeros((), self.np.uint32)))   # NNX bookkeeping, mapped to nothing
    for path, leaf in leaves:
      d = enc
      for key in path[:-1]:
        d = d.setdefault(key, {})
      d[path[-1]] = {'value': leaf} if style == 'nnx' else leaf
    if style == 'items':
      root = {'params': {'params': root}}
    ocp.Checkpointer(ocp.PyTreeCheckpointHandler(use_ocdbt=ocdbt, use_zarr3=ocdbt)).save(self.tmp / name, root)
    return self.tmp / name

  def export(self, item, ocdbt, *extra):
    p = subprocess.run([sys.executable, str(HERE / 'host/export_projector.py'), str(item), str(self.tmp / 'proj.safetensors'),
                        '--ocdbt', str(ocdbt).lower(), '--zarr3', str(ocdbt).lower(), '--tower', str(self.tmp / 'tower.safetensors'),
                        '--index', str(self.tmp / 'index.json'), *extra], capture_output=True, text=True, check=False, timeout=600)
    return p.returncode, [l for l in p.stdout.splitlines() if l.startswith(('PROJECTOR', 'TOWER'))]

  def test_the_tower_is_read_as_stored_in_hf_orientation(self):
    np, x = self.np, self.x
    for style, dtype, ocdbt in (('nnx', 'float32', True), ('items', 'bfloat16', False)):
      rc, lines = self.export(self.save(f'{style}-{dtype}', style, dtype, ocdbt), ocdbt)
      stored = 'F32' if dtype == 'float32' else 'BF16'
      self.assertEqual(rc, 0, lines)
      self.assertEqual(lines[1], f'TOWER tensors={4 + 13 * self.LAYERS} stored_dtype={dtype} unmapped=1', lines)
      header = x.read_header(self.tmp / 'tower.safetensors')
      self.assertEqual(sorted(header), sorted(n for n in self.index if x.group(n) == 'vision'))
      for k, v in self.tower.items():
        name, kind = x.tower_map((x.TOWER_ENCODER,) + k)
        e = header[name]
        self.assertEqual((e['dtype'], e['shape']), (stored, self.index[name]['shape']), name)
        want = x.tower_to_hf(kind, v if stored == 'F32' else x.as_float32(x.to_bf16(v), 'BF16').reshape(v.shape), e['shape'])
        got = x.as_float32(np.asarray(x.raw(self.tmp / 'tower.safetensors', e)), e['dtype']).reshape(e['shape'])
        np.testing.assert_array_equal(got, want, err_msg=name)
      self.assertEqual(len(x.tower_fingerprint(self.tmp / 'tower.safetensors', self.index)), 4 + 13 * self.LAYERS)

  def test_refusals(self):
    rc, lines = self.export(self.save('mixed', 'nnx', 'float32', True, tower_dtype='bfloat16'), True, '--require', 'float32')
    self.assertEqual(rc, 1)
    self.assertRegex(lines[-1], r'^TOWER_FAIL .* is stored as bfloat16, not float32')
    gone = ('layer_1', 'mlp', 'wo', 'kernel')
    rc, lines = self.export(self.save('gone', 'nnx', 'float32', True, drop=gone), True)
    self.assertEqual(rc, 1)
    self.assertRegex(lines[-1], r'^TOWER_FAIL the checkpoint tower maps to .* missing ')
    self.index['model.vision_tower.encoder.layers.9.mlp.down_proj.linear.weight'] = dict(dtype='BF16', shape=[4, 6], file='m')
    (self.tmp / 'index.json').write_text(json.dumps(self.index))
    rc, lines = self.export(self.save('full', 'nnx', 'float32', True), True)
    self.assertEqual(rc, 1)
    self.assertRegex(lines[-1], r'^TOWER_FAIL ')


class ExportCase(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    try:
      import numpy  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    except ImportError as e:
      raise unittest.SkipTest('numpy is not installed here') from e
    cls.x = load('export_check')

  def setUp(self):
    import numpy as np  # pylint: disable=import-outside-toplevel
    self.np = np
    self.tmp = Path(tempfile.mkdtemp(prefix='s0export-'))
    self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
    rng = np.random.default_rng(0)
    bf = lambda *shape: self.x.to_bf16(rng.normal(size=shape).astype(np.float32))  # noqa: E731
    self.base = {'model.language_model.embed_tokens.weight': bf(16, 8), 'model.language_model.layers.0.mlp.weight': bf(8, 8),
                 'model.language_model.norm.weight': bf(8), 'model.vision_tower.encoder.layers.0.q.weight': bf(4, 4),
                 'model.vision_tower.std_bias': bf(4), self.x.PROJECTOR: bf(8, 4)}
    self.snap = self.tmp / 'snapshot'
    self.write(self.snap, self.base, ('model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'), index=True)
    self.index = self.x.snapshot_index(self.snap)

  def write(self, directory, tensors, shards, index=False):
    """tensors {name: uint16 array of bf16 bits} over the named shard files; returns the shard paths."""
    directory.mkdir(parents=True, exist_ok=True)
    names, weight_map = sorted(tensors), {}
    for i, shard in enumerate(shards):
      mine = names[i::len(shards)]
      self.x.write_safetensors(directory / shard, {n: ('BF16', tensors[n].shape, tensors[n].astype('<u2').tobytes()) for n in mine})
      weight_map.update({n: shard for n in mine})
    if index:
      (directory / 'model.safetensors.index.json').write_text(json.dumps(dict(metadata={}, weight_map=weight_map)))
    self.weight_map = weight_map
    return [directory / s for s in shards]

  def records(self, model, tensors, work=None, shards=('model-00001-of-00003.safetensors', 'model-00002-of-00003.safetensors',
                                                      'model-00003-of-00003.safetensors'), tower=None):
    out = []
    for shard in self.write(self.tmp / f'export-{model}-{len(list(self.tmp.iterdir()))}', tensors, shards):
      out += self.x.check_shard(model, shard, self.snap, self.index, work or self.tmp, shard.name, tower=tower)
    return out

  def bits(self, *values):
    return self.x.to_bf16(self.np.array(values, dtype=self.np.float32))

  def test_safetensors_reading_and_bf16_steps(self):
    np, x = self.np, self.x
    self.assertEqual(len(self.index), 6)
    e = self.index[x.PROJECTOR]
    self.assertEqual((e['dtype'], e['shape']), ('BF16', [8, 4]))
    self.assertEqual([x.group(n) for n in sorted(self.index)], ['proj', 'lm', 'lm', 'lm', 'vision', 'vision'])
    values = np.array([1.0, -2.5, 3.1415927, 1e-3, 0.0], dtype=np.float32)
    back = x.as_float32(x.to_bf16(values), 'BF16')
    self.assertTrue(np.all(np.abs(back - values) <= 2.0 ** -8 * np.abs(values)))
    self.assertEqual(x.to_bf16(np.array([1.0], dtype=np.float32))[0], 0x3F80)
    # ties go to even: 1 + 2^-8 is halfway between two bf16 values
    self.assertEqual(x.to_bf16(np.array([1.0 + 2.0 ** -8], dtype=np.float32))[0], 0x3F80)
    self.assertEqual(x.to_bf16(np.array([1.0 + 3 * 2.0 ** -8], dtype=np.float32))[0], 0x3F82)
    # steps between representable values, whatever the magnitude and across zero
    step = lambda a, b: int(abs(x.bf16_ordinal(self.bits(a)) - x.bf16_ordinal(self.bits(b)))[0])  # noqa: E731
    self.assertEqual((step(1.0, 1.0078125), step(1.75, 1.7734375), step(1024.0, 1032.0), step(0.0, -0.0)), (1, 3, 1, 0))
    self.assertEqual(int(abs(x.bf16_ordinal(np.array([0x0001])) - x.bf16_ordinal(np.array([0x8001])))[0]), 2)   # smallest +, smallest -
    self.assertEqual((x.nonfinite(np.array([0x7F80, 0xFF80, 0x7FC0, 0x3F80], dtype=np.uint16), 'BF16'),
                      x.nonfinite(np.array([1.0, np.inf, np.nan], dtype=np.float32), 'F32')), (3, 2))

  def test_base_round_trip_in_bf16_steps(self):
    tokens = self.x.verdict_base(self.index, self.records('base', self.base))
    self.assertEqual(tokens, ['tensors=6', 'lm=3', 'vision=2', 'proj=1', 'base_roundtrip_max_steps=0', 'base_roundtrip_max=0',
                              'base_roundtrip_differ=0'])
    name = 'model.language_model.norm.weight'
    for moved, verdict in ((1, 'pass'), (2, 'pass'), (3, 'base_roundtrip')):
      # 1.75 moved by 1, 2 and 3 adjacent bf16 values (3 steps is 1.7734375: a relative tolerance would let it through)
      near = dict(self.base)
      target = self.bits(*[1.75] * 8)
      near_snapshot = dict(self.base, **{name: target})
      self.write(self.snap, near_snapshot, ('model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'), index=True)
      index = self.x.snapshot_index(self.snap)
      near.update(near_snapshot)
      shifted = target.copy()
      shifted[0] += moved
      near[name] = shifted
      recs = []
      for shard in self.write(self.tmp / f'near-{moved}', near, ('a.safetensors',)):
        recs += self.x.check_shard('base', shard, self.snap, index, self.tmp, shard.name)
      if verdict == 'pass':
        tokens = self.x.verdict_base(index, recs)
        self.assertEqual((tokens[4], tokens[6]), (f'base_roundtrip_max_steps={moved}', 'base_roundtrip_differ=1'))
      else:
        with self.assertRaises(self.x.Problem) as e:
          self.x.verdict_base(index, recs)
        self.assertEqual(e.exception.reason, verdict)
        self.assertIn('up to 3 steps', e.exception.detail)

  def test_coverage_shape_dtype_and_non_finite_values(self):
    missing = {k: v for k, v in self.base.items() if k != 'model.vision_tower.std_bias'}
    with self.assertRaises(self.x.Problem) as e:
      self.x.verdict_base(self.index, self.records('base', missing))
    self.assertEqual(e.exception.reason, 'export_coverage')
    self.assertIn('1 snapshot tensors not exported (e.g. model.vision_tower.std_bias)', e.exception.detail)
    extra = dict(self.base, **{'model.audio_tower.x': self.base['model.vision_tower.std_bias']})
    with self.assertRaises(self.x.Problem) as e:
      self.x.verdict_trained(self.index, self.records('trained', extra), [])
    self.assertIn('1 not in the snapshot', e.exception.detail)
    shaped = dict(self.base, **{self.x.PROJECTOR: self.base[self.x.PROJECTOR].T.copy()})
    with self.assertRaises(self.x.Problem) as e:
      self.x.verdict_base(self.index, self.records('base', shaped))
    self.assertIn('another shape or dtype', e.exception.detail)
    wide = self.tmp / 'wide'
    wide.mkdir()
    tensors = {n: ('BF16', v.shape, v.astype('<u2').tobytes()) for n, v in self.base.items()}
    tensors['model.language_model.norm.weight'] = ('F32', (8,), self.np.ones(8, dtype='<f4').tobytes())
    self.x.write_safetensors(wide / 'model.safetensors', tensors)
    with self.assertRaises(self.x.Problem) as e:
      self.x.verdict_base(self.index, self.x.check_shard('base', wide / 'model.safetensors', self.snap, self.index, self.tmp))
    self.assertIn('F32 [8], the snapshot has BF16 [8]', e.exception.detail)
    # an infinity or a NaN anywhere refuses the export; in the trained model it never counts as "the language model changed"
    base = self.records('base', self.base)
    for bad_bits in (0x7F80, 0x7FC0):
      broken = dict(self.base)
      t = broken['model.language_model.layers.0.mlp.weight'].copy()
      t.flat[5] = bad_bits
      broken['model.language_model.layers.0.mlp.weight'] = t
      for verdict in (lambda r: self.x.verdict_base(self.index, r), lambda r: self.x.verdict_trained(self.index, r, base)):  # noqa: E731
        with self.assertRaises(self.x.Problem) as e:
          verdict(self.records('trained', broken))
        self.assertEqual(e.exception.reason, 'nonfinite')
        self.assertIn('model.language_model.layers.0.mlp.weight (1 elements)', e.exception.detail)

  def test_exported_index_must_point_at_the_shards(self):
    recs = self.records('base', self.base)
    good = dict(metadata={}, weight_map=dict(self.weight_map))
    self.assertEqual(self.x.check_exported_index(good, recs), 6)
    name = 'model.vision_tower.std_bias'
    cases = [({k: v for k, v in good['weight_map'].items() if k != name}, '1 tensors missing from the index'),
             (dict(good['weight_map'], **{'model.vision_tower.ghost': 'model-00001-of-00003.safetensors'}), '1 index entries without a tensor'),
             (dict(good['weight_map'], **{name: 'model-00009-of-00003.safetensors'}), '1 entries pointing at another shard')]
    for weight_map, why in cases:
      with self.assertRaises(self.x.Problem) as e:
        self.x.check_exported_index(dict(weight_map=weight_map), recs)
      self.assertEqual(e.exception.reason, 'export_index')
      self.assertIn(why, e.exception.detail)
    with self.assertRaises(self.x.Problem):
      self.x.check_exported_index({}, recs)

  def trained(self):
    t = dict(self.base)
    for name in ('model.language_model.layers.0.mlp.weight', self.x.PROJECTOR):
      moved = t[name].copy()
      moved.flat[:3] += 1          # three elements one bf16 step up
      t[name] = moved
    return t

  # ---- a trained vision encoder (sft.train_vision_encoder): `verdict vision` ----------------------------------------------
  def tower_file(self, path, values, dtype='F32'):
    """A checkpoint's tower as export_projector.py --tower writes it: {HF name: float32 values} stored as `dtype`."""
    np, x = self.np, self.x
    enc = lambda v: (np.asarray(v, dtype='<f4').tobytes() if dtype == 'F32' else x.to_bf16(v).astype('<u2').tobytes())  # noqa: E731
    x.write_safetensors(path, {n: (dtype, v.shape, enc(v)) for n, v in values.items()})
    return path

  def vision_case(self):
    """(base tower float32, trained tower float32, trained export) of the fixture: every tower element moved by a
    small float32 amount; the export is the trained tower rounded to bf16 (with the language model and projector moved)."""
    np, x = self.np, self.x
    names = sorted(n for n in self.index if x.group(n) == 'vision')
    base32 = {n: x.as_float32(self.base[n], 'BF16').reshape(self.base[n].shape) for n in names}
    trained32 = {n: (v + np.float32(3e-3) * np.sign(v + np.float32(1e-9))).astype(np.float32) for n, v in base32.items()}
    export = dict(self.trained(), **{n: x.to_bf16(v) for n, v in trained32.items()})
    return names, base32, trained32, export

  def test_tower_map_names_each_snapshot_tower_tensor_once(self):
    np, x = self.np, self.x
    self.assertEqual(len(x.TOWER_GLOBAL) + 27 * len(x.TOWER_LAYER), 355)     # the snapshot's tower: 27 blocks
    enc = ('vision_encoder', x.TOWER_ENCODER)
    self.assertEqual(x.tower_map(enc + ('layer_26', 'attention', 'out', 'kernel')),
                     ('model.vision_tower.encoder.layers.26.self_attn.o_proj.linear.weight', 'kernel'))
    self.assertEqual(x.tower_map(enc + ('layer_0', 'mlp', 'wi_0', 'kernel', 'value')),          # an NNX state leaf
                     ('model.vision_tower.encoder.layers.0.mlp.gate_proj.linear.weight', 'kernel'))
    self.assertEqual(x.tower_map(('params', 'params') + enc[:1] + enc[1:] + ('vision_entry', 'pos_emb_param')),  # the base's items
                     ('model.vision_tower.patch_embedder.position_embedding_table', 'swap01'))
    self.assertEqual(x.tower_map(enc + ('std_bias',)), ('model.vision_tower.std_bias', 'same'))
    for other in (enc + ('layer_01', 'mlp', 'wo', 'kernel'), enc + ('rngs', 'count'), enc + ('layer_0', 'attention', 'query'),
                  ('vision_encoder', 'Gemma4VisionProjector_0', 'projection', 'kernel'), ('decoder', 'layers_0', 'mlp', 'wo', 'kernel'),
                  enc + enc[1:] + ('std_bias',)):
      self.assertIsNone(x.tower_map(other), other)
    names = {x.tower_map(enc + (f'layer_{i}',) + k)[0] for i in range(27) for k in x.TOWER_LAYER}
    names |= {x.tower_map(enc + k)[0] for k in x.TOWER_GLOBAL}
    self.assertEqual(len(names), 355)
    self.assertTrue(all(x.group(n) == 'vision' for n in names))
    # MaxText -> HF orientation (the converter's saving_to_hf hooks): q [in, heads, head_dim], o [heads, head_dim, out]
    q, o = np.arange(24.0).reshape(4, 2, 3), np.arange(24.0).reshape(2, 3, 4)
    np.testing.assert_array_equal(x.tower_to_hf('kernel', q, (6, 4)), q.reshape(4, 6).T)
    np.testing.assert_array_equal(x.tower_to_hf('kernel', o, (4, 6)), o.reshape(6, 4).T)
    w = np.arange(12.0).reshape(3, 4)
    np.testing.assert_array_equal(x.tower_to_hf('transpose', w, (4, 3)), w.T)
    pos = np.arange(24.0).reshape(4, 2, 3)
    np.testing.assert_array_equal(x.tower_to_hf('swap01', pos, (2, 4, 3)), pos.transpose(1, 0, 2))
    np.testing.assert_array_equal(x.tower_to_hf('same', np.arange(4.0), (4,)), np.arange(4.0))
    for kind, a, shape in (('kernel', q, (5, 4)), ('transpose', w, (3, 4)), ('swap01', pos, (4, 2, 3)), ('same', w, (12, 1, 2)),
                           ('kernel', w.reshape(12), (3, 4, 1)), ('bogus', w, (4, 3))):
      with self.assertRaises(x.Problem) as e:
        x.tower_to_hf(kind, a, shape)
      self.assertEqual(e.exception.reason, 'vision_coverage', (kind, shape))

  def test_trained_vision_tower_changed_and_exported_exactly(self):
    np, x = self.np, self.x
    names, base32, trained32, export = self.vision_case()
    base_recs = self.records('base', self.base)
    t_tower = self.tower_file(self.tmp / 'tower-trained.safetensors', trained32)
    b_fp = x.tower_fingerprint(self.tower_file(self.tmp / 'tower-base.safetensors', base32, 'BF16'), self.index)
    t_fp = x.tower_fingerprint(t_tower, self.index)
    self.assertEqual((sorted(t_fp), {v['dtype'] for v in b_fp.values()}), (names, {'BF16'}))
    self.assertEqual(x.tower_fingerprint(self.tower_file(self.tmp / 'b32.safetensors', base32), self.index), dict(
        {n: dict(v, dtype='F32') for n, v in b_fp.items()}))                   # float32 hashes: the stored dtype does not matter
    recs = self.records('trained', export, tower=t_tower)
    self.assertTrue(all(r['tower_exact'] == r['tower_size'] > 0 for r in recs if r['group'] == 'vision'))
    self.assertFalse([r for r in recs if r['group'] != 'vision' and 'tower_exact' in r])
    self.assertEqual(x.verdict_vision(self.index, recs, base_recs, t_fp, b_fp),
                     ['vision_fp32_changed=2/2', 'vision_export_exact=2/2', 'vision_bf16_changed=2/2', 'lm_changed=1/3',
                      'vision_stored=f32/bf16'])

    def fails(reason, recs=recs, t_fp=t_fp, b_fp=b_fp):
      with self.assertRaises(x.Problem) as e:
        x.verdict_vision(self.index, recs, base_recs, t_fp, b_fp)
      self.assertEqual(e.exception.reason, reason)
      return e.exception.detail
    # a frozen encoder (the checkpoint's tower equals the base's in float32), and one trained only in part
    frozen = x.tower_fingerprint(self.tower_file(self.tmp / 'frozen.safetensors', base32), self.index)
    self.assertIn('2 of 2 vision-tower tensors', fails('vision_unchanged', t_fp=frozen))
    part = x.tower_fingerprint(self.tower_file(self.tmp / 'part.safetensors', dict(trained32, **{names[0]: base32[names[0]]})), self.index)
    self.assertIn(f'1 of 2 vision-tower tensors of the trained checkpoint equal the base', fails('vision_unchanged', t_fp=part))
    # float32 movement below a bf16 step still counts as training (the export then equals the base's in bf16)
    tiny = {n: np.nextafter(v, np.float32(np.inf)).astype(np.float32) for n, v in base32.items()}
    tiny_tower = self.tower_file(self.tmp / 'tiny.safetensors', tiny)
    tiny_recs = self.records('trained', dict(self.trained(), **{n: x.to_bf16(v) for n, v in tiny.items()}), tower=tiny_tower)
    self.assertEqual(x.verdict_vision(self.index, tiny_recs, base_recs, x.tower_fingerprint(tiny_tower, self.index), b_fp)[:3],
                     ['vision_fp32_changed=2/2', 'vision_export_exact=2/2', 'vision_bf16_changed=0/2'])
    # an export that is not that tower: one element off, the base's tower exported, or never compared
    off = dict(export)
    off[names[1]] = off[names[1]].copy()
    off[names[1]].flat[0] ^= 1
    self.assertIn(f'1 of 2 exported vision-tower tensors', fails('vision_export_mismatch', recs=self.records('trained', off, tower=t_tower)))
    stale = dict(export, **{n: self.base[n] for n in names})
    self.assertIn('2 of 2', fails('vision_export_mismatch', recs=self.records('trained', stale, tower=t_tower)))
    self.assertIn('None of None', fails('vision_export_mismatch', recs=self.records('trained', export)))
    other_shape = self.tower_file(self.tmp / 'shape.safetensors', dict(trained32, **{names[0]: trained32[names[0]].reshape(-1, 1)}))
    self.assertIn('checkpoint F32', fails('vision_export_mismatch', recs=self.records('trained', export, tower=other_shape)))
    missing = self.tower_file(self.tmp / 'missing.safetensors', {names[0]: trained32[names[0]]})
    self.assertIn('not in the checkpoint tower', fails('vision_export_mismatch', recs=self.records('trained', export, tower=missing)))
    # shards compared with one tower and the fingerprint of another (Codex c20261213-002741): refused
    other32 = {n: (v + np.float32(5e-3)).astype(np.float32) for n, v in trained32.items()}
    other_fp = x.tower_fingerprint(self.tower_file(self.tmp / 'other.safetensors', other32), self.index)
    self.assertIn('compared with a tower other than', fails('vision_export_mismatch', t_fp=other_fp))
    self.assertTrue(all(r['tower_sha256'] == t_fp[r['name']]['sha256_exact'] for r in recs if r['group'] == 'vision'))
    # a record or a fingerprint without the bit-exact hash (Codex c20261213-011908) is never taken as bound
    bare_fp = {n: {k: v for k, v in f.items() if k != 'sha256_exact'} for n, f in t_fp.items()}
    bare_recs = [{k: v for k, v in r.items() if k != 'tower_sha256'} for r in recs]
    self.assertIn('compared with a tower other than', fails('vision_export_mismatch', recs=bare_recs, t_fp=bare_fp))
    self.assertIn('compared with a tower other than', fails('vision_export_mismatch', t_fp=bare_fp))
    # a sign of zero is no movement: -0.0 and +0.0 hash alike
    zeros = {n: np.zeros_like(v) for n, v in base32.items()}
    zf = x.tower_fingerprint(self.tower_file(self.tmp / 'z.safetensors', zeros), self.index)
    nzf = x.tower_fingerprint(self.tower_file(self.tmp / 'nz.safetensors', {n: -v for n, v in zeros.items()}), self.index)
    self.assertEqual({n: v['sha256'] for n, v in zf.items()}, {n: v['sha256'] for n, v in nzf.items()})
    # ... but the shard comparison is bound bit for bit (Codex c20261213-004540): shards checked against a tower with -0.0
    # where the fingerprinted one has +0.0 are refused
    signed = dict(trained32, **{names[0]: trained32[names[0]].copy()})
    signed[names[0]].flat[0] = np.float32(0.0)
    neg = dict(signed, **{names[0]: signed[names[0]].copy()})
    neg[names[0]].flat[0] = np.float32(-0.0)
    neg_tower = self.tower_file(self.tmp / 'neg.safetensors', neg)
    neg_recs = self.records('trained', dict(export, **{n: x.to_bf16(v) for n, v in neg.items()}), tower=neg_tower)
    pos_fp = x.tower_fingerprint(self.tower_file(self.tmp / 'pos.safetensors', signed), self.index)
    self.assertIn('compared with a tower other than', fails('vision_export_mismatch', recs=neg_recs, t_fp=pos_fp))
    self.assertEqual(x.verdict_vision(self.index, neg_recs, base_recs, x.tower_fingerprint(neg_tower, self.index), b_fp)[1],
                     'vision_export_exact=2/2')
    # the trained checkpoint must store the tower in float32 (fp32 master weights)
    bf = x.tower_fingerprint(self.tower_file(self.tmp / 'bf.safetensors', trained32, 'BF16'), self.index)
    self.assertIn('not float32 only', fails('vision_fp32', t_fp=bf))
    # fingerprints of another tower, a NaN, the language model unchanged
    self.assertIn('trained checkpoint', fails('vision_coverage', t_fp={names[0]: t_fp[names[0]]}))
    with self.assertRaises(x.Problem) as e:
      x.tower_fingerprint(missing, self.index)
    self.assertEqual(e.exception.reason, 'vision_coverage')
    nan = dict(trained32, **{names[0]: np.full_like(trained32[names[0]], np.nan)})
    self.assertIn('trained checkpoint hold NaN', fails('nonfinite', t_fp=x.tower_fingerprint(self.tower_file(self.tmp / 'nan.safetensors', nan),
                                                                                              self.index)))
    lm_same = dict(self.base, **{n: x.to_bf16(v) for n, v in trained32.items()})
    self.assertIn('language-model tensors', fails('lm_unchanged', recs=self.records('trained', lm_same, tower=t_tower)))

  def test_vision_commands(self):
    names, base32, trained32, export = self.vision_case()
    py = [sys.executable, '-I', str(HERE / 'host/export_check.py')]
    sub = lambda *a: subprocess.run(py + [str(v) for v in a], capture_output=True, text=True, check=False)  # noqa: E731
    (self.tmp / 'index.json').write_text(json.dumps(self.index))
    shards = self.write(self.tmp / 'cli-trained', export, ('model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'))
    bshards = self.write(self.tmp / 'cli-base', self.base, ('model-00001-of-00001.safetensors',))
    tower = self.tower_file(self.tmp / 'tower-trained-ckpt.safetensors', trained32)
    self.tower_file(self.tmp / 'tower-base-ckpt.safetensors', base32, 'BF16')
    for m, fp in (('trained', 'tower-trained.json'), ('base', 'tower-base.json')):
      out = sub('tower-fingerprint', self.tmp / f'tower-{m}-ckpt.safetensors', self.tmp / 'index.json', self.tmp / fp)
      self.assertEqual(out.stdout.strip(), f"tower_tensors=2 tower_stored={'f32' if m == 'trained' else 'bf16'}", out.stderr)
    for s in bshards:
      self.assertEqual(sub('shard', 'base', s, s.name, self.snap, self.tmp / 'index.json', self.tmp / 'base.jsonl', self.tmp).returncode, 0)
    for s in shards:
      self.assertEqual(sub('shard', 'trained', s, s.name, self.snap, self.tmp / 'index.json', self.tmp / 'trained.jsonl', self.tmp,
                           tower).returncode, 0)
    self.assertEqual(sub('shard', 'trained', shards[0], 'x', self.snap, self.tmp / 'index.json', self.tmp / 'x.jsonl', self.tmp, tower,
                         'extra').returncode, 2)                                # a stray argument is refused, not ignored
    ok = sub('verdict', 'vision', self.tmp / 'index.json', self.tmp / 'trained.jsonl', self.tmp / 'base.jsonl',
             self.tmp / 'tower-trained.json', self.tmp / 'tower-base.json')
    self.assertEqual((ok.returncode, ok.stdout.split()[:2]), (0, ['vision_fp32_changed=2/2', 'vision_export_exact=2/2']), ok.stderr)
    self.tower_file(self.tmp / 'tower-frozen-ckpt.safetensors', base32)     # float32, the base's values: a frozen encoder
    sub('tower-fingerprint', self.tmp / 'tower-frozen-ckpt.safetensors', self.tmp / 'index.json', self.tmp / 'tower-frozen.json')
    bad = sub('verdict', 'vision', self.tmp / 'index.json', self.tmp / 'trained.jsonl', self.tmp / 'base.jsonl',
              self.tmp / 'tower-frozen.json', self.tmp / 'tower-base.json')
    self.assertEqual((bad.returncode, bad.stdout.split()[:2]), (1, ['EXPORT_FAIL', 'vision_unchanged']))
    # the frozen verdict refuses this export: its tower moved
    bad = sub('verdict', 'trained', self.tmp / 'index.json', self.tmp / 'trained.jsonl', self.tmp / 'base.jsonl')
    self.assertEqual((bad.returncode, bad.stdout.split()[:2]), (1, ['EXPORT_FAIL', 'vision_changed']))

  def test_trained_vision_unchanged_language_model_changed(self):
    base = self.records('base', self.base)
    self.assertEqual(self.x.verdict_trained(self.index, self.records('trained', self.trained()), base), ['vision_same=2/2', 'lm_changed=1/3'])
    with self.assertRaises(self.x.Problem) as e:
      self.x.verdict_trained(self.index, self.records('trained', self.base), base)
    self.assertEqual(e.exception.reason, 'lm_unchanged')
    vision = self.trained()
    vision['model.vision_tower.std_bias'] = vision['model.vision_tower.std_bias'] + 1
    with self.assertRaises(self.x.Problem) as e:
      self.x.verdict_trained(self.index, self.records('trained', vision), base)
    self.assertEqual(e.exception.reason, 'vision_changed')
    self.assertIn('1 of 2 vision-tower tensors', e.exception.detail)
    # a language-model element many bf16 steps from the snapshot is training, not a fault (`bad` fails only the base)
    far = self.trained()
    moved = far['model.language_model.norm.weight'].copy()
    moved.flat[0] += 50
    far['model.language_model.norm.weight'] = moved
    recs = self.records('trained', far)
    self.assertTrue(any(r['bad'] for r in recs))
    self.assertEqual(self.x.verdict_trained(self.index, recs, base), ['vision_same=2/2', 'lm_changed=2/3'])

  def test_byte_spans_must_match_the_shape(self):
    np, x = self.np, self.x
    name = 'model.language_model.layers.0.mlp.weight'
    short = self.tmp / 'short'
    short.mkdir()
    tensors = {n: ('BF16', v.shape, v.astype('<u2').tobytes()) for n, v in self.trained().items()}
    tensors[name] = ('BF16', (8, 8), b'')          # the right shape and dtype over an empty byte span
    x.write_safetensors(short / 'model.safetensors', tensors)
    recs = x.check_shard('trained', short / 'model.safetensors', self.snap, self.index, self.tmp)
    self.assertEqual(next(r for r in recs if r['name'] == name)['problem'], 'byte span 0, the shape [8, 8] BF16 needs 128')
    base = self.records('base', self.base)
    for verdict in (lambda r: x.verdict_base(self.index, r), lambda r: x.verdict_trained(self.index, r, base)):  # noqa: E731
      with self.assertRaises(x.Problem) as e:
        verdict(recs)
      self.assertEqual(e.exception.reason, 'export_coverage')
      self.assertIn('1 with a malformed byte span', e.exception.detail)
    tensors[name] = ('BF16', (8, 8), b'\0' * 130)  # too long counts too
    x.write_safetensors(short / 'model.safetensors', tensors)
    self.assertIn('byte span 130', next(r for r in x.check_shard('trained', short / 'model.safetensors', self.snap, self.index, self.tmp)
                                        if r['name'] == name)['problem'])
    # the snapshot's own spans are checked before anything is compared with it
    snap = self.tmp / 'bad-snapshot'
    snap.mkdir()
    x.write_safetensors(snap / 'model.safetensors', tensors)
    (snap / 'model.safetensors.index.json').write_text(json.dumps(dict(weight_map={n: 'model.safetensors' for n in tensors})))
    with self.assertRaises(x.Problem) as e:
      x.snapshot_index(snap)
    self.assertEqual(e.exception.reason, 'snapshot')
    self.assertIn('byte span 130', e.exception.detail)
    # two stored arrays that cannot be compared element by element are refused by both verdicts
    self.assertTrue(x.compare(np.zeros(3, dtype='<u2'), np.zeros(4, dtype='<u2'), 'BF16')['size_mismatch'])
    odd = [dict(r, size_mismatch=True) if r['name'] == name else r for r in self.records('trained', self.trained())]
    with self.assertRaises(x.Problem) as e:
      x.verdict_trained(self.index, odd, base)
    self.assertIn('not comparable', e.exception.detail)

  def test_projector_gates(self):
    np, x = self.np, self.x
    work = self.tmp / 'work'
    work.mkdir()
    base16 = self.base[x.PROJECTOR]
    shape = base16.shape
    b32 = x.as_float32(base16.ravel(), 'BF16').copy()
    k32 = b32 * np.float32(1.0 + 2.0 ** -12)     # every weight moved by less than a bf16 step: invisible in bf16
    k32[:5] *= np.float32(1.02)                  # five moved by more

    def checkpoints(trained_values=k32, trained_dtype='F32', base_dtype='BF16'):
      t, b = work / 'trained-ckpt.safetensors', work / 'base-ckpt.safetensors'
      pack = lambda values, dtype: values.astype('<f4').tobytes() if dtype == 'F32' else x.to_bf16(values).astype('<u2').tobytes()  # noqa: E731
      x.write_safetensors(t, {x.PROJECTOR: (trained_dtype, shape, pack(trained_values, trained_dtype))})
      x.write_safetensors(b, {x.PROJECTOR: (base_dtype, shape, pack(b32, base_dtype))})
      return t, b

    def exports(trained_bits):
      self.records('base', self.base, work)
      self.records('trained', dict(self.base, **{x.PROJECTOR: trained_bits.reshape(shape)}), work)
    exports(x.to_bf16(k32))
    changed16 = int(np.count_nonzero(x.to_bf16(k32) != base16.ravel()))
    self.assertEqual(x.verdict_projector(*checkpoints(), work),
                     [f'proj_fp32_changed={k32.size}/{k32.size}', f'proj_changed_elems={changed16}', f'proj_export_exact={k32.size}/{k32.size}',
                      'proj_stored=f32/bf16'])
    self.assertLess(changed16, k32.size)         # float32 against float32 shows training that bf16 hides
    # the review's case: the checkpoint holds 1.00391 (rounds to 1.0078125 in bf16) and the export still has the base's
    # 1.0. A relative tolerance passed this; every element must now be the rounded checkpoint value.
    one = np.full(k32.size, 1.0, dtype=np.float32)
    self.base[x.PROJECTOR] = x.to_bf16(one).reshape(shape)
    self.write(self.snap, self.base, ('model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'), index=True)
    self.index = x.snapshot_index(self.snap)
    b32 = one.copy()
    moved = one.copy()
    moved[0] = 1.00391
    self.assertEqual(int(x.to_bf16(moved)[0]), int(x.to_bf16(np.array([1.0078125], dtype=np.float32))[0]))
    exports(x.to_bf16(one))                      # the export kept the base projector
    with self.assertRaises(x.Problem) as e:
      x.verdict_projector(*checkpoints(trained_values=moved), work)
    self.assertEqual(e.exception.reason, 'projector_mismatch')
    self.assertIn('1 of 32', e.exception.detail)
    exports(x.to_bf16(moved))
    self.assertEqual(x.verdict_projector(*checkpoints(trained_values=moved), work)[:3],
                     ['proj_fp32_changed=1/32', 'proj_changed_elems=1', 'proj_export_exact=32/32'])
    # a projector that did not train (float32 equals the base checkpoint's)
    exports(x.to_bf16(one))
    with self.assertRaises(x.Problem) as e:
      x.verdict_projector(*checkpoints(trained_values=one), work)
    self.assertEqual(e.exception.reason, 'projector_unchanged')
    # a trained checkpoint that STORES the projector in bf16 cannot pass as float32
    with self.assertRaises(x.Problem) as e:
      x.verdict_projector(*checkpoints(trained_values=moved, trained_dtype='BF16'), work)
    self.assertEqual(e.exception.reason, 'projector_fp32')
    self.assertIn('stores the projector as BF16', e.exception.detail)
    # the base export must be the base checkpoint's projector
    exports(x.to_bf16(moved))
    (work / 'projector-base.bin').write_bytes(x.to_bf16(moved).astype('<u2').tobytes())
    with self.assertRaises(x.Problem) as e:
      x.verdict_projector(*checkpoints(trained_values=moved), work)
    self.assertEqual(e.exception.reason, 'projector_base_mismatch')
    source = (HERE / 'host/export_projector.py').read_text()     # the reader takes the dtype from the stored leaf and never casts
    self.assertIn('stored = jnp.dtype(leaf.dtype)', source)
    self.assertIn('dtype=stored)', source)
    self.assertNotIn('dtype=np.float32)', source)

  def test_commands_and_config_diff(self):
    shard = self.write(self.tmp / 'cli', self.base, ('model-00001-of-00001.safetensors',))[0]
    (self.tmp / 'exported-index.json').write_text(json.dumps(dict(weight_map=self.weight_map)))
    py = [sys.executable, '-I', str(HERE / 'host/export_check.py')]
    sub = lambda *a: subprocess.run(py + [str(x) for x in a], capture_output=True, text=True, check=False)  # noqa: E731
    self.assertEqual(sub('index', self.snap, self.tmp / 'index.json').stdout.strip(), 'tensors=6')
    self.assertEqual(sub('shard', 'base', shard, shard.name, self.snap, self.tmp / 'index.json', self.tmp / 'base.jsonl', self.tmp).returncode, 0)
    self.assertEqual(sub('exported-index', 'base', self.tmp / 'exported-index.json', self.tmp / 'base.jsonl').stdout.strip(), 'base_index_entries=6')
    ok = sub('verdict', 'base', self.tmp / 'index.json', self.tmp / 'base.jsonl')
    self.assertEqual((ok.returncode, ok.stdout.split()[0]), (0, 'tensors=6'))
    bad = sub('verdict', 'trained', self.tmp / 'index.json', self.tmp / 'base.jsonl', self.tmp / 'base.jsonl')
    self.assertEqual((bad.returncode, bad.stdout.split()[:2]), (1, ['EXPORT_FAIL', 'lm_unchanged']))
    (self.tmp / 'short-index.json').write_text(json.dumps(dict(weight_map={})))
    bad = sub('exported-index', 'base', self.tmp / 'short-index.json', self.tmp / 'base.jsonl')
    self.assertEqual((bad.returncode, bad.stdout.split()[:2]), (1, ['EXPORT_FAIL', 'export_index']))
    diff = self.x.config_diff(dict(a=1, text_config=dict(h=8, extra=1), dtype='bfloat16'), dict(a=1, text_config=dict(h=16), dtype='bfloat16', b=2))
    self.assertEqual([d['key'] for d in diff], ['b', 'text_config.extra', 'text_config.h'])


class ServeCase(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.s = load('serve_score')

  def test_question_choice(self):
    kinds = ['human_test' if i % 2 else 'augmented_test' for i in range(2500)]
    picked = self.s.select(kinds)
    self.assertEqual(len(picked), 64)
    self.assertEqual(picked, sorted(set(picked)))
    self.assertEqual(sum(kinds[i] == 'human_test' for i in picked), 32)
    self.assertEqual(picked, self.s.select(list(kinds)))                       # the same rows every time
    key = lambda i: hashlib.sha256(str(i).encode()).hexdigest()  # noqa: E731
    humans = sorted((i for i in range(2500) if kinds[i] == 'human_test'), key=key)
    self.assertEqual(sorted(i for i in picked if kinds[i] == 'human_test'), sorted(humans[:32]))
    self.assertEqual(len(self.s.select(kinds, 4)), 8)
    with self.assertRaises(ValueError):
      self.s.select(['human_test'] * 40 + ['augmented_test'] * 3)
    # only the two exact types are ever asked: a null or a typo never fills an augmented slot
    odd = ['human_test'] * 40 + [None, 'augmented', 'Augmented_test', ''] * 20
    with self.assertRaises(ValueError):
      self.s.select(odd)
    mixed = kinds[:200] + [None, 'typo'] * 50
    self.assertTrue(all(mixed[i] in ('human_test', 'augmented_test') for i in self.s.select(mixed)))

  def test_expansion(self):
    ids = [2, 10, 258880, 11, 12]
    out = self.s.expand(ids)
    self.assertEqual(len(out), len(ids) + 281)
    self.assertEqual(out[:3] + out[-3:], [2, 10, 255999, 258882, 11, 12])
    self.assertEqual(out[3:283], [258880] * 280)
    self.assertEqual(self.s.expand([2, 5]), [2, 5])

  def test_image_evidence_needs_another_output_for_another_image(self):
    # a decode: per position the chosen token, the next-best one, and a token only this run's top-k holds (the edge)
    decode = lambda tokens, shift=0.0, edge=90: dict(  # noqa: E731
        token_ids=list(tokens), top=[[(t, -0.1 - shift), (t + 1, -2.5 + shift), (edge, -9.0)] for t in tokens])
    gap = self.s.distribution_gap
    real = decode([5, 6, 7])
    self.assertEqual(gap(real, decode([5, 6, 7])), dict(gap=0.0, positions=3, same_tokens=True))
    self.assertAlmostEqual(gap(real, decode([5, 6, 7], 0.3))['gap'], 0.3)
    self.assertEqual(gap(real, decode([5, 6, 7], edge=91))['gap'], 0.0)             # another token at the top-k's edge alone: nothing
    other = gap(real, decode([5, 9, 7], 0.5))                                       # compared up to the first other token, it included
    self.assertEqual((other['positions'], other['same_tokens']), (2, False))
    self.assertAlmostEqual(other['gap'], 0.5)
    self.assertEqual(gap(real, decode([5, 6]))['same_tokens'], False)               # another length
    unrelated = dict(token_ids=[40, 41, 42], top=[[(t, -0.1), (t + 100, -3.0)] for t in (40, 41, 42)])   # each holds its own token
    self.assertEqual(gap(real, unrelated)['gap'], float('inf'))                     # no token in common at the first position
    evidence = self.s.image_evidence
    ok = evidence(real, decode([5, 6, 7]), decode([5, 9, 7], 0.5))
    self.assertEqual((ok['consumed'], ok['why'], ok['control'], ok['control_same_tokens'], ok['other_same_tokens']), (True, 'ok', 0.0, True, False))
    self.assertTrue(evidence(real, decode([5, 6, 7], 0.001), decode([5, 6, 7], 0.4))['consumed'])
    disjoint = evidence(real, decode([5, 6, 7]), unrelated)                         # top-k lists with nothing in common
    self.assertFalse(disjoint['consumed'])                                          # prove nothing (a routing or log-prob fault?)
    self.assertIn('no token in common', disjoint['why'])
    # the slots of a question's three requests rotate: over three questions every role sits in every slot once
    orders = [self.s.evidence_slots(i) for i in range(3)]
    self.assertTrue(all(sorted(o) == ['control', 'other', 'real'] for o in orders))
    self.assertEqual([sorted({o[slot] for o in orders}) for slot in range(3)], [['control', 'other', 'real']] * 3)
    serve = load('serve_run')                                                      # a probe position without the chosen token
    pos = lambda *pairs: {t: types.SimpleNamespace(logprob=v) for t, v in pairs}  # noqa: E731
    good_out = types.SimpleNamespace(token_ids=[5, 6], logprobs=[pos((5, -0.1), (9, -2.0)), pos((6, -0.2))])
    self.assertEqual(serve.decoded(good_out)['token_ids'], [5, 6])
    self.assertIsNone(serve.decoded(types.SimpleNamespace(token_ids=[5, 6], logprobs=[pos((5, -0.1)), pos((7, -0.2), (8, -1.0))])))
    self.assertIsNone(serve.decoded(types.SimpleNamespace(token_ids=[5, 6], logprobs=None)))
    nan, inf = float('nan'), float('-inf')
    for bad in ([pos((5, nan)), pos((6, -0.2))], [pos((5, -0.1), (9, nan)), pos((6, -0.2))], [pos((5, inf), (9, -1.0)), pos((6, -0.2))]):
      self.assertIsNone(serve.decoded(types.SimpleNamespace(token_ids=[5, 6], logprobs=bad)))   # no evidence from it
    with self.assertRaises(ValueError):                                             # nor in the comparison itself
      gap(real, dict(token_ids=[5, 6, 7], top=[[(5, nan), (6, -2.5)]] * 3))
    # only finite log-probabilities are compared: a -inf (or NaN) candidate both lists hold is dropped before subtracting,
    # so it can neither zero nor blow up the gap
    ninf = float('-inf')
    with_inf = lambda tokens, shift=0.0: dict(token_ids=list(tokens), top=[[(t, -0.1 - shift), (t + 1, -2.5), (99, ninf), (98, nan)]  # noqa: E731
                                                                           for t in tokens])
    self.assertAlmostEqual(gap(with_inf([5, 6, 7]), with_inf([5, 6, 7], 0.2))['gap'], 0.2)
    self.assertEqual(gap(with_inf([5, 6, 7]), with_inf([5, 6, 7]))['gap'], 0.0)
    noisy = evidence(with_inf([5, 6, 7]), with_inf([5, 6, 7], 0.2), with_inf([5, 6, 7], 0.5))   # the repeat's 0.2 still counts
    self.assertFalse(noisy['consumed'])
    self.assertAlmostEqual(noisy['control'], 0.2)
    chosen_inf = dict(token_ids=[5, 6, 7], top=[[(5, ninf), (6, -2.5)]] * 3)
    bad_evidence = evidence(real, chosen_inf, decode([5, 9, 7], 0.5))             # a chosen token without a finite log-prob
    self.assertFalse(bad_evidence['consumed'])
    self.assertIn('no comparison possible', bad_evidence['why'])
    json.dumps(bad_evidence, allow_nan=False)
    run_source = (HERE / 'host/serve_run.py').read_text()                            # the probe's own prompt ids are checked
    self.assertIn("the probe came back with other prompt ids", run_source)
    self.assertIn('list(probe_out.prompt_token_ids or []) != want[0]', run_source)
    dropped = evidence(real, decode([5, 6, 7]), decode([5, 6, 7]))                  # the image changed nothing
    self.assertFalse(dropped['consumed'])
    self.assertIn('did not demonstrably use the image', dropped['why'])
    noise = evidence(real, decode([5, 6, 7], 0.2), decode([5, 6, 7], 0.5))          # the other image moved it no more than a repeat does
    self.assertFalse(noise['consumed'])
    self.assertIn('a repeat of the same image by 0.2', noise['why'])
    self.assertTrue(evidence(real, decode([5, 6, 7], 0.2), decode([5, 6, 7], 0.9))['consumed'])    # 4 x the repeat's
    lost = evidence(real, unrelated, decode([5, 9, 7], 0.5))                        # the repeat itself gave something unrelated
    self.assertFalse(lost['consumed'])
    self.assertIn('no conclusion', lost['why'])
    for missing in (dict(token_ids=[5, 6], top=[]), dict(token_ids=[], top=[]), dict(token_ids=[5], top=[[]])):
      with self.assertRaises(ValueError):                                           # no log-probabilities: no evidence
        gap(real, missing)
    self.assertEqual((self.s.finite(0.25), self.s.finite(float('inf'))), (0.25, 'inf'))
    json.dumps(dict(evidence(real, decode([5, 6, 7]), unrelated), other=self.s.finite(float('inf'))), allow_nan=False)
    # the comparison image must be another image: several ChartQA questions share one chart
    self.assertEqual([self.s.other_index(['a', 'b', 'a', 'a'], i) for i in range(4)], [1, 3, 1, 1])
    self.assertEqual(self.s.other_index(list('abcdefgh'), 1), 5)
    self.assertIsNone(self.s.other_index(['a', 'a', 'a'], 0))
    source = (HERE / 'host/serve_run.py').read_text()
    self.assertIn('serve_score.other_index(pixels, i)', source)
    self.assertIn("if loaded is None:", source)                                                # an uninspectable engine fails
    self.assertNotIn("loaded is not None and", source)
    self.assertEqual(source.count('return 5'), 2)                                              # no log-probabilities: evidence, probe
    self.assertIn('image-evidence requests came back with other prompt ids', source)            # every evidence request's ids
    self.assertIn('list(o.prompt_token_ids or []) != want[j // 3]', source)
    self.assertIn('serve_score.evidence_slots(i)', source)

  def test_format_credit_needs_the_end_token_as_the_last_token(self):
    ended = self.s.ended_with_eos
    self.assertEqual((ended([5, 6, 1], 1), ended([5, 1, 6], 1), ended([], 1), ended([5, 6, 106], 1)), (True, False, False, False))
    source = (HERE / 'host/serve_run.py').read_text()
    self.assertIn('ended = serve_score.ended_with_eos(toks, fmt.EOS_ID)', source)
    code = source[source.index('ended = serve_score.ended_with_eos'):source.index("lines.append(")]
    self.assertNotIn('finish_reason', code)            # a stop for another reason is never credited by its reason
    self.assertIn('text = tok.decode(toks, skip_special_tokens=False)', code)   # and no <eos> is ever added to the text
    self.assertNotIn('eos_appended', source)

  def test_vendored_files_are_the_recorded_ones(self):
    source = json.loads((HERE / 'vero/SOURCE.json').read_text())
    for name, want in source['files'].items():
      self.assertEqual(hashlib.sha256((HERE / 'vero' / name).read_bytes()).hexdigest(), want, name)

  def test_scoring_sample_completions(self):
    try:
      import jinja2  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    except ImportError:
      self.skipTest('jinja2 (data/prompts/shared_format.py) is not installed here')
    try:
      import math_verify  # noqa: F401  pylint: disable=import-outside-toplevel,unused-import
    except ImportError:   # Vero's rule only asks math_verify for a number: a plain parser stands in on the controller
      stub = types.ModuleType('math_verify')

      def parse(value):
        try:
          return [float(str(value).strip().strip('$').replace(',', '')), str(value)]
        except ValueError:
          return []
      stub.parse = parse
      sys.modules['math_verify'] = stub
      self.addCleanup(sys.modules.pop, 'math_verify', None)
    sys.path.insert(0, str(REPO / 'data/prompts'))
    self.addCleanup(sys.path.remove, str(REPO / 'data/prompts'))
    import shared_format as fmt  # pylint: disable=import-outside-toplevel,import-error
    chartqa, extract = self.s.vero(HERE / 'vero')
    row = lambda text, answer, kind='human_test', reason='stop', n=100, **more: dict(  # noqa: E731
        type=kind, question='q', answer=answer, text=text, finish_reason=reason, completion_tokens=n, **more)
    good = 'The tallest bar reads 14.</think>\n<answer>\n\\boxed{14}\n</answer><eos>'
    cases = [
        (row(good, '14', ended_with_eos=True), dict(pred='14', correct=True, format_valid=True, truncated=False)),
        (row(good.replace('{14}', '{103}'), '100', 'augmented_test', ended_with_eos=True),
         dict(pred='103', correct=True, format_valid=True, truncated=False)),   # within 5 %
        (row(good.replace('{14}', '{120}'), '100', 'augmented_test', ended_with_eos=True),
         dict(pred='120', correct=False, format_valid=True, truncated=False)),
        (row(good.replace('{14}', '{italy}'), 'Italy', ended_with_eos=True), dict(pred='italy', correct=True, format_valid=True, truncated=False)),
        (row('It is 14.</think>\n\\boxed{14}<eos>', '14'), dict(pred='14', correct=True, format_valid=False, truncated=False)),   # right, wrong format
        (row('Counting the bars one by one, the first is', '14', reason='length', n=16384),
         dict(pred='Counting the bars one by one, the first is', correct=False, format_valid=False, truncated=True)),
        (row('x</think>\n<answer>\n14\n</answer><eos>', '14'), dict(pred='14', correct=True, format_valid=False, truncated=False)),   # no box
        # a well-formed answer whose generation did not end on the end token gets no format credit
        (row(good, '14', ended_with_eos=False), dict(pred='14', correct=True, format_valid=False, truncated=False)),
        # ... and so does a row scored on its own without the engine's record of its last token, whatever its text ends in
        (row(good, '14'), dict(pred='14', correct=True, format_valid=False, truncated=False)),
    ]
    rows = []
    for r, want in cases:
      r['score'] = self.s.score_row(r, fmt, chartqa, extract)
      self.assertEqual(r['score'], want, r['text'])
      rows.append(r)
    rows.append(dict(row(good, '14', kind='typo'), score=dict(correct=True, truncated=False, format_valid=True)))   # counted in neither split
    summary = self.s.aggregate(rows, 50.0)
    self.assertEqual((summary['correct'], summary['total'], summary['human_correct'], summary['human'], summary['augmented_correct'],
                      summary['augmented'], summary['truncated'], summary['format_valid']), (8, 10, 6, 7, 1, 2, 1, 5))
    self.assertEqual(summary['tokens'], ['acc=8/10', 'human=6/7', 'aug=1/2', 'trunc=1', 'valid=5', 'tokens_mean=1728', 'tok_s=346'])
    # the prompt the engine gets: the shared format with one image part, one <bos>
    text = fmt.render([{'type': 'image'}, {'type': 'text', 'text': 'How many bars?'}])
    self.assertTrue(text.startswith('<bos>') and text.endswith('Assistant: <think>\n'))
    self.assertEqual((text.count('<|image|>'), text.count('<bos>')), (1, 1))
    self.assertIn('User: <|image|>How many bars?', text)


class FilesCase(unittest.TestCase):
  def test_staged_set_and_keys_carry_the_step_folders(self):
    sys.path.insert(0, str(HERE))
    import driver as d  # pylint: disable=import-outside-toplevel
    rows = HERE / 'snapshot-24548b62.json'   # any file: only hashed
    names = [n for n, _ in d.stage_files(rows)]
    for must in ('worker/run_sft.py', 'worker/batch_checks.py', 'worker/tracked.py', 'vero/lmms_eval/tasks/chartqa/utils.py',
                 'vero/lmms_eval/tasks/_task_utils/answer_extraction.py', 'vero/SOURCE.json', 'host/sft.sh', 'host/sft_run.py',
                 'host/sft_preflight.py', 'host/sft_recipe.json', 'host/export.sh', 'host/export_check.py', 'host/export_projector.py',
                 'host/serve.sh', 'host/serve_run.py', 'host/serve_score.py', 'prompts/shared_format.py', 'prompts/chat_template.jinja'):
      self.assertIn(must, names)
    self.assertEqual(len(names), len(set(names)))
    self.assertFalse([n for n in names if '__pycache__' in n or n.endswith('.pyc')])
    self.assertTrue(d._is_step_file('worker/run_sft.py', 'sft') and not d._is_step_file('worker/run_sft.py', 'serve'))   # pylint: disable=protected-access
    self.assertTrue(d._is_step_file('vero/lmms_eval/tasks/chartqa/utils.py', 'serve'))   # pylint: disable=protected-access
    self.assertFalse(any(d._is_step_file('vero/SOURCE.json', s) for s in d.STEPS if s != 'serve'))   # pylint: disable=protected-access
    shas = {n: 'x' for n in names}
    base = d.step_keys(shas, 'ab' * 32, 'mt-x', 'v5p-32', 'float32', 0.03)
    changed = lambda name: {s for s, k in d.step_keys(dict(shas, **{name: 'y'}), 'ab' * 32, 'mt-x', 'v5p-32', 'float32', 0.03).items()  # noqa: E731
                            if k != base[s]}
    self.assertEqual(changed('worker/run_sft.py'), {'sft', 'export', 'serve'})
    self.assertEqual(changed('host/sft_recipe.json'), {'sft', 'export', 'serve'})
    self.assertEqual(changed('host/export_check.py'), {'export', 'serve'})
    self.assertEqual(changed('vero/lmms_eval/tasks/chartqa/utils.py'), {'serve'})
    self.assertEqual(changed('host/serve_score.py'), {'serve'})
    ctx = d.Context(run='r', bucket='b', acc='v5p-32', hosts=4, chips=16, mt_sha='m', base_tag='t', keys=base)
    env = dict(e.split('=', 1) for e in d.host_env(ctx, 'export'))
    keys = dict(part.split(':') for part in env['S0_KEYS'].split('/'))
    self.assertEqual((keys['sft'], keys['export'], env['S0_STEP_KEY']), (base['sft'], base['export'], base['export']))
    self.assertRegex(env['S0_KEYS'], r'^[A-Za-z0-9._:/=-]*$')              # what remote_s0.sh lets through
    self.assertGreaterEqual(d.STEP_MAX_S['export'], 4 * 3600)

  def test_overlay_worker_only_adds_to_its_source(self):
    for name in ('run_sft.py', 'batch_checks.py', 'tracked.py'):
      ours, theirs = (HERE / 'worker' / name).read_text(), (E4B_WORKER / name).read_text()
      head = ours[:ours.index('"""')]
      self.assertIn(f'Source: experiments/gemma4-e4b/openr1-sftrl/sft/worker/{name}', head)
      recorded = re.search(r'sha256 ([0-9a-f]{64})', head).group(1)
      if hashlib.sha256(theirs.encode()).hexdigest() != recorded:   # changed in the working tree: the recorded commit's copy
        commit = re.search(r'last commit ([0-9a-f]{7,40})', head).group(1)
        shown = subprocess.run(['git', '-C', str(REPO), 'show', f'{commit}:experiments/gemma4-e4b/openr1-sftrl/sft/worker/{name}'],
                               capture_output=True, text=True, check=False)
        if shown.returncode != 0 or hashlib.sha256(shown.stdout.encode()).hexdigest() != recorded:
          self.skipTest(f'the E4B {name} at {commit} is not the recorded source: compare by hand')
        theirs = shown.stdout
      body = ours[len(head):]
      if name != 'run_sft.py':
        self.assertEqual(body, theirs, name)                                   # the note is the only change
        continue
      removed, added = [], []
      for line in difflib.unified_diff(theirs.splitlines(), body.splitlines(), lineterm='', n=0):
        if line.startswith('-') and not line.startswith('---'):
          removed.append(line[1:].strip())
        elif line.startswith('+') and not line.startswith('+++'):
          added.append(line[1:].strip())
      self.assertEqual([r for r in removed if r not in added], [], 'a source line was dropped, not just moved under an else')
      for opt_in in ('SFT_PARQUET_REPORT', 'SFT_MAX_UPDATES', 'SFT_LOG_HBM', 'SFT_REQUIRE_IMAGES', 'SFT_BATCH_DIGEST', 'SFT_VISION_ENCODER',
                     'SFT_WANDB_ALLOW_ONLINE'):
        self.assertIn(f"os.environ.get('{opt_in}')", body)                     # each change is behind its own variable
        self.assertIn(opt_in, head)                                            # and listed in the note
        self.assertNotIn(opt_in, theirs)
      self.assertGreaterEqual(sum('stage0' in a for a in added), 7)

  def test_shell_scripts_parse_and_python_compiles(self):
    for script in sorted(HERE.glob('*.sh')) + sorted((HERE / 'host').glob('*.sh')):
      p = subprocess.run(['bash', '-n', str(script)], capture_output=True, text=True, check=False)
      self.assertEqual(p.returncode, 0, f'{script.name}: {p.stderr}')
    for py in sorted((HERE / 'host').glob('*.py')) + sorted((HERE / 'worker').glob('*.py')) + sorted((HERE / 'vero').rglob('*.py')):
      compile(py.read_text(), str(py), 'exec')

  def test_steps_name_their_inputs_and_failure_classes(self):
    sft, export, serve = ((HERE / 'host' / f'{s}.sh').read_text() for s in ('sft', 'export', 'serve'))
    self.assertIn('--launch "$S0_ATTEMPT"', sft)                               # one id per launch, the same on every worker
    fields = set(re.findall(r'\$\(field (\w+)\)', sft))
    self.assertTrue(fields and fields <= set(plan()), fields - set(plan()))    # the plan line names only what the plan holds
    self.assertIn('S0_RUN_PREFIX/sft/$S0_STEP_KEY', sft)
    self.assertIn("s/^sft:", export)
    self.assertIn("s/^export:", serve)
    for text in (sft, export, serve):
      self.assertNotIn('s0_fail not_implemented', text)
      self.assertNotIn('setsid', text)
      self.assertNotRegex(text, r'gcloud storage (rm|mv)\b')                   # nothing in the bucket is deleted or moved
    self.assertNotIn('s0_fail_infra', sft + export)                            # only serve retries in place: transient downloads
    self.assertEqual(serve.count('s0_fail_infra '), 3)                         # math-verify, ChartQA, the exported model
    self.assertIn('TMPDIR="$work/tmp"', export)                                # MaxText stages its shards where the disk is checked
    self.assertIn('exported-index', export)
    self.assertIn('--require float32', export)
    # what a failed download or install was decides how it is reported
    function = serve[serve.index('failure_kind() {'):serve.index('\n}\n', serve.index('failure_kind() {')) + 3]
    with tempfile.TemporaryDirectory() as tmp:
      def kind(text):
        (Path(tmp) / 'log').write_text(text + '\n')
        return subprocess.run(['bash', '-c', function + 'failure_kind "$1"', 'bash', str(Path(tmp) / 'log')], capture_output=True,
                              text=True, check=False).stdout.strip()
      self.check_failure_kinds(kind)
    oom = re.search(r"^OOM='([^']+)'", serve, re.M).group(1)
    for line in ('ValueError: total_hbm_used_gb=131.2 exceeds total_hbm_limit_cap_gb=125.0', 'RESOURCE_EXHAUSTED: out of memory',
                 'No available memory for the cache blocks.'):
      self.assertRegex(line, oom.replace('[^ ]', r'\S'))

  def check_failure_kinds(self, kind):
    self.assertEqual(kind('huggingface_hub.errors.EntryNotFoundError: 404 Client Error. Entry Not Found for url'), 'missing')
    self.assertEqual(kind('OSError: [Errno 28] No space left on device'), 'disk')
    self.assertEqual(kind('  x No solution found when resolving dependencies:'), 'conflict')
    self.assertEqual(kind('requests.exceptions.ReadTimeout: HTTPSConnectionPool(host=...): Read timed out.'), 'transient')
    self.assertEqual(kind('ERROR: (gcloud.storage.cp) The following URLs matched no objects or files:'), 'missing')
    self.assertEqual(kind('ERROR: 503 backend error, try again'), 'transient')


if __name__ == '__main__':
  unittest.main()
