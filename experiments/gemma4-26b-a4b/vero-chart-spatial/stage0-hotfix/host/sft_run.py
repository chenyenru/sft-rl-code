"""Step `sft`: plan, launch and bookkeeping of the image SFT gate on one multi-host slice (system python3, standard
library only; started by host/sft.sh on EVERY worker with `python3 -I`).

    sft_run.py plan  RECIPE.json REPORT.json ACC HOSTS CHIPS [MAX_UPDATES]     -> the plan as one JSON line (exit 2: refused)
    sft_run.py run   --recipe ... (see main)                                    -> S0_PHASE lines; RESULT.status / .tokens

What it runs: worker/run_sft.py (the overlay copy of the E4B worker) through worker/tracked.py, one process per worker,
all workers together (multi-controller JAX), as a child of this script in the step's own session.

The plan (plan()): the layout is chosen by the accelerator from the recipe's "layouts" (an accelerator without one is
refused); updates = rows // global batch, at least gate.min_updates; a checkpoint every gate.checkpoint_every updates
and at the end, all kept. Everything is counted in optimizer updates; a trainer step is a microbatch, and an update is
`mpu` of them (the layout's MultiSteps factor: global batch / micro-batch).

One deliberate resume. As soon as the first checkpoint (update gate.checkpoint_every) is committed and one microbatch
after it is logged, worker 0 stops every worker's trainer, whatever update they are in, and the identical command is
started again: it must restore that checkpoint's update. The stop cannot wait for a later update: MaxText logs
"completed step: N" only after step N+1 has run, so a later trigger risks the next checkpoint.

Workers coordinate through create-once objects in the region's bucket (this script deletes and overwrites nothing):
  OUT = $S0_RUN_PREFIX/sft/<step key>             MaxText base_output_directory; checkpoints in OUT/train/checkpoints/<step>
  OUT/ctl/<attempt id>-<slice>/                   this launch of the step only (the driver's S0_ATTEMPT names it):
      ready-w<k>.json     worker k has its inputs; carries the hash of the plan it computed
      go-<n>.json         worker 0: start the trainer now; carries the plan hash (a worker with another refuses) and,
                          for the deliberate resume, which stop it resumes
      stop-<n>.json       worker 0: stop the trainer (the deliberate stop)       stopped-<n>-w<k>.json   k stopped it
      end-<n>.json        worker 0: the last update is done                      finished-<n>-w<k>.json  k's trainer ended, rc 0
      fail-<n>-w<k>.json  worker k's trainer failed, or worker 0 failed the gate: every worker stops and fails
  OUT/STOP-<seq>.json     the intent to stop. Only the launch that creates it issues the stop; one that finds it
                          already created at that moment fails (`another_leader`)
  OUT/stop-<seq>/pre-w<k>.json    worker k, when stopped: the digests of the microbatches after the checkpoint it loaded
  OUT/STOPPED-<seq>.json  the stop was EXECUTED: written only after every worker acknowledged it. A stop intent without
                          this record (the slice was lost in between) counts for nothing: the next launch is an ordinary
                          restore and a new stop is made
  OUT/stop-<seq>/post-w<k>.json   worker k, after the relaunch: restored update, skipped microbatches, digests compared
  OUT/RESUMED.json        the deliberate resume: the first launch after STOPPED-<seq>.json restored the checkpoint's
                          update on every worker, each skipped that many microbatches (> 0) and reloaded the same data
  OUT/records/<pre|post>-u<update>.json   worker 0, per finished update: loss, per-microbatch seconds and total_weights,
                          chip memory. pre = before the deliberate resume, post = from it on
  OUT/launches/<attempt id>-<n>.json      every start of the trainer: the update it restored
  OUT/DONE.json           the result tokens and the plan hash, written after the last checkpoint is committed, the
                          checks passed and every worker acknowledged the end. Honoured later only for the same plan
A later attempt on a new slice (after a preemption at any point) reads these: the trainer restores the latest committed
checkpoint by itself, the STOPPED / RESUMED records say whether the deliberate resume is still owed, and the records
give the first update's loss and the pre-stop data even though the slice that measured them is gone. If the last
checkpoint is already committed and only DONE.json is missing, nothing is trained: the result is made from the records
(`finished=from_records`).

Same data across the resume, three ways: every worker's SHA-256 over its own inputs, targets and images of each
microbatch run both before the stop and after the resume (the overlay worker's SFT_BATCH_DIGEST lines); MaxText's
learning/total_weights of those microbatches; and every logged total_weights against the parquet's own count for that
microbatch plus the layout's constant placeholder-row inflation. A difference in any of them, or nothing to compare,
fails the step.

Before a trainer starts, a trainer of an earlier launch of this run still alive on the worker is stopped (it would write
the same checkpoint prefix); if it survives, the step fails.

Failures (never infra=1): `oom` (a trainer log shows RESOURCE_EXHAUSTED / out of memory), `nonfinite_loss`,
`images_missing` (a batch without a real image), `resume_restored_<n>` (the relaunch restored another update, e.g. a
later checkpoint was already committed), `resume_data_skip`, `resume_data_differs`, `resume_data_unchecked`,
`data_count_differs`, `plan_mismatch`, `another_leader`, `stale_trainer`, `workers_not_stopped` / `_resumed` /
`_finished` (an acknowledgement did not arrive by its deadline), otherwise the trainer's last error line. One worker's
failure marker makes every worker fail with the same reason (an out-of-memory report wins).
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time

POLL_S = 10
STOP_POLL_S = 5          # worker 0's poll until the deliberate stop is made: it must come well before the next checkpoint
READY_WAIT_S = 1800      # worker 0 waits this long for every worker's ready record
GO_WAIT_S = 5400         # a worker waits this long for worker 0's go (its CPU preflight comes first)
ACK_WAIT_S = 900         # worker 0 waits this long for every worker to acknowledge a stop or the end
RESUME_WAIT_S = 1800     # ... and, after its own trainer restored, for every worker's data comparison
VERDICT_WAIT_S = 1800    # a worker whose trainer ended cleanly waits this long for worker 0's stop or end
END_GRACE_S = 300        # after worker 0's end, a worker's own trainer has this long to exit
STOP_GRACE_S = 60        # a trainer that died: how long its worker waits for the stop marker before calling it a failure
SETTLE_S = 45            # after a failure: time for every worker's failure marker to arrive before the reason is chosen
KILL_WAIT_S = 30
RUN_NAME = 'train'       # MaxText run_name: checkpoints live in OUT/train/checkpoints/<trainer step>
PRIORITY = {'oom': 0, 'nonfinite_loss': 1}
ACTIVE = []              # every Trainer started by this process: main() stops what is still running when it ends


class Fail(Exception):
  """The step fails with this reason and detail (one S0_FAIL line)."""

  def __init__(self, reason, detail=''):
    super().__init__(f'{reason}: {detail}')
    self.reason, self.detail = reason, str(detail)


class Settled(Fail):
  """A failure already agreed between the workers from their failure markers (not published again)."""


class BucketError(Exception):
  pass


# ---- the plan (pure) --------------------------------------------------------------------------------------------------
def plan(recipe, acc, hosts, chips, rows, max_updates=None):
  """The run's numbers from the recipe, the slice and the row count. Raises Fail when the gate cannot run as specified."""
  layout = recipe.get('layouts', {}).get(acc)
  if layout is None:
    raise Fail('no_layout', f"no SFT layout for accelerator {acc!r}; known: {sorted(recipe.get('layouts', {}))}")
  if layout['processes'] != hosts or layout['devices'] != chips:
    raise Fail('layout_mismatch', f"layout {layout['name']} is {layout['devices']} chips on {layout['processes']} workers; "
                                  f'the slice has {chips} on {hosts}')
  gate, batch, pdbs = recipe['gate'], recipe['global_batch_size'], layout['per_device_batch_size']
  micro = int(pdbs * layout['devices'])                       # rows trained per microbatch (run_sft.py MICRO)
  if micro <= 0 or batch % micro:
    raise Fail('layout_mismatch', f'micro-batch {micro} does not divide the global batch {batch}')
  load = layout['devices'] if pdbs < 1 else micro             # rows MaxText loads per microbatch (per_device_batch_size < 1:
  if load % hosts or micro % (load // hosts):                 # one per chip, the first `micro` are trained, the rest are
    raise Fail('layout_mismatch', f'{load} loaded rows do not split over {hosts} workers')   # placeholder rows)
  updates = rows // batch
  if max_updates:
    updates = min(updates, int(max_updates))
  if updates < gate['min_updates']:
    raise Fail('too_few_rows', f"{rows} rows give {updates} updates of {batch}; the gate needs {gate['min_updates']}")
  every = gate['checkpoint_every']
  if not 0 < every or updates < 2 * every:   # the stop is made between the first checkpoint and the second
    raise Fail('bad_gate', f'a checkpoint every {every} updates and {updates} updates: the gate needs two checkpoint periods')
  mpu = batch // micro
  checkpoints = sorted(set(range(every, updates + 1, every)) | {updates})
  return dict(acc=acc, hosts=hosts, chips=chips, rows=rows, layout=layout['name'], layout_json=layout, global_batch=batch,
              micro=micro, mpu=mpu, load_rows=load, placeholder_rows=load - micro, rows_per_host=load // hosts,
              real_hosts=micro // (load // hosts), tw_inflation=(load - micro) * recipe['max_length'],
              max_length=recipe['max_length'], updates=updates, steps=updates * mpu, checkpoint_every=every,
              ckpt_update=every, ckpt_step=every * mpu, checkpoint_updates=checkpoints, keep=len(checkpoints),
              lr=recipe['learning_rate'], image_size=recipe['image_size'])


def plan_id(p, *identities):
  """What every worker must agree on before a trainer starts: the plan and the inputs' identities."""
  public = {k: v for k, v in p.items() if k != 'layout_json'}
  public['layout_args'] = {k: v for k, v in p['layout_json'].items() if k != 'note'}
  return hashlib.sha256(json.dumps([public, list(identities)], sort_keys=True).encode()).hexdigest()[:24]


def maxtext_argv(recipe, p, paths):
  """MaxText's arguments: the recipe's, with the launcher's values put over them (as the E4B supervisor builds them)."""
  lay = p['layout_json']
  over = dict(learning_rate=p['lr'], num_epoch=1, steps=p['steps'], learning_rate_schedule_steps=p['updates'],
              checkpoint_period=p['checkpoint_every'] * p['mpu'], gradient_clipping_threshold=0.0,
              gradient_accumulation_steps=1, ici_fsdp_parallelism=lay['ici_fsdp_parallelism'],
              ici_tensor_parallelism=lay['ici_tensor_parallelism'], per_device_batch_size=lay['per_device_batch_size'],
              tokenizer_path=paths['tokenizer'], tokenizer_type='huggingface', chat_template_path=paths['chat_template'],
              hf_train_files=paths['train_files'], load_parameters_path=paths['base_items'],
              base_output_directory=paths['out'], run_name=RUN_NAME, async_checkpointing='false', grain_worker_count=0,
              jax_cache_dir=paths['jax_cache'], enable_checkpointing='true')
  base = [a for a in recipe['maxtext_args'] if a.split('=', 1)[0] not in over]
  return [paths['config']] + base + [f'{k}={v}' for k, v in over.items()] + list(lay.get('extra_args', []))


def worker_env(recipe, p, paths, worker, run):
  """The environment worker/run_sft.py reads (and MaxText / JAX), added to a cleaned copy of this process's."""
  lay = {k: v for k, v in p['layout_json'].items() if k != 'note'}
  return dict(PYTHONUNBUFFERED='1', JAX_PLATFORMS='tpu', NEW_MODEL_DESIGN='1', TOKENIZERS_PARALLELISM='false',
              HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=f"{paths['worker']}:{paths['maxtext']}/src",
              WANDB_MODE='offline', WANDB_SILENT='true', WANDB_DIR=paths['run_dir'], SFT_WANDB_PROJECT='vero26b-stage0',
              SFT_RUN_NAME=f'{run}-sft', SFT_DATA=paths['data_dir'], SFT_RUN_DIR=paths['run_dir'], SFT_LR=repr(p['lr']),
              SFT_EPOCHS='1', SFT_TRAIN_ROWS=str(p['rows']), SFT_LAYOUT=json.dumps(lay, sort_keys=True),
              SFT_CHECKPOINT_EVERY=str(p['checkpoint_every']), SFT_KEEP=str(p['keep']), SFT_SAVE_STEPS='',
              SFT_MAXTEXT_OVERRIDES='{}', SFT_MODEL_NAME=recipe['model_name'], SFT_WORKER=str(worker),
              SFT_RECIPE_PATH=paths['recipe'], SFT_PARQUET_REPORT=paths['report'], SFT_MAX_UPDATES=str(p['updates']),
              SFT_LOG_HBM='1', SFT_BATCH_DIGEST='1', SFT_REQUIRE_IMAGES='x'.join(map(str, p['image_size'])))


# ---- the trainer's log (pure) -----------------------------------------------------------------------------------------
SETUP = re.compile(r'SFT_SETUP_COMPLETE restored_optimizer_step=(\d+) updates=(\d+) mpu=(\d+)')
SKIPPED = re.compile(r'SFT_DATA_RESUMED skipped_microbatches=(\d+)')
STEP = re.compile(r'completed step: (\d+), seconds: ([0-9.eE+-]+)')
WEIGHTS = re.compile(r'total_weights: (\d+)')
LOSS = re.compile(r'(?<![A-Za-z_])loss: ([^,\s]+)')
UPDATE = re.compile(r'^optimizer_step=(\d+)/(\d+) loss=(\S+)', re.M)
HBM = re.compile(r'SFT_HBM update=(\d+) in_use_gb=(\S+) peak_gb=(\S+) limit_gb=(\S+)')
DIGEST = re.compile(r'SFT_BATCH_DIGEST microbatch=(\d+) rows=(\d+) weights=(\d+) images=(\d+) sha256=([0-9a-f]{64})')
IMAGES = re.compile(r'SFT_IMAGE_CHECK ok microbatch=(\d+)')
OOM = re.compile(r'RESOURCE_EXHAUSTED|[Oo]ut of memory|Ran out of memory|OutOfMemory|total_hbm_used_gb\S* exceeds total_hbm_limit_cap_gb')
NONFINITE = re.compile(r'Nonfinite SFT loss|Aborting training due to (?:NaN|Inf) loss')   # the worker's, MaxText's own
NO_IMAGES = re.compile(r'SFT images check: .*')
ERROR_LINE = re.compile(r'^(?:[\w.]+(?:Error|Exception)|RuntimeError|AssertionError|SystemExit)\b.*$', re.M)


def _floats(text):
  out = []
  for x in text.split('/'):
    try:
      out.append(float(x))
    except ValueError:
      out.append(None)
  return out


def parse_log(text):
  """What one launch's worker log says: setup (restored update), the data skip, each finished microbatch
  {step: {seconds, total_weights, loss}}, each update's worker line, chip memory, the digest of each loaded microbatch
  {microbatch: {sha256, rows, weights, images}} and how many image checks passed."""
  out = dict(setup=None, skipped=None, steps={}, updates={}, hbm={}, digests={}, image_checks=0)
  m = SETUP.search(text)
  if m:
    out['setup'] = dict(restored=int(m.group(1)), updates=int(m.group(2)), mpu=int(m.group(3)))
  m = SKIPPED.search(text)
  if m:
    out['skipped'] = int(m.group(1))
  for line in text.splitlines():
    m = STEP.search(line)
    if m:
      w, l = WEIGHTS.search(line), LOSS.search(line)
      try:
        loss = float(l.group(1)) if l else None
      except ValueError:
        loss = None
      out['steps'][int(m.group(1))] = dict(seconds=float(m.group(2)), total_weights=int(w.group(1)) if w else None, loss=loss)
      continue
    m = DIGEST.search(line)
    if m:
      out['digests'][int(m.group(1))] = dict(rows=int(m.group(2)), weights=int(m.group(3)), images=int(m.group(4)), sha256=m.group(5))
      continue
    if IMAGES.search(line):
      out['image_checks'] += 1
      continue
    m = HBM.search(line)
    if m:
      out['hbm'][int(m.group(1))] = dict(in_use=_floats(m.group(2)), peak=_floats(m.group(3)), limit=_floats(m.group(4)))
  for m in UPDATE.finditer(text):
    try:
      out['updates'][int(m.group(1))] = float(m.group(3))
    except ValueError:
      out['updates'][int(m.group(1))] = float('nan')
  return out


def classify_failure(text, rc):
  """(reason, detail) of a trainer that ended with rc != 0, from its log."""
  tail = text[-400000:]
  errors = ERROR_LINE.findall(tail)
  last = errors[-1].strip()[:240] if errors else (tail.strip().splitlines() or [''])[-1][:240]
  if OOM.search(tail):
    where = next((l.strip()[:240] for l in tail.splitlines() if OOM.search(l)), last)
    return 'oom', f'rc {rc}: {where}'
  m = NONFINITE.search(tail)
  if m:
    return 'nonfinite_loss', f'rc {rc}: {m.group(0)}'
  m = NO_IMAGES.search(tail)
  if m:
    return 'images_missing', f'rc {rc}: {m.group(0)[:220]}'
  return 'trainer_failed', f'rc {rc}: {last}'


def update_records(log, p, restored):
  """{update: record} for every update whose microbatches are all in this launch's log.

  An update is the plan's mpu trainer steps (MultiSteps factor: 2 on v5p-32 and v6e-32, 1 on v6e-64, where trainer
  steps are updates). Its loss is the mean of its microbatch lines' losses (MaxText's own "completed step" lines, each
  about exactly that microbatch). The worker's `optimizer_step=` line is kept only as worker_loss: it reports the loss
  of the microbatch before the one that closes the update, so with a factor of 1 it is the previous update's.
  """
  out = {}
  for u in range(restored + 1, p['updates'] + 1):
    steps = range((u - 1) * p['mpu'] + 1, u * p['mpu'] + 1)
    if not all(s in log['steps'] for s in steps):
      continue
    losses = [log['steps'][s]['loss'] for s in steps]
    out[u] = dict(update=u, steps={str(s): log['steps'][s] for s in steps},
                  loss=None if any(l is None for l in losses) else sum(losses) / len(losses),
                  worker_loss=log['updates'].get(u), first_of_launch=u == restored + 1, hbm=log['hbm'].get(u))
  return out


def resume_check(pre, post, p, stopped=None):
  """(matched, compared, differing steps): total_weights of the microbatches after the checkpoint that ran before the
  deliberate stop (records, and STOPPED-<seq>.json for an update the stop cut short) against the same trainer steps
  after the resume. A constant placeholder-row inflation is in both sides and cancels."""
  before = {}
  for rec in pre.values():
    for step, v in rec.get('steps', {}).items():
      if int(step) > p['ckpt_step'] and v.get('total_weights') is not None:
        before[int(step)] = v['total_weights']
  for step, w in ((stopped or {}).get('total_weights') or {}).items():
    if int(step) > p['ckpt_step'] and w is not None:
      before.setdefault(int(step), w)
  after = {int(step): v['total_weights'] for rec in post.values() for step, v in rec.get('steps', {}).items()
           if v.get('total_weights') is not None}
  matched, compared, bad = 0, 0, []
  for step in sorted(before):
    if step not in after:
      continue
    compared += 1
    if before[step] == after[step]:
      matched += 1
    else:
      bad.append(f'{step}:{before[step]}!={after[step]}')
  return matched, compared, bad


def data_check(records, expected, p):
  """(matched, compared, differing): logged total_weights against the data file's own count for that microbatch (file
  rows [k*micro, (k+1)*micro): the response tokens of its rows) plus the layout's constant placeholder-row inflation
  (placeholder rows x training length: none on v5p-32, 16 rows on v6e-32, 32 on v6e-64). None without a count."""
  if not expected:
    return None
  matched, compared, bad = 0, 0, []
  for rec in records:
    for step, v in rec.get('steps', {}).items():
      i = int(step) - 1
      if v.get('total_weights') is None or i >= len(expected):
        continue
      compared += 1
      if v['total_weights'] == expected[i] + p['tw_inflation']:
        matched += 1
      else:
        bad.append(f"{step}:{v['total_weights']}!={expected[i]}+{p['tw_inflation']}")
  return matched, compared, bad


def summarize(p, pre, post, stopped, resumed, expected=None):
  """Result tokens from the bucket's records, or Fail. pre / post: {update: record}; stopped: STOPPED-<seq>.json;
  resumed: RESUMED.json."""
  every = list(pre.values()) + list(post.values())
  first = pre.get(1) or post.get(1)
  if first is None or not every:
    raise Fail('records_missing', 'no record of update 1 in the bucket')
  last = max(every, key=lambda r: r['update'])
  seen = [x for r in every for x in [r.get('loss'), r.get('worker_loss')] + [s.get('loss') for s in r['steps'].values()]]
  if first.get('loss') is None or last.get('loss') is None or any(x is not None and not math.isfinite(x) for x in seen):
    raise Fail('nonfinite_loss', f'a recorded update has a missing or non-finite loss: {[x for x in seen if x is None or not math.isfinite(x)][:3]}')
  if not stopped or not resumed:
    raise Fail('no_deliberate_resume', 'no executed deliberate stop and resume on record (STOPPED-<seq>.json, RESUMED.json)')
  if resumed.get('stop_seq') != stopped.get('seq'):
    raise Fail('no_deliberate_resume', f"RESUMED.json is about stop {resumed.get('stop_seq')}, the executed stop is {stopped.get('seq')}")
  if resumed.get('restored_update') != p['ckpt_update']:
    raise Fail(f"resume_restored_{resumed.get('restored_update')}", f"the deliberate resume must restore update {p['ckpt_update']}")
  if resumed.get('skipped_microbatches') != p['ckpt_step'] or p['ckpt_step'] <= 0:
    raise Fail('resume_data_skip', f"the resumed data iterator skipped {resumed.get('skipped_microbatches')} microbatches, not {p['ckpt_step']}")
  if resumed.get('workers') != p['hosts'] or not resumed.get('digest_compared') or resumed.get('digest_matched') != resumed.get('digest_compared'):
    raise Fail('resume_data_unchecked', f"RESUMED.json covers {resumed.get('workers')} of {p['hosts']} workers, digests "
                                        f"{resumed.get('digest_matched')}/{resumed.get('digest_compared')}")
  matched, compared, bad = resume_check(pre, post, p, stopped)
  if bad:
    raise Fail('resume_data_differs', 'total_weights before the stop and after the resume, by trainer step: ' + ' '.join(bad[:6]))
  if compared < 1:
    raise Fail('resume_data_unchecked', 'no microbatch after the checkpoint has total_weights both before the stop and after the resume')
  dc = data_check(every, expected, p)
  if dc and dc[2]:
    raise Fail('data_count_differs', f'{len(dc[2])} of {dc[1]} logged total_weights are not the parquet rows\' count '
                                     f'(step:logged!=expected+placeholder): ' + ' '.join(dc[2][:4]))
  steady = [sum(s['seconds'] for s in r['steps'].values()) for r in every if not r.get('first_of_launch')]
  micro = [s['seconds'] for r in every if not r.get('first_of_launch') for s in r['steps'].values()]
  tokens = [f"updates={p['updates']}", f"rows={p['rows']}", f"loss_first={first['loss']:.4f}", f"loss_last={last['loss']:.4f}",
            f"sec_per_update={statistics.median(steady):.1f}" if steady else 'sec_per_update=na']
  if last['update'] != p['updates']:
    tokens.append(f"last_recorded_update={last['update']}")
  save = ((pre.get(p['ckpt_update']) or post.get(p['ckpt_update']) or {}).get('steps', {}).get(str(p['ckpt_step'])) or {}).get('seconds')
  if save is not None and micro:   # the microbatch line that follows a checkpoint save carries the save's time
    tokens.append(f'ckpt_save_s={max(save - statistics.median(micro), 0):.0f}')
  peaks = [r['hbm'] for r in every if r.get('hbm')]
  if peaks:
    best = lambda key: '/'.join('na' if not vals else f'{max(vals):.1f}' for vals in  # noqa: E731
                                ([h[key][i] for h in peaks if i < len(h[key]) and h[key][i] is not None]
                                 for i in range(max(len(h[key]) for h in peaks))))
    tokens += [f"hbm_peak_gb={best('peak')}", f"hbm_in_use_gb={best('in_use')}", f"hbm_limit_gb={best('limit')}"]
  else:
    tokens.append('hbm_peak_gb=not_logged')
  stop_update = (stopped.get('logged_step', p['ckpt_step'] + 1) - 1) // p['mpu'] + 1
  tokens += [f"layout={p['layout']}", f"micro_batch={p['micro']}", f"mpu={p['mpu']}", f"load_rows={p['load_rows']}",
             f"stop_seq={stopped.get('seq')}", f'stop_update={stop_update}',
             f"restored_update={resumed['restored_update']}", f"resume_skipped_mb={resumed['skipped_microbatches']}",
             f'resume_tw_match={matched}/{compared}',
             f"resume_digest_match={resumed['digest_matched']}/{resumed['digest_compared']}", f"resume_workers={resumed['workers']}",
             f"tw_inflation={p['tw_inflation']}", f'tw_data_match={dc[0]}/{dc[1]}' if dc else 'tw_data_match=na']
  return tokens


# ---- the bucket (gcloud on the VM, this region's bucket; fail closed, create-once) ----------------------------------------
class Bucket:
  ABSENT = re.compile(r'matched no objects|not found: 404|No URLs matched')

  def __init__(self, tries=3, pause=5):
    self.tries, self.pause = tries, pause

  def _run(self, *args, timeout=300):
    return subprocess.run(['gcloud', 'storage', *args], capture_output=True, text=True, timeout=timeout, check=False)

  def _retry(self, call):
    why = ''
    for i in range(self.tries):
      try:
        return call()
      except (BucketError, subprocess.TimeoutExpired) as e:
        why = str(e)
        if i + 1 < self.tries:
          time.sleep(self.pause)
    raise BucketError(why[-300:])

  def cat(self, url):
    """The object's text (a wildcard: all matches joined), or None when nothing matches."""
    def call():
      r = self._run('cat', url)
      if r.returncode == 0:
        return r.stdout
      if self.ABSENT.search(r.stderr):
        return None
      raise BucketError(f'cat {url}: {r.stderr.strip()[-200:]}')
    return self._retry(call)

  def ls(self, pattern):
    def call():
      r = self._run('ls', pattern)
      if r.returncode == 0:
        return [l.strip() for l in r.stdout.splitlines() if l.startswith('gs://')]
      if self.ABSENT.search(r.stderr):
        return []
      raise BucketError(f'ls {pattern}: {r.stderr.strip()[-200:]}')
    return self._retry(call)

  def put_once(self, url, text):
    """True when created, False when the object already exists (kept as it is)."""
    def call():
      with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
        f.write(text)
      try:
        r = self._run('cp', '--if-generation-match=0', f.name, url)
      finally:
        os.unlink(f.name)
      if r.returncode == 0:
        return True
      if re.search(r'precondition|412', r.stderr, re.I):
        return False
      raise BucketError(f'write {url}: {r.stderr.strip()[-200:]}')
    return self._retry(call)

  def du(self, url):
    def call():
      r = self._run('du', '-s', url, timeout=900)
      m = re.match(r'\s*(\d+)\s', r.stdout or '')
      if r.returncode == 0 and m:
        return int(m.group(1))
      raise BucketError(f'du {url}: {(r.stderr or r.stdout).strip()[-200:]}')
    return self._retry(call)


# ---- trainer processes ----------------------------------------------------------------------------------------------------
class Trainer:
  """worker/tracked.py -> worker/run_sft.py in its own process group (not its own session: the driver stops a step by
  session), its combined output in `log`."""

  def __init__(self, argv, env, cwd, log):
    self.log = Path(log)
    ACTIVE.append(self)
    self.proc = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.STDOUT, preexec_fn=os.setpgrp)   # pylint: disable=subprocess-popen-preexec-fn

  def poll(self):
    return self.proc.poll()

  def text(self):
    try:
      return self.log.read_text(errors='replace')
    except OSError:
      return ''

  def kill(self, wait=KILL_WAIT_S):
    """TERM, then KILL, to the whole process group (tracked.py and the worker under it); returns when it is gone."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
      try:
        os.killpg(self.proc.pid, sig)
      except ProcessLookupError:
        pass
      for _ in range(wait):
        self.proc.poll()   # reap the group leader, or the group never reads as gone
        try:
          os.killpg(self.proc.pid, 0)
        except ProcessLookupError:
          return
        time.sleep(1)


def stale_trainers(run, worker):
  """pids on this machine that are a trainer of this run and worker: S0_RUN=<run> (the tag every process of a step
  inherits) and SFT_WORKER=<worker> in their environment, worker/run_sft.py or worker/tracked.py on their command line."""
  tags, out = {f'S0_RUN={run}'.encode(), f'SFT_WORKER={worker}'.encode()}, []
  for d in Path('/proc').iterdir():
    if not d.name.isdigit() or int(d.name) == os.getpid():
      continue
    try:
      cmd = (d / 'cmdline').read_bytes().split(b'\0')
      if any(c.endswith((b'worker/run_sft.py', b'worker/tracked.py')) for c in cmd) and tags <= set((d / 'environ').read_bytes().split(b'\0')):
        out.append(int(d.name))
    except OSError:
      continue
  return sorted(out)


def clear_stale_trainers(run, worker, wait=10):
  """Before a trainer starts: a trainer of an earlier launch of this run still alive here would write the same
  checkpoint prefix. It is stopped (TERM, then KILL). Returns the pids found; Fail when one survives."""
  found = stale_trainers(run, worker)
  for sig in (signal.SIGTERM, signal.SIGKILL):
    left = stale_trainers(run, worker)
    if not left:
      break
    for pid in left:
      try:
        os.kill(pid, sig)
      except OSError:
        pass
    for _ in range(wait * 2):
      if not stale_trainers(run, worker):
        break
      time.sleep(0.5)
  left = stale_trainers(run, worker)
  if left:
    raise Fail('stale_trainer', f'trainer processes of an earlier launch of this run are still alive on this worker: {left}')
  return found


# ---- the roles ----------------------------------------------------------------------------------------------------------
class Role:   # pylint: disable=too-many-instance-attributes
  """What worker 0 and the other workers share: the bucket names, phase lines, records, failure markers."""

  def __init__(self, p, pid, out, launch, slice_name, worker, bucket, start, sleep=time.sleep, now=time.time, say=print):
    self.p, self.plan_id, self.out, self.worker, self.bucket, self.start = p, pid, out.rstrip('/'), int(worker), bucket, start
    self.launch, self.slice = launch, slice_name
    self.ctl = f'{self.out}/ctl/{launch}-{slice_name}'
    self.ckpt_root = f'{self.out}/{RUN_NAME}/checkpoints'
    self.sleep, self.now, self.say = sleep, now, say
    self.t0 = now()

  def phase(self, **kv):
    self.say('S0_PHASE step=sft ' + ' '.join(f'{k}={re.sub(r"[^!-~]+", "_", str(v))[:160]}' for k, v in kv.items()), flush=True)

  def names(self):
    """Base names of this execution's control objects."""
    return {u.rsplit('/', 1)[1] for u in self.bucket.ls(f'{self.ctl}/')}

  def mark(self, name, **record):
    return self.bucket.put_once(f'{self.ctl}/{name}', json.dumps(dict(record, worker=self.worker, at=round(self.now()))) + '\n')

  def read(self, name):
    text = self.bucket.cat(f'{self.out}/{name}')
    return json.loads(text) if text else None

  def publish_fail(self, n, reason, detail):
    self.mark(f'fail-{n}-w{self.worker}.json', reason=reason, detail=str(detail)[:400])

  def settle(self, wait=True):
    """The reason every worker reports: of all failure markers of this execution, an out-of-memory one first, then a
    non-finite loss, then the lowest worker's."""
    if wait:
      self.sleep(SETTLE_S)
    marks = []
    for line in (self.bucket.cat(f'{self.ctl}/fail-*.json') or '').splitlines():
      try:
        marks.append(json.loads(line))
      except ValueError:
        continue
    if not marks:
      return 'failed', 'a failure marker could not be read'
    best = min(marks, key=lambda m: (PRIORITY.get(m.get('reason'), 2), m.get('worker', 99)))
    return best.get('reason', 'failed'), f"worker_{best.get('worker')}: {best.get('detail', '')}"

  def abort_if_failed(self, names, trainer=None):
    if any(n.startswith('fail-') for n in names):
      if trainer is not None:
        trainer.kill()
      raise Settled(*self.settle())

  def stored_done(self):
    """The stored result tokens of an earlier attempt with the same plan, or None. Another plan's record is refused."""
    record = self.read('DONE.json')
    if record is None:
      return None
    if record.get('plan_id') != self.plan_id:
      raise Fail('stored_result_other_plan', f"DONE.json was written for plan {record.get('plan_id')}, this launch computed {self.plan_id}")
    return record['tokens']

  def check_images(self, log):
    """The overlay worker's image assertion must have run before anything is loaded for training."""
    if (log['steps'] or log['digests']) and not log['image_checks']:
      raise Fail('image_check_missing', 'the trainer loaded batches without an SFT_IMAGE_CHECK ok line: the image assertion did not run')

  def write_pre(self, seq, log):
    """When stopped: this worker's digests of the microbatches after the checkpoint (what the resume must reload)."""
    digests = {str(m): d['sha256'] for m, d in sorted(log['digests'].items()) if m > self.p['ckpt_step']}
    self.bucket.put_once(f'{self.out}/stop-{seq}/pre-w{self.worker}.json', json.dumps(dict(
        worker=self.worker, seq=seq, digests=digests, launch=self.launch, slice=self.slice, at=round(self.now()))) + '\n')

  def resume_record(self, seq, log, rc):
    """After the relaunch that follows stop `seq`: this worker restored the checkpoint's update, skipped that many
    microbatches and reloaded the microbatches it had loaded before the stop with the same digest. Writes
    stop-<seq>/post-w<k>.json and returns True; False while the trainer has not got that far; Fail otherwise."""
    p, r = self.p, log['setup']['restored']
    if r != p['ckpt_update']:
      raise Fail(f'resume_restored_{r}', f"after the deliberate stop the trainer restored update {r}, not {p['ckpt_update']}")
    if log['skipped'] is None:
      if log['digests'] or log['steps'] or rc is not None:
        raise Fail('resume_data_skip', 'the trainer went on without reporting the microbatches it skipped')
      return False
    if log['skipped'] <= 0 or log['skipped'] != r * p['mpu']:
      raise Fail('resume_data_skip', f"restored update {r} but the data iterator skipped {log['skipped']} microbatches, not {r * p['mpu']}")
    pre = self.read(f'stop-{seq}/pre-w{self.worker}.json')
    if pre is None or not pre.get('digests'):
      raise Fail('resume_data_unchecked', f'worker {self.worker} has no digest of a microbatch after the checkpoint from before stop {seq}')
    have = {str(m): d['sha256'] for m, d in log['digests'].items()}
    if not all(s in have for s in pre['digests']):
      if rc is not None:
        raise Fail('resume_data_unchecked', 'the trainer ended before it reloaded the microbatches it ran before the stop')
      return False
    differ = sorted(int(s) for s in pre['digests'] if have[s] != pre['digests'][s])
    self.bucket.put_once(f'{self.out}/stop-{seq}/post-w{self.worker}.json', json.dumps(dict(
        worker=self.worker, seq=seq, restored_update=r, skipped_microbatches=log['skipped'], compared=len(pre['digests']),
        matched=len(pre['digests']) - len(differ), differ=differ, launch=self.launch, slice=self.slice, at=round(self.now()))) + '\n')
    if differ:
      raise Fail('resume_data_differs', f'worker {self.worker}: microbatches {differ} (inputs, targets, images) have another digest '
                                        'after the resume than before the stop')
    return True


class Follower(Role):
  """A worker other than 0: start its trainer when worker 0 says go, acknowledge worker 0's stop or end durably."""

  def run(self):
    tag = ['role=worker', f'worker={self.worker}']
    if self.stored_done() is not None:
      return tag + ['training=finished_earlier']
    self.mark(f'ready-w{self.worker}.json', plan_id=self.plan_id)
    n = 1
    while True:
      self.phase(phase='wait_for_go', launch=n)
      waited = 0
      while True:
        names = self.names()
        self.abort_if_failed(names)
        if n == 1 and 'end-0.json' in names:   # the last checkpoint was already committed: nothing to run
          self.mark(f'finished-0-w{self.worker}.json', rc=None)
          return tag + ['training=finished_earlier']
        if f'go-{n}.json' in names:
          break
        if waited >= GO_WAIT_S:
          raise Fail('no_go', f'worker 0 did not start launch {n} within {GO_WAIT_S}s')
        self.sleep(5)
        waited += 5
      go = json.loads(self.bucket.cat(f'{self.ctl}/go-{n}.json'))
      if go.get('plan_id') != self.plan_id:
        why = f"worker 0 starts plan {go.get('plan_id')}, worker {self.worker} computed {self.plan_id}"
        self.publish_fail(n, 'plan_mismatch', why)
        raise Fail('plan_mismatch', why)
      trainer = self.start(n)
      self.phase(phase='train', launch=n, resume_of=go.get('resume_of', 'none'))
      outcome, restored = self.follow(n, trainer, go.get('resume_of'))
      if outcome == 'finished':
        return tag + [f'launches={n}', f'restored_update={restored}']
      n += 1

  def follow(self, n, trainer, seq):   # pylint: disable=too-many-branches
    """('stopped' | 'finished', restored update): this worker's side of launch n."""
    p, seen, restored, resume_done, ended_at = self.p, False, None, seq is None, None
    try:
      while True:
        self.sleep(POLL_S)
        rc, names = trainer.poll(), self.names()
        log = parse_log(trainer.text())
        if log['setup'] and not seen:
          seen, restored = True, log['setup']['restored']
          self.phase(phase='restored', launch=n, restored_update=restored)
          if log['setup']['updates'] != p['updates'] or log['setup']['mpu'] != p['mpu']:
            raise Fail('plan_mismatch', f"this worker trains {log['setup']['updates']} updates x {log['setup']['mpu']}, the plan {p['updates']} x {p['mpu']}")
        if seen:
          self.check_images(log)
        if seen and not resume_done:
          resume_done = self.resume_record(seq, log, rc)
        if f'stop-{n}.json' in names:          # also when this trainer has already ended, cleanly or not
          stop = json.loads(self.bucket.cat(f'{self.ctl}/stop-{n}.json'))
          trainer.kill()
          self.write_pre(stop['seq'], parse_log(trainer.text()))
          self.mark(f'stopped-{n}-w{self.worker}.json', rc=rc, seq=stop['seq'])
          self.phase(phase='stopped_for_resume', launch=n, seq=stop['seq'])
          return 'stopped', restored
        if f'end-{n}.json' in names:
          for _ in range(END_GRACE_S // 5):    # worker 0's trainer has ended: this one is at the same point
            if trainer.poll() is not None:
              break
            self.sleep(5)
          rc = trainer.poll()
          if rc is None:
            raise Fail('trainer_hung_at_end', f"worker 0's trainer finished; this worker's did not exit within {END_GRACE_S}s")
          if rc != 0:
            raise Fail(*classify_failure(trainer.text(), rc))
          if not resume_done and not self.resume_record(seq, parse_log(trainer.text()), rc):
            raise Fail('resume_data_unchecked', 'training ended before this worker compared its data across the resume')
          self.mark(f'finished-{n}-w{self.worker}.json', rc=0)
          return 'finished', restored
        self.abort_if_failed(names, trainer)
        if rc is not None:                     # ended with no word from worker 0 yet
          ended_at = self.now() if ended_at is None else ended_at
          if rc != 0 and self.now() - ended_at >= STOP_GRACE_S:
            raise Fail(*classify_failure(trainer.text(), rc))
          if rc == 0 and self.now() - ended_at >= VERDICT_WAIT_S:
            raise Fail('no_verdict', f'the trainer ended cleanly but worker 0 gave neither a stop nor an end for launch {n} in {VERDICT_WAIT_S}s')
    except Settled:
      trainer.kill()
      raise
    except Fail as e:
      self.publish_fail(n, e.reason, e.detail)
      trainer.kill()
      raise Settled(*self.settle()) from e


class Leader(Role):
  """Worker 0: decides the launches, the deliberate stop and the result."""

  def __init__(self, *args, expected=None, extra=(), **kw):
    super().__init__(*args, **kw)
    self.expected, self.extra = expected, list(extra)

  def committed(self):
    """Trainer steps whose checkpoint Orbax has committed (commit_success.txt is written last)."""
    steps = []
    for url in self.bucket.ls(f'{self.ckpt_root}/*/commit_success.txt'):
      m = re.search(r'/checkpoints/(\d+)/commit_success\.txt$', url)
      if m:
        steps.append(int(m.group(1)))
    return sorted(steps)

  def gate_state(self):
    """Stop intents (STOP-<seq>.json), executed stops (STOPPED-<seq>.json) and whether RESUMED.json exists."""
    names = {u.rstrip('/').rsplit('/', 1)[1] for u in self.bucket.ls(f'{self.out}/')}
    seqs = lambda kind: sorted(int(m.group(1)) for m in (re.fullmatch(rf'{kind}-(\d+)\.json', n) for n in names) if m)  # noqa: E731
    return dict(intents=seqs('STOP'), executed=seqs('STOPPED'), resumed='RESUMED.json' in names)

  def wait_for(self, kind, limit, what):
    """Every other worker's `<kind>-w<k>.json` in this launch's control objects, or Fail(what) at the deadline."""
    waited, want = 0, {f'{kind}-w{k}.json' for k in range(1, self.p['hosts'])}
    while not want <= (names := self.names()):
      self.abort_if_failed(names)
      if waited >= limit:
        raise Fail(what, f'no {kind} record from {sorted(want - names)} after {limit}s')
      self.sleep(5)
      waited += 5

  def check_ready_plans(self):
    for line in (self.bucket.cat(f'{self.ctl}/ready-w*.json') or '').splitlines():
      r = json.loads(line)
      if r.get('plan_id') != self.plan_id:
        raise Fail('plan_mismatch', f"worker {r.get('worker')} computed plan {r.get('plan_id')}, worker 0 {self.plan_id}")

  def on_setup(self, n, phase, log, expect):
    """The trainer has restored: record the launch and check the update it restored."""
    r, p = log['setup']['restored'], self.p
    self.bucket.put_once(f'{self.out}/launches/{self.launch}-{n}.json', json.dumps(dict(
        launch=self.launch, n=n, slice=self.slice, phase=phase, restored_update=r, at=round(self.now()))) + '\n')
    self.phase(phase='restored', launch=n, restored_update=r, expected=expect, part=phase)
    if log['setup']['updates'] != p['updates'] or log['setup']['mpu'] != p['mpu']:
      raise Fail('plan_mismatch', f"the worker trains {log['setup']['updates']} updates x {log['setup']['mpu']}, the plan {p['updates']} x {p['mpu']}")
    if r != expect:
      raise Fail('restore_mismatch', f'the trainer restored update {r}; the latest committed checkpoint is update {expect}')

  def upload(self, phase, log, restored, sent):
    for u, rec in update_records(log, self.p, restored).items():
      if u not in sent:
        self.bucket.put_once(f'{self.out}/records/{phase}-u{u:05d}.json',
                             json.dumps(dict(rec, phase=phase, launch=self.launch, slice=self.slice)) + '\n')
        sent.add(u)

  def deliberate_stop(self, n, trainer, log, intents, sent):
    """Stop every worker's trainer now. Only the launch that creates STOP-<seq>.json issues the stop; the stop counts
    as executed (STOPPED-<seq>.json) only once every worker acknowledged it."""
    p, seq = self.p, (max(intents) if intents else 0) + 1
    intent = dict(seq=seq, checkpoint_update=p['ckpt_update'], checkpoint_step=p['ckpt_step'], committed_steps=self.committed(),
                  logged_step=max(log['steps']), restored_this_launch=log['setup']['restored'], launch=self.launch, n=n,
                  slice=self.slice, at=round(self.now()))
    if not self.bucket.put_once(f'{self.out}/STOP-{seq}.json', json.dumps(intent) + '\n'):
      raise Fail('another_leader', f'STOP-{seq}.json was created by another launch of this run at this moment; this launch issues no stop')
    self.mark(f'stop-{n}.json', seq=seq)
    trainer.kill()
    log = parse_log(trainer.text())
    self.upload('pre', log, log['setup']['restored'], sent)   # what it logged until then
    self.write_pre(seq, log)
    self.wait_for(f'stopped-{n}', ACK_WAIT_S, 'workers_not_stopped')
    acks = {u.rsplit('/', 1)[1] for u in self.bucket.ls(f'{self.out}/stop-{seq}/')}
    missing = [k for k in range(p['hosts']) if f'pre-w{k}.json' not in acks]
    if missing:
      raise Fail('workers_not_stopped', f'no durable stop record (stop-{seq}/pre-w<k>.json) from workers {missing}')
    self.bucket.put_once(f'{self.out}/STOPPED-{seq}.json', json.dumps(dict(
        intent, logged_step=max(log['steps']), workers=p['hosts'], at=round(self.now()),
        total_weights={str(s): v['total_weights'] for s, v in sorted(log['steps'].items()) if s > p['ckpt_step']})) + '\n')
    self.phase(phase='stopped_for_resume', launch=n, seq=seq, checkpoint_update=p['ckpt_update'], logged_step=max(log['steps']))

  def close_resume(self, n, seq, log):
    """RESUMED.json once every worker has written its comparison for stop `seq`; False until they all have."""
    p = self.p
    recs = {}
    for line in (self.bucket.cat(f'{self.out}/stop-{seq}/post-w*.json') or '').splitlines():
      r = json.loads(line)
      recs[r['worker']] = r
    if set(recs) != set(range(p['hosts'])):
      return False
    bad = sorted(k for k, r in recs.items() if r['compared'] < 1 or r['matched'] != r['compared']
                 or r['restored_update'] != p['ckpt_update'] or r['skipped_microbatches'] != p['ckpt_step'])
    if bad:
      raise Fail('resume_data_differs', f'workers {bad}: restored update, skipped microbatches or data digests are not the stop\'s')
    self.bucket.put_once(f'{self.out}/RESUMED.json', json.dumps(dict(
        stop_seq=seq, restored_update=log['setup']['restored'], restored_microbatches=log['setup']['restored'] * p['mpu'],
        skipped_microbatches=log['skipped'], workers=len(recs), digest_compared=sum(r['compared'] for r in recs.values()),
        digest_matched=sum(r['matched'] for r in recs.values()), launch=self.launch, n=n, slice=self.slice,
        at=round(self.now()))) + '\n')
    self.phase(phase='resumed', launch=n, seq=seq, restored_update=log['setup']['restored'], workers=len(recs))
    return True

  def one_launch(self, n):   # pylint: disable=too-many-branches,too-many-statements
    """'stopped' (the deliberate stop was executed) or 'finished' (the last update is done and acknowledged)."""
    p = self.p
    state = self.gate_state()
    seq = max(state['executed']) if state['executed'] else None
    # pre: a deliberate stop is still owed. resume: this launch is the deliberate resume of executed stop `seq`.
    phase = 'post' if state['resumed'] else 'resume' if seq else 'pre'
    done = self.committed()
    expect = max(done) // p['mpu'] if done else 0
    if phase == 'resume' and expect != p['ckpt_update']:
      raise Fail(f'resume_restored_{expect}', f"stop {seq} was executed, but the latest committed checkpoint is update {expect}: the "
                                              f"relaunch cannot restore update {p['ckpt_update']}")
    if phase == 'pre' and expect > p['ckpt_update']:
      raise Fail('later_checkpoint_committed', f"update {expect} is committed and no deliberate stop was executed: a resume can no "
                                               f"longer restore update {p['ckpt_update']}")
    self.mark(f'go-{n}.json', plan_id=self.plan_id, phase=phase, expect_restore=expect, **({'resume_of': seq} if phase == 'resume' else {}))
    trainer = self.start(n)
    self.phase(phase='train', launch=n, part=phase, committed='/'.join(map(str, done)) or 'none')
    seen, sent, shown, own, closed, t_setup = False, set(), -1, phase != 'resume', phase != 'resume', None
    while True:
      self.sleep(POLL_S if phase == 'post' else STOP_POLL_S)
      rc = trainer.poll()
      text = trainer.text()
      log = parse_log(text)
      try:
        if log['setup'] and not seen:
          seen, t_setup = True, self.now()
          self.on_setup(n, phase, log, expect)
        if seen:
          self.check_images(log)
        # The deliberate stop comes before anything slower: as soon as the checkpoint is committed and one microbatch
        # after it is logged (the comparison across the resume needs one), whatever update the trainers are in.
        if rc is None and seen and phase == 'pre' and max(log['steps'], default=0) > p['ckpt_step'] and p['ckpt_step'] in self.committed():
          self.deliberate_stop(n, trainer, log, state['intents'], sent)
          return 'stopped'
        if seen and not own:
          own = self.resume_record(seq, log, rc)
        if own and not closed:
          closed = self.close_resume(n, seq, log)
          if not closed and (rc is not None or self.now() - t_setup > RESUME_WAIT_S):
            raise Fail('workers_not_resumed', f'not every worker recorded its data comparison for stop {seq} (stop-{seq}/post-w<k>.json)')
        if seen:
          self.upload('pre' if phase == 'pre' else 'post', log, log['setup']['restored'], sent)
      except Settled:
        trainer.kill()
        raise
      except Fail as e:
        self.publish_fail(n, e.reason, e.detail)
        trainer.kill()
        raise
      self.abort_if_failed(self.names(), trainer)
      at = max(log['steps'], default=0)
      if at != shown:
        shown = at
        self.phase(phase='train', launch=n, part=phase, update=at // p['mpu'], of=p['updates'],
                   loss=log['steps'][at]['loss'] if at else 'na', sec=log['steps'][at]['seconds'] if at else 'na')
      if rc is None:
        continue
      if rc != 0:
        self.publish_fail(n, *classify_failure(text, rc))
        raise Settled(*self.settle())
      reached = max(at, log['setup']['restored'] * p['mpu'] if seen else 0)   # restored at the end: nothing left to run
      if not seen or reached < p['steps']:
        why = ('trainer_ended_early', f"the trainer exited 0 at trainer step {reached} of {p['steps']}")
      elif phase == 'pre':
        why = ('no_deliberate_resume', f"training ended without a deliberate stop (was the update-{p['ckpt_update']} checkpoint "
                                       'ever committed?)')
      elif not closed:
        why = ('workers_not_resumed', f'training ended before every worker recorded its data comparison for stop {seq}')
      else:
        self.mark(f'end-{n}.json', steps=p['steps'])
        self.wait_for(f'finished-{n}', ACK_WAIT_S, 'workers_not_finished')
        return 'finished'
      self.publish_fail(n, *why)
      raise Fail(*why)

  def finish(self, extra=()):
    """The result from the bucket: the committed last checkpoint, the records, the stop and resume records."""
    p = self.p
    final = f"{self.ckpt_root}/{p['steps']}"
    done = self.committed()
    items = {u.rstrip('/').rsplit('/', 1)[1] for u in self.bucket.ls(f'{final}/')}
    if p['steps'] not in done or not {'model_params', 'optimizer_state', '_CHECKPOINT_METADATA'} <= items:
      raise Fail('final_checkpoint', f"{final}: committed steps {done}, holds {sorted(items)}")
    pre, post = {}, {}
    for line in (self.bucket.cat(f'{self.out}/records/*.json') or '').splitlines():
      rec = json.loads(line)
      (pre if rec['phase'] == 'pre' else post).setdefault(rec['update'], rec)
    state = self.gate_state()
    stopped = self.read(f"STOPPED-{max(state['executed'])}.json") if state['executed'] else None
    tokens = ['role=trainer'] + summarize(p, pre, post, stopped, self.read('RESUMED.json'), self.expected)
    tokens += [f'ckpt={final}', f'ckpt_gib={self.bucket.du(final) / 2**30:.1f}', f"checkpoints={'/'.join(map(str, done))}",
               f"launches={len(self.bucket.ls(f'{self.out}/launches/'))}", f"acc={p['acc']}"] + list(extra) + self.extra
    self.bucket.put_once(f'{self.out}/DONE.json', json.dumps(dict(
        tokens=tokens, final_checkpoint=final, plan_id=self.plan_id, plan={k: v for k, v in p.items() if k != 'layout_json'},
        slice=self.slice, at=round(self.now()))) + '\n')
    return self.stored_done()   # an earlier attempt's, if one was there first

  def run(self):
    stored = self.stored_done()
    if stored is not None:
      return stored + ['result=stored']
    self.phase(phase='wait_for_workers', workers=self.p['hosts'])
    self.wait_for('ready', READY_WAIT_S, 'workers_not_ready')
    try:
      self.check_ready_plans()
      if self.p['steps'] in self.committed():
        # an earlier attempt committed the last checkpoint and was lost before its result was recorded: nothing to train
        self.phase(phase='finished_earlier', checkpoint=self.p['steps'])
        self.mark('end-0.json', steps=self.p['steps'], finished_earlier=True)
        self.wait_for('finished-0', ACK_WAIT_S, 'workers_not_finished')
        return self.finish(['finished=from_records']) + [f'wall_s={round(self.now() - self.t0)}']
      for n in (1, 2):
        if self.one_launch(n) == 'finished':
          return self.finish() + [f'wall_s={round(self.now() - self.t0)}']
      raise Fail('resume_bookkeeping', 'two launches ended in a deliberate stop')
    except Settled:
      raise
    except Fail as e:
      self.publish_fail(0, e.reason, e.detail)   # so workers still waiting for a go, a stop or an end stop too
      raise
    except BucketError as e:
      self.publish_fail(0, 'bucket', str(e))
      raise


# ---- command line -------------------------------------------------------------------------------------------------------
def write_result(prefix, status, lines):
  Path(f'{prefix}.tokens').write_text('\n'.join(str(l).replace('\n', ' ') for l in lines) + '\n')
  Path(f'{prefix}.status').write_text(status + '\n')


def file_sha256(path):
  digest = hashlib.sha256()
  with open(path, 'rb') as f:
    for block in iter(lambda: f.read(1 << 22), b''):
      digest.update(block)
  return digest.hexdigest()


def main(argv=None):   # pylint: disable=too-many-locals,too-many-statements
  argv = sys.argv[1:] if argv is None else argv
  if argv and argv[0] == 'plan':
    recipe, report = json.loads(Path(argv[1]).read_text()), json.loads(Path(argv[2]).read_text())
    try:
      p = plan(recipe, argv[3], int(argv[4]), int(argv[5]), report['rows_out'], argv[6] if len(argv) > 6 and argv[6] else None)
    except Fail as e:
      print(f'{e.reason} {e.detail}')
      return 2
    print(json.dumps({k: v for k, v in p.items() if k != 'layout_json'}, sort_keys=True))
    return 0
  ap = argparse.ArgumentParser()
  for name in ('recipe', 'report', 'acc', 'hosts', 'chips', 'worker', 'slice', 'launch', 'run', 'out', 'files', 'work', 'py',
               'maxtext', 'snapshot', 'data-dir', 'base-items', 'result'):
    ap.add_argument(f'--{name}', required=True)
  ap.add_argument('--max-updates', default='')
  ap.add_argument('--preflight', default='')
  ap.add_argument('--jax-cache', default='')
  a = ap.parse_args(argv[1:] if argv and argv[0] == 'run' else argv)
  recipe, report = json.loads(Path(a.recipe).read_text()), json.loads(Path(a.report).read_text())
  try:
    p = plan(recipe, a.acc, int(a.hosts), int(a.chips), report['rows_out'], a.max_updates or None)
  except Fail as e:
    write_result(a.result, 'fail', [e.reason, e.detail])
    return 1
  pid = plan_id(p, file_sha256(a.recipe), file_sha256(a.report), a.base_items)
  run_dir = Path(a.work) / f'run-{a.launch}'
  run_dir.mkdir(parents=True, exist_ok=True)
  paths = dict(config=f'{a.maxtext}/src/maxtext/configs/post_train/sft.yml', tokenizer=a.snapshot,
               chat_template=f'{a.files}/prompts/chat_template.jinja', train_files=f'{a.data_dir}/train-*.parquet',
               base_items=a.base_items, out=a.out, jax_cache=a.jax_cache or f'{a.work}/jax-cache', worker=f'{a.files}/worker',
               maxtext=a.maxtext, run_dir=str(run_dir), data_dir=a.data_dir, recipe=a.recipe, report=a.report)
  args = maxtext_argv(recipe, p, paths)
  # this step's environment without what would redirect JAX, Python or MaxText (it reads M_<SETTING> variables as
  # overrides). S0_RUN stays in it: the driver's stop finds a run's processes by that variable (slice_stop.sh)
  keep = {k: v for k, v in os.environ.items() if not k.startswith(('TPU_', 'JAX_', 'XLA_', 'CLOUD_TPU', 'PYTHON', 'M_'))}
  set_here = worker_env(recipe, p, paths, a.worker, a.run)
  env = dict(keep, **set_here)
  (run_dir / f'command-worker-{a.worker}.json').write_text(json.dumps(dict(argv=args, env=set_here, plan_id=pid), indent=1) + '\n')

  def start(n):
    found = clear_stale_trainers(a.run, a.worker)   # none of an earlier launch may write the same checkpoint prefix
    if found:
      print(f"S0_PHASE step=sft phase=stale_trainers_stopped pids={'/'.join(map(str, found))}", flush=True)
    subprocess.run(['bash', '-c', f'. "{a.files}/host/common.sh"; s0_tpu_unlock'], check=False, capture_output=True,
                   env=dict(os.environ, S0_RUN=a.run))
    w = a.worker
    cmd = [a.py, f'{a.files}/worker/tracked.py', '--log', str(run_dir / f'worker-{w}.launch{n}.log'), '--status',
           str(run_dir / f'tracked-{w}.json'), '--progress', str(run_dir / f'progress-worker-{w}.json'), '--run-id',
           f'{a.launch}-{n}', '--experiment', a.run, '--worker', str(w), '--', a.py, '-u', f'{a.files}/worker/run_sft.py'] + args
    return Trainer(cmd, env, str(run_dir), run_dir / f'worker-{w}.launch{n}.log')

  def on_signal(signum, _frame):   # the step is being stopped (its time limit, or the driver): take the trainer along,
    for trainer in ACTIVE:         # which sits in a process group of its own
      trainer.kill(wait=15)
    os._exit(128 + signum)         # pylint: disable=protected-access
  for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(sig, on_signal)

  common = (p, pid, a.out, a.launch, a.slice, a.worker, Bucket(), start)
  if int(a.worker) == 0:
    pre = json.loads(Path(a.preflight).read_text()) if a.preflight else {}
    role = Leader(*common, expected=pre.get('expected_total_weights'), extra=pre.get('tokens', []))
  else:
    role = Follower(*common)
  try:
    write_result(a.result, 'done', role.run())
    return 0
  except Fail as e:
    write_result(a.result, 'fail', [e.reason, e.detail])
  except BucketError as e:
    write_result(a.result, 'fail', ['bucket', str(e)])
  finally:   # whatever happened, no trainer outlives this script
    for trainer in ACTIVE:
      if trainer.poll() is None:
        trainer.kill()
  return 1


if __name__ == '__main__':
  sys.path.insert(0, str(Path(__file__).resolve().parent))
  sys.exit(main())
