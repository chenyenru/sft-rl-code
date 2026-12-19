"""Step `sft`: plan, launch and bookkeeping of the image SFT gate on one multi-host slice (system python3, standard
library only; started by host/sft.sh on EVERY worker with `python3 -I`).

    sft_run.py plan  RECIPE.json REPORT.json ACC HOSTS CHIPS [MAX_UPDATES]     -> the plan as one JSON line (exit 2: refused)
    sft_run.py run   --recipe ... (see main)                                    -> S0_PHASE lines; RESULT.status / .tokens
    sft_run.py recipe BASE.json --lr LR --max-prompt P --max-response R --min-updates M --checkpoints-per-epoch K
                     [--keep-extra E] [--max-updates N] [--train-vision-encoder] -> a profile's recipe (host/psft.sh)

Profile SFT (host/psft.sh; a recipe from `recipe`, whose gate has "deliberate_resume": false): the same launch,
agreement and bookkeeping without the deliberate stop and resume. A checkpoint every ceil(updates / K) updates and at
the end; the trainer keeps that many plus E (none is ever deleted by the plan); every launch is an ordinary restore of
the latest committed checkpoint (after a preemption, a new slice resumes there). Worker 0 lists the committed
checkpoints at least every CKPT_POLL_S and records each planned one create-once as OUT/committed/u<update>.json (its
path, trainer step, the plan's hash), after checking it holds model_params and _CHECKPOINT_METADATA, and names the
recorded updates in its phase lines with the plan (committed=482/964 mpu=1 planned=482/964/1446/1926), which the driver
keeps for the auto-eval. A trainer that
completes no microbatch for --stall-s seconds (--first-step-s from the launch to its first one) fails the step
(trainer_stalled): with no deliberate stop the hang guard is this, not the step's limit. With --train-vision-encoder the
vision encoder trains too (derive_recipe); the plan and PLAN.json name it (vision_encoder=trained|frozen), and the
overlay worker checks MaxText's resolved settings against it (SFT_VISION_ENCODER).

W&B (profile SFT only: --wandb-project and --wandb-run, which host/psft.sh passes; user 2026-12-13 'launch all three now.
remember to have wandb logging'), the OLMicro RL hosts' pattern (experiments/olmicro/label-budget/rl/rl_host.sh): worker
0 reads the key object olmicro-secrets/wandb-api-key of the bucket its checkpoints go to (--out's, so this region's;
uploaded by the user, never written here) with gcloud storage cat (HTTP logging off, no input, 60 s at most, its error
output discarded). The key goes into worker 0's trainer environment alone: not into this process's environment, the
command record (command-worker-<k>.json), a command line, a phase line or a log. W&B runs online there only when that
read succeeded, offline otherwise; every other worker runs it offline and never reads the key (Tunix creates its W&B run
on JAX process 0 only; worker/run_sft.py drops the key on any other process). One W&B run per train prefix: WANDB_RUN_ID
is --wandb-run (host/psft.sh: <run>-<train key>-<region>, sanitized as rl_host.sh does) with WANDB_RESUME=allow, so every
later launch (a preemption, a new slice) continues it; updates replayed after a restore appear twice there. Console
capture, system stats, host metadata and the package list are off. Without the options (the gate's sft step) the
trainer's W&B settings are exactly as before: offline, project vero26b-stage0. Inherited WANDB_* variables never reach a
trainer.

What it runs: worker/run_sft.py (the overlay copy of the E4B worker) through worker/tracked.py, one process per worker,
all workers together (multi-controller JAX), as a child of this script in the step's own session.

The plan (plan()): the layout is chosen by the accelerator from the recipe's "layouts" (an accelerator without one is
refused); updates = rows // global batch, at least gate.min_updates; a checkpoint every gate.checkpoint_every updates
and at the end, all kept. Everything is counted in optimizer updates; a trainer step is a microbatch, and an update is
`mpu` of them (the layout's MultiSteps factor: global batch / micro-batch).

One deliberate resume. As soon as the first checkpoint (update gate.checkpoint_every) is committed (and worker 0's
trainer has loaded the microbatch after it, which it does right after the save), worker 0 issues the stop, whatever
update the trainers are in, before any other bucket call; the identical command is then started again and must
restore that checkpoint's update. The stop cannot wait for a later update: Tunix logs "completed step: N" only after
step N+1 was dispatched, and every second of delay narrows the window before the next checkpoint.
The stop's order: stop-<n>.json carries worker 0's wall time when it was written. Every other worker sees it, waits
(while its trainer runs) until the trainer has loaded the first microbatch after the checkpoint, stops it if it still
runs (TERM, then KILL, to the process group, confirmed gone) and acknowledges: whether its trainer had ended before the
marker's time (by the trainer's exit time, which a watcher thread records; a trainer still running once its worker saw
the marker ended after it), whether the group is gone, the exit status. Worker 0 stops its own trainer after the
acknowledgements (LEADER_KILL_S at most). In a multi-host JAX job the other processes usually abort once one is
stopped: a trainer that ends by itself AFTER the marker, with any exit code, is part of a clean stop. A clean stop is:
the checkpoint committed before the marker, no trainer ended before it (a crash before the marker fails the step), every
process group gone afterwards and no later checkpoint committed.

Workers coordinate through create-once objects in the region's bucket (this script deletes and overwrites nothing):
  OUT = $S0_RUN_PREFIX/sft/<step key>             MaxText base_output_directory; checkpoints in OUT/train/checkpoints/<step>
  OUT/ctl/<attempt id>-<slice>/                   this launch of the step only (the driver's S0_ATTEMPT names it):
      ready-w<k>.json     worker k has its inputs; carries the hash of the plan it computed
      go-<n>.json         worker 0: start the trainer now; carries the plan hash (a worker with another refuses) and,
                          for the deliberate resume, which stop it resumes
      stop-<n>.json       worker 0: stop the trainer (the deliberate stop)
      stopped-<n>-w<k>.json   k's acknowledgement: whether its trainer had ended before the marker's time, whether its
                          process group is gone, the exit status and exit time
      end-<n>.json        worker 0: its trainer exited 0 at the last step        finished-<n>-w<k>.json  k's trainer ended, rc 0
      fail-<n>-w<k>.json  worker k's trainer failed, or worker 0 failed the gate: every worker stops and fails
  OUT/STOP-<seq>.json     stop number <seq> reserved by one launch, before its trainers start. Only that launch may stop
                          and record stop <seq>; a launch that finds the number taken fails (`another_leader`)
  OUT/stop-<seq>/pre-w<k>.json    worker k, when stopped: digest and loss-counted target count of every microbatch it
                          loaded after the checkpoint
  OUT/STOPPED-<seq>.json  the stop was EXECUTED: written only after every worker acknowledged that its trainer had not
                          ended before the marker and its process group is gone. A reserved number without this record
                          (the slice was lost in between) counts for nothing: the next launch is an ordinary restore
  OUT/stop-<seq>/post-<attempt id>-<n>-w<k>.json   worker k, in the relaunch: restored update, skipped microbatches,
                          digests compared; named by the launch, so records of different launches never mix
  OUT/RESUMED.json        the deliberate resume: the first launch after STOPPED-<seq>.json restored the checkpoint's
                          update on every worker, each skipped that many microbatches (> 0) and reloaded the same data,
                          all in that one launch
  OUT/records/<pre|post>-u<update>.json   worker 0, per finished update: loss, per-microbatch seconds and total_weights,
                          chip memory. pre = before the deliberate resume, post = from it on
  OUT/launches/<attempt id>-<n>.json      every start of the trainer: the update it restored
  OUT/DONE.json           the result tokens and the plan hash, written after the last checkpoint is committed, the
                          checks passed and every worker acknowledged the end. Honoured later only for the same plan
A later attempt on a new slice (after a preemption at any point) reads these: the trainer restores the latest committed
checkpoint by itself, the STOPPED / RESUMED records say whether the deliberate resume is still owed, and the records
give the first update's loss and the pre-stop data even though the slice that measured them is gone. If the last
checkpoint is already committed and only DONE.json is missing, nothing is trained, and the result is made from the
records (`finished=from_records`) ONLY when the launch that trained the last update left its proof: worker 0's
end-<n>.json and every other worker's finished-<n>-w<k>.json with rc 0, and the record of the last update. Otherwise
the step fails (`final_unverified`): a committed checkpoint alone does not show that every worker finished cleanly.

Same data across the resume, three ways: every worker's SHA-256 over its own inputs, targets, positions, segmentation
and images of each microbatch it loaded both before the stop and after the resume (the overlay worker's
SFT_BATCH_DIGEST lines); the total_weights of those microbatches, before the stop as MaxText logged it or as the
workers counted it in the batch (+ the placeholder constant), after the resume as MaxText logged it; and every logged
total_weights against the parquet's own count for that microbatch plus the layout's constant placeholder-row
inflation. A difference in any of them, or nothing to compare, fails the step. Every loaded microbatch must carry real
images (the overlay worker's SFT_IMAGE_CHECK line for each one).

Before a trainer starts, a trainer of an earlier launch of this run still alive on the worker is stopped (it would write
the same checkpoint prefix); if it survives, the step fails. It is found by its command line (base_output_directory=OUT),
never by its environment. A step replayed after a lost save is safe for the same reason: Orbax treats a step prefix
without commit_success.txt as unfinished and replaces it when that step is saved again, so no other writer may be left.

Failures (never infra=1): `oom` (a trainer log shows RESOURCE_EXHAUSTED / out of memory), `nonfinite_loss`,
`images_missing` (a batch without a real image), `image_check_missing`, `resume_restored_<n>` (the relaunch restored
another update, e.g. a later checkpoint was already committed), `resume_data_skip`, `resume_data_differs`,
`resume_data_unchecked`, `data_count_differs`, `plan_mismatch`, `another_leader`, `stale_trainer`, `stop_unclean` (a
trainer had ended before the stop marker was written), `trainer_not_stopped` (its process group survived the kill),
`final_unverified`, `workers_not_stopped` / `_resumed` / `_finished` (an acknowledgement did not arrive by its
deadline, counted in elapsed time), otherwise the trainer's last error line. One worker's failure marker makes every
worker fail with the same reason (an out-of-memory report wins).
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
import threading
import time

POLL_S = 10
STOP_POLL_S = 5          # every worker's poll in a launch that owes the deliberate stop: it must come well before the
                         # next checkpoint
ACK_POLL_S = 2           # worker 0's poll for the stop's acknowledgements
LEADER_KILL_S = 60       # worker 0 stops its own trainer at the latest this long after the stop marker
DIGEST_WAIT_S = 30       # a worker that sees the stop waits at most this long for its first microbatch after the checkpoint
READY_WAIT_S = 1800      # worker 0 waits this long for every worker's ready record
GO_WAIT_S = 5400         # a worker waits this long for worker 0's go (its CPU preflight comes first)
ACK_WAIT_S = 900         # worker 0 waits this long for every worker to acknowledge a stop or the end
RESUME_WAIT_S = 1800     # ... and, after its own trainer restored, for every worker's data comparison
VERDICT_WAIT_S = 1800    # a worker whose trainer ended cleanly waits this long for worker 0's stop or end
END_GRACE_S = 300        # after worker 0's end, a worker's own trainer has this long to exit
SETTLE_S = 45            # after a failure: time for every worker's failure marker to arrive before the reason is chosen
KILL_WAIT_S = 30         # every deadline above is elapsed time (now()), never a count of sleeps
STALL_S = 3600           # profile runs: no microbatch completed for this long while the trainer runs: trainer_stalled
FIRST_STEP_S = 3 * 3600  # ... and from a launch to its first completed microbatch (restore, compile, the data skip)
CKPT_POLL_S = 60         # profile runs: worker 0 lists the committed checkpoints at most this often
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
  if gate.get('max_updates'):
    updates = min(updates, int(gate['max_updates']))
  if max_updates:
    updates = min(updates, int(max_updates))
  if updates < gate['min_updates']:
    raise Fail('too_few_rows', f"{rows} rows give {updates} updates of {batch}; the gate needs {gate['min_updates']}")
  deliberate = gate.get('deliberate_resume', True)   # a profile's recipe (`recipe`) turns the deliberate stop off
  every = gate['checkpoint_every'] if 'checkpoint_every' in gate else -(-updates // int(gate['checkpoints_per_epoch']))
  if not 0 < every or (deliberate and updates < 2 * every):   # the stop is made between the first checkpoint and the second
    raise Fail('bad_gate', f'a checkpoint every {every} updates and {updates} updates: the gate needs two checkpoint periods')
  mpu = batch // micro
  checkpoints = sorted(set(range(every, updates + 1, every)) | {updates})
  out = dict(acc=acc, hosts=hosts, chips=chips, rows=rows, layout=layout['name'], layout_json=layout, global_batch=batch,
             micro=micro, mpu=mpu, load_rows=load, placeholder_rows=load - micro, rows_per_host=load // hosts,
             real_hosts=micro // (load // hosts), tw_inflation=(load - micro) * recipe['max_length'],
             max_length=recipe['max_length'], updates=updates, steps=updates * mpu, checkpoint_every=every,
             ckpt_update=every, ckpt_step=every * mpu, checkpoint_updates=checkpoints, keep=len(checkpoints),
             lr=recipe['learning_rate'], image_size=recipe['image_size'])
  if not deliberate:   # (only then: the gate's plan, and so its plan hash, is what it was)
    out.update(deliberate=False, keep=len(checkpoints) + int(gate.get('keep_extra', 0)), vision_encoder=vision_mode(recipe))
  return out


# A trained vision encoder (a profile's sft.train_vision_encoder): MaxText's stop_gradient on the encoder output is off,
# and each encoder block is rematerialized under this policy (the fork's per-block remat, gemma4_vision.vit_remat_policy;
# "full" as the decoder's remat_policy: the encoder runs in float32 with dot-product attention, so without remat every
# block's attention weights over all 2,520 patches of an image would be kept for the backward).
VISION_REMAT = 'full'


def recipe_args(recipe):
  """{MaxText setting: value} of a recipe's maxtext_args; a setting given twice is refused."""
  names = [a.split('=', 1)[0] for a in recipe['maxtext_args']]
  if len(names) != len(set(names)):
    raise Fail('bad_profile', f'the recipe sets {sorted({n for n in names if names.count(n) > 1})} more than once')
  return dict(a.split('=', 1) for a in recipe['maxtext_args'])


def vision_mode(recipe):
  """'frozen' or 'trained': the recipe's freeze_vision_encoder_params (it must say true or false)."""
  value = recipe_args(recipe).get('freeze_vision_encoder_params')
  if value not in ('true', 'false'):
    raise Fail('bad_profile', f'the recipe sets freeze_vision_encoder_params to {value!r}, not true or false')
  return 'frozen' if value == 'true' else 'trained'


def derive_recipe(base, lr, max_prompt, max_response, min_updates, checkpoints_per_epoch, keep_extra=0, max_updates=None,
                  train_vision_encoder=False):
  """A profile's recipe: the gate's (BASE: host/sft_recipe.json) with only these changed, so everything else (layouts,
  precision, Adam, MaxText arguments) is the gate's by construction: the learning rate (constant), the token caps and
  the training length (max_target_length), and a gate without the deliberate stop and resume, checkpointing every
  ceil(updates / checkpoints_per_epoch) updates and at the end. With train_vision_encoder the vision encoder trains
  with the language model, at the same learning rate: freeze_vision_encoder_params=false and the encoder's per-block
  remat (remat_policy_for_vit=VISION_REMAT, added; the gate recipe does not set it)."""
  if not (lr > 0 and max_prompt > 0 and max_response > 0 and min_updates > 0 and checkpoints_per_epoch > 0 and keep_extra >= 0):
    raise Fail('bad_profile', 'the learning rate, the caps, the minimum updates and checkpoints per epoch must be positive')
  out = json.loads(json.dumps(base))
  length = max_prompt + max_response
  over = {'learning_rate': repr(lr), 'max_target_length': str(length)}
  if train_vision_encoder:
    if vision_mode(base) != 'frozen' or 'remat_policy_for_vit' in recipe_args(base):
      raise Fail('bad_profile', 'the base recipe must freeze the vision encoder and leave remat_policy_for_vit unset')
    over['freeze_vision_encoder_params'] = 'false'
  if any(sum(a.split('=', 1)[0] == k for a in out['maxtext_args']) != 1 for k in over):
    raise Fail('bad_profile', f'the base recipe does not set each of {sorted(over)} exactly once')
  out['maxtext_args'] = [f"{a.split('=', 1)[0]}={over[a.split('=', 1)[0]]}" if a.split('=', 1)[0] in over else a
                         for a in out['maxtext_args']]
  changed = ['learning_rate', 'max_prompt_tokens', 'max_response_tokens', 'max_length', 'lr_schedule', 'gate',
             'maxtext_args:learning_rate', 'maxtext_args:max_target_length', 'title', 'status', 'experiment']
  vision = ''
  if train_vision_encoder:
    out['maxtext_args'].append(f'remat_policy_for_vit={VISION_REMAT}')
    out['vision_encoder_note'] = (f'the vision encoder trains with the language model at the same learning rate '
                                  f'(freeze_vision_encoder_params=false; user 2026-12-13: "no we want to train vision encoder"), '
                                  f'each encoder block rematerialized (remat_policy_for_vit={VISION_REMAT}: the fork\'s per-block remat)')
    changed += ['maxtext_args:freeze_vision_encoder_params', 'maxtext_args:remat_policy_for_vit', 'vision_encoder_note']
    vision = ', vision encoder trained'
  out.update(experiment=f"{base['experiment']}-profile", learning_rate=lr, max_prompt_tokens=max_prompt,
             max_response_tokens=max_response, max_length=length,
             lr_schedule=f'constant {lr!r}: MaxText cosine with warmup 0 and final fraction 1.0, counted in optimizer updates',
             title=f'Profile SFT from the gate recipe: constant LR {lr!r}, {length} tokens, no deliberate stop{vision}',
             status='derived by host/sft_run.py recipe from the gate recipe (host/sft_recipe.json); only the keys named in '
                    'derived_from.changed differ')
  out['gate'] = dict(deliberate_resume=False, min_updates=int(min_updates), checkpoints_per_epoch=int(checkpoints_per_epoch),
                     keep_extra=int(keep_extra), **({'max_updates': int(max_updates)} if max_updates else {}),
                     note='a checkpoint every ceil(updates / checkpoints_per_epoch) updates and at the end, all kept '
                          '(keep = their count + keep_extra); no deliberate stop: every launch restores the latest committed checkpoint')
  out['derived_from'] = dict(experiment=base['experiment'], changed=changed)
  return out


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


def worker_env(recipe, p, paths, worker, run, wandb=None):
  """The environment worker/run_sft.py reads (and MaxText / JAX), added to a cleaned copy of this process's. `wandb`
  (wandb_settings: a profile run's W&B, never its key) replaces the gate's offline W&B settings; without it they are
  the gate's, as before."""
  lay = {k: v for k, v in p['layout_json'].items() if k != 'note'}
  env = dict(PYTHONUNBUFFERED='1', JAX_PLATFORMS='tpu', NEW_MODEL_DESIGN='1', TOKENIZERS_PARALLELISM='false',
             HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONPATH=f"{paths['worker']}:{paths['maxtext']}/src",
             WANDB_MODE='offline', WANDB_SILENT='true', WANDB_DIR=paths['run_dir'], SFT_WANDB_PROJECT=WANDB_GATE_PROJECT,
             SFT_RUN_NAME=f'{run}-sft', SFT_DATA=paths['data_dir'], SFT_RUN_DIR=paths['run_dir'], SFT_LR=repr(p['lr']),
             SFT_EPOCHS='1', SFT_TRAIN_ROWS=str(p['rows']), SFT_LAYOUT=json.dumps(lay, sort_keys=True),
             SFT_CHECKPOINT_EVERY=str(p['checkpoint_every']), SFT_KEEP=str(p['keep']), SFT_SAVE_STEPS='',
             SFT_MAXTEXT_OVERRIDES='{}', SFT_MODEL_NAME=recipe['model_name'], SFT_WORKER=str(worker),
             SFT_RECIPE_PATH=paths['recipe'], SFT_PARQUET_REPORT=paths['report'], SFT_MAX_UPDATES=str(p['updates']),
             SFT_LOG_HBM='1', SFT_BATCH_DIGEST='1', SFT_REQUIRE_IMAGES='x'.join(map(str, p['image_size'])),
             SFT_VISION_ENCODER=vision_mode(recipe))
  if wandb:
    if 'WANDB_API_KEY' in wandb:
      raise ValueError('the W&B key never goes into the recorded settings')
    env.update(wandb)
  return env


# ---- W&B of a profile run (see the module docstring) ---------------------------------------------------------------------
WANDB_GATE_PROJECT = 'vero26b-stage0'        # the gate's: offline only (worker/run_sft.py refuses it online)
WANDB_KEY_OBJECT = 'olmicro-secrets/wandb-api-key'
WANDB_PROJECT = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}')
WANDB_KEY = re.compile(r'[!-~]{20,512}')     # one token of printable ASCII, 20 to 512 long; anything else is no key
# rl_host.sh's settings besides the key and the mode: one run resumed by every launch, W&B init waits at most ~60 s for
# the server (Tunix then trains without its W&B backend), console capture, system stats, host metadata and the package
# list off. SFT_WANDB_ALLOW_ONLINE: the launcher asked for this (worker/run_sft.py accepts online only with it)
WANDB_QUIET = dict(WANDB_RESUME='allow', WANDB_INIT_TIMEOUT='60', WANDB_CONSOLE='off', WANDB_X_DISABLE_STATS='true',
                   WANDB__DISABLE_STATS='true', WANDB__DISABLE_META='true', WANDB__SAVE_REQUIREMENTS='false')


def wandb_run_id(name):
  """rl_host.sh's WANDB_RUN_ID: every character but letters, digits, _ and - becomes -, at most 120."""
  return re.sub(r'[^A-Za-z0-9_-]', '-', name)[:120]


def wandb_settings(project, name, mode):
  """A profile run's W&B settings for every worker's trainer (never the key): `name` is its WANDB_RUN_ID and display
  name, resumed by every launch."""
  rid = wandb_run_id(name)
  return dict(WANDB_MODE=mode, SFT_WANDB_PROJECT=project, SFT_RUN_NAME=rid, WANDB_RUN_ID=rid, SFT_WANDB_ALLOW_ONLINE='1',
              **WANDB_QUIET)


def bucket_of(out):
  """The bucket of a gs:// checkpoint prefix (where this run trains, so this region's), or None."""
  m = re.fullmatch(r'gs://([a-z0-9][a-z0-9_.-]{1,61}[a-z0-9])/.+', out or '')
  return m.group(1) if m else None


def read_wandb_key(bucket, timeout=60):
  """W&B's API key: gs://<bucket>/olmicro-secrets/wandb-api-key with its whitespace removed, or '' when it cannot be read.
  gcloud storage cat, in a process group of its own, with HTTP logging off, no input (a prompt reads nothing), its error
  output discarded and no W&B variable in its environment; after `timeout` seconds its whole process group is killed
  and there is no key. A call that failed is no key even when it printed something, and so is anything but one token of
  20 to 512 printable ASCII characters (WANDB_KEY). The key is never printed, logged or written here."""
  if not bucket:
    return ''
  env = {k: v for k, v in os.environ.items() if not k.startswith('WANDB_')}
  env['CLOUDSDK_CORE_LOG_HTTP'] = 'false'
  try:
    # its own process group (as Trainer), not its own session: the driver's stop finds a step's processes by session
    proc = subprocess.Popen(['gcloud', 'storage', 'cat', f'gs://{bucket}/{WANDB_KEY_OBJECT}'], stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env,
                            preexec_fn=os.setpgrp)   # pylint: disable=subprocess-popen-preexec-fn
  except (OSError, ValueError):
    return ''
  try:
    out, _ = proc.communicate(timeout=timeout)
  except subprocess.TimeoutExpired:
    try:
      os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
      pass
    try:
      proc.communicate(timeout=10)
    except subprocess.TimeoutExpired:   # a descendant that left the group still holds the pipe: give up on it
      proc.kill()
    return ''
  if proc.returncode != 0:
    return ''
  key = out.decode('ascii', 'replace').strip()   # one token of printable ASCII: an error message is never a key
  return key if WANDB_KEY.fullmatch(key) else ''


def wandb_project_arg(value):
  """--wandb-project: a W&B project name, never the gate's."""
  if not WANDB_PROJECT.fullmatch(value) or value == WANDB_GATE_PROJECT:
    raise argparse.ArgumentTypeError(f'{value!r}: a W&B project name other than the gate\'s {WANDB_GATE_PROJECT}')
  return value


# ---- the trainer's log (pure) -----------------------------------------------------------------------------------------
SETUP = re.compile(r'SFT_SETUP_COMPLETE restored_optimizer_step=(\d+) updates=(\d+) mpu=(\d+)')
LISTS = ('committed', 'planned')   # update lists in a profile run's phase lines, read by the driver (note_checkpoints)


def list_token(name, ups, limit):
  """name=482/964 (none when empty), or name=long when the token would be longer than limit: the line that carries it
  cuts a token there (s0_done 400, s0_fail's extra tokens 200), and a cut list names a wrong update."""
  tok = f"{name}={'/'.join(map(str, ups)) or 'none'}"
  return tok if len(tok) <= limit else f'{name}=long'

PHASE_MAX = 290                    # remote_s0.sh status keeps 300 characters of a phase line
SKIPPED = re.compile(r'SFT_DATA_RESUMED skipped_microbatches=(\d+)')
STEP = re.compile(r'completed step: (\d+), seconds: ([0-9.eE+-]+)')
WEIGHTS = re.compile(r'total_weights: (\d+)')
LOSS = re.compile(r'(?<![A-Za-z_])loss: ([^,\s]+)')
UPDATE = re.compile(r'^optimizer_step=(\d+)/(\d+) loss=(\S+)', re.M)
HBM = re.compile(r'SFT_HBM update=(\d+) in_use_gb=(\S+) peak_gb=(\S+) limit_gb=(\S+)')
DIGEST = re.compile(r'SFT_BATCH_DIGEST microbatch=(\d+) rows=(\d+) weights=(\d+) images=(\d+) sha256=([0-9a-f]{64})')
IMAGES = re.compile(r'SFT_IMAGE_CHECK ok microbatch=(\d+) ')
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
  {microbatch: {sha256, rows, weights, images}} and the set of microbatches whose image check passed. A last line the
  trainer is still writing (no newline yet) is left out."""
  if text and not text.endswith('\n'):
    text = text[:text.rfind('\n') + 1]
  out = dict(setup=None, skipped=None, steps={}, updates={}, hbm={}, digests={}, image_checks=set())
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
    m = IMAGES.search(line)
    if m:
      out['image_checks'].add(int(m.group(1)))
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
  """(matched, compared, differing): total_weights of the microbatches after the checkpoint that were loaded before the
  deliberate stop against MaxText's logged total_weights of the same trainer steps after the resume. Two sources
  before the stop, each compared on its own: MaxText's logged value (records, and STOPPED-<seq>.json for an update the
  stop cut short), and the workers' own count of loss-counted targets in the batch they loaded (STOPPED-<seq>.json
  digest_weights, summed over every worker) plus the layout's placeholder constant. The stop comes right after the
  checkpoint, before MaxText logs any later step, so the second source is what is usually there."""
  sources = {}
  for rec in pre.values():
    for step, v in rec.get('steps', {}).items():
      if int(step) > p['ckpt_step'] and v.get('total_weights') is not None:
        sources.setdefault(int(step), {})['maxtext'] = v['total_weights']
  for step, w in ((stopped or {}).get('total_weights') or {}).items():
    if int(step) > p['ckpt_step'] and w is not None:
      sources.setdefault(int(step), {}).setdefault('maxtext', w)
  for m, w in ((stopped or {}).get('digest_weights') or {}).items():
    if int(m) > p['ckpt_step'] and w is not None:
      sources.setdefault(int(m), {})['workers'] = w + p['tw_inflation']
  after = {int(step): v['total_weights'] for rec in post.values() for step, v in rec.get('steps', {}).items()
           if v.get('total_weights') is not None}
  matched, compared, bad = 0, 0, []
  for step in sorted(sources):
    if step not in after:
      continue
    for source, w in sorted(sources[step].items()):
      compared += 1
      if w == after[step]:
        matched += 1
      else:
        bad.append(f'{step}:{w}!={after[step]}' + ('' if source == 'maxtext' else '(workers)'))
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
  if not p.get('deliberate', True):
    return summarize_profile(p, every, first, last, expected)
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
  digest_workers = resumed.get('digest_workers', p['hosts'])
  # the workers' own target counts sum over EVERY worker: when some aborted before their first digest, the comparison
  # can be empty (each logged total_weights is still checked against the parquet's count below)
  if compared < 1 and digest_workers == p['hosts']:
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
  # the update the trainers were in: that of the last microbatch any worker had loaded when stopped
  stop_update = (stopped.get('loaded_microbatch') or stopped.get('logged_step', p['ckpt_step'] + 1)) - 1
  stop_update = stop_update // p['mpu'] + 1
  tokens += [f"layout={p['layout']}", f"micro_batch={p['micro']}", f"mpu={p['mpu']}", f"load_rows={p['load_rows']}",
             f"stop_seq={stopped.get('seq')}", f'stop_update={stop_update}',
             f"restored_update={resumed['restored_update']}", f"resume_skipped_mb={resumed['skipped_microbatches']}",
             f'resume_tw_match={matched}/{compared}',
             f"resume_digest_match={resumed['digest_matched']}/{resumed['digest_compared']}",
             f"resume_digest_workers={resumed.get('digest_workers', p['hosts'])}/{p['hosts']}", f"resume_workers={resumed['workers']}",
             f"tw_inflation={p['tw_inflation']}", f'tw_data_match={dc[0]}/{dc[1]}' if dc else 'tw_data_match=na']
  return tokens


def summarize_profile(p, every, first, last, expected=None):
  """Result tokens of a profile run (no deliberate stop): the losses, speed, chip memory, the layout and the data check."""
  dc = data_check(every, expected, p)
  if dc and dc[2]:
    raise Fail('data_count_differs', f'{len(dc[2])} of {dc[1]} logged total_weights are not the parquet rows\' count '
                                     f'(step:logged!=expected+placeholder): ' + ' '.join(dc[2][:4]))
  steady = [sum(s['seconds'] for s in r['steps'].values()) for r in every if not r.get('first_of_launch')]
  micro = [s['seconds'] for r in every if not r.get('first_of_launch') for s in r['steps'].values()]
  tokens = [f"updates={p['updates']}", f"rows={p['rows']}", f"loss_first={first['loss']:.4f}", f"loss_last={last['loss']:.4f}",
            f"sec_per_update={statistics.median(steady):.1f}" if steady else 'sec_per_update=na',
            f"sec_per_update_mean={statistics.mean(steady):.1f}" if steady else 'sec_per_update_mean=na']
  if last['update'] != p['updates']:
    tokens.append(f"last_recorded_update={last['update']}")
  saves = [r['steps'][str(u * p['mpu'])]['seconds'] for r in every for u in p['checkpoint_updates'][:-1]
           if r['update'] == u and str(u * p['mpu']) in r['steps']]
  if saves and micro:   # the microbatch line that follows a checkpoint save carries the save's time
    tokens.append(f'ckpt_save_s={max(max(saves) - statistics.median(micro), 0):.0f}')
  peaks = [r['hbm'] for r in every if r.get('hbm')]
  if peaks:
    best = lambda key: '/'.join('na' if not vals else f'{max(vals):.1f}' for vals in  # noqa: E731
                                ([h[key][i] for h in peaks if i < len(h[key]) and h[key][i] is not None]
                                 for i in range(max(len(h[key]) for h in peaks))))
    tokens += [f"hbm_peak_gb={best('peak')}", f"hbm_in_use_gb={best('in_use')}", f"hbm_limit_gb={best('limit')}"]
  else:
    tokens.append('hbm_peak_gb=not_logged')
  launches = sorted({r.get('launch') for r in every if r.get('launch')})
  tokens += [f"layout={p['layout']}", f"micro_batch={p['micro']}", f"mpu={p['mpu']}", f"load_rows={p['load_rows']}",
             f"lr={p['lr']!r}", f"max_length={p['max_length']}", f"checkpoint_every={p['checkpoint_every']}",
             f"tw_inflation={p['tw_inflation']}", f'tw_data_match={dc[0]}/{dc[1]}' if dc else 'tw_data_match=na',
             f'record_launches={len(launches)}']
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
  session), its combined output in `log`. A watcher thread waits for the process and records when it ended (this
  VM's clock, time.time()), which the deliberate stop compares with the stop marker's time."""

  def __init__(self, argv, env, cwd, log):
    self.log, self.ended_at = Path(log), None
    ACTIVE.append(self)
    self.proc = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.STDOUT, preexec_fn=os.setpgrp)   # pylint: disable=subprocess-popen-preexec-fn
    self.watcher = threading.Thread(target=self._watch, daemon=True)
    self.watcher.start()

  def _watch(self):
    self.proc.wait()                 # it reaps the process; poll() reads the exit code once this returns
    self.ended_at = time.time()

  def poll(self):
    return self.proc.poll()

  def ended(self):
    """When the trainer process ended (time.time() on this VM), or None while it runs."""
    if self.proc.poll() is not None:
      self.watcher.join(timeout=5)
    return self.ended_at

  def text(self):
    try:
      return self.log.read_text(errors='replace')
    except OSError:
      return ''

  def kill(self, wait=KILL_WAIT_S):
    """TERM, then KILL, to the whole process group (tracked.py and the worker under it). True once no process of the
    group is left; False when one is still there `wait` seconds after the KILL (the caller decides what that means)."""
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
          return True
        time.sleep(1)
    self.proc.poll()
    try:
      os.killpg(self.proc.pid, 0)
    except ProcessLookupError:
      return True
    return False


def stale_trainers(out):
  """pids on this machine of a trainer that writes the checkpoint prefix `out`: worker/run_sft.py or worker/tracked.py
  on its command line together with the argument base_output_directory=<out> (tracked.py carries its child's arguments
  after `--`). Only command lines are read (no process's environment), as slice_stop.sh does; a process whose command
  line cannot be read is not counted."""
  want, found = f'base_output_directory={out}'.encode(), []
  for d in Path('/proc').iterdir():
    if not d.name.isdigit() or int(d.name) == os.getpid():
      continue
    try:
      cmd = (d / 'cmdline').read_bytes().split(b'\0')
    except OSError:
      continue
    if want in cmd and any(c.endswith((b'/worker/run_sft.py', b'/worker/tracked.py')) for c in cmd):
      found.append(int(d.name))
  return sorted(found)


def clear_stale_trainers(out, wait=10):
  """Before a trainer starts: a trainer of an earlier launch of this run still alive here would write the same
  checkpoint prefix (and a replayed step's save replaces an uncommitted prefix). It is stopped (TERM, then KILL).
  Returns the pids found; Fail when one survives."""
  found = stale_trainers(out)
  for sig in (signal.SIGTERM, signal.SIGKILL):
    left = stale_trainers(out)
    if not left:
      break
    for pid in left:
      try:
        os.kill(pid, sig)
      except OSError:
        pass
    for _ in range(wait * 2):
      if not stale_trainers(out):
        break
      time.sleep(0.5)
  left = stale_trainers(out)
  if left:
    raise Fail('stale_trainer', f'trainer processes of an earlier launch of this run are still alive on this worker: {left}')
  return found


# ---- the roles ----------------------------------------------------------------------------------------------------------
class Role:   # pylint: disable=too-many-instance-attributes
  """What worker 0 and the other workers share: the bucket names, phase lines, records, failure markers."""

  def __init__(self, p, pid, out, launch, slice_name, worker, bucket, start, sleep=time.sleep, now=time.time, say=print,
               wall=time.time, step_name='sft'):   # pylint: disable=too-many-arguments
    self.wall = wall   # the clock compared across workers (the stop marker's time against a trainer's exit time)
    self.step_name = step_name   # the step these phase lines belong to (sft; psft for a profile)
    self.p, self.plan_id, self.out, self.worker, self.bucket, self.start = p, pid, out.rstrip('/'), int(worker), bucket, start
    self.launch, self.slice = launch, slice_name
    self.ctl = f'{self.out}/ctl/{launch}-{slice_name}'
    self.ckpt_root = f'{self.out}/{RUN_NAME}/checkpoints'
    self.sleep, self.now, self.say = sleep, now, say
    self.t0 = now()

  def phase(self, **kv):
    vals = {k: re.sub(r'[^!-~]+', '_', str(v)) for k, v in kv.items()}
    # an update list the status read would cut (160 a value here, 300 a line there) is not shown at all: a cut list names
    # a wrong update. The driver's claim-end read of the records gives the whole list.
    for k in LISTS:
      if k in vals and len(vals[k]) > 160:
        vals[k] = 'long'
    # a profile run's phase line ends with end=1: the driver takes a list only from a line it knows whole
    tail = ' end=1' if not self.p.get('deliberate', True) else ''
    line = f'S0_PHASE step={self.step_name} ' + ' '.join(f'{k}={v[:160]}' for k, v in vals.items()) + tail
    if len(line) > PHASE_MAX:
      vals.update({k: 'long' for k in LISTS if k in vals})
      line = f'S0_PHASE step={self.step_name} ' + ' '.join(f'{k}={v[:160]}' for k, v in vals.items()) + tail
    self.say(line, flush=True)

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
      # a profile run's identity is its train prefix and schedule (PLAN.json): a launch that passes the plan check takes a
      # result of another launch that also passes it (a recipe title or launcher revision changes plan_id, not the run)
      plan = record.get('plan') or {}
      if self.p.get('deliberate', True) or any(plan.get(k) != self.p.get(k) for k in ('mpu', 'checkpoint_updates', 'updates')):
        raise Fail('stored_result_other_plan', f"DONE.json was written for plan {record.get('plan_id')}, this launch computed {self.plan_id}")
    return record['tokens']

  @staticmethod
  def ended_before(alive_when_seen, ended_at, marker_at):
    """Whether a trainer had ended before the stop marker was written: never when it was still running once its worker
    saw the marker; otherwise by its exit time against the marker's time (either unknown: yes, fail closed)."""
    if alive_when_seen:
      return False
    return ended_at is None or marker_at is None or ended_at < marker_at

  def stop_record(self, trainer, marker_at, alive_when_seen, killed, gone):
    """This worker's side of a stop: how and when its trainer ended, against the marker."""
    rc, ended_at = trainer.poll(), trainer.ended()
    return dict(ended_before_marker=self.ended_before(alive_when_seen, ended_at, marker_at), alive_when_seen=alive_when_seen,
                killed=killed, group_gone=bool(gone), rc=rc, ended_at=ended_at, marker_at=marker_at)

  def check_images(self, log):
    """The overlay worker asserts real images on EVERY batch it loads and prints SFT_IMAGE_CHECK ok for it before the
    batch's digest line: a loaded microbatch without that line, or training without any, fails the step."""
    missing = sorted((set(log['digests']) | set(log['steps'])) - log['image_checks'])   # loaded, and completed
    if missing:
      raise Fail('image_check_missing', f'microbatches {missing[:6] or "(all)"} were loaded without an SFT_IMAGE_CHECK ok line: '
                                        'the image assertion did not run on every batch')

  def write_pre(self, seq, log):
    """When stopped: this worker's digest and loss-counted target count of every microbatch it loaded after the
    checkpoint (what the resume must reload)."""
    after = {m: d for m, d in sorted(log['digests'].items()) if m > self.p['ckpt_step']}
    self.bucket.put_once(f'{self.out}/stop-{seq}/pre-w{self.worker}.json', json.dumps(dict(
        worker=self.worker, seq=seq, digests={str(m): d['sha256'] for m, d in after.items()},
        weights={str(m): d['weights'] for m, d in after.items()}, images={str(m): d['images'] for m, d in after.items()},
        launch=self.launch, slice=self.slice, at=round(self.now()))) + '\n')

  def post_name(self, seq, n, worker='*'):
    """The comparison records of THIS launch (attempt id and launch number) after stop `seq`."""
    return f'{self.out}/stop-{seq}/post-{self.launch}-{n}-w{worker}.json'

  def resume_record(self, seq, log, rc, n):
    """In launch n, the relaunch after stop `seq`: this worker restored the checkpoint's update, skipped that many
    microbatches and reloaded the microbatches it had loaded before the stop with the same digest. Writes this launch's
    stop-<seq>/post-<attempt>-<n>-w<k>.json and returns True; False while the trainer has not got that far; Fail
    otherwise."""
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
    if pre is None or pre.get('seq') != seq or (self.worker == 0 and not pre.get('digests')):
      raise Fail('resume_data_unchecked', f'worker {self.worker} has no digest of a microbatch after the checkpoint from before stop {seq}')
    # a worker whose trainer aborted (a peer was stopped) before its first digest has nothing to compare: compared=0
    before = pre.get('digests') or {}
    have = {str(m): d['sha256'] for m, d in log['digests'].items()}
    if not all(s in have for s in before):
      if rc is not None:
        raise Fail('resume_data_unchecked', 'the trainer ended before it reloaded the microbatches it ran before the stop')
      return False
    differ = sorted(int(s) for s in before if have[s] != before[s])
    self.bucket.put_once(self.post_name(seq, n, self.worker), json.dumps(dict(
        worker=self.worker, seq=seq, restored_update=r, skipped_microbatches=log['skipped'], compared=len(before),
        matched=len(before) - len(differ), differ=differ, stop_launch=pre.get('launch'), launch=self.launch, n=n,
        slice=self.slice, at=round(self.now()))) + '\n')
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
      t0 = self.now()
      while True:
        names = self.names()
        self.abort_if_failed(names)
        if n == 1 and 'end-0.json' in names:   # the last checkpoint was already committed: nothing to run
          self.mark(f'finished-0-w{self.worker}.json', rc=None)
          return tag + ['training=finished_earlier']
        if f'go-{n}.json' in names:
          break
        if self.now() - t0 >= GO_WAIT_S:
          raise Fail('no_go', f'worker 0 did not start launch {n} within {GO_WAIT_S}s')
        self.sleep(5)
      go = json.loads(self.bucket.cat(f'{self.ctl}/go-{n}.json'))
      if go.get('plan_id') != self.plan_id:
        why = f"worker 0 starts plan {go.get('plan_id')}, worker {self.worker} computed {self.plan_id}"
        self.publish_fail(n, 'plan_mismatch', why)
        raise Fail('plan_mismatch', why)
      trainer = self.start(n)
      self.phase(phase='train', launch=n, resume_of=go.get('resume_of', 'none'))
      outcome, restored = self.follow(n, trainer, go.get('resume_of'), go.get('phase'))
      if outcome == 'finished':
        return tag + [f'launches={n}', f'restored_update={restored}']
      n += 1

  def follow(self, n, trainer, seq, phase=None):   # pylint: disable=too-many-branches
    """('stopped' | 'finished', restored update): this worker's side of launch n. In a launch that owes the deliberate
    stop (phase 'pre') it polls every STOP_POLL_S, so the stop takes effect quickly."""
    p, seen, restored, resume_done, ended_at = self.p, False, None, seq is None, None
    try:
      while True:
        self.sleep(STOP_POLL_S if phase == 'pre' else POLL_S)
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
          resume_done = self.resume_record(seq, log, rc, n)
        if f'stop-{n}.json' in names:          # also when this trainer has already ended: its exit time decides
          return self.on_stop(n, trainer), restored
        if f'end-{n}.json' in names:
          t_end = self.now()                   # worker 0's trainer has ended: this one is at the same point
          while trainer.poll() is None and self.now() - t_end < END_GRACE_S:
            self.sleep(5)
          rc = trainer.poll()
          if rc is None:
            raise Fail('trainer_hung_at_end', f"worker 0's trainer finished; this worker's did not exit within {END_GRACE_S}s")
          if rc != 0:
            raise Fail(*classify_failure(trainer.text(), rc))
          final = parse_log(trainer.text())
          self.check_images(final)               # the last microbatches too, read after the trainer ended
          if not resume_done and not self.resume_record(seq, final, rc, n):
            raise Fail('resume_data_unchecked', 'training ended before this worker compared its data across the resume')
          self.mark(f'finished-{n}-w{self.worker}.json', rc=0)
          return 'finished', restored
        self.abort_if_failed(names, trainer)
        if rc is not None:                     # ended, and the listing made AFTER that showed no marker: it ended before it
          if rc != 0:                          # a crash before any stop is this worker's failure, never a stop
            raise Fail(*classify_failure(trainer.text(), rc))
          ended_at = self.now() if ended_at is None else ended_at
          if self.now() - ended_at >= VERDICT_WAIT_S:
            raise Fail('no_verdict', f'the trainer ended cleanly but worker 0 gave neither a stop nor an end for launch {n} in {VERDICT_WAIT_S}s')
    except Settled:
      trainer.kill()
      raise
    except Fail as e:
      self.publish_fail(n, e.reason, e.detail)
      trainer.kill()
      raise Settled(*self.settle()) from e

  def on_stop(self, n, trainer):
    """Worker 0's stop for launch n. Waits (DIGEST_WAIT_S at most, while the trainer runs) until the trainer has loaded
    the first microbatch after the checkpoint, stops it if it still runs (a trainer whose peer was stopped usually aborts
    by itself: that is fine), records this worker's digests durably, then acknowledges: whether its trainer had ended
    BEFORE the marker was written (its exit time against the marker's), whether its process group is gone, its exit
    status. A trainer that had ended before the marker fails the step (a crash keeps its own reason, otherwise
    stop_unclean), and so does a process group that survives the kill (trainer_not_stopped), after the acknowledgement."""
    stop = json.loads(self.bucket.cat(f'{self.ctl}/stop-{n}.json'))
    seq, marker_at, first, t0 = stop['seq'], stop.get('marker_at'), self.p['ckpt_step'] + 1, self.now()
    alive = trainer.poll() is None             # once this worker has seen the marker
    while trainer.poll() is None and first not in parse_log(trainer.text())['digests'] and self.now() - t0 < DIGEST_WAIT_S:
      self.sleep(1)
    killed = trainer.poll() is None
    gone = trainer.kill()
    text = trainer.text()
    self.check_images(parse_log(text))         # the final snapshot: every loaded or completed microbatch had its images
    rec = self.stop_record(trainer, marker_at, alive, killed, gone)
    self.write_pre(seq, parse_log(text))       # durable before the acknowledgement
    self.mark(f'stopped-{n}-w{self.worker}.json', seq=seq, **rec)
    if rec['ended_before_marker']:
      rc = rec['rc']
      reason, detail = classify_failure(text, rc) if rc not in (0, None) else ('stop_unclean', f'it had exited {rc}')
      raise Fail('stop_unclean' if reason == 'trainer_failed' else reason,
                 f'worker {self.worker}: the trainer had ended (rc {rc}) before the stop marker was written, so stop {seq} is not '
                 f'executed: {detail}')
    if not gone:
      raise Fail('trainer_not_stopped', f'worker {self.worker}: the trainer\'s process group is still there after TERM and KILL')
    self.phase(phase='stopped_for_resume', launch=n, seq=seq, killed=killed, rc=rec['rc'])
    return 'stopped'


class Leader(Role):
  """Worker 0: decides the launches, the deliberate stop and the result."""

  def __init__(self, *args, expected=None, extra=(), stall_s=STALL_S, first_step_s=FIRST_STEP_S, **kw):
    super().__init__(*args, **kw)
    self.expected, self.extra = expected, list(extra)
    self.stall_s, self.first_step_s = stall_s, first_step_s   # profile runs only (no deliberate stop)
    self.recorded_ckpts, self.ckpt_polled = set(), None        # profile runs: updates with a committed/ record
    self.plan_checked = False   # profile runs: PLAN.json written or matched; no committed/ record is written before

  def record_committed(self, force=False):
    """Profile runs: every planned checkpoint Orbax has committed gets a create-once record OUT/committed/u<update>.json
    (path, trainer step, the plan's hash) once its step folder holds model_params and _CHECKPOINT_METADATA. Lists at
    most every CKPT_POLL_S unless forced. Returns the recorded updates, sorted."""
    p = self.p
    if not p.get('deliberate', True) and not self.plan_checked:
      return sorted(self.recorded_ckpts)   # a launch whose plan is not (yet) the train prefix's writes no record
    if not force and self.ckpt_polled is not None and self.now() - self.ckpt_polled < CKPT_POLL_S:
      return sorted(self.recorded_ckpts)
    self.ckpt_polled = self.now()
    planned = {u * p['mpu']: u for u in p['checkpoint_updates']}
    for step in self.committed():
      u = planned.get(step)
      if u is None or u in self.recorded_ckpts:
        continue
      path = f'{self.ckpt_root}/{step}'
      items = {x.rstrip('/').rsplit('/', 1)[1] for x in self.bucket.ls(f'{path}/')}
      if not {'model_params', '_CHECKPOINT_METADATA', 'commit_success.txt'} <= items:
        continue   # committed but not (yet) listed whole: looked at again on the next listing
      self.bucket.put_once(f'{self.out}/committed/u{u:05d}.json', json.dumps(dict(
          update=u, step=step, path=path, plan_id=self.plan_id, lr=p['lr'], updates=p['updates'], mpu=p['mpu'],
          launch=self.launch, slice=self.slice, at=round(self.now()))) + '\n')
      rec = json.loads(self.bucket.cat(f'{self.out}/committed/u{u:05d}.json') or '{}')
      # the record's identity is the checkpoint (path, step, update x mpu), not plan_id: every launch that passes the plan
      # check (PLAN.json: train key and schedule) writes and accepts the same record
      if rec.get('path') != path or rec.get('step') != step or rec.get('update') != u or rec.get('mpu') != p['mpu']:
        raise Fail('checkpoint_record', f'committed/u{u:05d}.json names {rec.get("path")} step {rec.get("step")}, not {path}')
      self.recorded_ckpts.add(u)
    return sorted(self.recorded_ckpts)

  def write_plan(self):
    """Profile runs: OUT/PLAN.json, create-once at the first start under the train prefix: what pexport trusts for a
    checkpoint whose record is missing (its update planned, its step update x mpu), and for every checkpoint whether
    the vision encoder trained (vision_encoder: pexport's tower check follows it). A later launch whose plan differs
    in any of these stops (plan_record): one train prefix, one plan."""
    p = self.p
    want = dict(mpu=p['mpu'], planned=p['checkpoint_updates'], updates=p['updates'], train_key=self.out.rsplit('/', 1)[1],
                vision_encoder=p['vision_encoder'])
    self.bucket.put_once(f'{self.out}/PLAN.json', json.dumps(dict(want, plan_id=self.plan_id, at=round(self.now()))) + '\n')
    have = json.loads(self.bucket.cat(f'{self.out}/PLAN.json') or '{}')
    if {k: have.get(k) for k in want} != want:
      raise Fail('plan_record', f'PLAN.json names {({k: have.get(k) for k in want})}, this launch plans {want}')

  def committed(self):
    """Trainer steps whose checkpoint Orbax has committed (commit_success.txt is written last)."""
    steps = []
    for url in self.bucket.ls(f'{self.ckpt_root}/*/commit_success.txt'):
      m = re.search(r'/checkpoints/(\d+)/commit_success\.txt$', url)
      if m:
        steps.append(int(m.group(1)))
    return sorted(steps)

  def gate_state(self):
    """Reserved stop numbers (STOP-<seq>.json), executed stops (STOPPED-<seq>.json) and whether RESUMED.json exists."""
    names = {u.rstrip('/').rsplit('/', 1)[1] for u in self.bucket.ls(f'{self.out}/')}
    seqs = lambda kind: sorted(int(m.group(1)) for m in (re.fullmatch(rf'{kind}-(\d+)\.json', n) for n in names) if m)  # noqa: E731
    return dict(intents=seqs('STOP'), executed=seqs('STOPPED'), resumed='RESUMED.json' in names)

  def wait_for(self, kind, limit, what, since=None, trainer=None):
    """Every other worker's `<kind>-w<k>.json` in this launch's control objects, or Fail(what) once `limit` seconds of
    elapsed time (from `since`, default now) have passed."""
    t0, want = self.now() if since is None else since, {f'{kind}-w{k}.json' for k in range(1, self.p['hosts'])}
    while not want <= (names := self.names()):
      self.abort_if_failed(names, trainer)
      if self.now() - t0 >= limit:
        raise Fail(what, f'no {kind} record from {sorted(want - names)} after {limit}s')
      self.sleep(5)

  def records(self, pattern):
    """The JSON records matching a wildcard, by worker."""
    out = {}
    for line in (self.bucket.cat(pattern) or '').splitlines():
      r = json.loads(line)
      out[r['worker']] = r
    return out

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

  def deliberate_stop(self, n, trainer, seq, sent, committed_at_marker):   # pylint: disable=too-many-locals
    """The stop, issued the moment the checkpoint was seen committed: stop-<n>.json, stamped with this VM's wall time,
    is the first bucket call. A clean deliberate stop is what the gate needs, no more:
      - the update-10 checkpoint was committed before the marker was written (the listing just before it);
      - when the marker was written every worker's trainer was running: none had ended, cleanly or not, before the
        marker's time (each worker compares its trainer's exit time with it; a trainer still running when its worker saw
        the marker ended after it);
      - afterwards every worker's process group is gone, however it ended (stopped by its worker, or aborted by itself
        once a peer was stopped, any exit code), and no checkpoint later than update 10 is committed.
    Worker 0 stops its own trainer after the other workers acknowledged (LEADER_KILL_S at most), which leaves them time
    to load the first microbatch after the checkpoint; its trainer ending earlier by itself is fine. The stop counts as
    executed (STOPPED-<seq>.json, under the number this launch reserved) only when all of this holds and every worker
    recorded the digest of the first microbatch after the checkpoint."""
    p, t0, first = self.p, self.now(), self.p['ckpt_step'] + 1
    marker_at = self.wall()
    self.mark(f'stop-{n}.json', seq=seq, marker_at=marker_at, committed_steps=committed_at_marker)
    want = {f'stopped-{n}-w{k}.json' for k in range(1, p['hosts'])}
    while not want <= (names := self.names()):
      self.abort_if_failed(names, trainer)   # a worker whose trainer had ended before the marker fails the step here
      if self.now() - t0 >= LEADER_KILL_S:
        break
      self.sleep(ACK_POLL_S)
    alive = trainer.poll() is None
    gone = trainer.kill()
    text = trainer.text()
    own = self.stop_record(trainer, marker_at, alive, alive, gone)   # running after the marker; else its exit time decides
    log = parse_log(text)
    self.check_images(log)                     # the final snapshot: every loaded or completed microbatch had its images
    self.upload('pre', log, log['setup']['restored'], sent)   # what it logged until then
    self.write_pre(seq, log)
    self.phase(phase='stopping', launch=n, seq=seq, own_killed=alive, own_gone=gone, own_rc=own['rc'])
    if own['ended_before_marker']:
      rc = own['rc']
      reason, detail = classify_failure(text, rc) if rc not in (0, None) else ('stop_unclean', f'it had exited {rc}')
      raise Fail('stop_unclean' if reason == 'trainer_failed' else reason,
                 f'worker 0: the trainer had ended (rc {rc}) before the stop marker was written, so stop {seq} is not executed: {detail}')
    if not gone:
      raise Fail('trainer_not_stopped', "worker 0: the trainer's process group is still there after TERM and KILL")
    self.wait_for(f'stopped-{n}', ACK_WAIT_S, 'workers_not_stopped', since=t0)
    acks = {**self.records(f'{self.ctl}/stopped-{n}-w*.json'), 0: dict(own, worker=0)}
    early = sorted(k for k in range(p['hosts']) if acks.get(k, {}).get('ended_before_marker') is not False)
    if early:
      raise Fail('stop_unclean', f'workers {early}: their trainer had ended before the stop marker was written '
                                 f"({[acks.get(k) for k in early[:2]]}): stop {seq} is not executed")
    kept = sorted(k for k in range(p['hosts']) if not acks[k].get('group_gone'))
    if kept:
      raise Fail('trainer_not_stopped', f'workers {kept}: the trainer\'s process group is still there after the stop')
    later = [s for s in self.committed() if s > p['ckpt_step']]
    if later:
      raise Fail('later_checkpoint_committed', f'trainer step {max(later)} was committed before every trainer had stopped: the '
                                               f"relaunch cannot restore update {p['ckpt_update']}")
    pres = {k: r for k, r in self.records(f'{self.out}/stop-{seq}/pre-w*.json').items() if r.get('seq') == seq and r.get('launch') == self.launch}
    absent = [k for k in range(p['hosts']) if k not in pres]
    if absent:
      raise Fail('workers_not_stopped', f'no durable stop record (stop-{seq}/pre-w<k>.json) from workers {absent}')
    if str(first) not in pres[0].get('digests', {}):   # worker 0 stops its own trainer last: it always has one
      raise Fail('resume_data_unchecked', f'worker 0 recorded no digest of microbatch {first} (the first after the checkpoint) before stop {seq}')
    digest_workers = sorted(k for k, r in pres.items() if r.get('digests'))
    common = set.intersection(*(set(r.get('weights') or {}) for r in pres.values()))   # empty unless every worker has it
    loaded = max(int(m) for r in pres.values() for m in r['digests'])
    self.bucket.put_once(f'{self.out}/STOPPED-{seq}.json', json.dumps(dict(
        seq=seq, checkpoint_update=p['ckpt_update'], checkpoint_step=p['ckpt_step'], restored_this_launch=log['setup']['restored'],
        logged_step=max(log['steps'], default=0), loaded_microbatch=loaded, workers=p['hosts'], launch=self.launch, n=n,
        slice=self.slice, stop_s=round(self.now() - t0), marker_at=marker_at, committed_at_marker=committed_at_marker,
        total_weights={str(s): v['total_weights'] for s, v in sorted(log['steps'].items()) if s > p['ckpt_step']},
        digest_weights={m: sum(r['weights'][m] for r in pres.values()) for m in sorted(common, key=int)}, digest_workers=digest_workers,
        acks={str(k): {f: a.get(f) for f in ('ended_before_marker', 'killed', 'group_gone', 'rc', 'ended_at')} for k, a in sorted(acks.items())},
        at=round(self.now()))) + '\n')
    self.phase(phase='stopped_for_resume', launch=n, seq=seq, checkpoint_update=p['ckpt_update'], loaded_microbatch=loaded)

  def close_resume(self, n, seq, log):
    """RESUMED.json once every worker has written its comparison for stop `seq` IN THIS LAUNCH (records of another
    launch, e.g. one lost halfway through its resume, are never counted); False until they all have."""
    p = self.p
    recs = {k: r for k, r in self.records(self.post_name(seq, n)).items()
            if r.get('launch') == self.launch and r.get('n') == n and r.get('slice') == self.slice and r.get('seq') == seq}
    if set(recs) != set(range(p['hosts'])):
      return False
    bad = sorted(k for k, r in recs.items() if r['matched'] != r['compared'] or (k == 0 and r['compared'] < 1)
                 or r['restored_update'] != p['ckpt_update'] or r['skipped_microbatches'] != p['ckpt_step'])
    if bad:
      raise Fail('resume_data_differs', f'workers {bad}: restored update, skipped microbatches or data digests are not the stop\'s')
    compared_workers = sum(1 for r in recs.values() if r['compared'] > 0)   # those that had a digest before the stop
    self.bucket.put_once(f'{self.out}/RESUMED.json', json.dumps(dict(
        stop_seq=seq, restored_update=log['setup']['restored'], restored_microbatches=log['setup']['restored'] * p['mpu'],
        skipped_microbatches=log['skipped'], workers=len(recs), digest_workers=compared_workers,
        digest_compared=sum(r['compared'] for r in recs.values()),
        digest_matched=sum(r['matched'] for r in recs.values()), launch=self.launch, n=n, slice=self.slice,
        records=self.post_name(seq, n), at=round(self.now()))) + '\n')
    self.phase(phase='resumed', launch=n, seq=seq, restored_update=log['setup']['restored'], workers=len(recs))
    return True

  def one_launch(self, n):   # pylint: disable=too-many-branches,too-many-statements
    """'stopped' (the deliberate stop was executed) or 'finished' (the last update is done and acknowledged)."""
    p = self.p
    state = self.gate_state()
    seq = max(state['executed']) if state['executed'] else None
    # pre: a deliberate stop is still owed. resume: this launch is the deliberate resume of executed stop `seq`.
    # A profile run (no deliberate stop) is 'post' from its first launch: an ordinary restore of the latest checkpoint.
    profile = not p.get('deliberate', True)
    phase = 'post' if state['resumed'] or profile else 'resume' if seq else 'pre'
    done = self.committed()
    expect = max(done) // p['mpu'] if done else 0
    if phase == 'resume' and expect != p['ckpt_update']:
      raise Fail(f'resume_restored_{expect}', f"stop {seq} was executed, but the latest committed checkpoint is update {expect}: the "
                                              f"relaunch cannot restore update {p['ckpt_update']}")
    if phase == 'pre' and expect > p['ckpt_update']:
      raise Fail('later_checkpoint_committed', f"update {expect} is committed and no deliberate stop was executed: a resume can no "
                                               f"longer restore update {p['ckpt_update']}")
    stop_seq = None
    if phase == 'pre':   # reserve this launch's stop number now, so that the stop itself needs no bucket call before it
      stop_seq = (max(state['intents']) if state['intents'] else 0) + 1
      if not self.bucket.put_once(f'{self.out}/STOP-{stop_seq}.json', json.dumps(dict(
          seq=stop_seq, launch=self.launch, n=n, slice=self.slice, checkpoint_update=p['ckpt_update'], checkpoint_step=p['ckpt_step'],
          committed_steps=done, reserved=True, at=round(self.now()))) + '\n'):
        raise Fail('another_leader', f'STOP-{stop_seq}.json was taken by another launch of this run at this moment; this launch starts no trainer')
    self.mark(f'go-{n}.json', plan_id=self.plan_id, phase=phase, expect_restore=expect,
              **({'resume_of': seq} if phase == 'resume' else {}), **({'stop_seq': stop_seq} if stop_seq else {}))
    trainer = self.start(n)
    t_start = self.now()
    if profile:
      self.phase(phase='train', launch=n, part=phase, committed='/'.join(map(str, self.record_committed(force=True))) or 'none',
                 mpu=p['mpu'], planned='/'.join(map(str, p['checkpoint_updates'])))
    else:
      self.phase(phase='train', launch=n, part=phase, committed='/'.join(map(str, done)) or 'none')
    seen, sent, shown, own, closed, t_setup, t_exit = False, set(), -1, phase != 'resume', phase != 'resume', None, None
    t_progress, shown_ckpts = None, None
    while True:
      self.sleep(POLL_S if phase == 'post' else STOP_POLL_S)
      rc = trainer.poll()
      if rc is not None and t_exit is None:
        t_exit = self.now()
      text = trainer.text()
      log = parse_log(text)
      try:
        if profile:   # no deliberate stop: the hang guard is the trainer's own progress
          at_now = max(log['steps'], default=0)
          if t_progress is None or at_now != t_progress[0]:
            t_progress = (at_now, self.now())
          if rc is None and at_now == 0 and self.now() - t_start > self.first_step_s:
            raise Fail('trainer_stalled', f'no microbatch completed {self.first_step_s}s after launch {n} started')
          if rc is None and at_now and self.now() - t_progress[1] > self.stall_s:
            raise Fail('trainer_stalled', f'no microbatch completed for {self.stall_s}s after trainer step {at_now}')
        if log['setup'] and not seen:
          seen, t_setup = True, self.now()
          self.on_setup(n, phase, log, expect)
        if seen:
          self.check_images(log)
        # The deliberate stop comes before anything slower: once this trainer has loaded the first microbatch after the
        # checkpoint (it does so right after the save; the comparison across the resume needs its digest), one listing
        # confirms the commit and the very next bucket call is the stop, whatever update the trainers are in.
        if rc is None and seen and phase == 'pre' and p['ckpt_step'] + 1 in log['digests']:
          now_committed = self.committed()
          if p['ckpt_step'] in now_committed:
            if max(now_committed) > p['ckpt_step']:
              raise Fail('later_checkpoint_committed', f'trainer step {max(now_committed)} is committed before the stop: the relaunch '
                                                       f"cannot restore update {p['ckpt_update']}")
            self.deliberate_stop(n, trainer, stop_seq, sent, now_committed)
            return 'stopped'
        if seen and not own:
          own = self.resume_record(seq, log, rc, n)
        if own and not closed:
          closed = self.close_resume(n, seq, log)
          # deadline: RESUME_WAIT_S after the restore while training goes on; once this trainer has ended, ACK_WAIT_S more
          if not closed and (self.now() - t_setup > RESUME_WAIT_S if rc is None else self.now() - t_exit >= ACK_WAIT_S):
            raise Fail('workers_not_resumed', f'not every worker recorded its data comparison for stop {seq} in this launch '
                                              f'({self.post_name(seq, n)})')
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
      ckpts = self.record_committed() if profile else None
      if at != shown or ckpts != shown_ckpts:
        shown, shown_ckpts = at, ckpts
        self.phase(phase='train', launch=n, part=phase, update=at // p['mpu'], of=p['updates'],
                   loss=log['steps'][at]['loss'] if at else 'na', sec=log['steps'][at]['seconds'] if at else 'na',
                   **(dict(committed='/'.join(map(str, ckpts)) or 'none', mpu=p['mpu'],
                           planned='/'.join(map(str, p['checkpoint_updates']))) if profile else {}))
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
        continue   # the other workers' comparisons may still be on their way; the deadline above ends the wait
      else:
        self.mark(f'end-{n}.json', steps=p['steps'])
        self.wait_for(f'finished-{n}', ACK_WAIT_S, 'workers_not_finished')
        return 'finished'
      self.publish_fail(n, *why)
      raise Fail(*why)

  def original_end(self):
    """The launch that trained the last update and ended cleanly everywhere: in one earlier launch's control objects,
    worker 0's end-<n>.json (n >= 1, written only after its trainer exited 0 at the last step; never a recovery's
    end-0) and every other worker's finished-<n>-w<k>.json with rc 0; and the record of the last update in the bucket.
    Returns '<control dir>/<n>', or Fail('final_unverified'): a committed checkpoint alone does not show that every
    worker finished, and the empty records of a new slice are no evidence."""
    p, last = self.p, f"records/post-u{self.p['updates']:05d}.json"
    if self.read(last) is None:
      raise Fail('final_unverified', f"the last checkpoint is committed but {last} (the loss of update {p['updates']}) is not in the bucket")
    seen = []
    for d in self.bucket.ls(f'{self.out}/ctl/'):
      d = d.rstrip('/')
      if d == self.ctl:
        continue
      names = {u.rsplit('/', 1)[1] for u in self.bucket.ls(f'{d}/')}
      for name in sorted(names):
        m = re.fullmatch(r'end-(\d+)\.json', name)
        if not m or int(m.group(1)) < 1:
          continue
        n, end = int(m.group(1)), json.loads(self.bucket.cat(f'{d}/{name}') or '{}')
        fin = {}
        for line in (self.bucket.cat(f'{d}/finished-{n}-w*.json') or '').splitlines():
          r = json.loads(line)
          fin[r.get('worker')] = r
        clean = [k for k in range(1, p['hosts']) if fin.get(k, {}).get('rc') == 0]
        seen.append(f"{d.rsplit('/', 1)[1]}/{n}:{len(clean)}of{p['hosts'] - 1}")
        if end.get('steps') == p['steps'] and not end.get('finished_earlier') and len(clean) == p['hosts'] - 1:
          return f"{d.rsplit('/', 1)[1]}/{n}"
    raise Fail('final_unverified', 'the last checkpoint is committed, but no earlier launch has worker 0\'s end record and every other '
                                   f"worker's finished record with rc 0 (launches with an end record: {seen or 'none'})")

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
    tokens += [f'ckpt={final}', f'ckpt_gib={self.bucket.du(final) / 2**30:.1f}', list_token('checkpoints', done, 400),
               f"launches={len(self.bucket.ls(f'{self.out}/launches/'))}", f"acc={p['acc']}"] + list(extra) + self.extra
    if not p.get('deliberate', True):   # every planned checkpoint recorded (the final one included) and named for the driver
      recorded = self.record_committed(force=True)
      missing = [u for u in p['checkpoint_updates'] if u not in recorded]   # reported, not fatal: the training is done
      tokens += [list_token('committed', recorded, 400), list_token('planned', p['checkpoint_updates'], 400)]
      tokens += [list_token('checkpoints_missing', missing, 400)] if missing else []
    self.bucket.put_once(f'{self.out}/DONE.json', json.dumps(dict(
        tokens=tokens, final_checkpoint=final, plan_id=self.plan_id, plan={k: v for k, v in p.items() if k != 'layout_json'},
        slice=self.slice, at=round(self.now()))) + '\n')
    return self.stored_done()   # an earlier attempt's, if one was there first

  def run(self):
    stored = self.stored_done()
    if stored is not None:
      return stored + ['result=stored']
    if not self.p.get('deliberate', True):
      # the train prefix's plan first (Codex c20261206-201841): a launch whose plan is not PLAN.json's writes no
      # committed/ record at all, its failure path included (committed_tokens)
      try:
        self.write_plan()
      except (Fail, BucketError) as e:
        self.publish_fail(0, getattr(e, 'reason', 'bucket'), getattr(e, 'detail', str(e)))
        raise
      self.plan_checked = True
      # a profile run records every committed checkpoint (the final one too) before anything can end this launch, e.g.
      # final_unverified after a preemption between the last commit and the end acknowledgements
      self.phase(phase='checkpoints', committed='/'.join(map(str, self.record_committed(force=True))) or 'none', mpu=self.p['mpu'],
                 planned='/'.join(map(str, self.p['checkpoint_updates'])))
    self.phase(phase='wait_for_workers', workers=self.p['hosts'])
    self.wait_for('ready', READY_WAIT_S, 'workers_not_ready')
    try:
      self.check_ready_plans()
      if self.p['steps'] in self.committed():
        # an earlier attempt committed the last checkpoint and was lost before its result was recorded: nothing to train,
        # and the result only with that attempt's own proof that every worker finished cleanly
        proof = self.original_end()
        self.phase(phase='finished_earlier', checkpoint=self.p['steps'], proof=proof)
        self.mark('end-0.json', steps=self.p['steps'], finished_earlier=True, proof=proof)   # the other workers: nothing to run
        return self.finish(['finished=from_records', f'finished_by={proof}']) + [f'wall_s={round(self.now() - self.t0)}']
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
def committed_tokens(role):
  """A profile leader's failure line still names every committed checkpoint, so the driver keeps it for the eval:
  ['committed=482/964', 'mpu=1', 'planned=482/964/1446/1926'] after one more reconciliation (a failure of that leaves
  what was recorded before; committed=none when nothing is). A list too long for the failure line is shown as long."""
  if not isinstance(role, Leader) or role.p.get('deliberate', True):
    return []
  try:
    role.record_committed(force=True)
  except (Fail, BucketError, OSError, ValueError):
    pass
  done = sorted(role.recorded_ckpts)
  # host/common.sh s0_fail keeps an extra token of up to 200 characters
  return [list_token('committed', done, 200), f"mpu={role.p['mpu']}", list_token('planned', role.p['checkpoint_updates'], 200)]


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
  if argv and argv[0] == 'recipe':
    rp = argparse.ArgumentParser(prog='sft_run.py recipe')
    rp.add_argument('base')
    rp.add_argument('--lr', type=float, required=True)
    rp.add_argument('--max-prompt', type=int, required=True)
    rp.add_argument('--max-response', type=int, required=True)
    rp.add_argument('--min-updates', type=int, required=True)
    rp.add_argument('--checkpoints-per-epoch', type=int, required=True)
    rp.add_argument('--keep-extra', type=int, default=0)
    rp.add_argument('--max-updates', default='')
    rp.add_argument('--train-vision-encoder', action='store_true')
    r = rp.parse_args(argv[1:])
    try:
      out = derive_recipe(json.loads(Path(r.base).read_text()), r.lr, r.max_prompt, r.max_response, r.min_updates,
                          r.checkpoints_per_epoch, r.keep_extra, int(r.max_updates) if r.max_updates else None,
                          train_vision_encoder=r.train_vision_encoder)
    except Fail as e:
      print(f'{e.reason} {e.detail}')
      return 2
    print(json.dumps(out, indent=1))
    return 0
  ap = argparse.ArgumentParser()
  for name in ('recipe', 'report', 'acc', 'hosts', 'chips', 'worker', 'slice', 'launch', 'run', 'out', 'files', 'work', 'py',
               'maxtext', 'snapshot', 'data-dir', 'base-items', 'result'):
    ap.add_argument(f'--{name}', required=True)
  ap.add_argument('--max-updates', default='')
  ap.add_argument('--preflight', default='')
  ap.add_argument('--jax-cache', default='')
  ap.add_argument('--step-name', default='sft', choices=('sft', 'psft'))
  ap.add_argument('--stall-s', type=int, default=STALL_S)
  ap.add_argument('--first-step-s', type=int, default=FIRST_STEP_S)
  ap.add_argument('--wandb-project', default=None, type=wandb_project_arg)   # profile runs (host/psft.sh), with --wandb-run
  ap.add_argument('--wandb-run', default='')
  a = ap.parse_args(argv[1:] if argv and argv[0] == 'run' else argv)
  if bool(a.wandb_project) != bool(a.wandb_run) or (a.wandb_run and not wandb_run_id(a.wandb_run).strip('-_')):
    ap.error('--wandb-project and --wandb-run go together, and the run needs a name')
  if a.wandb_project and a.step_name != 'psft':
    ap.error('W&B online is for a profile run (--step-name psft) only')
  for k in [k for k in os.environ if k.startswith('WANDB_')]:   # as rl_host.sh: no inherited W&B setting or key reaches
    del os.environ[k]                                           # any process started here (gcloud, the unlock, a trainer)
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
  # overrides), nor any inherited W&B setting or key. The driver's stop (slice_stop.sh) finds the trainer by its working
  # directory, run_dir under this run's work directory; the stale-trainer check by its command line (base_output_directory)
  keep = {k: v for k, v in os.environ.items()
          if not k.startswith(('TPU_', 'JAX_', 'XLA_', 'CLOUD_TPU', 'PYTHON', 'M_', 'WANDB_', 'SFT_WANDB_'))}
  wandb, key = None, ''
  if a.wandb_project:   # a profile run: worker 0 alone reads the key, from the bucket its checkpoints go to
    key = read_wandb_key(bucket_of(a.out)) if int(a.worker) == 0 else ''
    wandb = wandb_settings(a.wandb_project, a.wandb_run, 'online' if key else 'offline')
  set_here = worker_env(recipe, p, paths, a.worker, a.run, wandb)
  env = dict(keep, **set_here)
  if key:
    env['WANDB_API_KEY'] = key   # the trainer's environment only: never set_here (the command record), never printed
  del key
  (run_dir / f'command-worker-{a.worker}.json').write_text(json.dumps(dict(argv=args, env=set_here, plan_id=pid), indent=1) + '\n')
  if wandb:
    print(f"S0_PHASE step={a.step_name} phase=wandb mode={wandb['WANDB_MODE']} project={wandb['SFT_WANDB_PROJECT']} "
          f"run_id={wandb['WANDB_RUN_ID']}", flush=True)

  def start(n):
    found = clear_stale_trainers(a.out)   # none of an earlier launch may write the same checkpoint prefix
    if found:
      print(f"S0_PHASE step={a.step_name} phase=stale_trainers_stopped pids={'/'.join(map(str, found))}", flush=True)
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
    role = Leader(*common, expected=pre.get('expected_total_weights'), extra=pre.get('tokens', []), step_name=a.step_name,
                  stall_s=a.stall_s, first_step_s=a.first_step_s)
  else:
    role = Follower(*common, step_name=a.step_name)
  try:
    write_result(a.result, 'done', role.run())
    return 0
  except Fail as e:
    write_result(a.result, 'fail', [e.reason, e.detail] + committed_tokens(role))
  except BucketError as e:
    write_result(a.result, 'fail', ['bucket', str(e)] + committed_tokens(role))
  finally:   # whatever happened, no trainer outlives this script
    for trainer in ACTIVE:
      if trainer.poll() is None:
        trainer.kill()
  return 1


if __name__ == '__main__':
  sys.path.insert(0, str(Path(__file__).resolve().parent))
  sys.exit(main())
