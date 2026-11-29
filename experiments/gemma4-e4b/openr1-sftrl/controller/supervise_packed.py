"""Packed variant of the 60K SFT recipe (plan item packed-60k-trial): us-east5-a v5p only, 1 epoch.

It claims nothing until the packing isolation test (controller/packing_test_job.py) has written a passing result
with MaxText's packed-row count for this data. Then each update trains 32 packed rows of up to 17,408 tokens (about
100-112 examples, vs 128 unpacked), with the same data, LR, schedule, precision and seed as the 60K run. Updates
per epoch = 98% of the measured packed rows / 32, so no host shard runs out of rows. Data and base checkpoint are
the 60K run's, already in rebecca_east5 (same region as us-east5-a); outputs go to .../sft-packed.

  python3 controller/supervise_packed.py run
  python3 controller/supervise_packed.py candidates
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import supervise_60k as math  # noqa: E402

sweep = math.sweep
EXP = 'gemma4-e4b-openr1-sft60k-packed-trial'
RECIPE_PATH = sweep.HERE / 'sft' / 'recipe-60k-packed.json'
RESULT = sweep.HERE / 'runs' / 'packing-isolation-test' / 'result.json'
ZONE = 'us-east5-a'
V5P = ('v5p-128', 'v5p-64', 'v5p-32', 'v5p-16', 'v5p-8')
SHARD_MARGIN = 0.98


def packing_gate(result_path=RESULT):
  """(open, packed_rows or None, why): open only for a passing result that counted the packed rows."""
  if not result_path.exists():
    return False, None, 'waiting for the packing isolation test'
  r = json.loads(result_path.read_text())
  if not r.get('pass'):
    return False, None, f'packing isolation test failed ({str(r.get("error") or r)[:200]}); not starting'
  rows = r.get('packed_rows')
  if not rows:
    return False, None, 'packing test passed but recorded no packed-row count; not starting'
  return True, int(rows), 'packing test passed'


def valid_layouts(layouts, global_rows):
  """Layouts whose microbatch (per-device batch x devices) divides the global batch of packed rows."""
  out = []
  for lay in layouts:
    micro = lay['per_device_batch_size'] * lay['devices']
    if micro >= 1 and float(micro).is_integer() and micro <= global_rows and global_rows % int(micro) == 0:
      out.append(lay)
  return out


class Supervisor(math.Supervisor):

  def packed_rows(self):
    open_, rows, _ = packing_gate()
    return int(rows * SHARD_MARGIN) if open_ else None

  def wants_slot(self):
    open_, _, why = packing_gate()
    if not open_:
      self.pool_note = why
      return False
    return super().wants_slot()

  def capacity(self, dry=False):
    out = super().capacity(dry=dry)
    open_, _, why = packing_gate()
    if not open_:
      self.pool_note = why   # the base note ("holding 0 slot(s)") hides why nothing is claimed
    return out

  def usable(self):
    return [a for a in super().usable() if a in V5P]

  def layout(self, acc):
    lays = valid_layouts(sweep.LAYOUTS[acc], sweep.RECIPE['global_batch_size'])
    if not lays:
      raise RuntimeError(f'no {acc} layout fits {sweep.RECIPE["global_batch_size"]} packed rows per update')
    return lays[min(self.state['layout_index'].get(acc, 0), len(lays) - 1)]

  def updates_per_epoch(self, rows):
    packed = self.packed_rows()
    if not packed:
      raise RuntimeError('packed-row count missing: the packing test has not passed')
    return packed // sweep.RECIPE['global_batch_size']

  def extra_env(self):
    return {'SFT_PACKED_ROWS': str(self.packed_rows())}


def main():
  recipe = json.loads(RECIPE_PATH.read_text())
  assert recipe['packing'] is True and 'packing=true' in recipe['maxtext_args'], 'not a packed recipe'
  math.RECIPE_PATH, math.RECIPE, math.NAME = RECIPE_PATH, recipe, recipe['experiment']
  math.ZONE = ZONE
  math.TARGET_NAME = math.TARGET_RESOURCE = math.TARGET_OWNER = None
  sweep.RECIPE = recipe
  sweep.RUNS = {math.NAME: dict(lr=recipe['learning_rate'], epochs=recipe['epochs'], checkpoint_every=recipe['checkpoint_every_updates'],
                                keep=recipe['keep_resume_checkpoints'], output='sft-packed', epoch_checkpoints=True)}
  sweep.eval_labels = lambda: []
  sweep.EXPERIMENT_ID = EXP
  sweep.POOL_RUN = 'E4B-PACKED-TRIAL'   # not a pool run
  sweep.UNIT = 'e4bpacked'
  sweep.REGION, sweep.ZONES = 'us-east5', [ZONE]
  sweep.RUN_DIR = sweep.HERE / 'runs' / math.NAME
  sweep.STATE_PATH = sweep.RUN_DIR / 'supervisor-state.json'
  sweep.STATUS_PATH = sweep.RUN_DIR / 'supervisor-status.json'
  controller = Supervisor()
  if sys.argv[1:] == ['candidates']:
    controller.capacity(dry=True)
    print(json.dumps(dict(pool=controller.pool_note, verdicts=controller.verdicts, gate=packing_gate()[2]), indent=1))
  elif sys.argv[1:] == ['run']:
    controller.save()
    controller.run()
  else:
    raise SystemExit('Pass candidates or run')


if __name__ == '__main__':
  main()
