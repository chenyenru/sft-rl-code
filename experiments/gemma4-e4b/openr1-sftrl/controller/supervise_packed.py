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
# The user's decision to use packing although the strict test failed (user 2026-11-29: "yes use packing", after the debug run
# showed exact segment isolation and a packed-vs-unpacked gap the size of the row-roll null). result.json keeps the test's
# own verdict; this file only overrides it, and only for the data and row length the packed rows were counted on.
DECISION = sweep.HERE / 'runs' / 'packing-isolation-test' / 'user-decision.json'
ZONE = 'us-east5-a'
V5P = ('v5p-128', 'v5p-64', 'v5p-32', 'v5p-16', 'v5p-8')
SHARD_MARGIN = 0.98


def read_json(path):
  """The parsed file, or None when it is missing; ValueError (with the reason) when it cannot be read or is not an object."""
  try:
    if not path.exists():
      return None
    d = json.loads(path.read_text())
  except (OSError, ValueError, RecursionError) as e:
    raise ValueError(f'{path.name} cannot be read: {type(e).__name__}') from e
  if not isinstance(d, dict):
    raise ValueError(f'{path.name} is not a JSON object')
  return d


def counted_for(r, recipe):
  """Whether a result's packed-row count was measured on this recipe's data and row length (fields absent: older result)."""
  return (r.get('data_sha256', recipe.get('train_jsonl_sha256')) == recipe.get('train_jsonl_sha256')
          and r.get('count_len', recipe.get('max_length')) in (recipe.get('max_length'), str(recipe.get('max_length'))))


def user_decision(decision, result, recipe):
  """(open, packed_rows or None, why) from the user's decision, or None when there is none. It opens the gate only when it
  says open, quotes the user, is dated, and its packed_rows equals the count the packing test measured (result.json) on this
  recipe's data (train_jsonl_sha256) at this recipe's row length (max_length); anything else keeps the gate closed."""
  if decision is None:
    return None
  name = 'user-decision.json'
  rows = decision.get('packed_rows')
  ok = (decision.get('open') is True
        and isinstance(decision.get('user_quote'), str) and decision['user_quote'].strip()
        and isinstance(decision.get('date'), str) and decision['date'].strip()
        and type(rows) is int and rows > 0
        and decision.get('data_sha256') == recipe.get('train_jsonl_sha256') and decision.get('count_len') == recipe.get('max_length'))
  if not ok:
    return False, None, f'{name} does not open the gate (needs open, user_quote, date, packed_rows, matching data_sha256 and count_len)'
  measured = (result or {}).get('packed_rows')
  if (result is None or str(measured) != str(rows) or not counted_for(result, recipe)
      or 'data_sha256' not in result or 'count_len' not in result):   # the override needs the test's own record of both
    return False, None, f'{name} packed_rows {rows} is not the count result.json measured on this data ({measured}); not starting'
  return True, rows, f'user decision {decision["date"]}: "{decision["user_quote"]}" (strict test failed; see {name})'


def packing_gate(result_path=RESULT, decision_path=None, recipe=None):
  """(open, packed_rows or None, why): open for a passing result that counted the packed rows on this recipe's data, or for
  a valid user decision (decision_path; the supervisor passes DECISION) that matches the measured count. recipe: the one the
  supervisor trains with (it passes the recipe it loaded at startup); default: the recipe file."""
  recipe = recipe if recipe is not None else json.loads(RECIPE_PATH.read_text())
  try:
    r = read_json(result_path)
    d = read_json(decision_path) if decision_path is not None else None
  except ValueError as e:
    return False, None, f'{e}; not starting'
  decided = user_decision(d, r, recipe)
  if decided is not None:
    return decided
  if r is None:
    return False, None, 'waiting for the packing isolation test'
  if not r.get('pass'):
    return False, None, f'packing isolation test failed ({str(r.get("error") or r)[:200]}); not starting'
  rows = r.get('packed_rows')
  if type(rows) is not int or rows <= 0:
    return False, None, 'packing test passed but recorded no packed-row count (or an invalid one); not starting'
  if not counted_for(r, recipe):
    return False, None, 'packing test result was counted on other data or another row length; not starting'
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
    """Packed rows per epoch for the worker (98% of the count). The count is taken from the gate once and kept in state, so
    the controller's update count and the worker's SFT_PACKED_ROWS always come from the same number, also if the gate's
    files change later (closing the gate stops new claims; a placement that holds a slice still trains with this count)."""
    state = getattr(self, 'state', None)
    rows = (state or {}).get('packed_rows_counted')
    if rows is None:
      open_, rows, _ = packing_gate(RESULT, DECISION, sweep.RECIPE)
      if not open_:
        return None
      if state is not None:
        state['packed_rows_counted'] = rows
    return int(rows * SHARD_MARGIN)

  def wants_slot(self):
    open_, _, why = packing_gate(RESULT, DECISION, sweep.RECIPE)
    if not open_:
      self.pool_note = why
      return False
    self.packed_rows()   # fix the count before any claim
    return super().wants_slot()

  def capacity(self, dry=False):
    out = super().capacity(dry=dry)
    open_, _, why = packing_gate(RESULT, DECISION, sweep.RECIPE)
    if not open_:
      self.pool_note = why   # the base note ("holding 0 slot(s)") hides why nothing is claimed
    return out

  def usable(self):
    # only types with a layout whose microbatch divides the packed global batch (no v5p-128 layout fits 32 rows: a claimed
    # v5p-128 would sit in READY unable to train while holding the slot)
    rows = sweep.RECIPE['global_batch_size']
    return [a for a in super().usable() if a in V5P and valid_layouts(sweep.LAYOUTS.get(a, []), rows)]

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
    print(json.dumps(dict(pool=controller.pool_note, verdicts=controller.verdicts, gate=packing_gate(RESULT, DECISION, sweep.RECIPE)[2]), indent=1))
  elif sys.argv[1:] == ['run']:
    controller.save()
    controller.run()
  else:
    raise SystemExit('Pass candidates or run')


if __name__ == '__main__':
  main()
