"""bigsft copy (controller/cooldown_bigsft.py) of controller/cooldown/worker/cooldown_schedule.py, for a packed source run and
a branch shorter than an epoch. plan() differs only where marked "bigsft:":
  - packed recipes (packing true) take updates per epoch from cooldown.updates_per_epoch (the source run's packed-row count / 32,
    which the launcher's SFT_PACKED_ROWS reproduces) instead of training_rows // global_batch_size;
  - the branch length is cooldown.extra_updates (any whole number of updates) instead of extra_epochs; 'epochs' is then the
    number of passes the data stream needs to hold start + extra updates (ceil), which the worker passes as num_epoch.
The schedule, the run name rule and the optimizer check are the original's.

Cooldown branch numbers, its learning-rate schedule and the restored-optimizer check (pure Python; no jax needed).

Staged next to run_sft.py on the TPU hosts (controller/cooldown.py) and imported by the controller and its tests, so the
worker and the controller derive every number from the same "cooldown" block of sft/recipe-cooldown.json:
  start_update     optimizer updates the source run had finished at the restored checkpoint (1212 = 6 epochs x 202)
  extra_epochs     passes trained on top of it (1 = 202 updates); the branch ends at total = start + extra x updates/epoch
  decay_updates    the LR decays over the last `decay_updates` updates of the branch (default 202 = all of it)
  final_fraction   LR of the last update / peak LR (default 0.1: 3e-5 -> 3e-6)

Schedule, as a function of the optimizer count c (optax's scale_by_schedule passes the number of updates already applied,
so update u, 1-based, uses lr(u - 1)):
  c < warmup                         peak * c / warmup     (the source run's warmup: int(start_update * warmup fraction) = 36)
  warmup <= c < decay_start          peak                  (the source run: learning_rate_final_fraction 1.0)
  decay_start <= c < total           final + (peak - final) * (1 + cos(pi * k / (decay_updates - 1))) / 2,  k = c - decay_start
  c >= total                         final                 (never used: training stops at total)
The cosine piece is MaxText's own (maxtext_utils.create_learning_rate_schedule make_cos_schedule): the first decayed update
runs at the peak and the last at exactly `final`. With the defaults decay_start = start_update = 1212, so the first branch
update (count 1212) uses 3e-5 and the last (count 1413) uses 3e-6; counts below 1212 reproduce the source run's schedule.
"""
import decimal
import math

PLAN_KEYS = ('start_update', 'extra_epochs', 'decay_updates', 'final_fraction')


def _is_int(x):
  return isinstance(x, int) and not isinstance(x, bool)


def plan(recipe):
  """Every derived number of the cooldown, validated. Raises ValueError on a block that cannot describe a cooldown branch."""
  c = recipe.get('cooldown') or {}
  length_key = 'extra_updates' if 'extra_updates' in c else 'extra_epochs'   # bigsft: either, not both
  if 'extra_updates' in c and 'extra_epochs' in c:
    raise ValueError('cooldown block has both extra_updates and extra_epochs')
  keys = ('start_update', length_key, 'decay_updates', 'final_fraction')
  missing = [k for k in keys if k not in c]
  if missing:
    raise ValueError(f'recipe cooldown block lacks {missing}')
  start, extra, decay, frac = (c[k] for k in keys)
  rows, batch = recipe['training_rows'], recipe['global_batch_size']
  if not (_is_int(start) and _is_int(extra) and _is_int(decay) and _is_int(rows) and _is_int(batch)):
    raise ValueError(f'cooldown start_update, {length_key}, decay_updates, training_rows and global_batch_size are integers')
  if isinstance(frac, bool) or not isinstance(frac, (int, float)) or not 0.0 <= float(frac) <= 1.0:
    raise ValueError(f'final_fraction {frac!r} must be a number in [0, 1]')
  if decimal.Decimal(repr(frac)).as_tuple().exponent < -4:
    raise ValueError(f'final_fraction {frac!r} has more than 4 decimals (the run name encodes it in hundredths of a percent)')
  packed = bool(recipe.get('packing'))
  if packed:   # bigsft: the source run's measured packed rows set the epoch length
    per_epoch = c.get('updates_per_epoch')
    if not _is_int(per_epoch):
      raise ValueError('a packed recipe needs cooldown.updates_per_epoch (an integer: the source run\'s updates per epoch)')
  else:
    per_epoch = rows // batch               # run_sft.py: the last partial batch of each epoch is not trained
  if per_epoch <= 0 or start <= 0 or start % per_epoch:
    raise ValueError(f'start_update {start} must be a positive whole number of epochs of {per_epoch} updates')
  if extra < 1:
    raise ValueError(f'{length_key} must be at least 1')
  if length_key == 'extra_updates':   # bigsft
    total = start + extra
    epochs = -(-total // per_epoch)
    extra_epochs = None
  else:
    total = start + extra * per_epoch
    epochs = start // per_epoch + extra
    extra_epochs = extra
  if not 1 <= decay <= total - start:
    raise ValueError(f'decay_updates {decay} must be in [1, {total - start}] (the decay cannot begin before the restored state)')
  args = dict(a.split('=', 1) for a in recipe['maxtext_args'])
  peak = float(recipe['learning_rate'])
  if not peak > 0:
    raise ValueError('learning_rate must be positive')
  return dict(per_epoch=per_epoch, source_epochs=start // per_epoch, epochs=epochs, start_update=start,
              extra_epochs=extra_epochs, extra_updates=total - start, packed=packed, total_updates=total, decay_updates=decay,
              decay_start=total - decay, final_fraction=float(frac), peak=peak, final=peak * float(frac),
              warmup=int(start * float(args['warmup_steps_fraction'])))


def lr_value(count, p):
  """The schedule at optimizer count `count` (an int), in float64."""
  c = int(count)
  if c < p['warmup']:
    return p['peak'] * c / p['warmup']
  if c < p['decay_start']:
    return p['peak']
  if c < p['total_updates']:
    k, d = c - p['decay_start'], p['decay_updates']
    a = 0.5 * (1.0 + math.cos(math.pi * (k / (d - 1) if d > 1 else 1.0)))
    return p['peak'] * a + p['final'] * (1.0 - a)
  return p['final']


def lr_array(count, p, xp, dtype=None):
  """The same schedule for an array or traced count with an array module `xp` (jax.numpy in the worker, numpy in tests)."""
  dtype = dtype or xp.float32
  c = xp.asarray(count).astype(dtype)
  peak, final, warmup = p['peak'], p['final'], p['warmup']
  start, d = p['decay_start'], p['decay_updates']
  warm = peak * c / warmup if warmup > 0 else xp.zeros_like(c) + peak
  pct = xp.clip((c - start) / (d - 1), 0.0, 1.0) if d > 1 else xp.ones_like(c)
  a = 0.5 * (1.0 + xp.cos(math.pi * pct))
  decayed = peak * a + final * (1.0 - a)
  out = xp.where(c < warmup, warm, xp.where(c < start, peak + xp.zeros_like(c),
                                            xp.where(c < p['total_updates'], decayed, final + xp.zeros_like(c))))
  return out.astype(dtype)


def run_name(source_run, p):
  """Branch run name (also its eval label): no dots, so it is safe in systemd unit names, e.g.
  full-fp32w-const-lr3e-5-cooldown202-f10 (decay over the last 202 updates to 10% of the peak)."""
  hundredths = round(p['final_fraction'] * 10000)   # plan() allows at most 4 decimals, so this is exact and one-to-one
  pct = str(hundredths // 100) + (f'p{hundredths % 100:02d}'.rstrip('0') if hundredths % 100 else '')
  if p.get('extra_epochs') is None:   # bigsft: a partial-epoch branch; '-u<n>' only when it is longer than its decay
    extra = '' if p['extra_updates'] == p['decay_updates'] else f'-u{p["extra_updates"]}'
  else:
    extra = '' if p['extra_epochs'] == 1 else f'-x{p["extra_epochs"]}'
  return f'{source_run}-cooldown{p["decay_updates"]}-f{pct}{extra}'


# ------------------------------------------------------------------------------------------- restored optimizer state
def key_name(k):
  """A readable name for one entry of a jax key path (DictKey, GetAttrKey, SequenceKey, FlattenedIndexKey) or a plain key."""
  for attr in ('key', 'name', 'idx'):
    if hasattr(k, attr):
      return str(getattr(k, attr))
  return str(k)


def path_names(path):
  """Key path -> names, without the trailing variable-wrapper entries flax adds ('value', 'raw_value')."""
  names = [key_name(k) for k in path]
  while names and names[-1] in ('value', 'raw_value', '[...]'):
    names.pop()
  return tuple(names)


def verify_opt_state(scalars, nu, updates, microbatches):
  """Check that the optimizer state the trainer holds is the restored train state of `updates` optimizer updates.

  scalars: {'a/b/count': int} for the integer scalar leaves of nnx.state(optimizer, OptState) that this host can read;
  nu: dict(leaves=number of Adam second-moment leaves, nonzero=whether any of this host's nu shards holds a nonzero value,
  finite=whether all of this host's nu shards are finite).
  optax.MultiSteps(chain(clip, adamw)) keeps: gradient_step (inner updates applied), mini_step (microbatches into the current
  update; 0 at an update boundary), and the inner 'count's (scale_by_adam, scale_by_schedule), each = updates applied.
  flax's nnx.Optimizer keeps 'step', incremented on every optimizer.update call, i.e. every microbatch (tunix calls it per
  microbatch; MultiSteps accumulates). A fresh optimizer has every count 0 and nu all zero. Raises ValueError (message starts
  with SFT_COOLDOWN_FATAL) on any mismatch. Returns a summary for the log."""
  def last(path):
    return path.rsplit('/', 1)[-1]
  counts = {k: v for k, v in scalars.items() if last(k) == 'count'}
  grad = {k: v for k, v in scalars.items() if last(k) == 'gradient_step'}
  mini = {k: v for k, v in scalars.items() if last(k) == 'mini_step'}
  step = {k: v for k, v in scalars.items() if k == 'step'}
  bad = []
  if not counts:
    bad.append(f'no optimizer count found among {sorted(scalars)[:12]}')
  bad += [f'{k}={v}, expected {updates}' for k, v in sorted(counts.items()) if v != updates]
  bad += [f'{k}={v}, expected {updates}' for k, v in sorted(grad.items()) if v != updates]
  bad += [f'{k}={v}, expected 0 (restored mid-update)' for k, v in sorted(mini.items()) if v != 0]
  bad += [f'{k}={v}, expected {microbatches} (one per microbatch)' for k, v in sorted(step.items()) if v != microbatches]
  if not nu.get('leaves'):
    bad.append('no Adam second-moment (nu) leaf found')
  elif not nu.get('nonzero'):
    bad.append(f'the Adam second moments are all zero in {nu["leaves"]} leaves (a fresh optimizer, not the restored one)')
  if nu.get('finite') is False:
    bad.append('the Adam second moments hold NaN or inf (a nonfinite update was saved)')
  if bad:
    raise ValueError('SFT_COOLDOWN_FATAL restored optimizer state does not match the source train state: ' + '; '.join(bad))
  return dict(counts=counts, gradient_step=grad, mini_step=mini, step=step, nu=nu)
