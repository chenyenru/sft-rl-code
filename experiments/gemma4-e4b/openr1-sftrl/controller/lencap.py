"""Length-cap SFT experiment on the 26K OpenR1-Math set: a response-length-capped arm against a random control of the same size.

Hypothesis: training on shorter reasoning traces teaches the model to stop, cutting the repetition loops that make
23-56% of MATH-500 samples hit the 16,384-token limit. Two arms, identical except for which rows of the 25,909-row SFT set
they train on:
  cap      every row whose response (target + <eos>, local row index) is at most `response_token_cap` tokens;
  control  as many rows drawn from all rows with `control_seed`, stratified so its per-source counts equal the cap arm's.
Both: the baseline recipe (sft/recipe.json at c2eeacf, weight_dtype=float32 override as the fp32w runs), `learning_rate`
peak, cosine over all updates of `epochs` epochs (warmup 3%, final 0.1), global batch 128, 17,408 padded tokens, no packing,
the file order (MaxText shuffling is off), checkpoint every 20 updates keep 2, plus every epoch's checkpoint when epochs > 1.
Both arms have the same row count, so the same updates (rows // 128 per epoch; the worker never trains the last partial
batch of 128). The four parameters live in sft/recipe-lencap.json; `freeze` derives everything else into sft/lencap/.

Phases, one process (systemd user unit gemma4-e4b-sft26k-lencap.service):
  TRAIN (supervise_60k.py's controller, itself the sweep supervisor): claims unowned us-east5-a v5p-32/v5p-16 slots (or
    slots owned by this experiment), one arm per slice, both arms concurrently when two slices are free. The first claim
    fixes the accelerator type and layout (supervisor.LAYOUTS, first layout) in state; every later claim must match. The fix
    is dropped only while nothing is placed and no arm was ever launched; an out-of-memory failure before any optimizer
    step moves both arms to the type's next layout. Before the first arm, worker 0 of a slice runs lencap_build.py (copy the
    full file from the bucket, check it against the index, write both arm files, recount the cap arm's tokens with the
    runtime tokenizer, create-once upload, read back); every host then stages both arm files from the bucket with SHA-256
    checks, the pinned worker (git, ea37364) and the per-arm recipes (sft/lencap/recipe-<run>.json, which carry each arm
    file's SHA-256 that the worker checks again).
  EVAL (eval_60k.py's controller): once both arms are DONE and their slices released, each epoch checkpoint of each arm
    under protocol e4b-openr1-math-benchmarks-v1 taken from the pin (git show c2eeacf; SHA-256 062355133fcc), one us-east5-a
    v5p slice, one vLLM engine per chip; epoch-E labels first. Results: runs/<experiment>/results/eval-<label>.json.

  lencap.py freeze       derive sft/lencap/ from the spec, the local row index and the local full-file copy (offline)
  lencap.py arms|labels  read-only: arms, rows, mean tokens, data URIs, runs, checkpoints, eval labels and outputs
  lencap.py register     Jobman experiment (run with ~/.venvs/jobman-v4/bin/python)
  lencap.py candidates   dry run of the current phase's capacity step (probes READY slots over SSH; claims nothing)
  lencap.py run          the controller loop
"""
import argparse
import base64
import collections
import decimal
import fcntl
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import statistics
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import supervise_60k as s60  # noqa: E402  (imports ../supervisor.py as s60.sweep)
import eval_60k as ev  # noqa: E402

sweep = s60.sweep
EXP_DIR = sweep.HERE
REL = EXP_DIR.relative_to(sweep.REPO).as_posix()
SPEC_PATH = EXP_DIR / 'sft' / 'recipe-lencap.json'
FROZEN = EXP_DIR / 'sft' / 'lencap'
BUILD_SCRIPT = HERE / 'lencap_build.py'
EXP = json.loads(SPEC_PATH.read_text())['experiment']
RUN_DIR = EXP_DIR / 'runs' / EXP
REGION, BUCKET = 'us-east5', 'rebecca_east5'
POOL_RUN = 'E4B-SFT26K-LENCAP'   # not a pool run; a unique name keeps write_intent() off the other runs' files
TRAIN_UNIT, EVAL_UNIT = 'e4blencap', 'e4blencapeval'
ROLES = ('cap', 'control')
SPEC_KEYS = ('schema', 'experiment', 'parameters', 'data', 'recipe', 'worker', 'training', 'eval')
# Keys of a per-arm worker recipe that differ from the pinned recipe.json: data identity and the run's own numbers.
ARM_RECIPE_KEYS = ('experiment', 'status', 'train_jsonl', 'train_jsonl_sha256', 'training_rows', 'epochs', 'max_epochs',
                   'learning_rate', 'optimizer_updates', 'updates_per_epoch', 'epoch_checkpoint_updates', 'lencap')
FILE_KEYS = ('train_jsonl_sha256', 'recipe_sha256')   # per-arm values that need the full file, set by freeze only
BUILD_DEADLINE = 90 * 60
BUILD_POLL = 120
MAX_BUILD_FAILURES = 3
PHASE_DEADLINE = 3 * 3600   # CLONE / SETUP / WAIT_PREPARE / READY longer than this releases the slice
ORPHAN_WAIT = 30 * 60   # a slice waits this long in WAIT_PREPARE behind an orphan builder, then is released
DRAIN_DEADLINE = 3600   # a placement draining this long (units' stop unconfirmed, claim held) is flagged for a person
ORPHAN_DEADLINE = 8 * 3600   # unconfirmed workers of an arm block it this long at most (a whole run takes ~2.5-5 h)


# ------------------------------------------------------------------------------------------------ pure helpers
def sha256(data):
  return hashlib.sha256(data if isinstance(data, bytes) else data.encode()).hexdigest()


def canonical(obj):
  return json.dumps(obj, sort_keys=True, separators=(',', ':'))


def git_show(commit, path):
  return subprocess.check_output(['git', 'show', f'{commit}:{path}'], cwd=sweep.REPO, timeout=60)


def lr_tag(lr):
  """6e-05 -> '6e-5', 1.5e-05 -> '1p5e-5': every digit of the float's shortest repr (two learning rates never share a run
  name, so never a checkpoint directory), and only [0-9a-z-] (run names become unit names and bucket paths)."""
  return format(decimal.Decimal(repr(float(lr))), 'e').replace('+', '').replace('.', 'p')


def load_spec(path=SPEC_PATH):
  spec = json.loads(Path(path).read_text())
  p = spec['parameters']
  if set(p) != {'response_token_cap', 'control_seed', 'learning_rate', 'epochs'}:
    raise ValueError(f'parameters must be exactly response_token_cap, control_seed, learning_rate, epochs: {sorted(p)}')
  def is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)
  if not (is_int(p['response_token_cap']) and 0 < p['response_token_cap'] <= 16384):
    raise ValueError(f'response_token_cap {p["response_token_cap"]!r}: an integer in 1..16384')
  if not (is_int(p['control_seed']) and p['control_seed'] >= 0):
    raise ValueError(f'control_seed {p["control_seed"]!r}: an integer >= 0')
  if not (isinstance(p['learning_rate'], (int, float)) and not isinstance(p['learning_rate'], bool) and 0 < p['learning_rate'] <= 1e-3):
    raise ValueError(f'learning_rate {p["learning_rate"]!r}: a number in (0, 1e-3]')
  if not (is_int(p['epochs']) and 1 <= p['epochs'] <= 6):
    raise ValueError(f'epochs {p["epochs"]!r}: an integer in 1..6')
  if spec['experiment'] != EXP:
    raise ValueError(f'experiment {spec["experiment"]} differs from {EXP}')
  return spec


def spec_digest(spec):
  return sha256(canonical({k: spec[k] for k in SPEC_KEYS}))


def pinned_recipe(spec):
  raw = git_show(spec['recipe']['commit'], spec['recipe']['path'])
  if sha256(raw) != spec['recipe']['sha256']:
    raise ValueError('pinned recipe.json does not match its SHA-256')
  return json.loads(raw)


def worker_files(spec):
  out = {}
  for name, digest in spec['worker']['files'].items():
    raw = git_show(spec['worker']['commit'], f'{REL}/sft/worker/{name}')
    if sha256(raw) != digest:
      raise ValueError(f'worker {name} at {spec["worker"]["commit"][:12]} does not match its SHA-256')
    out[name] = raw
  return out


def validate_index(index):
  offset, seen = 0, set()
  for n, r in enumerate(index):
    if r['i'] != n or r['offset'] != offset or r['size'] <= 0 or r['problem_id'] in seen:
      raise ValueError(f'index row {n}: position, offset, size or problem_id is inconsistent')
    seen.add(r['problem_id'])
    offset += r['size']
  return index


def load_index(path, digest):
  raw = Path(path).read_bytes()
  if sha256(raw) != digest:
    raise ValueError(f'{path} does not match its SHA-256')
  rows = [json.loads(line) for line in gzip.decompress(raw).decode('utf-8').splitlines() if line.strip()]
  return validate_index([dict(i=r['i'], offset=r['offset'], size=r['size'], problem_id=r['problem_id'], source=r['source'],
                              tokens=int(r['tokens'])) for r in rows])


def select_cap(index, cap):
  return [r['i'] for r in index if r['tokens'] <= cap]


def control_key(seed, problem_id):
  """A seeded random order that never depends on the Python version (random.sample's algorithm may change)."""
  return sha256(f'lencap-control:{seed}:{problem_id}')


def select_control(index, cap_rows, seed):
  """Per source, the rows (from all rows of that source) with the smallest seeded keys, as many as the cap arm has."""
  want = collections.Counter(index[i]['source'] for i in cap_rows)
  by_source = collections.defaultdict(list)
  for r in index:
    by_source[r['source']].append(r)
  out = []
  for source, n in sorted(want.items()):
    ranked = sorted(by_source[source], key=lambda r: (control_key(seed, r['problem_id']), r['i']))
    out.extend(r['i'] for r in ranked[:n])
  return sorted(out)


def rows_text(rows):
  return ''.join(f'{i}\n' for i in rows)


def table_sha256(index, rows):
  return sha256(''.join(f'{i}\t{index[i]["offset"]}\t{index[i]["size"]}\n' for i in rows))


def bitmap(rows, n):
  bits = bytearray((n + 7) // 8)
  for i in rows:
    bits[i >> 3] |= 1 << (i & 7)
  return base64.b64encode(bytes(bits)).decode()


def mpu_of(layout, global_batch):
  return global_batch // int(layout['per_device_batch_size'] * layout['devices'])


def derive(spec, recipe, index):
  """(frozen record without the file SHA-256s, row lists by role) from the spec's parameters and the row index."""
  p, data = spec['parameters'], spec['data']
  cap, seed, lr, epochs = p['response_token_cap'], p['control_seed'], p['learning_rate'], p['epochs']
  if len(index) != data['full_rows']:
    raise ValueError(f'index has {len(index)} rows, the full file {data["full_rows"]}')
  gbs = recipe['global_batch_size']
  rows = dict(cap=select_cap(index, cap))
  rows['control'] = select_control(index, rows['cap'], seed)
  n = len(rows['cap'])
  if len(rows['control']) != n or n == len(index) or rows['control'] == rows['cap']:
    raise ValueError(f'cap {cap}, seed {seed}: {n} of {len(index)} rows, the arms would be identical or unequal')
  per_epoch = n // gbs
  if per_epoch < 1:
    raise ValueError(f'cap {cap} keeps {n} rows, fewer than one batch of {gbs}')
  full_dir = data['full_uri'].removesuffix('/sft/train.jsonl')
  ids = dict(cap=f'cap{cap}', control=f'ctrl{cap}s{seed}')
  dirs = dict(cap=f'{full_dir}-cap{cap}', control=f'{full_dir}-ctrl{n}-cap{cap}-seed{seed}')
  arms = {}
  for role in ROLES:
    sel = rows[role]
    toks = [index[i]['tokens'] for i in sel]
    head = sel[:per_epoch * gbs]
    run = f'lencap-{ids[role]}-lr{lr_tag(lr)}-{epochs}ep'
    arms[role] = dict(
        role=role, id=ids[role], run=run, rows=n, rows_file=f'rows-{ids[role]}.txt', rows_sha256=sha256(rows_text(sel)),
        row_table_sha256=table_sha256(index, sel), tokens_sha256=sha256(''.join(f'{t}\n' for t in toks)),
        mean_response_tokens=round(statistics.mean(toks), 1), max_response_tokens=max(toks),
        rows_over_cap=sum(t > cap for t in toks),
        by_source=dict(sorted(collections.Counter(index[i]['source'] for i in sel).items())),
        first_full_batches=dict(rows=len(head), mean_response_tokens=round(statistics.mean(index[i]['tokens'] for i in head), 1),
                                by_source=dict(sorted(collections.Counter(index[i]['source'] for i in head).items()))),
        data_uri=f'{dirs[role]}/sft/train.jsonl', train_jsonl_bytes=sum(index[i]['size'] for i in sel),
        recipe_file=f'recipe-{run}.json')
  labels = [dict(label=f'{arms[role]["run"]}-ep{k}', role=role, run=arms[role]['run'], epoch=k, update=per_epoch * k)
            for k in range(epochs, 0, -1) for role in ROLES]
  frozen = dict(
      schema='e4b-sft26k-lencap-arms-v1', generated_by='controller/lencap.py freeze', spec_sha256=spec_digest(spec),
      parameters=dict(p), global_batch_size=gbs, rows=n, updates_per_epoch=per_epoch, epochs=epochs, updates=per_epoch * epochs,
      epoch_checkpoint_updates=[per_epoch * k for k in range(1, epochs + 1)],
      save_steps=','.join(str(per_epoch * k) for k in range(1, epochs + 1)) if epochs > 1 else '',
      untrained_row_passes=epochs * n - epochs * per_epoch * gbs,
      partial_batch_note=(f'run_sft.py: updates = (rows // {gbs}) x epochs, and the trainer stops there, so '
                          f'{epochs * n - epochs * per_epoch * gbs} of the {epochs * n} row-passes are never trained (the baseline '
                          f'1-epoch run: 53 of 25,909). MaxText (archived source; the pinned version is unverified offline) repeats '
                          f'the file `epochs` times before host sharding and batching, so a pass\'s last partial batch carries into '
                          f'the next and the epoch-k checkpoint is the state after k x {per_epoch} updates, not the exact end of '
                          f'pass k. The same in both arms (same row count, same hardware and layout).'),
      full=dict(uri=data['full_uri'], sha256=data['full_sha256'], rows=len(index), index_sha256=data['index_sha256'],
                row_table_sha256=table_sha256(index, range(len(index))),
                mean_response_tokens=round(statistics.mean(r['tokens'] for r in index), 1)),
      arms=arms, eval_labels=labels)
  return frozen, rows


def arm_recipe_bytes(recipe, frozen, role):
  """The worker recipe for one arm: the pinned recipe.json with only ARM_RECIPE_KEYS set (run_sft.py checks the data file's
  SHA-256 and row count against it)."""
  a, p = frozen['arms'][role], frozen['parameters']
  out = dict(recipe)
  out.update(
      experiment=a['run'], status=f'{EXP} arm {a["id"]} ({role}); generated by controller/lencap.py freeze',
      train_jsonl=a['data_uri'], train_jsonl_sha256=a['train_jsonl_sha256'], training_rows=a['rows'], epochs=p['epochs'],
      max_epochs=p['epochs'], learning_rate=p['learning_rate'], optimizer_updates=frozen['updates'],
      updates_per_epoch=frozen['updates_per_epoch'], epoch_checkpoint_updates=frozen['epoch_checkpoint_updates'],
      lencap=dict(role=role, arm=a['id'], response_token_cap=p['response_token_cap'], control_seed=p['control_seed'],
                  rows_sha256=a['rows_sha256'], spec_sha256=frozen['spec_sha256']))
  assert set(out) - set(recipe) <= set(ARM_RECIPE_KEYS)
  return (json.dumps(out, indent=1) + '\n').encode()


def arm_file_digests(full_path, full_sha, index, rows):
  """SHA-256 and size of each arm file built from a local copy of the full file, which must match the index line by line."""
  h, offset, count = hashlib.sha256(), 0, 0
  with open(full_path, 'rb') as f:
    for i, line in enumerate(f):
      if i >= len(index) or index[i]['offset'] != offset or index[i]['size'] != len(line):
        raise ValueError(f'local full copy row {i} differs from the index')
      h.update(line)
      offset += len(line)
      count += 1
  if count != len(index) or h.hexdigest() != full_sha:
    raise ValueError('local full copy does not match the full file SHA-256 / row count')
  out = {}
  with open(full_path, 'rb') as f:
    for role, sel in rows.items():
      h, size = hashlib.sha256(), 0
      for i in sel:
        f.seek(index[i]['offset'])
        line = f.read(index[i]['size'])
        h.update(line)
        size += len(line)
      out[role] = (h.hexdigest(), size)
  return out


def freeze(spec_path=SPEC_PATH, frozen_dir=FROZEN, full_path=None, index=None):
  """Write frozen_dir: arms.json, rows-<arm>.txt and recipe-<run>.json; remove files of earlier settings."""
  spec = load_spec(spec_path)
  recipe = pinned_recipe(spec)
  if index is None:
    index = load_index(spec['data']['index'], spec['data']['index_sha256'])
  frozen, rows = derive(spec, recipe, index)
  digests = arm_file_digests(full_path or spec['data']['local_full_copy'], spec['data']['full_sha256'], index, rows)
  for role in ROLES:
    digest, size = digests[role]
    if size != frozen['arms'][role]['train_jsonl_bytes']:
      raise ValueError(f'{role}: {size} bytes, the index says {frozen["arms"][role]["train_jsonl_bytes"]}')
    frozen['arms'][role]['train_jsonl_sha256'] = digest
  recipes = {role: arm_recipe_bytes(recipe, frozen, role) for role in ROLES}
  for role in ROLES:
    frozen['arms'][role]['recipe_sha256'] = sha256(recipes[role])
  frozen_dir = Path(frozen_dir)
  frozen_dir.mkdir(parents=True, exist_ok=True)
  keep = {'arms.json'}
  for role in ROLES:
    a = frozen['arms'][role]
    (frozen_dir / a['rows_file']).write_text(rows_text(rows[role]))
    (frozen_dir / a['recipe_file']).write_bytes(recipes[role])
    keep |= {a['rows_file'], a['recipe_file']}
  (frozen_dir / 'arms.json').write_text(json.dumps(frozen, indent=1) + '\n')
  for path in frozen_dir.iterdir():
    if path.name not in keep and (path.name.startswith(('rows-', 'recipe-')) or path.suffix == '.tmp'):
      path.unlink()
  return frozen


def strip_file_keys(frozen):
  out = json.loads(json.dumps(frozen))
  for a in out['arms'].values():
    for k in FILE_KEYS:
      a.pop(k, None)
  return out


class Context:
  """Everything the controller needs, from the spec and the frozen files (or, in tests, a derived record)."""

  def __init__(self, spec, recipe, frozen, rows, workers):
    self.spec, self.recipe, self.frozen, self.rows, self.workers = spec, recipe, frozen, rows, workers
    self.params = frozen['parameters']
    self.arms = frozen['arms']
    self.runs = {a['run']: role for role, a in self.arms.items()}
    self.labels = [x['label'] for x in frozen['eval_labels']]
    self.label_map = {x['label']: x for x in frozen['eval_labels']}
    self.digest = sha256(canonical(frozen))

  def run_specs(self):
    t = self.spec['training']
    return {self.arms[role]['run']: dict(
        lr=self.params['learning_rate'], epochs=self.params['epochs'], checkpoint_every=t['checkpoint_every_updates'],
        keep=t['keep_resume_checkpoints'], output=t['output'], epoch_checkpoints=self.params['epochs'] > 1,
        maxtext_overrides=dict(self.spec['recipe']['maxtext_overrides'])) for role in ROLES}

  def recipe_bytes(self, role):
    return arm_recipe_bytes(self.recipe, self.frozen, role)

  def data_dir_name(self, role):
    return self.arms[role]['data_uri'].removesuffix('/sft/train.jsonl').rsplit('/', 1)[1]

  def accelerators(self):
    return [a for a in self.spec['training']['accelerators'] if a in sweep.LAYOUTS]


def load_context(spec_path=SPEC_PATH, frozen_dir=FROZEN, check_index=True):
  """The frozen files, checked: same spec, row lists and recipes matching their SHA-256s, and (when the local index is
  present) everything equal to a fresh derivation."""
  spec = load_spec(spec_path)
  recipe = pinned_recipe(spec)
  frozen_dir = Path(frozen_dir)
  frozen = json.loads((frozen_dir / 'arms.json').read_text())
  if frozen.get('spec_sha256') != spec_digest(spec):
    raise ValueError(f'{frozen_dir} was frozen from other settings than {spec_path}; run `lencap.py freeze`')
  rows = {}
  for role in ROLES:
    a = frozen['arms'][role]
    text = (frozen_dir / a['rows_file']).read_text()
    if sha256(text) != a['rows_sha256']:
      raise ValueError(f'{a["rows_file"]} does not match its SHA-256')
    rows[role] = [int(x) for x in text.split()]
    if len(rows[role]) != a['rows'] or rows[role] != sorted(set(rows[role])):
      raise ValueError(f'{a["rows_file"]}: {len(rows[role])} rows, expected {a["rows"]} distinct ascending')
    if len(str(a.get('train_jsonl_sha256') or '')) != 64:
      raise ValueError(f'{role}: no arm file SHA-256; run `lencap.py freeze`')
    expected = arm_recipe_bytes(recipe, frozen, role)
    if (frozen_dir / a['recipe_file']).read_bytes() != expected or sha256(expected) != a['recipe_sha256']:
      raise ValueError(f'{a["recipe_file"]} differs from the recipe freeze writes; run `lencap.py freeze`')
  index_path = Path(spec['data']['index'])
  if check_index and index_path.exists():
    derived, derived_rows = derive(spec, recipe, load_index(index_path, spec['data']['index_sha256']))
    if derived != strip_file_keys(frozen) or derived_rows != rows:
      raise ValueError(f'{frozen_dir} differs from a fresh derivation from the index; run `lencap.py freeze`')
  elif check_index:
    sweep.log(f'{index_path} not found: frozen files checked against their own SHA-256s only')
  return Context(spec, recipe, frozen, rows, worker_files(spec))


def build_job(ctx, tokenizer_dir):
  """lencap_build.py's input (bytes; its SHA-256 names the host's result file)."""
  data = ctx.spec['data']
  arms = [dict(id=a['id'], uri=a['data_uri'], rows=a['rows'], bitmap=bitmap(ctx.rows[role], data['full_rows']),
               rows_sha256=a['rows_sha256'], row_table_sha256=a['row_table_sha256'], train_jsonl_sha256=a['train_jsonl_sha256'],
               tokens_sha256=a['tokens_sha256'], recount=role == 'cap')
          for role, a in ((role, ctx.arms[role]) for role in ROLES)]
  job = dict(schema='lencap-build-v1', experiment=EXP, full_uri=data['full_uri'], full_sha256=data['full_sha256'],
             full_rows=data['full_rows'], full_row_table_sha256=ctx.frozen['full']['row_table_sha256'],
             cap=ctx.params['response_token_cap'], tokenizer_dir=tokenizer_dir, arms=arms)
  return (canonical(job) + '\n').encode()


def check_build_result(ctx, res, job_sha):
  if res.get('job_sha256') != job_sha or res.get('full_sha256') != ctx.spec['data']['full_sha256']:
    raise ValueError('result is for another job or full file')
  if set(res.get('arms') or {}) != {ctx.arms[role]['id'] for role in ROLES}:
    raise ValueError(f'result arms {sorted(res.get("arms") or {})}')
  for role in ROLES:
    a = ctx.arms[role]
    r = res['arms'][a['id']]
    if (r['rows'], r['sha256'], r['bytes'], r['uri']) != (a['rows'], a['train_jsonl_sha256'], a['train_jsonl_bytes'], a['data_uri']):
      raise ValueError(f'{a["id"]}: built {r}, expected rows {a["rows"]} sha256 {a["train_jsonl_sha256"]} at {a["data_uri"]}')
    count = r.get('recount') or {}
    if count.get('status') == 'ok' and count.get('over_cap'):
      raise ValueError(f'{a["id"]}: recount found rows over the cap: {count}')


def _verified(digest, path):
  return f'echo {shlex.quote(digest + "  " + path)} | sha256sum --check --status'


def file_command(contents, destination):
  """Shell that writes contents to destination unless it is already there (base64 inline), then exits 1 unless destination
  has the SHA-256. It never relies on `set -e`, which bash ignores in some contexts (e.g. a subshell left of `||`)."""
  if len(contents) > 48_000:
    raise ValueError(f'{destination}: {len(contents)} bytes is too large to stage inline')
  digest = sha256(contents)
  payload = base64.b64encode(contents).decode()
  dest, staging = shlex.quote(destination), shlex.quote(destination + '.staging')
  return (f'mkdir -p {shlex.quote(str(PurePosixPath(destination).parent))} || exit 1; '
          f'if ! {_verified(digest, destination)}; then rm -f {staging}; echo {payload} | base64 -d > {staging} && '
          f'{_verified(digest, destination + ".staging")} && mv {staging} {dest}; fi; '
          f'{_verified(digest, destination)} || {{ echo STAGE_FAILED {dest} >&2; exit 1; }}')


def data_command(uri, destination, digest):
  """Shell that copies uri to destination unless a file with that SHA-256 is there, then exits 1 unless it is; a wrong copy
  never replaces the destination."""
  dest, staging = shlex.quote(destination), shlex.quote(destination + '.bucket-staging')
  return (f'mkdir -p {shlex.quote(str(PurePosixPath(destination).parent))} || exit 1; '
          f'if ! {_verified(digest, destination)}; then rm -f {staging}; gcloud storage cp -q {shlex.quote(uri)} {staging} && '
          f'{_verified(digest, destination + ".bucket-staging")} && mv {staging} {dest}; fi; '
          f'{_verified(digest, destination)} || {{ echo STAGE_FAILED {dest} >&2; exit 1; }}')


def checkpoint_for(ctx, label, train_state):
  """(checkpoint model_params URI, compare=False) once label's checkpoint is saved and kept, else None. Steps in checkpoint
  paths count microbatches (update * microbatches per update of the layout that trained)."""
  m = ctx.label_map.get(label)
  if not m:
    return None
  run = (train_state.get('runs') or {}).get(m['run'])
  if not run or not run.get('mpu') or not run.get('instance') or run.get('updates') != ctx.frozen['updates']:
    return None
  final = m['update'] >= run['updates']
  if not final and str(m['update']) not in (run.get('save_steps') or '').split(','):
    return None   # an intermediate epoch's checkpoint is kept only through save_steps
  saved = run['status'] == 'DONE' if final else (run['status'] == 'DONE' or (run.get('step') or 0) >= m['update'] + 2)
  if not saved:
    return None
  return checkpoint_uri(ctx, m['run'], m['update'], run['mpu']), False


def label_instance(ctx, label, train_state):
  instance = ((train_state.get('runs') or {}).get(ctx.label_map[label]['run']) or {}).get('instance')
  if not instance:
    raise ValueError(f'{label}: its run has no training instance yet')
  return instance


def cache_command(host_base, label, protocol_key, instance):
  """Shell that empties eval_engine.sh's per-label cache ($HOST_BASE/eval/<label>/<protocol key>) unless it was written
  for this training instance, then marks it with the instance."""
  cache = shlex.quote(f'{host_base}/eval/{label}/{protocol_key}')
  mark = shlex.quote(f'{host_base}/eval/{label}/{protocol_key}/.lencap-instance')
  return (f'if test -e {cache} && ! grep -qx {shlex.quote(instance)} {mark} 2>/dev/null; then rm -rf -- {cache}; '
          f'test ! -e {cache} || exit 1; fi; mkdir -p {cache} && echo {shlex.quote(instance)} > {mark}')


def reconcile_claims(state, save):
  """Report ABSENT every Jobman claim of this experiment that neither the training nor the eval state recorded (both
  phases claim as the same experiment; a crash or lost reply between a claim and its save leaves such a claim, and
  nothing is dispatched before the save). Jobman's claim token is its run id."""
  known = {(p.get('claim') or {}).get('run_id') for p in state['placements'].values()}
  inherited = []
  for other in (RUN_DIR / 'supervisor-state.json', RUN_DIR / 'eval-state.json'):
    try:
      saved = json.loads(other.read_text())
    except (OSError, ValueError):
      continue
    known |= {(p.get('claim') or {}).get('run_id') for p in saved.get('placements', {}).values()}
    inherited += saved.get('reconciling', [])   # closings the other phase started (e.g. across the training -> eval handoff)
  claims = sweep.jobman('active_claims')
  active = {c.get('run_id') for c in claims}
  # Jobman closes a claim after two ABSENT reports >= 30 s apart (and >= 10 min after it was granted); the first one moves it
  # to UNKNOWN, so the ids being closed are kept in state until Jobman no longer lists them.
  closing = state['reconciling'] = [r for r in dict.fromkeys(state.get('reconciling', []) + inherited) if r in active]
  for c in claims:
    # LAUNCHING: Jobman granted it and nobody ever observed it, which every recorded placement does right after its save
    # (a claim from a state moved aside was observed, and its workers may live: a person handles those)
    if c.get('experiment_id') == EXP and c.get('run_id') not in known and (c.get('state') == 'LAUNCHING' or c['run_id'] in closing):
      if c['run_id'] not in closing:
        closing.append(c['run_id'])
        save()   # recorded before the first ABSENT, which turns the claim UNKNOWN (no longer recognisable as stranded)
      r = sweep.jobman('observe', token=c['run_id'], state='ABSENT', detail=dict(reason='claim never recorded by the controller'))
      sweep.log(f'unrecorded claim {c["run_id"][:12]} on {c.get("resource_id")}: reported ABSENT ({r.get("state")})')


def checkpoint_uri(ctx, run, update, mpu):
  return f'{sweep.SWEEP["prefix"]}/{ctx.spec["training"]["output"]}/{run}/checkpoints/{update * mpu}/model_params'


def checkpoint_manifest(ctx, train_state, now=None):
  """runs/<experiment>/checkpoints.json, read by the separate screening-eval controller: one entry per eval label, with the
  checkpoint path once the microbatches per update are known (from the fixed layout, which every launch and pin follows) and
  "saved" by checkpoint_for's rule (2 updates past the save step, or the run DONE)."""
  hw = train_state.get('hardware')
  stored = (hw or {}).get('layout_def')
  by_name = None
  if hw and hw.get('accelerator') in sweep.LAYOUTS:
    by_name = next((x for x in sweep.LAYOUTS[hw['accelerator']] if x['name'] == hw.get('layout')), None)
  labels = {}
  for label in ctx.labels:
    m = ctx.label_map[label]
    run = (train_state.get('runs') or {}).get(m['run']) or {}
    # the stored definition first (after an out-of-memory fallback run['mpu'] holds the failed attempt's value until
    # relaunch), then what the run actually launched with, and sweep.json's entry of that name only for a run never launched
    gbs = ctx.frozen['global_batch_size']
    if stored:
      mpu = mpu_of(stored, gbs)
    elif run.get('mpu') or run.get('launched_at'):
      mpu = run.get('mpu')   # launched: only its own record counts (None until known: no path rather than a guessed one)
    else:
      mpu = mpu_of(by_name, gbs) if by_name else None
    labels[label] = dict(run=m['run'], update=m['update'], epoch=m['epoch'], instance=run.get('instance'),
                         checkpoint=checkpoint_uri(ctx, m['run'], m['update'], mpu) if mpu else None,
                         saved=checkpoint_for(ctx, label, train_state) is not None)
  return dict(experiment=EXP, updated_at=time.time() if now is None else now, labels=labels)


# ------------------------------------------------------------------------------------------------ training phase
def pin_sweep_values(spec):
  """The values supervisor.py reads from sweep.json that decide what is trained and evaluated (output prefix, base
  checkpoint, model revision) come from the spec instead, so an edit of the shared sweep.json between restarts cannot give
  the arms different starting points or outputs."""
  t = spec['training']
  if spec['data']['full_uri'].split('/data/')[0] != t['output_prefix']:
    raise ValueError('data and outputs must share the experiment prefix')
  sweep.SWEEP = dict(sweep.SWEEP, prefix=t['output_prefix'], base_checkpoint=t['base_checkpoint'], model_revision=t['model_revision'])


def configure_train(ctx):
  spec = ctx.spec
  if s60.PIN != spec['recipe']['commit'] or ev.PIN != spec['eval']['commit']:
    raise ValueError('supervise_60k / eval_60k pins differ from the spec')
  pin_sweep_values(spec)
  for uri in [sweep.SWEEP['prefix'], sweep.SWEEP['base_checkpoint'], spec['data']['full_uri']] + [a['data_uri'] for a in ctx.arms.values()]:
    if not uri.startswith(f'gs://{BUCKET}/'):
      raise ValueError(f'{uri} is outside gs://{BUCKET} (training uses its region\'s bucket)')
  s60.RECIPE = dict(ctx.recipe, training_rows=ctx.frozen['rows'], train_jsonl_sha256=None)   # supervise_60k's prepare stub
  s60.NAME = EXP
  s60.ZONE = spec['training']['zone']
  s60.TARGET_NAME = s60.TARGET_RESOURCE = s60.TARGET_OWNER = None   # no named-slice path
  sweep.EXPERIMENT_ID = EXP
  sweep.POOL_RUN = POOL_RUN
  sweep.UNIT = TRAIN_UNIT
  sweep.RECIPE = ctx.recipe
  sweep.RUN_DIR = RUN_DIR
  sweep.STATE_PATH = RUN_DIR / 'supervisor-state.json'
  sweep.STATUS_PATH = RUN_DIR / 'supervisor-status.json'
  sweep.REGION, sweep.ZONES, sweep.BUCKET = REGION, [spec['training']['zone']], BUCKET
  sweep.RUNTIME = f'{sweep.HOST_BASE}/runtime/{EXP}-train'   # its own venv: MaxText's editable install points at this clone
  sweep.RUNS = ctx.run_specs()
  sweep.eval_labels = lambda: []
  sweep.EVAL_ACCELERATORS = None


class TrainSupervisor(s60.Supervisor):

  def __init__(self, ctx):
    self.ctx, self._arm = ctx, None
    super().__init__()
    stale = sorted(set(self.state['runs']) - set(sweep.RUNS))
    if stale:
      raise ValueError(f'state has runs of other settings {stale}; first drain it (Jobman lifecycle PAUSED until it holds no placement), then move {sweep.STATE_PATH} aside')
    if self.state.setdefault('arms_sha256', ctx.digest) != ctx.digest:
      raise ValueError(f'state was made from other frozen arms; first drain it (Jobman lifecycle PAUSED until it holds no placement), then move {sweep.STATE_PATH} aside')
    self.state.setdefault('build', dict(status='PENDING', failures=0))
    self.state.setdefault('hardware', None)

  # ---------------------------------------------------------------- paths on the hosts
  def src(self):
    return f'{sweep.Supervisor.src(self)}-{EXP}'

  def remote_sft(self):
    return f'{self.src()}/{REL}/sft'

  def recipe_path(self, run):
    return f'{self.remote_sft()}/lencap/recipe-{run}.json'

  def host_data(self, role):
    return f'{sweep.HOST_BASE}/data/{self.ctx.data_dir_name(role)}/sft/train.jsonl'

  def build_work(self):
    return f'{sweep.HOST_BASE}/lencap-build/{EXP}'

  def data_path(self):
    if self._arm is None:
      raise RuntimeError('data_path() outside start_train')
    return self.host_data(self.ctx.runs[self._arm])

  def extra_env(self):
    if self._arm is None:
      raise RuntimeError('extra_env() outside start_train')
    return {'SFT_RECIPE_PATH': self.recipe_path(self._arm)}

  # ---------------------------------------------------------------- one accelerator type and layout for both arms
  def training_started(self):
    """True once any arm's launch was recorded (start_train saves launched_at before it dispatches anything)."""
    return any(r.get('launched_at') or r.get('mpu') or r.get('pin') or r.get('step') for r in self.state['runs'].values())

  def effective_hardware(self):
    """The fixed type and layout; an unused fix (nothing placed, no arm ever launched) no longer binds."""
    hw = self.state.get('hardware')
    if hw and not self.live() and not self.training_started():
      return None
    return hw

  def usable(self):
    hw = self.effective_hardware()
    if hw and not self.layout_ok():
      return []   # no slice could launch an arm: blocked() reports it once nothing is placed
    return [a for a in self.ctx.accelerators() if hw is None or a == hw['accelerator']]

  def layout_ok(self):
    try:
      self.layout(self.state['hardware']['accelerator'])
      return True
    except (RuntimeError, KeyError, TypeError):
      return False

  def layout(self, acc):
    """The fixed layout as it was when fixed (state), checked against sweep.json's current entry of that name: the base
    start_train resolves a pinned run's layout by name from the working tree, so an edited entry must stop the launch."""
    hw = self.state.get('hardware')
    if not hw or hw['accelerator'] != acc:
      raise RuntimeError(f'no layout fixed for {acc}: {hw}')
    current = next((x for x in sweep.LAYOUTS.get(acc, []) if x['name'] == hw['layout']), None)
    fixed = hw.get('layout_def')
    if fixed is None:   # state from before definitions were stored: adopt sweep.json's only while no arm has launched
      if self.training_started():
        raise RuntimeError(f'no stored definition of layout {hw["layout"]} for arms already launched: a person decides')
      if current is None:
        raise RuntimeError(f'layout {hw["layout"]} is not in sweep.json and no definition was stored')
      fixed = hw['layout_def'] = current
    if current != fixed:
      raise RuntimeError(f'sweep.json layout {hw["layout"]} changed since it was fixed: {current} != {fixed}')
    return fixed

  def capacity(self, dry=False):
    self._claim_failed, self._held_back = False, set()
    try:
      return super().capacity(dry=dry)
    finally:   # candidates held back after a failed claim were not refused: no cooldown for them (the failed one keeps its)
      for rid in self._held_back:
        self.state['pool_skip'].pop(rid, None)

  def probe_slot(self, rid, acc, central, allowed):
    if getattr(self, '_claim_failed', False):
      # a failed claim may have been granted with its reply lost: no further claim this tick (the next tick's
      # reconciliation sees such a claim and counts it toward the two)
      self._held_back.add(rid)
      return 'a claim failed earlier this tick'
    if acc not in self.usable():
      return f'{acc} not usable here (usable: {self.usable()})'
    result = super().probe_slot(rid, acc, central, allowed)
    if not isinstance(result, str) and any(o['node_id'] == result[1] for o in self.state.get('orphans', [])):
      return 'units of this controller on that node not confirmed stopped'   # eval_60k's rule
    return result

  def claim(self, rid, ident, node_id, acc, pool_exps):
    usable = self.usable()
    if acc not in usable or ident.get('zone') != self.ctx.spec['training']['zone'] or pool_exps:
      raise ValueError(f'refusing {acc} in {ident.get("zone")} (usable {usable} in {self.ctx.spec["training"]["zone"]}, pool {pool_exps})')
    previous = self.state.get('hardware')
    if self.effective_hardware() is None:
      if previous:
        self.state.setdefault('hardware_history', []).append(dict(previous, dropped_at=time.time()))
      lay = sweep.Supervisor.layout(self, acc)
      self.state['hardware'] = dict(accelerator=acc, layout=lay['name'], layout_def=lay, fixed_at=time.time(), resource_id=rid)
      sweep.log(f'hardware fixed for both arms: {acc} {self.state["hardware"]["layout"]}')
    try:
      return super().claim(rid, ident, node_id, acc, pool_exps)   # saves the fix together with the placement
    except BaseException:
      self._claim_failed = True
      self.state['hardware'] = previous
      if previous and self.state.get('hardware_history') and self.state['hardware_history'][-1].get('fixed_at') == previous.get('fixed_at'):
        self.state['hardware_history'].pop()
      raise

  def fail_attempt(self, p, why, oom=False):
    """The failed attempt's workers must be confirmed stopped before its arm may run elsewhere; otherwise the arm stays
    blocked as an orphan and the claim is held (release -> DRAINING).

    Out-of-memory before the attempt's first step moves the fixed layout (both arms) to the type's next one. The one thing
    that must never happen is resuming a checkpoint written under the old layout with the new one (checkpoint steps count
    microbatches), and steps without a checkpoint are void (a restart begins from scratch). So the change is made only
    when every worker of every arm is confirmed stopped (this attempt's; a running peer's, stopped and requeued here; no
    placement launching; no orphan), and then a listing of every launched arm's checkpoints, taken after those stops, is
    empty. The runs' recorded steps and pins are reset with it. The change is made in memory first, so the parent's save
    stores it together with the failure."""
    name, units = p['run'], list(p['attempt'].get('units') or [])
    stopped = self.stop_confirmed(p, units)
    hw = self.state.get('hardware')
    if oom and stopped and not self.state['runs'][name]['step'] > p['attempt']['start_step']:
      acc = p['accelerator']
      names = [x['name'] for x in sweep.LAYOUTS.get(acc, [])]
      peers = [x for x in self.live() if x.get('run') and x['session'] != p['session']]
      launching = [x for x in self.live() if x.get('launching') and x['session'] != p['session']]
      if (hw and hw['accelerator'] == acc and not launching and not self.state.get('orphans') and self.layout_ok()
          and hw['layout'] in names and names.index(hw['layout']) + 1 < len(names)
          and (not peers or self.no_checkpoints(p))   # a peer is never interrupted for a fallback a checkpoint already rules out
          and all(self.requeue_peer(x) for x in peers)   # memory is shape-bound: the peer cannot fit the old layout either
          and self.no_checkpoints(p)):   # listed after every worker is stopped, so no save can land after the check
        hw.setdefault('changes', []).append(dict(at=time.time(), from_layout=hw['layout'], why='out of memory before a step'))
        hw['layout'] = names[names.index(hw['layout']) + 1]
        hw['layout_def'] = next(x for x in sweep.LAYOUTS[acc] if x['name'] == hw['layout'])
        for nf in self.state['node_failures'].values():   # those failures were the layout's, not the nodes'
          nf['count'] = 0
        for r in self.state['runs'].values():   # no checkpoint anywhere: every arm starts over on the new layout
          r.update(step=0, pin=None)
        # the parent counts this (old-layout) failure on the node right after; -1 makes that 0 in the same save
        self.state['node_failures'][p['node_id']]['count'] = -1
        sweep.log(f'both arms move to layout {hw["layout"]} (all workers stopped, no checkpoint in the bucket)')
      else:
        sweep.log(f'layout stays {hw and hw["layout"]}: a placement is launching, an orphan or a checkpoint exists, a peer '
                  f'did not stop, or no layout is left')
    if not stopped:
      # The parent would clear the attempt (and with it the unit list) and could later release with nothing left to
      # check: count the failure here, then hold the claim in DRAINING with these units (release) instead.
      nf = self.state['node_failures'][p['node_id']]
      progressed = self.state['runs'][name]['step'] > p['attempt']['start_step']
      nf['count'] = 0 if progressed else nf['count'] + 1
      nf['history'].append(dict(at=time.time(), run=name, attempt=p['attempt']['id'], why=why[:500], oom=oom,
                                progressed=progressed, stopped=False))
      self.keep_orphan(p, name, units)
      self.release(p, f'attempt failed ({why[:200]}); its workers are not confirmed stopped')
      return
    try:
      # its layout_index only seeds a later fix (layout() follows state['hardware']); it reads LAYOUTS[acc] on an OOM,
      # so an accelerator gone from sweep.json is passed as a plain failure (layout() then refuses the next launch)
      super().fail_attempt(p, why, oom and p['accelerator'] in sweep.LAYOUTS)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
      # its own (redundant) stop SSH raised before it requeued the run: give the slice up instead (release is
      # exception-safe); a layout change made above stays valid, its conditions were checked with every worker stopped
      self.release(p, f'failed attempt could not be stopped: {str(e)[-200:]}')

  def requeue_peer(self, x):
    """Stop the other arm's attempt before a layout change; True once its workers are confirmed stopped and its arm is
    back in the queue (not counted as a failure of its node)."""
    if not self.stop_confirmed(x, list((x.get('attempt') or {}).get('units') or [])):
      return False
    sweep.log(f'{x["session"]} {x["run"]} stopped for the layout change')
    self.state['runs'][x['run']].update(status='PENDING', session=None)
    x.update(run=None, attempt=None)
    self.set_phase(x, 'READY')
    return True

  def observe(self, p, state_name, **detail):
    """When Jobman ends the claim (preemption, lease lost), stop what this placement started and dispatch nothing more:
    the base drive keeps dispatching after observe() returns, and a run back in the queue must not train twice."""
    was_closed, attempt, label = p.get('closed'), p.get('attempt'), p.get('run')
    result = super().observe(p, state_name, **detail)
    if p.get('closed') and not was_closed and p.get('phase') != 'RELEASING':
      units, tokens = list((attempt or {}).get('units') or []), []
      b = self.state['build']
      if b.get('status') == 'RUNNING' and b.get('session') == p['session']:
        units.append(f'{sweep.UNIT}-build')
        tokens.append(b.get('launch_id'))
      if p.get('phase') == 'SETUP' and p.get('setup_unit'):
        units.append(p['setup_unit'])
        tokens.append(p.get('setup_token'))
      launching, cancel = p.pop('launching', None), p.pop('launch_token', None)
      tokens.append(cancel)
      cancel = [t for t in tokens if t]
      if launching:
        units.append(self.arm_pattern(launching))   # an interrupted launch: its units are not recorded
      if units and not self.stop_confirmed(p, units, cancel):
        self.keep_orphan(p, label or launching, units, cancel)
      sweep.log(f'{p["session"]} claim ended while {p["phase"]} ({label or launching}); placement closed')
      p.update(attempt=None, phase='CLOSED', phase_at=time.time())
      self.save()
    return result

  # ---------------------------------------------------------------- stopping units, orphans
  def arm_pattern(self, run):
    """This arm's training units on a host (the base start_train names them {UNIT}-{run without dots}-{attempt}-w{worker});
    never the other arm's."""
    return f'{sweep.UNIT}-{run.replace(".", "")}-*'

  def cancel_marker(self, token):
    return f'{sweep.HOST_BASE}/run/.lencap-cancel-{token}'

  def launch_lock(self, wait=None):
    """Shell prefix taking this controller's host launch lock (held until the remote shell exits). Every launch command
    checks its cancel marker under it, and every cleanup takes it before leaving a marker, so a launch command that
    stalls anywhere either finishes before the cleanup looks for units or finds the marker."""
    run_dir, lock = shlex.quote(f'{sweep.HOST_BASE}/run'), shlex.quote(f'{sweep.HOST_BASE}/run/.lencap-launch.lock')
    return f'mkdir -p {run_dir} && exec 9>>{lock} && flock {f"-w {wait} " if wait else ""}9 || exit 1; '

  def stop_confirmed(self, p, units, cancel=None):
    """Stop units (names or `*` patterns) on every host of p; True only when every host answers that none of them is left
    in any state but inactive or failed (eval_60k's check). With cancel (launch tokens), first leave those launches' cancel
    markers under the host launch lock (see launch_lock), so no cancelled launch can start a unit afterwards."""
    if not units:
      return True
    names = shlex.join(units)
    services = shlex.join(u if u.endswith('*') else f'{u}.service' for u in units)
    tokens = [cancel] if isinstance(cancel, str) else [t for t in (cancel or []) if t]
    # always under the host launch lock: a launch command in flight finishes (its unit then exists and is stopped here)
    marker = self.launch_lock(wait=90) + (f'touch {" ".join(shlex.quote(self.cancel_marker(t)) for t in tokens)} || exit 1; '
                                          if tokens else '')
    command = (f'{marker}sudo -n systemctl stop {names} 2>/dev/null; '
               f'states=$(systemctl list-units --all --plain --no-legend {services}) || exit 1; '
               '''awk 'NF && $3 != "inactive" && $3 != "failed" { exit 1 }' <<< "$states" && echo STOPPED''')

    def stop(w):
      try:
        r = sweep.ssh(p, command, w, timeout=120, check=False)
        return r.returncode == 0 and sweep.last_line(r) == 'STOPPED'
      except Exception:  # pylint: disable=broad-except
        return False
    try:
      return all(sweep.per_host(p, stop))
    except Exception:  # pylint: disable=broad-except
      return False

  def keep_orphan(self, p, run, units, cancel=None):
    """Workers that may still run on a slice: their arm stays off every slice until they are confirmed stopped or the
    slice is gone or replaced (after ORPHAN_DEADLINE the record is flagged for a person, never dropped)."""
    orphans = self.state.setdefault('orphans', [])
    same = next((o for o in orphans if (o['session'], o['run']) == (p['session'], run)), None)
    if same:   # one record per slice and arm: merge
      same['units'] = sorted(set(same['units']) | set(units))
      same['cancel'] = same.get('cancel') or cancel
      same['build'] = same.get('build') or f'{sweep.UNIT}-build' in units
      return
    sweep.log(f'{p["session"]} units of {run} not confirmed stopped ({units}); blocked until they are or {p["tpu_name"]} is gone')
    orphans.append(dict(session=p['session'], tpu_name=p['tpu_name'], zone=p['zone'], node_id=p['node_id'], hosts=p['hosts'],
                        run=run, units=list(units), cancel=cancel, build=f'{sweep.UNIT}-build' in units, since=time.time(),
                        polled_at=0))   # checked again on the next tick

  def node_gone(self, p):
    """True when the cloud positively says nothing of ours can run on p's node: deleted, replaced (another id), or
    preempted/terminated/stopped (terminal states). Unhealthy, unreachable, stopping or deleting is not gone."""
    node = sweep.describe(p['tpu_name'], p['zone'])
    return (node is None or str(node.get('id')) != p['node_id']
            or node.get('state') in ('PREEMPTED', 'TERMINATED', 'STOPPED'))   # terminal; STOPPING/DELETING may still run

  def chase_orphans(self):
    now, keep = time.time(), []
    for o in self.state.get('orphans', []):
      if now - o['since'] >= ORPHAN_DEADLINE and not o.get('stale'):
        # never dropped on time alone (a stalled trainer has no lifetime limit): flagged for a person instead
        o['stale'] = True
        sweep.log(f'{o["session"]} orphan units of {o["run"]} on {o["tpu_name"]} unconfirmed for '
                  f'{ORPHAN_DEADLINE // 3600} h: needs a person (stop them, then drop the record from state)')
      if now - o.get('polled_at', 0) >= sweep.POLL_EVERY:
        o['polled_at'] = now
        try:
          if self.node_gone(o):
            sweep.log(f'{o["session"]} orphan slice {o["tpu_name"]} gone, replaced or preempted; {o["run"]} unblocked')
            continue
          if self.stop_confirmed(o, o['units'], o.get('cancel')):
            sweep.log(f'{o["session"]} orphan units of {o["run"]} stopped; arm unblocked')
            continue
        except Exception as e:  # pylint: disable=broad-except
          sweep.log(f'{o["session"]} orphan check: {e}')
      keep.append(o)
    self.state['orphans'] = keep

  def reconcile_claims(self):  # noqa: D401
    """A claim Jobman granted that this state never recorded (a crash or lost reply between the claim and the save)
    holds a slot nobody drives. Nothing was dispatched on it (dispatch follows the save), so it is reported ABSENT
    (Jobman's claim token is its run id) until Jobman closes it."""
    reconcile_claims(self.state, self.save)

  def tick(self):
    self.chase_orphans()
    try:
      self.reconcile_claims()
    except Exception as e:  # pylint: disable=broad-except
      sweep.log(f'claim reconciliation: {e}')
    super().tick()

  # ---------------------------------------------------------------- capacity
  def build_exhausted(self):
    b = self.state['build']
    return b['status'] == 'FAILED' and b.get('failures', 0) >= MAX_BUILD_FAILURES

  def wants_slot(self):
    """At most one slice per arm (2): both arms train at once when two slices of the fixed type are free, else in turn."""
    if self.state['build']['status'] != 'READY' and any(o.get('build') for o in self.state.get('orphans', [])):
      return False   # no slice could stage until the orphan builder is confirmed stopped or its slice is gone
    if self.build_exhausted() or len(self.live()) + len(self.state.get('reconciling', [])) >= len(ROLES):
      return False   # every claim counts toward the two, draining ones and those being closed included
    usable = [p for p in self.live() if not p.get('run') and not p.get('launching') and p['phase'] not in ('DRAINING', 'RELEASING')]
    return len(self.unplaced()) > len(usable)   # a draining or releasing slice will take no arm

  def save(self):
    super().save()
    try:   # derived: rewritten on every save, and its failure must not undo anything the state already recorded
      sweep.atomic(RUN_DIR / 'checkpoints.json', checkpoint_manifest(self.ctx, self.state))
    except Exception as e:  # pylint: disable=broad-except
      sweep.log(f'checkpoints.json not written: {e}')

  # ---------------------------------------------------------------- data build (worker 0 of one slice) and staging
  def stage(self, p):
    """supervise_60k.drive calls this every tick while p waits in WAIT_PREPARE; True moves p to READY."""
    if p.get('closed') or p.get('phase') != 'WAIT_PREPARE':
      return False   # e.g. observe() just found the claim ended
    b = self.state['build']
    if b['status'] == 'READY':
      self.stage_inputs(p)
      return True
    if self.build_exhausted():
      self.release(p, f'data build failed {b["failures"]} times: {str(b.get("error"))[:300]}')
      return False
    if b['status'] == 'RUNNING':
      if b.get('session') == p['session']:
        self.poll_build(p)
        if self.state['build']['status'] == 'READY':
          self.stage_inputs(p)
          return True
        return False
      owner = self.state['placements'].get(b.get('session'))
      if owner and not owner.get('closed') and owner.get('phase') == 'WAIT_PREPARE':
        return False   # another slice is building
    if any(o.get('build') for o in self.state.get('orphans', [])):
      # a builder on a lost or released slice is not confirmed stopped yet: wait a while, then free this slice
      p.setdefault('orphan_wait_since', time.time())
      if time.time() - p['orphan_wait_since'] > ORPHAN_WAIT:
        self.release(p, f'waited {ORPHAN_WAIT // 60} min for an unconfirmed builder to stop')
      return False
    p.pop('orphan_wait_since', None)
    self.start_build(p)
    return False

  def build_probe(self, job_sha):
    work, unit = self.build_work(), f'{sweep.UNIT}-build'
    result, log = f'{work}/result-{job_sha[:12]}.json', f'{work}/build.log'
    return (f'if systemctl is-active --quiet {unit}; then echo "RUNNING $(grep -o "BUILD_PHASE=[a-z_0-9]*" {log} | tail -1)"; '
            f'elif test -f {result}; then echo "READY $(cat {result})"; '
            f'else echo "STOPPED $(tail -c 800 {log} 2>/dev/null | tr "\\n" " ")"; fi')

  def start_build(self, p):
    job = build_job(self.ctx, f'{sweep.RUNTIME}/tokenizer-{sweep.SWEEP["model_revision"]}')
    job_sha, script = sha256(job), BUILD_SCRIPT.read_bytes()
    work, unit = self.build_work(), f'{sweep.UNIT}-build'
    script_path, job_path = f'{work}/lencap_build.py', f'{work}/job-{job_sha[:12]}.json'
    launch = uuid.uuid4().hex[:8]
    # Ownership first: after a lost SSH reply or a crash past this save the build stays with this placement (its next
    # poll finds the unit running, a result, or neither), so a second slice never starts a second builder.
    self.state['build'] = dict(status='RUNNING', session=p['session'], started_at=time.time(), job_sha256=job_sha,
                               script_sha256=sha256(script), launch_id=launch, launched=False,
                               failures=self.state['build'].get('failures', 0), history=self.state['build'].get('history', []))
    p['build_polled_at'] = time.time()
    self.save()
    marker = shlex.quote(self.cancel_marker(launch))   # left by release/observe/build_failed: this launch never starts
    inner = f'test -e {marker} && exit 0; exec {shlex.join([f"{sweep.RUNTIME}/venv/bin/python", "-u", script_path, job_path, work, launch])}'
    if '$' in inner or '%' in inner:   # systemd-run expands both in its arguments
      raise ValueError(f'build command has $ or %: {inner[:200]}')
    # Every failure path confirms the previous builder stopped (build_failed, release, observe), so the launch never needs
    # to stop one itself; a stalled earlier launch command can only reach its own cancel check.
    command = self.launch_lock() + '; '.join([
                         f'if test -e {marker}; then echo CANCELLED; exit 3; fi', f'mkdir -p {shlex.quote(work)} || exit 1',
                         file_command(script, script_path), file_command(job, job_path),
                         sweep.systemd_run(unit, ['/bin/sh', '-c', inner],
                                           dict(HOME=f'/home/{sweep.TPU_USER}', PYTHONUNBUFFERED='1'), f'{work}/build.log', work)])
    out = sweep.last_line(sweep.ssh(p, command, 0, timeout=300))
    if out != unit:
      raise RuntimeError(f'build launch on {p["tpu_name"]}: {out!r}')
    self.state['build']['launched'] = True
    sweep.log(f'{p["session"]} data build started (job {job_sha[:12]}, launch {launch})')
    self.save()

  def build_failed(self, p, why):
    """Every failure cancels this launch and confirms its builder stopped (a launch whose reply was lost may still start),
    else keeps it as a builder orphan, which blocks any new builder and any new claim until resolved."""
    b = self.state['build']
    if not self.stop_confirmed(p, [f'{sweep.UNIT}-build'], b.get('launch_id')):
      self.keep_orphan(p, None, [f'{sweep.UNIT}-build'], b.get('launch_id'))   # no second builder while it may run
    b.update(status='FAILED', failures=b.get('failures', 0) + 1, error=why[-800:], at=time.time())
    b.setdefault('history', []).append(dict(at=time.time(), session=p['session'], why=why[-400:]))
    sweep.log(f'{p["session"]} data build failed ({b["failures"]}/{MAX_BUILD_FAILURES}): {why[-400:]}')
    self.save()

  def poll_build(self, p):
    b, now = self.state['build'], time.time()
    if now - b['started_at'] > BUILD_DEADLINE:   # before any SSH: probes that time out or answer nothing count too
      self.build_failed(p, f'no result within {BUILD_DEADLINE // 60} min ({str(b.get("progress"))[:100]})')
      return
    if now - p.get('build_polled_at', 0) < BUILD_POLL:
      return
    p['build_polled_at'] = now
    line = sweep.last_line(sweep.ssh(p, self.build_probe(b['job_sha256']), 0, timeout=120, check=False))
    if line.startswith('READY '):
      try:
        res = json.loads(line[6:])
        if (res.get('launch_id'), res.get('script_sha256')) != (b.get('launch_id'), b.get('script_sha256')):
          raise ValueError(f'result of launch {res.get("launch_id")} (script {str(res.get("script_sha256"))[:12]}), '
                           f'not of this launch {b.get("launch_id")}')
        check_build_result(self.ctx, res, b['job_sha256'])
      except (ValueError, KeyError, TypeError) as e:
        self.build_failed(p, f'result rejected: {e}')
        return
      self.state['build'] = dict(status='READY', session=p['session'], at=now, job_sha256=b['job_sha256'],
                                 launch_id=b['launch_id'], failures=b.get('failures', 0), history=b.get('history', []), result=res)
      sweep.log('data built: ' + '; '.join(f'{k} {v["rows"]} rows sha256 {v["sha256"][:12]} recount {v.get("recount")}'
                                           for k, v in res['arms'].items()))
      self.save()
    elif line.startswith('RUNNING'):
      b.update(progress=line[:200], launched=True)
    elif line.startswith('STOPPED'):
      self.build_failed(p, line if b.get('launched') else f'launch not confirmed; {line}')
    # an empty line is an SSH failure: the slice check decides whether the slice is gone, the deadline whether to give up

  def stage_command(self):
    sft, cmds = self.remote_sft(), ['set -e']
    for name, contents in self.ctx.workers.items():
      cmds.append(file_command(contents, f'{sft}/worker/{name}'))
    for role in ROLES:
      a = self.ctx.arms[role]
      cmds.append(file_command(self.ctx.recipe_bytes(role), self.recipe_path(a['run'])))
      cmds.append(data_command(a['data_uri'], self.host_data(role), a['train_jsonl_sha256']))
    return '; '.join(cmds + ['echo STAGED'])

  def stage_inputs(self, p):
    """Every host: the pinned worker, both arms' recipes and both arm files (from the bucket), all SHA-256 checked."""
    command = self.stage_command()
    outs = sweep.per_host(p, lambda w: sweep.last_line(sweep.ssh(p, command, w, timeout=1200)))
    if outs != ['STAGED'] * p['hosts']:
      raise RuntimeError(f'stage: {outs}')

  def no_checkpoints(self, p):
    """True only when no launched arm has a checkpoint in the bucket (listing errors count as 'maybe')."""
    try:
      return not any(self.outputs_exist(p, n, 'checkpoints/') for n, r in self.state['runs'].items() if r.get('launched_at'))
    except Exception as e:  # pylint: disable=broad-except
      sweep.log(f'{p["session"]} checkpoint listing failed ({e}); treating as present')
      return False

  def start_train(self, p, name):
    hw = self.state.get('hardware')
    if not hw or hw['accelerator'] != p['accelerator']:
      self.release(p, f'{p["accelerator"]} slice, but both arms are fixed to {hw}')
      return
    pin = self.state['runs'][name].get('pin')
    if pin and (pin['accelerator'], pin['layout']) != (hw['accelerator'], hw['layout']):
      raise RuntimeError(f'{name} is pinned to {pin}, the fixed hardware is {hw}')
    if self.state['build']['status'] != 'READY':
      raise RuntimeError('arm data not built')
    self.layout(hw['accelerator'])   # the fixed definition still matches sweep.json (raises otherwise)
    self.ensure_src(p)
    if not self.stop_confirmed(p, [f'{sweep.UNIT}-lencap-*']):
      raise RuntimeError(f'units of this controller still running on {p["tpu_name"]}')
    self.stage_inputs(p)
    run = self.state['runs'][name]
    if not run.get('launched_at') and self.outputs_exist(p, name):
      # MaxText would resume from checkpoints this state never launched (e.g. a run name kept across a settings change,
      # such as the cap arm after a control_seed change), possibly on another layout: a person decides.
      run.update(status='HELD', held_reason=f'{sweep.SWEEP["prefix"]}/{self.ctx.spec["training"]["output"]}/{name}/ already '
                                            f'has outputs that this state never launched; delete or rename them, then set PENDING')
      sweep.log(f'{name} HELD: {run["held_reason"]}')
      self.save()
      return
    # Recorded before any worker can start. From here a checkpoint may exist, so the hardware fix is never dropped again;
    # and until the parent records the attempt, `launching` keeps the arm off every other slice (workers may already run
    # here if a launch reply is lost or the controller stops mid-launch).
    if not run.get('instance'):
      run['instance'] = uuid.uuid4().hex[:8]   # names this training's eval outputs (a retrain under the same run name gets new ones)
    run.update(launched_at=run.get('launched_at') or time.time(), launched_layout=hw['layout'])
    token = uuid.uuid4().hex[:8]
    p.update(launching=name, launch_token=token)
    self.save()
    marker, original, original_ssh = shlex.quote(self.cancel_marker(token)), sweep.systemd_run, sweep.ssh
    guard = f'if test -e {marker}; then echo CANCELLED; exit 3; fi; '

    def guarded(unit, command, env, log_path, workdir):
      # A launch cancelled by clear_launch/release/observe never starts: checked before systemd-run, and again inside the
      # unit, for a launch command that passed the first check and stalled until after the cleanup looked for units.
      inner = f'test -e {marker} && exit 0; exec {shlex.join(command)}'
      if '$' in inner or '%' in inner:   # systemd-run expands both in its arguments
        raise ValueError(f'training command has $ or %: {inner[:200]}')
      return guard + original(unit, ['/bin/sh', '-c', inner], env, log_path, workdir)

    def guarded_ssh(q, command, worker, **kw):   # the launch command: lock, then check, before the base's prep rotates files
      return original_ssh(q, self.launch_lock() + guard + command if guard in command else command, worker, **kw)
    self._arm, sweep.systemd_run, sweep.ssh = name, guarded, guarded_ssh
    try:
      super().start_train(p, name)
    finally:
      self._arm, sweep.systemd_run, sweep.ssh = None, original, original_ssh
    p.pop('launching', None)   # the attempt and its units are recorded now
    p.pop('launch_token', None)
    self.save()

  def unplaced(self, acc=None):
    busy = ({p.get('launching') for p in self.live()} | {o['run'] for o in self.state.get('orphans', [])}) - {None}
    return [n for n in super().unplaced(acc) if n not in busy]

  def clear_launch(self, p):
    """An interrupted launch on p: free its arm once whatever it may have started there is confirmed stopped."""
    if not self.stop_confirmed(p, [self.arm_pattern(p['launching'])], p.get('launch_token')):
      sweep.log(f'{p["session"]} interrupted launch of {p["launching"]}: units not confirmed stopped; arm stays reserved')
      return False
    sweep.log(f'{p["session"]} interrupted launch of {p["launching"]}: units stopped, arm back in the queue')
    p.pop('launching')
    p.pop('launch_token', None)
    self.save()
    return True

  def outputs_exist(self, p, run, sub=''):
    """Whether the run's output directory (or its sub directory) already holds anything, asked on worker 0 (the controller
    never lists buckets). Raises when the listing fails for another reason than an empty prefix."""
    uri = f'{sweep.SWEEP["prefix"]}/{self.ctx.spec["training"]["output"]}/{run}/{sub}'
    probe = (f'out=$(gcloud storage ls {shlex.quote(uri)} 2>&1); rc=$?; if [ $rc -eq 0 ] && [ -n "$out" ]; then echo EXISTS; '
             f'elif echo "$out" | grep -qi "matched no objects"; then echo ABSENT; else echo "ERROR rc=$rc $(echo "$out" | tail -c 300 | tr "\\n" " ")"; fi')
    line = sweep.last_line(sweep.ssh(p, probe, 0, timeout=120, check=False))
    if line not in ('EXISTS', 'ABSENT'):
      raise RuntimeError(f'listing {uri}: {line or "no answer"}')
    return line == 'EXISTS'

  # ---------------------------------------------------------------- restart safety and deadlines
  def start_setup(self, p):
    # eval_60k's fix: a restart between saving SETUP and dispatching it retries the launcher instead of failing on a
    # missing setup_unit every tick
    p['setup_unit'] = f'{sweep.UNIT}-setup-{self.commit()[:8]}'
    p.setdefault('setup_token', uuid.uuid4().hex[:8])
    self.save()
    guard = f'if test -e {shlex.quote(self.cancel_marker(p["setup_token"]))}; then echo CANCELLED; exit 3; fi; '
    original_ssh = sweep.ssh

    def guarded_ssh(q, command, worker, **kw):   # a setup launch cancelled by release/observe never starts
      return original_ssh(q, self.launch_lock() + guard + command if 'systemd-run' in command else command, worker, **kw)
    sweep.ssh = guarded_ssh
    try:
      super().start_setup(p)
    finally:
      sweep.ssh = original_ssh
    p['setup_started'] = True

  def setup_status(self, p):
    if not p.get('setup_started'):
      self.start_setup(p)
    return super().setup_status(p)

  def release(self, p, why):
    """Stop everything this placement started (confirmed), then release. Jobman reads ABSENT as "nothing of ours runs
    there", so while a stop is unconfirmed the claim is held in DRAINING (see drain()) and the arm kept as an orphan."""
    if p['phase'] in ('DRAINING', 'RELEASING'):
      return
    b = self.state['build']
    build = b.get('status') == 'RUNNING' and b.get('session') == p['session']
    run = p.get('launching') or p.get('run')
    run_units = (list((p.get('attempt') or {}).get('units') or [])
                 + ([self.arm_pattern(p['launching'])] if p.get('launching') else []))
    setup = p.get('phase') == 'SETUP' and p.get('setup_unit')
    units = run_units + ([f'{sweep.UNIT}-build'] if build else []) + ([p['setup_unit']] if setup else [])
    cancel = [t for t in (p.get('launch_token'), b.get('launch_id') if build else None,
                          p.get('setup_token') if setup else None) if t]
    for o in self.state.get('orphans', []):   # units of this placement still unresolved (e.g. a failed builder)
      if o['session'] == p['session']:
        units += [u for u in o['units'] if u not in units]
        cancel += [t for t in ([o.get('cancel')] if isinstance(o.get('cancel'), str) else (o.get('cancel') or [])) if t not in cancel]
    if units and not self.stop_confirmed(p, units, cancel):
      if run and run_units:
        self.keep_orphan(p, run, run_units, p.get('launch_token'))
      if build:
        self.keep_orphan(p, None, [f'{sweep.UNIT}-build'], b.get('launch_id'))   # no second builder while it may run
      if setup:
        self.keep_orphan(p, None, [p['setup_unit']], p.get('setup_token'))   # its node is not reclaimed meanwhile
      if run:
        self.state['runs'][run].update(status='PENDING', session=None)   # blocked by the orphan record meanwhile
      p.update(run=None, attempt=None, drain=dict(units=units, cancel=cancel))
      p.pop('launching', None)
      p.pop('launch_token', None)
      self.set_phase(p, 'DRAINING', release_reason=why)
      return
    p.pop('launching', None)
    p.pop('launch_token', None)
    super().release(p, why)

  def drain(self, p):
    """A DRAINING placement keeps its claim (reported RUNNING) until its units are confirmed stopped or its node is gone
    or replaced, then releases; past DRAIN_DEADLINE it is flagged for a person, never released on time alone."""
    d = p.get('drain') or {}
    if time.time() - p['phase_at'] > DRAIN_DEADLINE and not p.get('drain_flagged'):
      p['drain_flagged'] = True   # never released on time alone: Jobman would hand the node on with our units maybe alive
      sweep.log(f'{p["session"]} {p["tpu_name"]}: stop unconfirmed for {DRAIN_DEADLINE // 60} min; claim held, needs a person')
    if self.node_gone(p) or self.stop_confirmed(p, d.get('units') or [], d.get('cancel')):   # unhealthy is not gone
      sweep.Supervisor.release(self, p, p.get('release_reason') or 'drained')
      return
    self.observe(p, 'RUNNING', phase='DRAINING')

  def drive(self, p):
    if p.get('closed'):
      return
    if p['phase'] == 'DRAINING':
      self.drain(p)
      return
    if p['phase'] in ('CLONE', 'SETUP', 'WAIT_PREPARE', 'READY') and time.time() - p['phase_at'] > PHASE_DEADLINE:
      self.state['pool_skip'][p['resource_id']] = time.time() + sweep.POOL_SKIP
      self.release(p, f'{p["phase"]} over {PHASE_DEADLINE // 3600} h')
      return
    if p['phase'] == 'READY' and p.get('launching') and not self.clear_launch(p):
      if self.node_gone(p):   # nothing of that launch can run on a deleted, replaced or preempted node
        sweep.log(f'{p["session"]} {p["tpu_name"]} gone or replaced during the launch of {p["launching"]}; arm freed')
        p.pop('launching')
        p.pop('launch_token', None)
        sweep.Supervisor.release(self, p, 'slice gone or replaced')
        return
      self.observe(p, 'RUNNING', phase='READY')
      return   # retried next tick; the arm stays reserved to this slice meanwhile
    try:
      return super().drive(p)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
      # The base poll raises before its stale-progress check when a host keeps timing out: give such a slice up after
      # the same time the stale-progress rule allows (stopping is then confirmed or the arm kept as an orphan).
      a = p.get('attempt') or {}
      run = self.state['runs'].get(p.get('run')) or {}
      window = sweep.STALE_PROGRESS + (3600 if run.get('step', 0) == a.get('start_step') else 0)   # as check_train
      if p['phase'] == 'TRAIN' and a and time.time() - a.get('progress_at', time.time()) > window:
        self.release(p, f'no answer while training for {int((time.time() - a["progress_at"]) / 60)} min: {str(e)[-200:]}')
        return
      raise

  # ---------------------------------------------------------------- loop
  def require_active(self):
    life = self.lifecycle()
    if life != 'ACTIVE' and not self.live() and not self.state.get('orphans') and not self.state.get('reconciling'):
      sweep.log(f'Jobman lifecycle for {EXP} is {life}; register or set it ACTIVE before starting')
      raise SystemExit(2)
    return life

  def training_done(self):
    """Both arms DONE, nothing placed, and no orphan units left to chase (the eval phase would not chase them)."""
    return (all(r['status'] == 'DONE' for r in self.state['runs'].values()) and not self.live()
            and not self.state.get('orphans'))

  def blocked(self):
    """Why training cannot go on without a person, once nothing is placed: the data build failed MAX_BUILD_FAILURES
    times, or an arm is HELD (e.g. existing outputs) and nothing else can run."""
    if self.live() or self.state.get('reconciling'):   # a claim being closed needs this process to keep reporting it
      return None
    orphans = self.state.get('orphans', [])
    if self.effective_hardware() and not self.layout_ok() and all(o.get('stale') for o in orphans):
      # no arm can launch; orphans still being chased are finished first (their units may be alive)
      return f'the fixed layout {self.state["hardware"].get("layout")} no longer matches sweep.json'
    if self.state['build']['status'] != 'READY' and any(o.get('build') and o.get('stale') for o in orphans):
      return f'a builder on {[o["tpu_name"] for o in orphans if o.get("build")]} unconfirmed for over {ORPHAN_DEADLINE // 3600} h'
    if orphans:
      if all(o.get('stale') for o in orphans) and not self.unplaced():
        return f'orphan units unconfirmed for over {ORPHAN_DEADLINE // 3600} h: {[(o["tpu_name"], o["run"]) for o in orphans]}'
      return None
    if self.build_exhausted():
      return f'data build failed {self.state["build"]["failures"]} times: {str(self.state["build"].get("error"))[:300]}'
    held = sorted(n for n, r in self.state['runs'].items() if r['status'] == 'HELD')
    if held and not self.pending_runs():
      return f'runs HELD: {held}'
    return None

  def write_status(self, life):
    super().write_status(life)
    status = json.loads(sweep.STATUS_PATH.read_text())
    if status.get('phase') == 'DONE':
      status['phase'] = 'TRAINED'   # the base calls it DONE; evals follow
    status.update(stage='TRAIN', build={k: v for k, v in self.state['build'].items() if k != 'history'},
                  hardware=self.state.get('hardware'), arms=arm_summary(self.ctx), evals_planned=self.ctx.labels)
    sweep.atomic(sweep.STATUS_PATH, status)

  def run_training(self):
    sweep.log(f'{EXP} training: {list(sweep.RUNS)}, {self.ctx.frozen["rows"]} rows each, {self.ctx.frozen["updates"]} updates, '
              f'pin {self.commit()[:12]}, hardware {self.state.get("hardware")}')
    try:
      while not self.training_done():
        try:
          self.require_active()
          self.tick()
        except Exception as exc:  # pylint: disable=broad-except
          sweep.log(f'training tick failed: {type(exc).__name__}: {str(exc)[-800:]}')
        if self.training_done():
          break
        why = self.blocked()
        if why:
          sweep.log(f'{EXP} training blocked, needs a person: {why}')
          raise SystemExit(2)
        time.sleep(sweep.TICK)
    finally:
      if self.agent:
        self.agent.close()
        self.agent = None
    sweep.log(f'{EXP}: both arms trained')


# ------------------------------------------------------------------------------------------------ eval phase
def configure_eval(ctx):
  spec = ctx.spec
  if ev.PIN != spec['eval']['commit']:
    raise ValueError('eval_60k pin differs from the spec')
  ev.EXP = EXP
  ev.LABELS = tuple(ctx.labels)
  ev.RUN_DIR = RUN_DIR
  ev.TRAIN_STATE = RUN_DIR / 'supervisor-state.json'
  ev.TRAIN_RUN = None
  ev.ACCELERATORS = tuple(spec['eval']['accelerators'])
  ev.ZONE = spec['training']['zone']
  pin_sweep_values(spec)
  ev.configure()   # protocol.json from the pin (git show), sweep paths, labels, region, runtime
  if sweep.EVAL_SHA != spec['eval']['protocol_sha256'] or sweep.EVAL_PROTOCOL['schema'] != spec['eval']['schema']:
    raise ValueError(f'pinned protocol {sweep.EVAL_SHA[:12]} {sweep.EVAL_PROTOCOL.get("schema")} differs from the spec')
  sweep.STATE_PATH = RUN_DIR / 'eval-state.json'   # eval_60k refuses a state with training runs in it
  sweep.UNIT = EVAL_UNIT
  sweep.POOL_RUN = POOL_RUN
  ev.script_bytes()


class EvalSupervisor(ev.Supervisor):

  def __init__(self, ctx):
    self.ctx = ctx
    super().__init__()
    stale = sorted(set(self.state['evals']) - set(ev.LABELS))
    if stale:
      raise ValueError(f'eval state has labels of other settings {stale}; move {sweep.STATE_PATH} aside first')
    if self.state.setdefault('arms_sha256', ctx.digest) != ctx.digest:
      raise ValueError(f'eval state was made from other frozen arms; move {sweep.STATE_PATH} aside first')
    try:
      runs = json.loads(ev.TRAIN_STATE.read_text())['runs']
    except (OSError, ValueError, KeyError):
      runs = {}
    instances = {n: (runs.get(n) or {}).get('instance') for n in ctx.runs}
    if self.state.setdefault('train_instances', instances) != instances:
      raise ValueError(f'eval state belongs to training instances {self.state["train_instances"]}, the training state has '
                       f'{instances} (a retrain); move {sweep.STATE_PATH} aside first')

  def src(self):
    return f'{sweep.Supervisor.src(self)}-{EXP}-eval'

  def tick(self):
    try:
      reconcile_claims(self.state, self.save)
    except Exception as e:  # pylint: disable=broad-except
      sweep.log(f'claim reconciliation: {e}')
    super().tick()

  def all_done(self):
    """eval_60k's condition, plus no claim of this experiment still being closed (its loop and COMPLETED wait for it)."""
    return super().all_done() and not self.state.get('reconciling')

  def require_active(self):
    """eval_60k's gate, kept open while claims of this experiment are being reconciled; a COMPLETED experiment with every
    label DONE and nothing left to clean exits 0 (e.g. after the last closing of a restart)."""
    if self.state.get('reconciling'):
      return self.lifecycle()
    if (self.lifecycle() == 'COMPLETED' and not self.live() and not self.state.get('orphans')
        and all(e['status'] == 'DONE' for e in self.state['evals'].values())):
      self.write_status('COMPLETED')
      sweep.log(f'{EXP} COMPLETED')
      raise SystemExit(0)
    return super().require_active()

  def eval_checkpoint(self, label):
    try:
      state = json.loads(ev.TRAIN_STATE.read_text())
    except FileNotFoundError:
      return None
    return checkpoint_for(self.ctx, label, state)

  def start_eval(self, p, label):
    """Engines reuse raw and graded files from the host cache keyed by label and protocol only: before an attempt, every
    host drops a cache written for another training instance (a same-name retrain must not be graded on old samples)."""
    if not p.get('attempt') and self.eval_checkpoint(label):
      instance = label_instance(self.ctx, label, json.loads(ev.TRAIN_STATE.read_text()))
      sweep.per_host(p, lambda host: sweep.ssh(p, cache_command(sweep.HOST_BASE, label, sweep.EVAL_SHA[:12], instance), host,
                                               timeout=120))
    return super().start_eval(p, label)

  def eval_out(self, label):
    """The pinned protocol's prefix plus the training instance: engines skip chunks already in the output prefix, so a
    retrain under the same run name (same checkpoint URI) must not reuse an earlier training's chunks."""
    return f'{super().eval_out(label)}-{label_instance(self.ctx, label, json.loads(ev.TRAIN_STATE.read_text()))}'

  def write_status(self, life):
    super().write_status(life)
    status = json.loads(sweep.STATUS_PATH.read_text())
    try:
      runs = json.loads(ev.TRAIN_STATE.read_text())['runs']
    except (OSError, ValueError, KeyError):
      runs = {}
    status.update(stage='EVAL', arms=arm_summary(self.ctx),
                  runs={k: {x: r.get(x) for x in ('status', 'step', 'updates', 'mpu', 'pin', 'save_steps')} for k, r in runs.items()})
    sweep.atomic(sweep.STATUS_PATH, status)


# ------------------------------------------------------------------------------------------------ read-only views
def arm_summary(ctx):
  return {role: {k: a[k] for k in ('id', 'run', 'rows', 'mean_response_tokens', 'max_response_tokens', 'data_uri', 'train_jsonl_sha256')}
          for role, a in ctx.arms.items()}


def describe(ctx):
  """The `arms` action: everything derived, plus checkpoint and eval output paths (no remote calls)."""
  pin_sweep_values(ctx.spec)   # the same prefix the phases use, whatever sweep.json says
  try:
    train = json.loads((RUN_DIR / 'supervisor-state.json').read_text())
  except (OSError, ValueError):
    train = {}
  try:
    evals = json.loads((RUN_DIR / 'eval-state.json').read_text()).get('evals', {})
  except (OSError, ValueError):
    evals = {}
  protocol = git_show(ctx.spec['eval']['commit'], f'{REL}/eval/protocol.json')
  eval_prefix = f'{sweep.SWEEP["prefix"]}/eval/{sha256(protocol)[:12]}'
  hw = train.get('hardware')
  layouts = {hw['accelerator']: hw['layout']} if hw else {a: sweep.LAYOUTS[a][0]['name'] for a in ctx.accelerators()}
  gbs = ctx.frozen['global_batch_size']
  out = dict(experiment=EXP, parameters=ctx.params, rows=ctx.frozen['rows'], updates_per_epoch=ctx.frozen['updates_per_epoch'],
             updates=ctx.frozen['updates'], epoch_checkpoint_updates=ctx.frozen['epoch_checkpoint_updates'],
             untrained_row_passes=ctx.frozen['untrained_row_passes'], hardware=hw or f'not fixed yet; first claim picks one of {layouts}',
             build=(train.get('build') or {}).get('status', 'PENDING'), full=ctx.frozen['full'], arms={}, eval_labels={})
  for role, a in ctx.arms.items():
    run = (train.get('runs') or {}).get(a['run']) or {}
    out['arms'][role] = dict({k: v for k, v in a.items() if k not in ('row_table_sha256', 'tokens_sha256')},
                             status=run.get('status', 'PENDING'), step=run.get('step', 0),
                             output=f'{sweep.SWEEP["prefix"]}/{ctx.spec["training"]["output"]}/{a["run"]}')
  for label in ctx.labels:
    m = ctx.label_map[label]
    paths = {acc: f'{sweep.SWEEP["prefix"]}/{ctx.spec["training"]["output"]}/{m["run"]}/checkpoints/'
                  f'{m["update"] * mpu_of(next(x for x in sweep.LAYOUTS[acc] if x["name"] == lay), gbs)}/model_params'
             for acc, lay in layouts.items()}
    ready = checkpoint_for(ctx, label, train) if train else None
    out['eval_labels'][label] = dict(role=m['role'], epoch=m['epoch'], update=m['update'], checkpoint=ready[0] if ready else paths,
                                     checkpoint_saved=bool(ready),
                                     out=f'{eval_prefix}/{label}-' + (((train.get("runs") or {}).get(m["run"]) or {}).get("instance")
                                                                      or '<instance set at first launch>'),
                                     result=str(RUN_DIR / 'results' / f'eval-{label}.json'),
                                     status=(evals.get(label) or {}).get('status', 'PENDING'))
  return out


def register(ctx):
  import yaml  # pylint: disable=import-outside-toplevel
  from jobman.board import BoardRegistry, default_registry_path  # pylint: disable=import-outside-toplevel
  from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
  from jobman.database import Database  # pylint: disable=import-outside-toplevel
  db = Database()
  p = ctx.params
  entry = dict(id=EXP, title=f'Gemma 4 E4B 26K SFT length cap: cap {p["response_token_cap"]} vs source-matched control, '
                             f'lr {p["learning_rate"]:g}, {p["epochs"]} ep, then math eval',
               task_kind='training', portable_task=str(Path(__file__).resolve()), compatible_accelerators=ctx.accelerators(),
               allowed_regions=[REGION], artifact_buckets={REGION: [BUCKET]}, assigned_resource_ids=[],
               checkpoint_id=f'google/gemma-4-E4B@{sweep.SWEEP["model_revision"]}')
  RUN_DIR.mkdir(parents=True, exist_ok=True)
  with request_lock(db.root):
    registry = default_registry_path(db)
    original = registry.read_text()
    data = yaml.safe_load(original)
    if not any(row['id'] == EXP for row in data['experiments']):
      data['experiments'].append(entry)
      BoardRegistry.model_validate(data)
      (RUN_DIR / 'control-board.before-register.yaml').write_text(original)
      staging = registry.with_suffix('.yaml.lencap-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  before = db.experiment_states().get(EXP)   # before register_experiment_shards, which may create a lifecycle row
  db.register_experiment_shards(EXP, ['train', 'eval'])
  if before is None:
    db.set_experiment_lifecycle(EXP, 'ACTIVE', note=(
        f'User 2026-11-29: "8,192 + control", then "10,240 at 6e-5, 2 ep". Arms {", ".join(a["run"] for a in ctx.arms.values())} '
        f'({ctx.frozen["rows"]} rows, {ctx.frozen["updates"]} updates each), us-east5-a {"/".join(ctx.accelerators())}, '
        f'bucket {BUCKET}; then {len(ctx.labels)} math evals (protocol {ctx.spec["eval"]["protocol_sha256"][:12]}). '
        f'Status: {RUN_DIR / "supervisor-status.json"}'))
  row = db.experiment_states().get(EXP)
  print(f'Jobman: {EXP} registered; lifecycle {row["lifecycle"] if row is not None else None}')


HELD_LOCKS = []


def acquire_lock():
  """One controller process per run dir: a second `run` (e.g. by hand next to the unit) could fix another accelerator type
  and overwrite the first one's state."""
  RUN_DIR.mkdir(parents=True, exist_ok=True)
  handle = (RUN_DIR / 'controller.lock').open('a')
  try:
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError:
    handle.close()
    raise SystemExit(f'another lencap.py run holds {RUN_DIR / "controller.lock"}')
  return handle


def run_controller(ctx):
  """Training until both arms are DONE and released, then the evals. A restart in the eval phase goes straight to the
  evaluator, so it can drain its own placements and orphans even when the lifecycle is no longer ACTIVE."""
  HELD_LOCKS.append(acquire_lock())   # held for the life of the process
  configure_train(ctx)
  trainer = TrainSupervisor(ctx)
  if not trainer.training_done():
    trainer.reconcile_claims()   # before the lifecycle gate, which stays open while claims are being closed
    trainer.require_active()
    trainer.save()
    trainer.run_training()
  else:
    trainer.save()   # refreshes checkpoints.json
  configure_eval(ctx)
  evaluator = EvalSupervisor(ctx)
  reconcile_claims(evaluator.state, evaluator.save)   # before the shortcut and the gate (it inherits the training phase's closings)
  if (evaluator.lifecycle() == 'COMPLETED' and not evaluator.live() and not evaluator.state.get('orphans')
      and not evaluator.state.get('reconciling')
      and all(e['status'] == 'DONE' for e in evaluator.state['evals'].values())):
    evaluator.write_status('COMPLETED')   # a restart after the last label: nothing left to do
    sweep.log(f'{EXP} already COMPLETED; status rewritten')
    return
  evaluator.require_active()
  evaluator.save()
  evaluator.run()
  failed = sorted(k for k, e in evaluator.state['evals'].items() if e['status'] == 'FAILED')
  if failed:
    sweep.log(f'{EXP}: evals FAILED after {sweep.MAX_EVAL_FAILURES} attempts: {failed}; lifecycle left ACTIVE for a decision')
    raise SystemExit(2)


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument('action', choices=('freeze', 'arms', 'labels', 'register', 'candidates', 'run'))
  args = ap.parse_args()
  if args.action == 'freeze':
    frozen = freeze()
    print(json.dumps({role: {k: a[k] for k in ('run', 'rows', 'mean_response_tokens', 'data_uri', 'train_jsonl_sha256')}
                      for role, a in frozen['arms'].items()}, indent=1))
    return
  ctx = load_context()
  if args.action in ('arms', 'labels'):
    print(json.dumps(describe(ctx), indent=1))
    return
  if args.action == 'register':
    register(ctx)
    return
  if args.action == 'run':
    run_controller(ctx)
    return
  configure_train(ctx)
  trainer = TrainSupervisor(ctx)
  if trainer.training_done():
    configure_eval(ctx)
    evaluator = EvalSupervisor(ctx)
    evaluator.capacity(dry=True)
    print(json.dumps(dict(stage='EVAL', pool=evaluator.pool_note, verdicts=evaluator.verdicts), indent=1))
  else:
    trainer.capacity(dry=True)
    print(json.dumps(dict(stage='TRAIN', pool=trainer.pool_note, verdicts=trainer.verdicts), indent=1))


if __name__ == '__main__':
  main()
