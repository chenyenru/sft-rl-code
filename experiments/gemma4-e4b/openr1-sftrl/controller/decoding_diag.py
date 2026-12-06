"""Decoding diagnostic: re-decode MATH-500 with the best 26K SFT checkpoint at the instruction-tuned model's sampling.

User 2026-11-29, "Yes, run it", approving a re-decode of MATH-500 with the best checkpoint at temperature 1.0 to see how much
of the runaway-repetition truncation comes from decoding. Checkpoint: full-fp32w-lr6e-5 epoch 3 (update 606), whose
baseline under protocol e4b-openr1-math-benchmarks-v1 @ c2eeacf (temperature 0.6, top_p 0.95, 4 samples) is MATH-500
50.7% +- 1.8 with 22.8% of samples truncated (runs/gemma4-e4b-openr1-sftrl-20261112/results/eval-full-fp32w-lr6e-5-ep3.json).
This run changes only the sampling to the Gemma 4 model card's (temperature 1.0, top_p 0.95, top_k 64, as the
gemma-4-E4B-it AIME 2026 reference run on the same vllm-torchtpu 0.29.0 engine), MATH-500 only, 2 samples per problem,
16 chunks. Prompt, token limit (16,384), engine settings, runtime, conversion and grading are the pinned protocol's.

It reuses controller/eval_60k.py (claim, setup, staging, per-chip vLLM engines, aggregate, release) with that module's
settings replaced, its own host clone (<pin>-decoding-diag) and units (e4bdecdiag-*), and three files staged into that
clone's eval/ directory before each attempt: protocol.json and generate.py (the bytes checked at startup; base64, SHA-256
checked on the host) and benchmarks.jsonl (built on the host from the pinned file by TRANSFORM, then SHA-256 checked).
generate.py's SHA-256 is part of the protocol, so the output prefix names the generator too. Placement: us-east5-a v5p-16
only, which is outside the us-east5 pool (its v5p-32/v5p-64 members serve the 26K sweep); one engine per chip, 4 per host
(eval_60k's launcher; the pinned protocol text says one per host, which is how the sweep supervisor ran the baseline).
Inherited from eval_60k and accepted there: a drain deadline can release the slice while an engine is not confirmed
stopped (each engine has its own 4 h timeout).
Actions: build (writes decoding_diag/protocol.json from the pinned files), register (Jobman), labels, candidates, run.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_60k as base  # noqa: E402

sweep = base.sweep
FILES = Path(__file__).resolve().parent / 'decoding_diag'
PROTOCOL_PATH = FILES / 'protocol.json'
GENERATE_PATH = FILES / 'generate.py'
EXP = 'gemma4-e4b-decoding-diag'
LABEL = 'lr6e5-ep3-t1k64'
CHECKPOINT = 'gs://rebecca_east5/gemma4-e4b-openr1-sftrl/sft-full/full-fp32w-lr6e-5/checkpoints/2424/model_params'
PINNED_PROTOCOL_SHA = '062355133fcc9d3ac63f250a48308183733bc04fbb66601e060808e27bd47805'
PINNED_BENCHMARKS_SHA = '8da40158ce23e7ff85c1b4645c8d53480562f0139019bf5001c8c6842d196acc'
SAMPLES, CHUNKS = 2, 16
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=64)
UNIT = 'e4bdecdiag'
ACCELERATORS = ('v5p-16',)
STAGED = {}   # file name -> bytes checked by configure(); every attempt stages exactly these

# argv: pinned benchmarks.jsonl, output path. Keeps the MATH-500 rows in file order with idx renumbered 0..499 and n=SAMPLES.
# The same program builds the file locally (build, tests) and on the host (stage), so both give identical bytes.
TRANSFORM = r'''
import json, sys
src, dst, samples = sys.argv[1], sys.argv[2], int(sys.argv[3])
out = []
with open(src, encoding='utf-8') as f:
    for line in f:
        row = json.loads(line)
        if row['source'] == 'math500':
            out.append(dict(row, idx=len(out), n=samples))
assert len(out) == 500, len(out)
with open(dst, 'w', encoding='utf-8') as f:
    f.write(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in out))
'''


def pinned(name):
  return subprocess.check_output(['git', 'show', f'{base.PIN}:{base.REL_EVAL}/{name}'], cwd=sweep.REPO)


def transformed_benchmarks(source: bytes) -> bytes:
  with tempfile.TemporaryDirectory() as tmp:
    src, dst = Path(tmp) / 'in.jsonl', Path(tmp) / 'out.jsonl'
    src.write_bytes(source)
    subprocess.run([sys.executable, '-I', '-c', TRANSFORM, str(src), str(dst), str(SAMPLES)], check=True)
    return dst.read_bytes()


def expected_generate() -> bytes:
  """The pinned generate.py with only top_k added to SamplingParams."""
  source = pinned('generate.py').decode()
  out = source.replace("max_tokens=S['max_tokens'],", "max_tokens=S['max_tokens'], top_k=S['top_k'],", 1)
  if out == source:
    raise ValueError('pinned generate.py no longer has the SamplingParams line this diagnostic patches')
  return out.encode()


def build_protocol() -> bytes:
  """The diagnostic protocol: the pinned protocol with only sampling, benchmarks and chunking changed."""
  source = pinned('protocol.json')
  if hashlib.sha256(source).hexdigest() != PINNED_PROTOCOL_SHA:
    raise ValueError('pinned protocol.json does not match its SHA-256')
  bench = pinned('benchmarks.jsonl')
  if hashlib.sha256(bench).hexdigest() != PINNED_BENCHMARKS_SHA:
    raise ValueError('pinned benchmarks.jsonl does not match its SHA-256')
  p = json.loads(source)
  p['schema'] = 'e4b-decoding-diag-t1-k64-v1'
  p['decided'] = dict(
      date='2026-11-29', request='user: "Yes, run it" (re-decode MATH-500 with the best checkpoint at temperature 1.0)',
      derived_from=f'e4b-openr1-math-benchmarks-v1 @ {base.PIN[:7]} (protocol.json sha256 {PINNED_PROTOCOL_SHA})',
      changes='sampling (temperature 1.0, top_k 64: the Gemma 4 model card sampling), MATH-500 only, 2 samples, 16 chunks; '
              'everything else unchanged',
      generate_py_sha256=hashlib.sha256(expected_generate()).hexdigest(),
      placement='us-east5-a v5p-16, one engine per chip (4 per host; controller/eval_60k.py launcher), not the one engine per '
                'host that the engine.placement text below describes (the baseline ran that way under the sweep supervisor)')
  p['benchmark_order'] = ['math500']
  p['benchmarks'] = {'math500': dict(p['benchmarks']['math500'], n=SAMPLES)}
  p['dataset'] = (f'eval/benchmarks.jsonl built on the host from the pinned file (sha256 {PINNED_BENCHMARKS_SHA}) by '
                  'controller/decoding_diag.py TRANSFORM: the MATH-500 rows in file order, idx renumbered 0..499, n=2')
  p['benchmarks_sha256'] = hashlib.sha256(transformed_benchmarks(bench)).hexdigest()
  p['chunks'] = CHUNKS
  p['chunk_rule'] = (f'problem i (benchmarks.jsonl order) is in chunk i % {CHUNKS}; engine w = 4 * host + chip of a slice with E '
                     'engines (4 per host) takes chunks c with c % E == w; a chunk is done when <out>/chunk-NN.json exists '
                     '(create-once, uploaded after its .jsonl.gz)')
  p['sampling'] = dict(p['sampling'], **SAMPLING)
  return (json.dumps(p, indent=1, ensure_ascii=False) + '\n').encode()


def check_files(protocol_bytes, pinned_protocol):
  p = json.loads(protocol_bytes)
  if protocol_bytes != build_protocol():
    raise ValueError(f'{PROTOCOL_PATH} differs from what `build` writes from the pinned files; rerun build')
  if p['runtime'] != pinned_protocol['runtime'] or p['engine'] != pinned_protocol['engine']:
    raise ValueError('diagnostic protocol must keep the pinned runtime and engine')
  generate = GENERATE_PATH.read_bytes()
  if generate != expected_generate() or hashlib.sha256(generate).hexdigest() != p['decided']['generate_py_sha256']:
    raise ValueError(f'{GENERATE_PATH} must be the pinned generate.py with only top_k added to SamplingParams')
  return generate


def configure():
  base.EXP = EXP
  base.LABELS = (LABEL,)
  base.RUN_DIR = sweep.HERE / 'runs' / EXP
  base.configure()   # reads the pinned protocol and points sweep's paths, labels and runtime at this experiment
  if sweep.EVAL_SHA != PINNED_PROTOCOL_SHA:
    raise ValueError('pinned protocol SHA-256 changed')
  pinned_protocol, pinned_key = sweep.EVAL_PROTOCOL, sweep.EVAL_KEY
  data = PROTOCOL_PATH.read_bytes()
  STAGED.update({'protocol.json': data, 'generate.py': check_files(data, pinned_protocol)})
  base.ACCELERATORS = ACCELERATORS
  sweep.EVAL_PROTOCOL = json.loads(data)
  sweep.EVAL_SHA = hashlib.sha256(data).hexdigest()
  sweep.EVAL_KEY = hashlib.sha256(json.dumps(sweep.EVAL_PROTOCOL['runtime'], sort_keys=True).encode()).hexdigest()[:16]
  assert sweep.EVAL_KEY == pinned_key   # same eval venv as the pinned protocol
  sweep.UNIT = UNIT


def file_command(contents: bytes, destination: str) -> str:
  if len(contents) > 32_768:
    raise ValueError(f'{destination}: {len(contents)} bytes is too large to stage inline')
  digest = hashlib.sha256(contents).hexdigest()
  payload = base64.b64encode(contents).decode()
  staging = destination + '.staging'
  verify = f'echo {shlex.quote(digest + "  " + destination)} | sha256sum --check --status'
  verify_staging = f'echo {shlex.quote(digest + "  " + staging)} | sha256sum --check --status'
  return (f'if ! {verify}; then echo {payload} | base64 -d > {shlex.quote(staging)}; '
          f'{verify_staging}; mv {shlex.quote(staging)} {shlex.quote(destination)}; fi')


def benchmarks_command(destination: str) -> str:
  staging = destination + '.staging'
  want = sweep.EVAL_PROTOCOL['benchmarks_sha256']
  return (f'if ! echo {shlex.quote(want + "  " + destination)} | sha256sum --check --status; then '
          f'echo {shlex.quote(PINNED_BENCHMARKS_SHA + "  " + destination)} | sha256sum --check --status; '
          f'python3 -I -c {shlex.quote(TRANSFORM)} {shlex.quote(destination)} {shlex.quote(staging)} {SAMPLES}; '
          f'echo {shlex.quote(want + "  " + staging)} | sha256sum --check --status; '
          f'mv {shlex.quote(staging)} {shlex.quote(destination)}; fi')


class Supervisor(base.Supervisor):

  def src(self):
    return f'{sweep.Supervisor.src(self)}-decoding-diag'

  def eval_checkpoint(self, label):
    return (CHECKPOINT, False) if label == LABEL else None

  def stage_commands(self):
    eval_dir = f'{self.src()}/{base.REL_EVAL}'
    return ['set -e',
            file_command(STAGED['protocol.json'], f'{eval_dir}/protocol.json'),
            file_command(STAGED['generate.py'], f'{eval_dir}/generate.py'),
            benchmarks_command(f'{eval_dir}/benchmarks.jsonl')]

  def stage(self, p):
    super().stage(p)   # the approved worker script and engine wrapper
    command = '; '.join(self.stage_commands())
    sweep.per_host(p, lambda host: sweep.ssh(p, command, host, timeout=120))

  def finish_eval(self, p, label, timeout):
    """eval_60k.finish_eval plus a check that the summary covers all 500 problems x SAMPLES samples."""
    deadline = time.monotonic() + timeout
    try:
      result = sweep.ssh(p, f'python3 {self.src()}/{base.REL_EVAL}/aggregate.py {self.eval_out(label)} {label} '
                           f'{sweep.EVAL_PROTOCOL["chunks"]}', 0, timeout=timeout, check=False)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
      self.fail_eval(p, f'aggregate: {exc}')
      return
    line = sweep.last_line(result)
    if result.returncode or not line.startswith('SUMMARY '):
      self.fail_eval(p, f'aggregate: {line[:300] or (result.stderr or "")[-300:]}')
      return
    summary = json.loads(line[8:])
    entry = self.state['evals'][label]
    if (summary['protocol_sha256'] != [sweep.EVAL_SHA]
        or set(summary['benchmarks']) != set(sweep.EVAL_PROTOCOL['benchmarks'])
        or [item['checkpoint'] for item in summary['conversion']] != [entry['checkpoint']]):
      self.fail_eval(p, 'aggregate protocol, benchmarks or checkpoint differ from the requested eval')
      return
    bench = summary['benchmarks'].get('math500') or {}
    want = (500, 500 * SAMPLES)
    if (summary.get('problems'), summary.get('samples')) != want or (bench.get('problems'), bench.get('samples')) != want:
      self.fail_eval(p, f'aggregate covers {summary.get("problems")} problems / {summary.get("samples")} samples, not {want}')
      return
    uri = f'{self.eval_out(label)}/summary.json'
    try:
      remaining = deadline - time.monotonic()
      if remaining <= 0:
        self.fail_eval(p, 'aggregate left no time to verify summary.json')
        return
      listing = sweep.ssh(p, f'gcloud storage ls {shlex.quote(uri)}', 0, timeout=remaining, check=False)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
      self.fail_eval(p, f'aggregate summary listing: {exc}')
      return
    if listing.returncode or (listing.stdout or '').strip().splitlines() != [uri]:
      self.fail_eval(p, f'aggregate summary missing or listing failed: {uri}')
      return
    sweep.atomic(base.RUN_DIR / 'results' / f'eval-{label}.json', summary)
    self.clean_attempt(p, complete=True)
    entry.update(status='DONE', session=None, finished_at=time.time(),
                 summary={k: summary.get(k) for k in ('benchmarks', 'format_valid', 'truncated', 'mean_completion_tokens')})
    sweep.log(f'eval {label} DONE: ' + ', '.join(f'{b} acc {v["accuracy"]:.4f} ± {v["accuracy_se"]:.4f}, trunc {v["truncated"]:.3f}'
                                                for b, v in summary['benchmarks'].items()))
    p.update(eval=None, attempt=None)
    self.set_phase(p, 'READY')


def register():
  import yaml
  from jobman.board import BoardRegistry, default_registry_path
  from jobman.board_assignments import request_lock
  from jobman.database import Database

  db = Database()
  entry = dict(id=EXP, title='Gemma 4 E4B decoding diagnostic (MATH-500, temperature 1.0, top_k 64)', task_kind='inference',
               portable_task=str(Path(__file__).resolve()), compatible_accelerators=list(base.ACCELERATORS),
               allowed_regions=[base.REGION], artifact_buckets={base.REGION: [base.BUCKET]}, assigned_resource_ids=[],
               checkpoint_id=f'google/gemma-4-E4B@{sweep.SWEEP["model_revision"]}')
  base.RUN_DIR.mkdir(parents=True, exist_ok=True)
  with request_lock(db.root):
    registry = default_registry_path(db)
    original = registry.read_text()
    data = yaml.safe_load(original)
    if not any(item['id'] == EXP for item in data['experiments']):
      data['experiments'].append(entry)
      BoardRegistry.model_validate(data)
      (base.RUN_DIR / 'control-board.before-register.yaml').write_text(original)
      staging = registry.with_suffix('.yaml.decoding-diag-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  before = db.experiment_states().get(EXP)
  db.register_experiment_shards(EXP, ['eval'])
  if before is None:
    db.set_experiment_lifecycle(EXP, 'ACTIVE', note=f'decoding diagnostic protocol {sweep.EVAL_SHA[:12]}; status: {sweep.STATUS_PATH}')
  row = db.experiment_states().get(EXP)
  print(f'Jobman: {EXP} registered; lifecycle {row["lifecycle"] if row is not None else None}')


def main():
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument('action', choices=('build', 'register', 'labels', 'candidates', 'run'))
  args = parser.parse_args()
  if args.action == 'build':
    PROTOCOL_PATH.write_bytes(build_protocol())
    print(f'wrote {PROTOCOL_PATH} sha256 {hashlib.sha256(PROTOCOL_PATH.read_bytes()).hexdigest()}')
    return
  try:
    configure()
    base.script_bytes()
  except (OSError, ValueError, subprocess.CalledProcessError) as exc:
    parser.error(str(exc))
  if args.action == 'register':
    register()
    return
  controller = Supervisor()
  if args.action == 'labels':
    print(json.dumps({LABEL: dict(checkpoint=CHECKPOINT, out=controller.eval_out(LABEL), protocol_sha256=sweep.EVAL_SHA,
                                  src=controller.src(), runtime=sweep.RUNTIME, unit=sweep.UNIT)}, indent=1))
  elif args.action == 'candidates':
    controller.capacity(dry=True)
    print(json.dumps(dict(pool=controller.pool_note, verdicts=controller.verdicts), indent=1))
  else:
    controller.require_active()
    controller.save()
    controller.run()


if __name__ == '__main__':
  main()
