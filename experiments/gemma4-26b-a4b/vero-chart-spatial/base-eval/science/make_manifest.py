"""Write base-eval/science/manifest.json (and science/host/aggregate_e4b.py): the 26B base science eval's fixed inputs.

Protocol e4b-science-gpqa-mmlupro-v1 (sha256 4a7228da5b2e...), as the E4B science rows ran it (experiments/scp116k-science/
eval_science.py): the built protocol.json, benchmarks.jsonl and selection.json from the git-ignored us-east5 run folder
(read, never rebuilt; GPQA's authors ask that its questions not be re-hosted, so they are not committed), and the eval code
of the pinned commit c2eeacf the E4B hosts cloned (generate.py, grade.py, shared_format.py and its prompt files), read from
git. Every sha256 goes into the manifest and the launcher refuses to stage anything that differs.
The pinned aggregate.py knows only the math id prefixes, so the E4B runner aggregated with its inline AGGREGATE script; that
script text (SOURCES substituted, as the runner runs it) is written byte for byte to science/host/aggregate_e4b.py after a
two-line header. The model's file hashes come from stage0/snapshot-24548b62.json. Offline: no network.
Usage: python3 make_manifest.py [--check]   (--check: rebuild in memory and compare with the files)
"""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=HERE, text=True).strip())
PROTOCOL_COMMIT = 'c2eeacf2933f4a12d3d87f94bf9d833f4e4d4774'   # eval_60k.PIN: the commit the E4B science hosts cloned
EVAL = 'experiments/gemma4-e4b/openr1-sftrl/eval'
BUILT_DIR = 'experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-scp116k-science-eval'   # eval_science.FILES_DIR
RUNNER = 'experiments/scp116k-science/eval_science.py'
PROTOCOL_SHA = '4a7228da5b2e4c535ba3f14346bcfb48e53793cf96bfda61d26899db1127168d'
PINNED_SHA = '062355133fcc9d3ac63f250a48308183733bc04fbb66601e060808e27bd47805'   # eval_science.PINNED_PROTOCOL_SHA
KEPT = ('prompt', 'sampling', 'scoring', 'engine', 'runtime', 'conversion')            # eval_science.KEPT
GIT_FILES = [f'{EVAL}/generate.py', f'{EVAL}/grade.py', 'data/prompts/shared_format.py', 'data/prompts/shared_system_prompt.txt',
             'data/prompts/chat_template.jinja']
SNAPSHOT = HERE.parents[1] / 'stage0' / 'snapshot-24548b62.json'
AGGREGATE_FILE = 'science/host/aggregate_e4b.py'
AGGREGATE_HEADER = ('# AGGREGATE of experiments/scp116k-science/eval_science.py (E4B science runner), SOURCES substituted, written by\n'
                    '# base-eval/science/make_manifest.py; byte for byte after these two lines. On a VM: python3 aggregate_e4b.py OUT CHUNKS\n')
PLACEMENT_NOTE = 'E4B rows: one engine per chip'   # launcher/supervisor.py PLACEMENT_NOTE
LAYOUTS = {'tp8x1': dict(groups=[list(range(8))], tp=8)}   # the only layout: two TP4 engines per v6e-8 fail (decided.placement)
LABEL = 'gemma-4-26B-A4B-base'


def blob(path, commit=PROTOCOL_COMMIT):
  return subprocess.check_output(['git', 'show', f'{commit}:{path}'], cwd=REPO)


def sha(b):
  return hashlib.sha256(b).hexdigest()


def aggregate_text(runner_bytes):
  """eval_science.AGGREGATE as the runner computes it (r'''...''' % json.dumps(SOURCES)), read from its source without importing
  it (the import pulls in the E4B supervisor)."""
  tree = ast.parse(runner_bytes)
  found = {}
  for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
      found[node.targets[0].id] = node.value
  agg = found['AGGREGATE']
  if not (isinstance(agg, ast.BinOp) and isinstance(agg.op, ast.Mod) and isinstance(agg.left, ast.Constant)
          and isinstance(agg.left.value, str) and ast.unparse(agg.right) == 'json.dumps(SOURCES)'):
    raise ValueError('eval_science.AGGREGATE is no longer r"""...""" % json.dumps(SOURCES)')
  return agg.left.value % json.dumps(ast.literal_eval(found['SOURCES']))


def model_block():
  snap = json.loads(SNAPSHOT.read_text())
  return dict(repo=snap['repo'], revision=snap['revision'], local_name=f'gemma-4-26B-A4B-{snap["revision"][:12]}', bytes=snap['bytes'],
              files=snap['files'], download='huggingface_hub.snapshot_download(token=False) on the VM, implicit tokens disabled; never published')


def conversion_record(model):
  """The conversion-0.json the E4B science runner's engine wrapper (science_engine.sh) wrote for an hf: label: no conversion, a
  sha256 over the snapshot's files as `sha256sum` lists them (here the manifest's files, each checked on the VM by setup)."""
  listing = ''.join(f'{model["files"][n]}  {n}\n' for n in sorted(model['files']))
  return dict(checkpoint=f'hf:{model["repo"]}@{model["revision"]}', checkpoint_metadata_sha256=sha(listing.encode()), converted=0,
              files=len(model['files']), note='hf snapshot, no conversion')


def consistency_error(protocol, bench, selection, pinned):
  """eval_science.consistency_error's checks that matter here: the built files belong together and keep the pinned prompt,
  sampling, scoring, engine, runtime and conversion; None when they do."""
  p, sel = json.loads(protocol), json.loads(selection)
  rows = [json.loads(line) for line in bench.decode().splitlines()]
  if p.get('schema') != 'e4b-science-gpqa-mmlupro-v1' or p.get('chunks') != 16 or p.get('benchmark_order') != ['gpqa_diamond', 'mmlu_pro_sci']:
    return 'schema, chunks or benchmark order'
  changed = [k for k in KEPT if p.get(k) != pinned[k]]
  if changed:
    return f'protocol must keep the pinned {changed}'
  if not p.get('benchmarks_sha256') == sel.get('benchmarks_sha256') == sha(bench):
    return 'benchmarks_sha256'
  ids = [r['problem_id'] for r in rows]
  if ids != sel.get('problem_ids') or [r['idx'] for r in rows] != list(range(len(rows))) or len(set(ids)) != len(ids):
    return 'problem ids or idx'
  for name, b in p['benchmarks'].items():
    mine = [r for r in rows if r['source'] == name]
    if len(mine) != b['problems'] or any(r['n'] != b['n'] for r in mine):
      return f'{name}: rows or n'
  if sel.get('problems') != len(rows) or sel.get('samples') != sum(r['n'] for r in rows):
    return 'selection counts'
  return None


def build():
  built = {n: (REPO / BUILT_DIR / n).read_bytes() for n in ('protocol.json', 'benchmarks.jsonl', 'selection.json')}
  if sha(built['protocol.json']) != PROTOCOL_SHA:
    raise ValueError(f'{BUILT_DIR}/protocol.json has sha256 {sha(built["protocol.json"])}, not {PROTOCOL_SHA}')
  pinned_bytes = blob(f'{EVAL}/protocol.json')
  if sha(pinned_bytes) != PINNED_SHA:
    raise ValueError('pinned protocol.json at c2eeacf changed')
  why = consistency_error(built['protocol.json'], built['benchmarks.jsonl'], built['selection.json'], json.loads(pinned_bytes))
  if why:
    raise ValueError(f'built science files are inconsistent: {why}')
  protocol = json.loads(built['protocol.json'])
  git_files = {p: sha(blob(p)) for p in GIT_FILES}
  staged = {f'proto/{EVAL}/protocol.json': sha(built['protocol.json']), f'proto/{EVAL}/benchmarks.jsonl': sha(built['benchmarks.jsonl'])}
  staged.update({f'proto/{p}': s for p, s in git_files.items()})
  runner = (REPO / RUNNER).read_bytes()
  agg = aggregate_text(runner)
  model = model_block()
  return dict(
      schema='g426b-base-eval-science-v1', created='2026-12-07', label=LABEL,
      decided=dict(
          task='user 2026-12-07: "hmm how about code? and maybe eval for gemma4-26b-a4b on math and science"; "can math science code '
               'start running first? since visual seems to need more time"',
          consistency='user 2026-12-07: "make sure the system prompt and evaluatoin setting are consistent to how we evaluate the '
                      'checkpoints": the E4B science protocol (4a7228da5b2e) byte for byte (prompt, sampling, n, cap, rows, grader, '
                      'aggregation); no base-specific prompt, no native chat template',
          placement='the one deviation from the E4B rows is engine placement: 51.6 GB of bf16 weights do not fit one 31.25 GB v6e chip '
                    '(E4B: one TP1 engine per chip). generate.py\'s LLM(...) arguments are checked against protocol.json and only '
                    'tensor_parallel_size changes (1 -> 8); every other engine setting, max_num_seqs included, is the protocol\'s. '
                    'Layout tp8x1 only (one TP8 engine on all 8 chips, no split environment; launch with --layout tp8x1): coordinator '
                    '2026-12-07, live on the math suite: "two TP4 vllm-torchtpu engines on one v6e-8 do NOT work ... Failed to acquire '
                    'a TPU device node ... The math placement is moving to tp8x1 ... Science and code ... must use tp8x1 too". TP8 on a '
                    'v6e-8 had not run before (October\'s one v6e-8 TP8 placement was lost while loading)',
          gpqa='benchmarks.jsonl reaches the VM only inside the launcher\'s SSH bundle (upload only, sha256-checked); part files '
               'and graded files carry problem_sha256 instead of the problem text; nothing returned to the controller holds '
               'GPQA text (the inspect record uses an MMLU-Pro problem)'),
      model=model,
      checkpoint=f'hf:{model["repo"]}@{model["revision"]}',
      conversion=conversion_record(model),
      protocol=dict(schema=protocol['schema'], sha256=PROTOCOL_SHA, path=f'{EVAL}/protocol.json', bench_path=f'{EVAL}/benchmarks.jsonl',
                    commit=PROTOCOL_COMMIT, benchmark_order=protocol['benchmark_order'], chunks=protocol['chunks'],
                    problems=sum(b['problems'] for b in protocol['benchmarks'].values()),
                    samples=sum(b['problems'] * b['n'] for b in protocol['benchmarks'].values()),
                    built=dict(dir=BUILT_DIR, files={n: sha(b) for n, b in built.items()}),
                    git_files=git_files, derived_from=dict(path=f'{EVAL}/protocol.json', commit=PROTOCOL_COMMIT, sha256=PINNED_SHA),
                    runner=dict(path=RUNNER, sha256=sha(runner), note='untracked in git; its AGGREGATE is frozen in aggregate_e4b.py'),
                    aggregate=dict(file=AGGREGATE_FILE, text_sha256=sha(agg.encode()),
                                   sha256=sha((AGGREGATE_HEADER + agg).encode()))),
      staged=staged,
      layout=dict(accelerator='v6e-8', chips=8, preferred='tp8x1', options=LAYOUTS, note=PLACEMENT_NOTE),
      engine_overrides=dict(tensor_parallel_size=[8], max_num_seqs_ladder=[protocol['engine']['max_num_seqs']]),
      engine=dict(source='protocol.json "engine" (unchanged)', **{k: protocol['engine'][k] for k in (
          'backend', 'max_model_len', 'max_num_seqs', 'max_num_batched_tokens', 'hbm_utilization', 'prefix_caching', 'generation_config')}),
      parts_per_chunk=1,
      inspect_sources=['mmlu_pro_sci'],
      runtime=dict(python='3.12.14 (uv)', eval_packages=protocol['runtime']['packages'], vllm_torchtpu=protocol['runtime']['vllm_torchtpu'],
                   grade_packages=['math-verify[antlr4_9_3]==0.9.0', 'antlr4-python3-runtime==4.9.3', 'jinja2'],
                   grade_note='the E4B grader ran in the MaxText runtime with math-verify[antlr4_9_3]==0.9.0 and antlr4-python3-runtime==4.9.3; '
                              'here a small venv with the same two pins (its sympy/latex2sympy2_extended versions are recorded, not matched)'),
      capacity=dict(region='europe-west4', zone='europe-west4-a', accelerator='v6e-8', bucket='rebecca_europe_west4'),
      outputs=dict(bucket_prefix='gs://rebecca_europe_west4/gemma4-26b-a4b-vero-chart-spatial/base-eval/science', hf='never'),
      host_base='/home/rebecca/g426b-base-eval',
  ), (AGGREGATE_HEADER + agg).encode()


def main():
  manifest, agg = build()
  body = (json.dumps(manifest, indent=1, sort_keys=True) + '\n').encode()
  path, apath = HERE / 'manifest.json', HERE.parent / AGGREGATE_FILE
  if '--check' in sys.argv:
    same = path.exists() and path.read_bytes() == body and apath.exists() and apath.read_bytes() == agg
    print('manifest.json and aggregate_e4b.py match' if same else 'manifest.json or aggregate_e4b.py DIFFERS')
    return 0 if same else 1
  apath.write_bytes(agg)
  path.write_bytes(body)
  print(sha(body))
  return 0


if __name__ == '__main__':
  sys.exit(main())
