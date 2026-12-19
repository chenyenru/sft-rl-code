"""Write base-eval/code/manifest.json: the 26B base Codeforces eval's fixed inputs, and print its sha256.

Protocol e4b-codeforces-holdout-v1-provisional (protocol.json sha256 2d7ed07f1532...; PROVISIONAL: the user has not confirmed
it), as the E4B code rows ran it (experiments/open-r1-codeforces-sftrl/eval_codeforces.py at commit 9e3af44): the files the
E4B hosts ran or read, from git at 9e3af44 (protocol.json, problems.jsonl, grade_code.py, aggregate_code.py, bwrap_status.sh,
run_eval.sh for the record, reward.py, verify_code_targets.py, count_code_tests.py, generate.py, shared_format.py and its prompt
files), and the holdout fixtures DB from the git-ignored E4B run folder (its sha256 must be the protocol's fixtures_sha256; it
reaches the VM only in the launcher's SSH bundle, never a bucket). Every sha256 goes into the manifest and the launcher refuses
to stage anything that differs. The model's file hashes come from stage0/snapshot-24548b62.json. Offline: no network.
Usage: python3 make_manifest.py [--check]   (--check: rebuild in memory and compare with manifest.json)
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=HERE, text=True).strip())
PROTOCOL_COMMIT = '9e3af44f7a2970f6e17730c77425a768a8847489'   # the commit every E4B code row (RESULTS.md) ran
REL = 'experiments/open-r1-codeforces-sftrl'
EVAL = f'{REL}/eval'
MATH_EVAL = 'experiments/gemma4-e4b/openr1-sftrl/eval'
PROTOCOL_SHA = '2d7ed07f15324d0f66da20e4b92b95af00c2a54a40d916cde9238b2de6133d87'
GIT_FILES = [f'{EVAL}/protocol.json', f'{EVAL}/problems.jsonl', f'{EVAL}/grade_code.py', f'{EVAL}/aggregate_code.py',
             f'{EVAL}/bwrap_status.sh', f'{EVAL}/run_eval.sh', f'{REL}/reward.py',
             'experiments/openthoughts3-test-coverage/verify_code_targets.py', 'experiments/openthoughts3-test-coverage/count_code_tests.py',
             f'{MATH_EVAL}/generate.py', 'data/prompts/shared_format.py', 'data/prompts/shared_system_prompt.txt',
             'data/prompts/chat_template.jinja']
FIXTURES = 'experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-codeforces-eval/holdout-fixtures.sqlite'   # eval_codeforces.FIXTURES_LOCAL
E4B_RESULT = 'experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-codeforces-eval/results/eval-base.json'
SNAPSHOT = HERE.parents[1] / 'stage0' / 'snapshot-24548b62.json'
PLACEMENT_NOTE = 'E4B rows: one engine per chip'   # launcher/supervisor.py PLACEMENT_NOTE
LAYOUTS = {'tp8x1': dict(groups=[list(range(8))], tp=8)}   # the only layout: two TP4 engines per v6e-8 fail (decided.placement)
LABEL = 'gemma-4-26B-A4B-base'


def blob(path, commit=PROTOCOL_COMMIT):
  return subprocess.check_output(['git', 'show', f'{commit}:{path}'], cwd=REPO)


def sha(b):
  return hashlib.sha256(b).hexdigest()


def model_block():
  snap = json.loads(SNAPSHOT.read_text())
  return dict(repo=snap['repo'], revision=snap['revision'], local_name=f'gemma-4-26B-A4B-{snap["revision"][:12]}', bytes=snap['bytes'],
              files=snap['files'], download='huggingface_hub.snapshot_download(token=False) on the VM, implicit tokens disabled; never published')


def conversion_record(model):
  """conversion-0.json for an hf: label, as the E4B science runner's engine wrapper wrote it (no conversion; a sha256 over the
  snapshot's files as `sha256sum` lists them, here the manifest's files, each checked on the VM by setup)."""
  listing = ''.join(f'{model["files"][n]}  {n}\n' for n in sorted(model['files']))
  return dict(checkpoint=f'hf:{model["repo"]}@{model["revision"]}', checkpoint_metadata_sha256=sha(listing.encode()), converted=0,
              files=len(model['files']), note='hf snapshot, no conversion')


def build():
  files = {p: blob(p) for p in GIT_FILES}
  protocol_bytes = files[f'{EVAL}/protocol.json']
  if sha(protocol_bytes) != PROTOCOL_SHA:
    raise ValueError(f'{EVAL}/protocol.json at {PROTOCOL_COMMIT[:12]} is not {PROTOCOL_SHA[:12]}')
  protocol = json.loads(protocol_bytes)
  if sha(files[f'{EVAL}/problems.jsonl']) != protocol['benchmarks_sha256']:
    raise ValueError('problems.jsonl does not match benchmarks_sha256')
  fixtures = (REPO / FIXTURES).read_bytes()
  if sha(fixtures) != protocol['fixtures_sha256']:
    raise ValueError(f'{FIXTURES} does not match the protocol fixtures_sha256')
  # the E4B eval venv installed the math protocol's runtime, which eval_codeforces checked equal to this one
  if json.loads(blob(f'{MATH_EVAL}/protocol.json'))['runtime'] != protocol['runtime']:
    raise ValueError('code and math protocol runtime blocks differ at the protocol commit')
  fixtures_rel = f'fixtures/holdout-fixtures-{protocol["fixtures_sha256"][:12]}.sqlite'
  staged = {f'proto/{p}': sha(b) for p, b in files.items()}
  staged[fixtures_rel] = sha(fixtures)
  e4b = json.loads((REPO / E4B_RESULT).read_text())
  judge = json.loads(e4b['judge'][0]) if len(e4b['judge']) == 1 else None
  model = model_block()
  return dict(
      schema='g426b-base-eval-code-v1', created='2026-12-07', label=LABEL,
      decided=dict(
          task='user 2026-12-07: "hmm how about code? and maybe eval for gemma4-26b-a4b on math and science"; "can math science code '
               'start running first? since visual seems to need more time"',
          consistency='user 2026-12-07: "make sure the system prompt and evaluatoin setting are consistent to how we evaluate the '
                      'checkpoints": the E4B Codeforces protocol (2d7ed07f1532) byte for byte (prompt, sampling, n, cap, problems, '
                      'fixtures, sandboxed grader, aggregation); no base-specific prompt, no native chat template',
          protocol_status='PROVISIONAL: e4b-codeforces-holdout-v1-provisional was built by Claude Code and awaits the user\'s '
                          'confirmation (plan item codeforces-eval); kept byte for byte, sha unchanged',
          placement='the one deviation from the E4B rows is engine placement: 51.6 GB of bf16 weights do not fit one 31.25 GB v6e chip '
                    '(E4B: one TP1 engine per chip). generate.py\'s LLM(...) arguments are checked against protocol.json and only '
                    'tensor_parallel_size changes (1 -> 8); every other engine setting, max_num_seqs included, is the protocol\'s. '
                    'Layout tp8x1 only (one TP8 engine on all 8 chips, no split environment; launch with --layout tp8x1): coordinator '
                    '2026-12-07, live on the math suite: "two TP4 vllm-torchtpu engines on one v6e-8 do NOT work ... Failed to acquire '
                    'a TPU device node ... The math placement is moving to tp8x1 ... Science and code ... must use tp8x1 too". TP8 on a '
                    'v6e-8 had not run before (October\'s one v6e-8 TP8 placement was lost while loading)',
          sandbox='programs run only inside bubblewrap (grade_code.py, verify_code_targets.ISOLATION through bwrap_status.sh, '
                  'prlimit, the host\'s /usr/bin/python3 -I); setup installs bubblewrap when missing (as run_eval.sh) and fails '
                  'unless grade_code.py --selftest passes; every grade job runs the self-test again first and refuses to grade '
                  'without it'),
      model=model,
      checkpoint=f'hf:{model["repo"]}@{model["revision"]}',
      conversion=conversion_record(model),
      protocol=dict(schema=protocol['schema'], sha256=PROTOCOL_SHA, path=f'{EVAL}/protocol.json', bench_path=f'{EVAL}/problems.jsonl',
                    commit=PROTOCOL_COMMIT, chunks=protocol['chunks'], problems=protocol['problems'], n=protocol['n'],
                    samples=protocol['problems'] * protocol['n'], official_cases=protocol['official_cases'],
                    git_files={p: sha(b) for p, b in files.items()},
                    fixtures=dict(source=FIXTURES, staged=fixtures_rel, sha256=sha(fixtures), bytes=len(fixtures)),
                    status='PROVISIONAL (not confirmed by the user)'),
      staged=staged,
      sandbox=dict(fixtures_rel=fixtures_rel, fixtures_sha256=sha(fixtures), grade_code_rel=f'proto/{EVAL}/grade_code.py',
                   tools=['bwrap', 'setpriv', 'timeout', '/usr/bin/prlimit', '/usr/bin/python3', '/bin/sh'],
                   judge_expected=judge, judge_source=f'{E4B_RESULT} "judge" (every E4B code row: bubblewrap 0.6.1, Python 3.10.12)'),
      grade_workers=8,
      layout=dict(accelerator='v6e-8', chips=8, preferred='tp8x1', options=LAYOUTS, note=PLACEMENT_NOTE),
      engine_overrides=dict(tensor_parallel_size=[8], max_num_seqs_ladder=[protocol['engine']['max_num_seqs']]),
      engine=dict(source='protocol.json "engine" (unchanged)', **{k: protocol['engine'][k] for k in (
          'backend', 'max_model_len', 'max_num_seqs', 'max_num_batched_tokens', 'hbm_utilization', 'prefix_caching', 'generation_config')}),
      parts_per_chunk=1,
      inspect_sources=['codeforces-holdout'],
      runtime=dict(python='3.12.14 (uv)', eval_packages=protocol['runtime']['packages'], vllm_torchtpu=protocol['runtime']['vllm_torchtpu'],
                   grade_packages=['jinja2', 'pyarrow'],
                   grade_note='the E4B grader ran in the MaxText runtime venv; grade_code.py needs jinja2 (shared_format) and pyarrow '
                              '(imported by count_code_tests, unused by the judge); judged programs run under the host\'s '
                              '/usr/bin/python3 in bubblewrap, not this venv (versions recorded, not matched)'),
      capacity=dict(region='europe-west4', zone='europe-west4-a', accelerator='v6e-8', bucket='rebecca_europe_west4'),
      outputs=dict(bucket_prefix='gs://rebecca_europe_west4/gemma4-26b-a4b-vero-chart-spatial/base-eval/code', hf='never'),
      host_base='/home/rebecca/g426b-base-eval',
  )


def main():
  body = (json.dumps(build(), indent=1, sort_keys=True) + '\n').encode()
  path = HERE / 'manifest.json'
  if '--check' in sys.argv:
    same = path.exists() and path.read_bytes() == body
    print('manifest.json matches' if same else 'manifest.json DIFFERS')
    return 0 if same else 1
  path.write_bytes(body)
  print(sha(body))
  return 0


if __name__ == '__main__':
  sys.exit(main())
