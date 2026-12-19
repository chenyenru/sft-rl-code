"""Write base-eval/math/manifest.json: the 26B base math eval's fixed inputs, and print its sha256.

The protocol files are read from git at PROTOCOL_COMMIT (never from the working tree), so the staged copies are the committed
bytes; their sha256 go into the manifest and the launcher refuses to stage anything that differs. The model's file hashes come
from stage0/snapshot-24548b62.json (the October run's Hugging Face file list, checked on its TPU hosts). Offline: no network.
Usage: python3 make_manifest.py [--check]   (--check: rebuild in memory and compare with manifest.json)
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = Path(subprocess.check_output(['git', 'rev-parse', '--show-toplevel'], cwd=HERE, text=True).strip())
PROTOCOL_COMMIT = 'fd2ddfff1c1647e97c4ebeddc1189598db28aa01'   # HEAD on 2026-12-07; protocol.json last changed in fc79a5b4
EVAL = 'experiments/gemma4-e4b/openr1-sftrl/eval'
PROTOCOL_FILES = [f'{EVAL}/protocol.json', f'{EVAL}/benchmarks.jsonl', f'{EVAL}/generate.py', f'{EVAL}/grade.py',
                  f'{EVAL}/aggregate.py', f'{EVAL}/build_benchmarks.py',
                  'data/prompts/shared_format.py', 'data/prompts/shared_system_prompt.txt', 'data/prompts/chat_template.jinja']
SNAPSHOT = HERE.parents[1] / 'stage0' / 'snapshot-24548b62.json'


def blob(path, commit=PROTOCOL_COMMIT):
  return subprocess.check_output(['git', 'show', f'{commit}:{path}'], cwd=REPO)


def sha(b):
  return hashlib.sha256(b).hexdigest()


def build():
  files = {p: sha(blob(p)) for p in PROTOCOL_FILES}
  protocol = json.loads(blob(f'{EVAL}/protocol.json'))
  snap = json.loads(SNAPSHOT.read_text())
  return dict(
      schema='g426b-base-eval-math-v1', created='2026-12-07', label='gemma-4-26B-A4B-base',
      decided=dict(
          task='user 2026-12-07: "i want europe v6e-8 i have available to be running base eval for math and visual reasoning chart and spatial"',
          consistency='user 2026-12-07: "make sure the system prompt and evaluatoin setting are consistent to how we evaluate the checkpoints": '
                      'the E4B checkpoint protocol at HEAD byte for byte (prompt, decoding, n, grading, aggregation); no base-specific prompt',
          layout='the one deviation from the E4B evals is engine placement: 51.6 GB of bf16 weights do not fit one 31.25 GB v6e chip '
                 '(E4B: one TP1 engine per chip). generate.py runs unmodified; its LLM(...) arguments are checked against protocol.json '
                 'and only tensor_parallel_size (1 -> 4, or 8) and, after an out-of-memory start, max_num_seqs (64 -> 32) are changed; '
                 'neither changes the sampling distribution. Default tp4x2 (chips 0-3 and 4-7, one TP4 engine each): October ran this '
                 'model only as TP4 on 4 v6e chips with this split env (v6e-32 hosts, 30 jobs collected); its one v6e-8 TP8 placement '
                 'was lost before its engine was ready, so TP8 on v6e-8 was never run either. tp8x1 is the launcher\'s --layout option.'),
      model=dict(repo=snap['repo'], revision=snap['revision'], local_name=f'gemma-4-26B-A4B-{snap["revision"][:12]}', bytes=snap['bytes'],
                 files=snap['files'], download='huggingface_hub.snapshot_download(token=False) on the VM, implicit tokens disabled; never published'),
      protocol=dict(schema=protocol['schema'], commit=PROTOCOL_COMMIT, path=f'{EVAL}/protocol.json', sha256=files[f'{EVAL}/protocol.json'],
                    benchmark_order=protocol['benchmark_order'], chunks=protocol['chunks'], files=files),
      layout=dict(accelerator='v6e-8', chips=8, default='tp4x2', options=dict(tp4x2=dict(groups=[[0, 1, 2, 3], [4, 5, 6, 7]], tp=4),
                                                                             tp8x1=dict(groups=[list(range(8))], tp=8))),
      engine_overrides=dict(tensor_parallel_size=[4, 8], max_num_seqs_ladder=[protocol['engine']['max_num_seqs'], 32]),
      parts_per_chunk=2,
      runtime=dict(python='3.12.14 (uv)', eval_packages=protocol['runtime']['packages'],
                   grade_packages=['math-verify[antlr4_9_3]==0.9.0', 'antlr4-python3-runtime==4.9.3', 'jinja2'],
                   grade_note='the E4B grader ran in the MaxText runtime with math-verify[antlr4_9_3]==0.9.0 and antlr4-python3-runtime==4.9.3; '
                              'here a small venv with the same two pins (its sympy/latex2sympy2_extended versions are recorded, not matched)'),
      capacity=dict(region='europe-west4', zone='europe-west4-a', accelerator='v6e-8', bucket='rebecca_europe_west4', max_slices=3),
      outputs=dict(bucket_prefix='gs://rebecca_europe_west4/gemma4-26b-a4b-vero-chart-spatial/base-eval/math', hf='never'),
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
