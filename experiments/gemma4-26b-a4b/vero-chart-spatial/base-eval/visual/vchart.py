"""ChartQA and the chart dev set of the visual eval, run through the checkpoint auto-eval's own code: chart-sft/
ceval_tasks.py, ceval_run.py, dev_images.py, dev_score.py and vero_chart_reward.py, staged byte for byte (protocol
"files"), with the commands chart-sft/cserve.sh gives them; only the bucket transfers and the slice layout differ
(two TP4 engines per v6e-8 or one TP8 engine on chip group all, the chip group's environment, local directories). Staged as visual/vchart.py; the runtime
python.

    vchart.py dev-images --protocol P --root ROOT --dev-dir DEV
        chart/dev_images.py on rows/dev-rows.parquet (the original Vero-600k images from Hugging Face, anonymous,
        sha256-checked), into DEV/build/; then DEV/dev.ready, or DEV/dev.failed with the reason. The engines wait for
        one of the two after their ChartQA share (ceval_run.py --dev-ready / --dev-failed), as in cserve.sh. An
        earlier build is reused only when its report names the protocol's dev rows, builder and dev_images.py.
    vchart.py tasks --protocol P --root ROOT --data-dir D --engines N --engine K --out TASKS.jsonl [--smoke]
        chart/ceval_tasks.py tasks: ChartQA question k and dev question j go to engine k mod N and j mod N (N engines
        over every v6e-8 of the run, K this engine's number). --smoke: the 64 ChartQA questions of stage 0's serve step
        (host/serve_score.select, 32 human + 32 augmented), no dev question, on one engine.
    vchart.py engine --protocol P --root ROOT --data-dir D --model-dir SNAPSHOT --tasks TASKS.jsonl --dev-dir DEV
        --chip-group 0|1 --out DIR
        chart/ceval_run.py with cserve.sh's arguments (--max-num-seqs and --hbm from the protocol, which copies
        chart-sft/profiles/eval.json) and the chip group's environment. Its exit code is passed through (3 prompt_ids,
        4 model_class, 5 probe_logprobs, 6 image_not_consumed, 7 dev_images_missing; 8 here: protocol or runtime).
        Writes DIR/generations.jsonl and DIR/meta.json (ceval_run.py's) and DIR/vchart.json, the record that binds
        them to this protocol, the model files, the task file and the dev images; prints CHART_ENGINE.
    vchart.py collect --protocol P --root ROOT --out DIR --gen GEN --engine K
        engine K's DIR (checked against its vchart.json) -> GEN/w<K>.jsonl, GEN/meta-w<K>.json, GEN/vchart-w<K>.json
        (the names cserve.sh uploads under; never overwrites). Every engine's DIR must reach the scoring VM's GEN.
    vchart.py score --protocol P --root ROOT --data-dir D --engines N --gen GEN --out OUT [--smoke]
        Every engine k < N must have left its three files, its record naming this protocol, the files' sha256, the
        pinned model files, one model dir for all, and the task file engine k of N gets (recomputed); the ChartQA rows
        must be exactly the expected indexes once each with the pinned parquet's question, answer and type. Then
        chart/ceval_tasks.py merge (every question exactly once, from its engine), score-chartqa (Vero's relaxed
        accuracy, host/serve_score.py), chart/dev_score.py (the Vero reward), and ceval_tasks.py tokens: the CHART
        line holds the tokens the checkpoint eval records. Then one VSCORE line each for chartqa and chart_dev in
        vscore.py's format. --smoke: GEN/w0.jsonl holds the 64 smoke questions, scored with score-chartqa alone.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
CHART_FILES = ('chart/ceval_run.py', 'chart/ceval_tasks.py', 'chart/dev_images.py', 'chart/dev_score.py',
               'chart/vero_chart_reward.py', 'host/serve_run.py', 'host/serve_score.py', 'vero/lmms_eval/tasks/chartqa/utils.py',
               'vero/lmms_eval/tasks/_task_utils/answer_extraction.py', 'prompts/shared_format.py', 'prompts/chat_template.jinja',
               'prompts/shared_system_prompt.txt', 'rows/dev-rows.parquet', 'build_sft_parquet.py')


def log(msg):
  print(msg, flush=True)


def chartqa_path(protocol, data_dir):
  import vtasks  # pylint: disable=import-outside-toplevel
  b = protocol['benchmarks']['chartqa']
  return vtasks.data_path(data_dir, b, b['files'][0]), b['files'][0]['sha256']


def engine_argv(protocol, root, python, tasks, chartqa, chartqa_sha, dev_dir, model_dir, out, tp=4):
  """ceval_run.py's command line, as chart-sft/cserve.sh builds it (no --max-tokens / --max-model-len: its defaults),
  plus --tp: the chip group's engine_tp (cserve.sh passes none, so 4)."""
  root, dev_dir = Path(root), Path(dev_dir)
  s = protocol['layouts']['checkpoint_auto_eval']['serve']
  return [python, '-u', str(root / 'chart/ceval_run.py'), '--tasks', str(tasks), '--chartqa', str(chartqa), '--chartqa-sha256', chartqa_sha,
          '--dev-images', str(dev_dir / 'build' / 'dev-images.parquet'), '--dev-ready', str(dev_dir / 'dev.ready'),
          '--dev-failed', str(dev_dir / 'dev.failed'), '--dev-wait-s', str(s['dev_wait_s']), '--model-dir', str(model_dir),
          '--prompts', str(root / 'prompts'), '--out', str(out), '--max-num-seqs', str(s['max_num_seqs']), '--hbm', str(s['hbm']), '--tp', str(int(tp))]


def run(argv, **kw):
  p = subprocess.run(argv, capture_output=True, text=True, check=False, **kw)
  return p.returncode, p.stdout, p.stderr


CSERVE_STAGED = ('chart/', 'host/serve_run.py', 'host/serve_score.py', 'host/serve_gemma4_compat.py', 'vero/', 'rows/dev-rows.parquet',
                 'prompts/', 'build_sft_parquet.py', 'snapshot.json', 'bundle/', 'host/setup.sh')   # host/setup.sh: in the cserve digest


def staged_manifest(root):
  """MANIFEST.sha256 text (sha256sum's format) of the staged files the checkpoint eval's protocol check looks at: every
  file under ROOT whose name starts with a cserve-own prefix, the snapshot pin and bundle/ (byte-compiled files left by an
  earlier run are not staged files and are left out)."""
  import vcommon  # pylint: disable=import-outside-toplevel
  root = Path(root)
  names = sorted(p.relative_to(root).as_posix() for p in root.rglob('*')
                 if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
  return ''.join(f'{vcommon.file_sha256(root / n)}  {n}\n' for n in names if n.startswith(CSERVE_STAGED))


def protocol_check(protocol, psha, root, py, workdir):
  """chart-sft/ceval_tasks.py protocol-check, the check chart-sft/cserve.sh runs on every worker before it generates,
  on this staged tree: the files it names (and no other cserve-own or bundle file), the serve setting, the ChartQA pin
  this eval reads (the protocol's chartqa entry) and the auto-eval's chip split. Returns '' or the reason it refused.
  The base eval's own chip groups are checked against the protocol separately (vcommon.chip_env / apply_env)."""
  workdir = Path(workdir)
  workdir.mkdir(parents=True, exist_ok=True)
  man = workdir / 'MANIFEST.sha256'
  man.write_text(staged_manifest(root))
  s = protocol['layouts']['checkpoint_auto_eval']['serve']
  b = protocol['benchmarks']['chartqa']
  env = protocol['layouts']['checkpoint_auto_eval']['env']
  rc, o, e = run([py, '-I', str(Path(root) / 'chart/ceval_tasks.py'), 'protocol-check', str(Path(root) / 'protocol/visual_protocol.json'),
                  str(man), str(s['max_num_seqs']), str(s['hbm']), str(s['dev_wait_s']), b['repo'], b['revision'], b['files'][0]['path'],
                  b['files'][0]['sha256'], *[f'{k}={v}' for k, v in env.items()]])
  said = ((o or '') + (e or '')).rstrip('\n')   # as bash's $( ) keeps it: only trailing newlines go
  if rc == 0 and said == f'PROTOCOL_OK sha256={psha}':   # the whole output, as chart-sft/cserve.sh compares it
    return ''
  return (said.strip().splitlines()[-1:] or [f'rc {rc} and no output'])[0][:300] or f'rc {rc}'


def dev_report_problems(protocol, report):
  """dev_images.py's report against the protocol's dev rows, question builder and dev_images.py ([] when they match)."""
  f = protocol['files']
  return [k for k, name in (('dev_rows_sha256', 'rows/dev-rows.parquet'), ('builder_sha256', 'build_sft_parquet.py'),
                            ('script_sha256', 'chart/dev_images.py')) if report.get(k) != f[name]['sha256']]


def write_tasks(protocol, root, py, cq, engines, engine, smoke, out):
  """(rc, message): engine `engine`'s task file. Smoke: the 64 questions of stage 0's serve step (serve_score.select);
  otherwise chart/ceval_tasks.py tasks with `engines` engines, as cserve.sh runs it."""
  if smoke:
    import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
    import serve_score  # pylint: disable=import-outside-toplevel,import-error
    picked = serve_score.select(pq.read_table(cq, columns=['type']).column('type').to_pylist(), protocol['smoke']['n_each'])
    Path(out).write_text(''.join(json.dumps(dict(kind='chartqa', index=i)) + '\n' for i in picked))
    return 0, f'CHART_TASKS smoke chartqa={len(picked)} dev=0'
  rc, o, e = run([py, '-I', str(Path(root) / 'chart/ceval_tasks.py'), 'tasks', str(cq), str(Path(root) / 'rows/dev-rows.parquet'),
                  str(engines), str(engine), str(out)])
  return rc, (f'CHART_TASKS engine={engine}/{engines} {o.strip()}' if rc == 0 else f'CHART_FAIL tasks {(o + e).strip()[-300:]}')


def check_engine_records(protocol, psha, root, py, cq, gen, n, smoke, scratch):
  """Every engine k < n left GEN/w<k>.jsonl, meta-w<k>.json and vchart-w<k>.json (vchart.py collect); each record names
  this protocol, the files' sha256, the pinned model files, and the task file this engine should have had (recomputed
  here); one model for all. Returns the slowest engine's generate seconds; ValueError naming what is wrong."""
  problems, models, devs, secs = [], set(), set(), []
  for k in range(n):
    files = [gen / f'w{k}.jsonl', gen / f'meta-w{k}.json', gen / f'vchart-w{k}.json']
    if not all(f.is_file() for f in files):
      problems.append(f'engine {k}: {[f.name for f in files if not f.is_file()]} missing')
      continue
    rec = json.loads(files[2].read_text())
    want_tasks = Path(scratch) / f'.tasks-w{k}.jsonl'
    rc, msg = write_tasks(protocol, root, py, cq, n, k, smoke, want_tasks)
    if rc != 0:
      problems.append(f'engine {k}: its expected tasks: {msg}')
      continue
    for what, ok in (('protocol', rec.get('protocol_sha256') == psha),
                     ('generations sha256', rec.get('generations_sha256') == vcommon_sha(files[0])),
                     ('meta sha256', rec.get('meta_sha256') == vcommon_sha(files[1])),
                     ('model', rec.get('model_pin_sha256') == protocol['files']['snapshot.json']['sha256'] and rec.get('model_verified') is True),
                     ('task list', rec.get('tasks_sha256') == vcommon_sha(want_tasks))):
      if not ok:
        problems.append(f'engine {k}: {what} differs')
    models.add(rec.get('model_dir'))
    devs.add(rec.get('dev_images_sha256'))
    secs.append(json.loads(files[1].read_text())['generate_seconds'])
    want_tasks.unlink()
  if len(models) > 1:
    problems.append(f'engines served different model dirs: {sorted(map(str, models))}')
  if not smoke and (None in devs or len(devs) != 1):
    problems.append(f'the engines\' dev images are not one checked file: {sorted(map(str, devs))}')
  if problems:
    raise ValueError('; '.join(problems[:6]))
  return max(secs)


def read_lf(path):
  import vcommon  # pylint: disable=import-outside-toplevel
  return vcommon.read_jsonl(path)


def dev_question_problems(root, gen, n):
  """Every dev generation was asked the question chart/dev_images.py derives from its dev row (the builder's rule on
  rows/dev-rows.parquet), so dev images built from other rows cannot pass unnoticed (ceval_tasks.py merge drops the
  question before dev_score.py grades by id)."""
  import importlib.util  # pylint: disable=import-outside-toplevel
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel

  def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
  di = load(Path(root) / 'chart/dev_images.py', 'dev_images_staged')
  builder = load(Path(root) / 'build_sft_parquet.py', 'build_sft_parquet_staged')
  want = {r['id']: di.question(r, builder) for r in pq.read_table(Path(root) / 'rows/dev-rows.parquet', columns=['id', 'prompt_text']).to_pylist()}
  out = []
  for k in range(n):
    for r in read_lf(Path(gen) / f'w{k}.jsonl'):
      if r.get('kind') == 'dev' and r.get('question') != want.get(r.get('id')):
        out.append(f"engine {k}: dev {r.get('id')} was asked another question than its dev row gives")
  return out


def vcommon_sha(path):
  import vcommon  # pylint: disable=import-outside-toplevel
  return vcommon.file_sha256(path)


def chartqa_row_problems(rows_path, cq, protocol, smoke):
  """The ChartQA rows about to be scored against the pinned parquet: each asked once, the right set (smoke: the 64
  stage-0 questions; full: every test row), and the question, answer and type the parquet holds at that index."""
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  import serve_score  # pylint: disable=import-outside-toplevel,import-error
  t = pq.read_table(cq, columns=['type', 'question', 'answer']).to_pylist()
  types_ = [r['type'] for r in t]
  want = (serve_score.select(types_, protocol['smoke']['n_each']) if smoke
          else [i for i, x in enumerate(types_) if x in ('human_test', 'augmented_test')])
  rows = read_lf(rows_path)
  got = [r.get('index') for r in rows]
  out = []
  if sorted(got) != sorted(want) or len(set(got)) != len(got):
    out.append(f'{len(rows)} rows, {len(set(got))} distinct indexes; want {len(want)}: missing {sorted(set(want) - set(got))[:5]}, '
               f'extra {sorted(set(got) - set(want))[:5]}')
  for r in rows:
    i = r.get('index')
    if isinstance(i, int) and 0 <= i < len(t) and (r.get('kind') != 'chartqa' or any(r.get(k) != t[i][k] for k in ('type', 'question', 'answer'))):
      out.append(f'row {i}: kind, type, question or answer differs from the pinned parquet')
  return out


def chart_rows(scored_path, fmt):
  """VSCORE rows of chart-sft's ChartQA scores (chartqa.scored.jsonl)."""
  return [dict(score=1.0 if r['score']['correct'] else 0.0, format_valid=bool(r['score']['format_valid']),
               truncated=bool(r['score']['truncated']), no_box=fmt.extract_answer(r['text']) is None,
               completion_tokens=int(r['completion_tokens']), group=r.get('type')) for r in read_lf(scored_path)]


def dev_rows(scored_path):
  """VSCORE rows of chart-sft's dev scores (dev.scored.jsonl): no_box is its `predicted` being null (the same
  shared_format.extract_answer rule)."""
  return [dict(score=1.0 if r['correct'] else 0.0, format_valid=bool(r['format_valid']), truncated=bool(r['truncated']),
               no_box=r['predicted'] is None, completion_tokens=int(r['completion_tokens']), group=r['data_source'])
          for r in read_lf(scored_path)]


def main(argv=None):   # pylint: disable=too-many-return-statements,too-many-branches,too-many-statements,too-many-locals
  ap = argparse.ArgumentParser()
  ap.add_argument('cmd', choices=['dev-images', 'tasks', 'engine', 'collect', 'score'])
  ap.add_argument('--protocol', required=True)
  ap.add_argument('--root', required=True)
  for name in ('data-dir', 'dev-dir', 'model-dir', 'tasks', 'chip-group', 'out', 'gen'):
    ap.add_argument(f'--{name}')
  ap.add_argument('--engines', type=int)
  ap.add_argument('--engine', type=int)
  ap.add_argument('--smoke', action='store_true')
  a = ap.parse_args(argv)
  root = Path(a.root)
  for p in (str(HERE), str(root / 'host'), str(root / 'prompts')):
    if p not in sys.path:
      sys.path.insert(0, p)
  import vcommon  # pylint: disable=import-outside-toplevel
  protocol, psha = vcommon.load_protocol(a.protocol)
  problems = vcommon.verify_staged(protocol, root, list(CHART_FILES))
  if problems:
    log(f'CHART_FAIL protocol {len(problems)} staged files differ from the protocol, e.g. {problems[:3]}')
    return 8
  py = sys.executable

  if a.cmd == 'dev-images':
    dev = Path(a.dev_dir)
    dev.mkdir(parents=True, exist_ok=True)
    build, ready, failed = dev / 'build', dev / 'dev.ready', dev / 'dev.failed'
    rep = build / 'report.json'
    try:
      report = json.loads(rep.read_text())
      reuse = (ready.is_file() and not dev_report_problems(protocol, report) and report.get('rows') == protocol['benchmarks']['chart_dev']['items']
               and vcommon.file_sha256(build / 'dev-images.parquet') == report.get('parquet_sha256'))
    except (OSError, ValueError, AttributeError):
      reuse = False
    if reuse:
      log(f'CHART_DEV ready {build / "dev-images.parquet"} (built before from these dev rows, builder and script)')
      return 0
    for f in (ready, failed):
      f.unlink(missing_ok=True)
    if build.exists():
      for f in sorted(build.rglob('*'), reverse=True):
        f.unlink() if f.is_file() else f.rmdir()
    env = dict(os.environ, HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_OFFLINE='0', HF_HOME=str(dev / 'hf-cache'))
    rc, out, err = run([py, '-I', str(root / 'chart/dev_images.py'), str(root / 'rows/dev-rows.parquet'),
                        str(root / 'build_sft_parquet.py'), str(build)], env=env)
    why = ''
    if rc != 0:
      why = f'dev_images.py rc {rc}: {(err or out).strip().splitlines()[-1:] }'
    else:
      report = json.loads(rep.read_text())
      if report['rows'] != protocol['benchmarks']['chart_dev']['items']:
        why = f"{report['rows']} dev images, the protocol has {protocol['benchmarks']['chart_dev']['items']} dev rows"
      elif dev_report_problems(protocol, report):
        why = f'the dev images were built from other inputs: {dev_report_problems(protocol, report)}'
      elif vcommon.file_sha256(build / 'dev-images.parquet') != report['parquet_sha256']:
        why = 'the dev images parquet is not the one its report lists'
    if why:
      failed.write_text(why[:300] + '\n')
      log(f'CHART_FAIL dev_images {why[:300]}')
      return 1
    ready.write_text(json.dumps(json.loads(rep.read_text()), sort_keys=True) + '\n')
    log(f'CHART_DEV ready {build / "dev-images.parquet"} {out.strip()[:300]}')
    return 0

  if a.cmd != 'collect':
    cq, cq_sha = chartqa_path(protocol, a.data_dir)
    if not cq.is_file() or vcommon.file_sha256(cq) != cq_sha:
      log(f'CHART_FAIL inputs the ChartQA test parquet {cq} is missing or not the pinned file (vtasks.py fetch --benchmarks chartqa)')
      return 9

  if a.cmd == 'tasks':
    rc, msg = write_tasks(protocol, root, py, cq, a.engines, a.engine, a.smoke, a.out)
    log(msg)
    return rc

  if a.cmd == 'collect':
    # engine K's outputs into GEN/ under the names score reads: every destination checked first (an existing one must
    # be byte-identical: a retry), every copy checked against the digests of the record read once, the record last
    src, gen = Path(a.out), Path(a.gen)
    rec_bytes = (src / 'vchart.json').read_bytes()
    rec = json.loads(rec_bytes)
    want = {'generations.jsonl': rec['generations_sha256'], 'meta.json': rec['meta_sha256'],
            'vchart.json': hashlib.sha256(rec_bytes).hexdigest()}
    if rec['protocol_sha256'] != psha:
      log(f'CHART_FAIL collect {src}: another protocol')
      return 1
    pairs = [('generations.jsonl', f'w{a.engine}.jsonl'), ('meta.json', f'meta-w{a.engine}.json'), ('vchart.json', f'vchart-w{a.engine}.json')]
    gen.mkdir(parents=True, exist_ok=True)
    lock = open(gen / f'.collect-w{a.engine}.lock', 'w')  # pylint: disable=consider-using-with
    fcntl.flock(lock, fcntl.LOCK_EX)   # one collector per engine at a time: check, stage and publish under the lock
    conflict = [name for f, name in pairs if (gen / name).exists() and vcommon.file_sha256(gen / name) != want[f]]
    if conflict:
      log(f'CHART_FAIL collect {conflict} exist in {gen} with other content')
      return 1
    staged = []
    for f, name in pairs:
      if (gen / name).exists():
        continue
      tmp = gen / f'.{name}.{os.getpid()}.tmp'
      shutil.copyfile(src / f, tmp)
      if vcommon.file_sha256(tmp) != want[f]:
        tmp.unlink()
        for t, _ in staged:
          t.unlink()
        log(f'CHART_FAIL collect {src / f} is not the file its record names')
        return 1
      staged.append((tmp, gen / name))
    for tmp, dst in staged:   # pairs order: the record last
      tmp.replace(dst)
    log(f'CHART_COLLECT engine={a.engine} -> {gen}')
    return 0

  if a.cmd == 'engine':
    bad = vcommon.runtime_problems(protocol, 'engine')
    if bad:
      log(f'CHART_FAIL protocol runtime {bad[:3]}')
      return 8
    if a.out is None:
      log('CHART_FAIL usage engine needs --out')
      return 2
    why = protocol_check(protocol, psha, root, py, Path(a.out) / 'protocol-check')
    if why:
      log(f'CHART_FAIL protocol_stale {why}')
      return 8
    for k in ('model_dir', 'tasks', 'dev_dir', 'chip_group', 'out'):
      if getattr(a, k) is None:
        log(f'CHART_FAIL usage engine needs --{k.replace("_", "-")}')
        return 2
    snap = vcommon.model_problems(protocol, root, a.model_dir)
    if snap:
      log(f'CHART_FAIL protocol the model dir is not the pinned base snapshot: {snap[:3]}')
      return 8
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    try:
      vcommon.apply_env(vcommon.chip_env(protocol, a.chip_group), env)
      tp = vcommon.engine_tp(protocol, a.chip_group)
    except ValueError as e:
      log(f'CHART_FAIL protocol {e}')
      return 8
    env['VLLM_XLA_CACHE_PATH'] = str(out.resolve() / 'xla-cache')   # local, per engine (never an inherited path)
    argv_ = engine_argv(protocol, root, py, a.tasks, cq, cq_sha, a.dev_dir, a.model_dir, out, tp)
    started_at, ready_at = time.time(), None
    with open(out / 'engine.log', 'w', encoding='utf-8') as f, \
         subprocess.Popen(argv_, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace') as proc:
      for line in proc.stdout:
        f.write(line)
        f.flush()
        if ready_at is None and line.startswith('SERVE_PHASE engine_ready'):
          ready_at = time.time()
      rc = proc.wait()
    finished_at = time.time()
    lines = (out / 'engine.log').read_text(errors='replace').split('\n')
    tail = [l for l in lines if l.startswith(('SERVE ', 'SERVE_FAIL '))][-1:]
    if rc != 0:
      log(f"CHART_FAIL engine rc={rc} {tail[0] if tail else (lines[-1:] or [''])[0][:300]}")
      return rc
    meta = json.loads((out / 'meta.json').read_text())
    if meta.get('loaded_class') != vcommon.NATIVE or not meta.get('multimodal'):
      log(f"CHART_FAIL model_class {meta.get('loaded_class')}")
      return 4
    vcommon.ascii_jsonl(out / 'generations.jsonl')   # same records; safe for ceval_tasks.py's splitlines readers
    dev_parquet = Path(a.dev_dir) / 'build' / 'dev-images.parquet'
    if meta.get('dev'):
      rep = Path(a.dev_dir) / 'build' / 'report.json'
      report = json.loads(rep.read_text()) if rep.is_file() else {}
      why = dev_report_problems(protocol, report) or ([] if vcommon.file_sha256(dev_parquet) == report.get('parquet_sha256') else ['parquet'])
      if why:
        log(f'CHART_FAIL dev_images the dev images this engine read are not the protocol\'s ({why})')
        return 7
    record = dict(protocol_sha256=psha, chip_group=str(a.chip_group), model_dir=str(Path(a.model_dir).resolve()),
                  tasks_sha256=vcommon.file_sha256(a.tasks), generations_sha256=vcommon.file_sha256(out / 'generations.jsonl'),
                  meta_sha256=vcommon.file_sha256(out / 'meta.json'), chartqa_sha256=cq_sha,
                  dev_images_sha256=vcommon.file_sha256(dev_parquet) if meta.get('dev') else None, dev_questions=meta.get('dev', 0),
                  model_pin_sha256=protocol['files']['snapshot.json']['sha256'], model_verified=True,
                  started_at=started_at, engine_ready_at=ready_at, finished_at=finished_at,
                  loaded_class=meta['loaded_class'], engine_line=tail[0] if tail else '')
    vcommon.atomic_write(out / 'vchart.json', json.dumps(record, indent=1, sort_keys=True) + '\n')
    log(f"CHART_ENGINE chip_group={a.chip_group} loaded={meta['loaded_class'].rsplit('.', 1)[1]} protocol={psha[:12]} {tail[0] if tail else ''}")
    return 0

  # ---- score
  import shared_format as fmt  # pylint: disable=import-outside-toplevel,import-error
  import vscore  # pylint: disable=import-outside-toplevel
  bad = vcommon.runtime_problems(protocol, 'scoring') + vcommon.verify_staged(protocol, root, ['visual/vchart.py', 'visual/vscore.py', 'visual/vcommon.py'])
  if bad:
    log(f'CHART_FAIL protocol scoring {bad[:3]}')
    return 8
  why = protocol_check(protocol, psha, root, py, Path(a.out) / 'protocol-check')
  if why:
    log(f'CHART_FAIL protocol_stale {why}')
    return 8
  gen, out = Path(a.gen), Path(a.out)
  scored = out / 'scored'
  scored.mkdir(parents=True, exist_ok=False)
  n = 1 if a.smoke else int(a.engines)
  try:
    gen_s = check_engine_records(protocol, psha, root, py, cq, gen, n, a.smoke, scored)
  except ValueError as e:
    log(f'CHART_FAIL generations {str(e)[:600]}')
    return 1
  tasks_py, dev = str(root / 'chart/ceval_tasks.py'), str(root / 'rows/dev-rows.parquet')
  if a.smoke:
    cq_rows = gen / 'w0.jsonl'
  else:
    rc, o, e = run([py, '-I', tasks_py, 'merge', str(cq), dev, str(n), str(gen), str(scored)])
    if rc != 0:
      log(f'CHART_FAIL merge {(o + e).strip()[-400:]}')
      return 1
    cq_rows = scored / 'chartqa.jsonl'
    vcommon.ascii_jsonl(cq_rows)   # merge writes raw Unicode again; score-chartqa reads with splitlines
  wrong = chartqa_row_problems(cq_rows, cq, protocol, a.smoke) + ([] if a.smoke else dev_question_problems(root, gen, n))
  if wrong:
    log(f'CHART_FAIL chartqa_rows {len(wrong)} problems, e.g. {wrong[:3]}')
    return 1
  rc, o, e = run([py, '-I', tasks_py, 'score-chartqa', str(cq_rows), str(root / 'vero'), str(root / 'prompts'), str(gen_s),
                  str(scored / 'chartqa')])
  if rc != 0:
    log(f'CHART_FAIL score chartqa: {(o + e).strip()[-300:]}')
    return 1
  lines = [vscore.summarize(chart_rows(scored / 'chartqa.scored.jsonl', fmt), 'chartqa', 'relaxed_overall')['line']
           + (f" smoke={2 * protocol['smoke']['n_each']}" if a.smoke else '')]
  if not a.smoke:
    rc, o, e = run([py, '-I', str(root / 'chart/dev_score.py'), dev, str(scored / 'dev-completions.jsonl'),
                    str(scored / 'dev.scored.jsonl'), '--prompts', str(root / 'prompts'), '--summary', str(scored / 'dev.summary.json')])
    if rc != 0:
      log(f'CHART_FAIL score dev: {(o + e).strip()[-300:]}')
      return 1
    rc, o, e = run([py, '-I', tasks_py, 'tokens', str(scored / 'chartqa.summary.json'), str(scored / 'dev.summary.json')])
    if rc != 0:
      log(f'CHART_FAIL tokens {(o + e).strip()[-300:]}')
      return 1
    # the result tokens the checkpoint eval records (ceval_tasks.py tokens), with its visual_protocol token: the sha256 of the
    # staged protocol file, as chart-sft/cserve.sh computes it; the full sha256 goes into chart-eval.json as visual_protocol_sha256
    toks = f'{o.strip()} engines={n} gen_s_max={gen_s:.0f} visual_protocol={psha[:12]}'
    (out / 'chart-eval.json').write_text(json.dumps(dict(tokens=toks.split(), visual_protocol_sha256=psha), indent=1, sort_keys=True) + '\n')
    log(f'CHART {toks}')
    lines.append(vscore.summarize(dev_rows(scored / 'dev.scored.jsonl'), 'chart_dev', 'vero_reward_correct')['line'])
  for line in lines:
    log(line)
  (out / 'summary.txt').write_text('\n'.join(lines) + '\n')
  return 0


if __name__ == '__main__':
  sys.exit(main())
