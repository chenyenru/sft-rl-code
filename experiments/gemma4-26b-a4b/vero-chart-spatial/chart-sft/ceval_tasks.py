"""Chart eval (step `cserve`): which questions each worker's engine asks, the merge of the workers' generations, the
ChartQA scoring and the result tokens. Staged as chart/ceval_tasks.py; run on the TPU workers with the runtime's
python (pyarrow), imported by the tests.

    ceval_tasks.py tasks CHARTQA_TEST.parquet DEV_ROWS.parquet HOSTS WORKER OUT.jsonl     -> "chartqa=<n> dev=<m>"
    ceval_tasks.py merge CHARTQA_TEST.parquet DEV_ROWS.parquet HOSTS GEN_DIR OUT_DIR
        GEN_DIR/w<k>.jsonl for k < HOSTS (each worker's generations) -> OUT_DIR/chartqa.jsonl (the ChartQA rows as
        host/serve_score.py scores them) and OUT_DIR/dev-completions.jsonl (one line per dev row, as chart-sft/
        dev_score.py reads them); every question exactly once, from the worker it was given to
    ceval_tasks.py score-chartqa CHARTQA.jsonl VERO_DIR PROMPTS_DIR GEN_SECONDS OUT_PREFIX
        Vero's ChartQA rule (host/serve_score.py) -> OUT_PREFIX.scored.jsonl, OUT_PREFIX.summary.json, tokens on stdout
    ceval_tasks.py tokens CHARTQA_SUMMARY.json DEV_SUMMARY.json                          -> the result tokens
    ceval_tasks.py protocol-check PROTOCOL MANIFEST MAX_SEQS HBM DEV_WAIT_S CQ_REPO CQ_REV CQ_FILE CQ_SHA SPLIT_ENV...
                                                         -> PROTOCOL_OK sha256= | PROTOCOL_STALE (exit 1)

The questions: every ChartQA test row of type human_test or augmented_test (the full test set, 2,500 rows: the same
file and rule as stage 0's serve step, which asks 64 of them), in row order, and every dev row (data/
select_chart_sft.py's 1,000) in sha256(id) order. ChartQA question k goes to worker k mod HOSTS, dev question j to
worker j mod HOSTS: each engine gets about 1/HOSTS of each set. A dev generation carries the dev row's id, a ChartQA one
its row index.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HUMAN, AUGMENTED = 'human_test', 'augmented_test'
HERE = Path(__file__).resolve().parent
GEN_FIELDS = ('text', 'finish_reason', 'completion_tokens', 'ended_with_eos')


def chartqa_indexes(types):
  """Row indexes of the ChartQA test rows asked: type exactly human_test or augmented_test, in row order."""
  return [i for i, t in enumerate(types) if t in (HUMAN, AUGMENTED)]


def dev_order(ids):
  """The dev ids in sha256(id) order (independent of the file's row order); ValueError on a duplicate or empty id."""
  if len(set(ids)) != len(ids) or not all(isinstance(i, str) and i for i in ids):
    raise ValueError('dev ids must be distinct non-empty strings')
  return sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())


def tasks(chartqa_types, dev_ids, hosts, worker):
  """This worker's questions: [{'kind': 'chartqa', 'index': i} ..., {'kind': 'dev', 'id': d} ...]."""
  if not 0 <= worker < hosts:
    raise ValueError(f'worker {worker} of {hosts}')
  cq = [dict(kind='chartqa', index=i) for k, i in enumerate(chartqa_indexes(chartqa_types)) if k % hosts == worker]
  dv = [dict(kind='dev', id=d) for k, d in enumerate(dev_order(dev_ids)) if k % hosts == worker]
  return cq + dv


def merge(shards, chartqa_types, dev_ids, hosts):
  """(chartqa rows by index, dev rows in dev order) from {worker: [generation dict]}: every question asked exactly once,
  by the worker it was given to, with the generation fields; ValueError naming what is missing, extra or misplaced."""
  if sorted(shards) != list(range(hosts)):
    raise ValueError(f'generations from workers {sorted(shards)}, expected 0..{hosts - 1}')
  want = {w: {(t['kind'], t.get('index', t.get('id'))) for t in tasks(chartqa_types, dev_ids, hosts, w)} for w in range(hosts)}
  got, problems = {}, []
  for w, rows in sorted(shards.items()):
    for r in rows:
      key = (r.get('kind'), r.get('index') if r.get('kind') == 'chartqa' else r.get('id'))
      if key in got:
        problems.append(f'{key} twice')
      elif key not in want[w]:
        problems.append(f'{key} from worker {w}, which was not given it')
      elif any(f not in r for f in GEN_FIELDS) or not isinstance(r.get('text'), str):
        problems.append(f'{key} without {[f for f in GEN_FIELDS if f not in r]}')
      got[key] = r
  missing = sorted(set().union(*want.values()) - set(got), key=str)
  if missing:
    problems.append(f'{len(missing)} questions without a generation, e.g. {missing[:3]}')
  if problems:
    raise ValueError('; '.join(problems[:6]))
  chartqa = [got[('chartqa', i)] for i in chartqa_indexes(chartqa_types)]
  dev = [got[('dev', d)] for d in dev_order(dev_ids)]
  return chartqa, dev


def dev_completion(row):
  """One line of dev_score.py's COMPLETIONS.jsonl."""
  return dict(id=row['id'], text=row['text'], finish_reason=row['finish_reason'], completion_tokens=int(row['completion_tokens']),
              ended_with_eos=bool(row['ended_with_eos']))


def score_chartqa(rows, vero_dir, prompts, seconds):
  """(scored rows, summary) with Vero's ChartQA rule and the shared format, as stage 0's serve step scores them."""
  for p in (str(HERE.parent / 'host'), str(HERE), str(prompts)):
    if p not in sys.path:
      sys.path.insert(0, p)
  import serve_score  # pylint: disable=import-outside-toplevel,import-error
  import shared_format as fmt  # pylint: disable=import-outside-toplevel,import-error
  chartqa, extract = serve_score.vero(vero_dir)
  for r in rows:
    r['score'] = serve_score.score_row(r, fmt, chartqa, extract)
  summary = serve_score.aggregate(rows, seconds)
  n = summary['total']
  acc = summary['correct'] / n if n else 0.0
  summary.update(accuracy=acc, accuracy_se=math.sqrt(acc * (1 - acc) / n) if n else None)
  return rows, summary


def result_tokens(cq, dev):
  """The result line's tokens from the ChartQA summary (score_chartqa) and dev_score.py's summary."""
  n, m = cq['total'], dev['rows']
  pct = lambda x: 'na' if x is None else f'{100 * x:.1f}'  # noqa: E731
  return [f"dev={dev['correct']}/{m}", f"dev_acc={pct(dev['accuracy'])}", f"dev_se={pct(dev['accuracy_se'])}",
          f"dev_valid={dev['format_valid']}/{m}", f"dev_correct_valid={dev['correct_and_valid']}", f"dev_trunc={dev['truncated']}",
          f"dev_reward={dev['mean_reward']:.4f}", f"dev_tokens_mean={dev['mean_completion_tokens']:.0f}",
          f"chartqa={cq['correct']}/{n}", f"chartqa_acc={pct(cq['accuracy'])}", f"chartqa_se={pct(cq['accuracy_se'])}",
          f"chartqa_human={cq['human_correct']}/{cq['human']}", f"chartqa_aug={cq['augmented_correct']}/{cq['augmented']}",
          f"chartqa_valid={cq['format_valid']}/{n}", f"chartqa_trunc={cq['truncated']}",
          f"chartqa_tokens_mean={cq['mean_completion_tokens']:.0f}" if n else 'chartqa_tokens_mean=na']


# The visual protocol (eval/visual_protocol.json) checked against the staged tree before anything is generated: the
# checkpoint evals and the base eval share one protocol, so an eval whose staged files or settings are not the ones the
# protocol names must not run (or publish the protocol's sha256).
PROTOCOL_SCHEMA = 'vero-visual-protocol-v1'
CSERVE_PREFIXES = ('chart/', 'host/serve_run.py', 'host/serve_score.py', 'host/serve_gemma4_compat.py', 'vero/',
                   'rows/dev-rows.parquet', 'prompts/',
                   'build_sft_parquet.py')   # = stage0-dev/driver.py PKEY_FILES['cserve'] (a test holds them equal)
SERVING_SETUP = ('host/setup.sh',)          # = build_visual_protocol.SERVING_SETUP: in the cserve inputs digest
# chart/cserve.sh's defaults for the profile's serve fields (a test holds them equal): both sides of every serve
# comparison are expanded with them, so a field left to its default compares equal to the default written out
SERVE_DEFAULTS = dict(max_num_seqs=16, hbm=0.70, dev_wait_s=10800)


def serve_settings(serve):
  """The serve setting with SERVE_DEFAULTS filled in and each known field as its type (int, hbm float)."""
  out = dict(SERVE_DEFAULTS, **(serve or {}))
  return {k: (float(v) if k == 'hbm' else int(v)) if k in SERVE_DEFAULTS else v for k, v in out.items()}


def cserve_digest(shas, serve, common):
  """The protocol's checkpoint_eval.cserve_inputs_sha256, recomputed exactly as build_visual_protocol.cserve_inputs
  computes it (a test holds them equal): "cserve-inputs-v3", name=sha256 of each cserve-own staged file (sorted), the
  serve setting and the host/common.sh settings as sorted JSON, then name=sha256 of each bundle/ file and host/setup.sh
  (sorted)."""
  own = [f'{n}={s}' for n, s in sorted(shas.items()) if n.startswith(CSERVE_PREFIXES)]
  runtime = [f'{n}={s}' for n, s in sorted(shas.items()) if n.startswith('bundle/') or n in SERVING_SETUP]
  text = '\n'.join(['cserve-inputs-v3', *own, 'serve=' + json.dumps(serve, sort_keys=True),
                    'common=' + json.dumps(common, sort_keys=True), *runtime])
  return hashlib.sha256(text.encode()).hexdigest()


def common_settings(text):
  """The ChartQA pin (S0_CHARTQA_REPO/REV/FILE/SHA, their defaults) and the chip split (S0_SPLIT_ENV) a host/common.sh
  text sets: what the driver compares before it claims (the worker compares the values it runs with). ValueError when
  one is not a single plain assignment."""
  pin = {}
  for key, var in (('repo', 'REPO'), ('revision', 'REV'), ('path', 'FILE'), ('sha256', 'SHA')):
    name = f'S0_CHARTQA_{var}'
    found = re.findall(rf'^{name}=(?:\$\{{{name}:-)?([A-Za-z0-9._/-]+)\}}?(?:\s|$)', text, re.M)
    if len(found) != 1:
      raise ValueError(f'host/common.sh: {name} is not one plain assignment')
    pin[key] = found[0]
  arrays = re.findall(r'^S0_SPLIT_ENV=\(([^)]*)\)', text, re.M | re.S)
  if len(arrays) != 1 or not all(re.fullmatch(r'[A-Z_][A-Z0-9_]*=[^=\s]*', w) for w in arrays[0].split()):
    raise ValueError('host/common.sh: S0_SPLIT_ENV is not one array of KEY=VALUE words')
  return dict(chartqa=pin, split_env=dict(w.split('=', 1) for w in arrays[0].split()))


def manifest_shas(text):
  """{staged name: sha256} of a MANIFEST.sha256 (sha256sum's format; s0_host.sh has checked every file against it)."""
  out = {}
  for line in text.split('\n'):
    if line.strip():
      sha, name = line.split(None, 1)
      out[name.lstrip('*').strip()] = sha
  return out


def protocol_problems(protocol, shas, serve=None, common=None):
  """Why the staged tree ({staged name: sha256}) is not what the protocol names, one string each ([]: it is): its
  schema; every cserve-own file (CSERVE_PREFIXES) and the snapshot pin named with its sha256, and no other cserve-own
  file staged; every runtime bundle file named with its sha256, and no other staged; the cserve inputs digest
  recomputed (which adds host/setup.sh); the serve setting, both sides with SERVE_DEFAULTS filled in; and the ChartQA pin
  and chip split (the driver: from the staged host/common.sh, common_settings; the worker: the values it runs with). The
  settings ceval_run.py hard-codes (prompt, image, decoding, engine) are covered by its sha256."""
  if not isinstance(protocol, dict) or protocol.get('schema') != PROTOCOL_SCHEMA:
    return [f"schema {protocol.get('schema') if isinstance(protocol, dict) else None!r} is not {PROTOCOL_SCHEMA}"]
  files, rt, ce = protocol.get('files') or {}, protocol.get('runtime_files') or {}, protocol.get('checkpoint_eval') or {}
  own = set(ce.get('cserve_own_files') or [])
  bad = [f'{n} is staged but not in the protocol' for n in sorted(n for n in shas if n.startswith(CSERVE_PREFIXES) and n not in own)]
  for names, table in ((sorted(own | {'snapshot.json'}), files), (sorted(set(rt) | {n for n in shas if n.startswith('bundle/')}), rt)):
    for n in names:
      want = (table.get(n) or {}).get('sha256')
      if n not in shas:
        bad.append(f'{n} is in the protocol but not staged')
      elif want is None:
        bad.append(f'{n} is staged but not in the protocol')
      elif shas[n] != want:
        bad.append(f"{n}: sha256 {shas[n][:12]} is not the protocol's {want[:12]}")
  # every input of the protocol's cserve digest (the cserve-own files, the bundle, host/setup.sh, the serve setting and
  # the host/common.sh settings it recorded) as the builder hashed them
  if cserve_digest(shas, ce.get('serve') or {}, ce.get('common_sh') or {}) != ce.get('cserve_inputs_sha256'):
    bad.append('the cserve inputs (cserve-own files, bundle, host/setup.sh, serve, common.sh settings) are not the digest '
               'the protocol recorded')
  if serve is not None and serve_settings(ce.get('serve')) != serve_settings(serve):
    bad.append(f"serve {serve_settings(serve)} is not the protocol's {serve_settings(ce.get('serve'))}")
  for k, v in (common or {}).items():
    if (ce.get('common_sh') or {}).get(k) != v:
      bad.append(f"host/common.sh {k} {v} is not the protocol's {(ce.get('common_sh') or {}).get(k)}")
  return bad


def read_jsonl(path):
  """The rows of a JSONL file written with ensure_ascii=False: split on '\\n' only. str.splitlines would also split on
  U+2028, U+2029, U+0085 and the other Unicode line breaks a generation can hold, breaking a row in two."""
  return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').split('\n') if l.strip()]


def _types_and_ids(chartqa_path, dev_path):
  import pyarrow.parquet as pq  # pylint: disable=import-outside-toplevel
  return pq.read_table(chartqa_path, columns=['type']).column('type').to_pylist(), \
      pq.read_table(dev_path, columns=['id']).column('id').to_pylist()


def main(argv):
  cmd = argv[1] if len(argv) > 1 else ''
  try:
    if cmd == 'tasks':
      types, ids = _types_and_ids(argv[2], argv[3])
      mine = tasks(types, ids, int(argv[4]), int(argv[5]))
      Path(argv[6]).write_text(''.join(json.dumps(t) + '\n' for t in mine))
      print(f"chartqa={sum(t['kind'] == 'chartqa' for t in mine)} dev={sum(t['kind'] == 'dev' for t in mine)}")
    elif cmd == 'merge':
      types, ids = _types_and_ids(argv[2], argv[3])
      hosts, gen, out = int(argv[4]), Path(argv[5]), Path(argv[6])
      shards = {}
      for w in range(hosts):
        f = gen / f'w{w}.jsonl'
        shards[w] = read_jsonl(f) if f.is_file() else []
      if not all((gen / f'w{w}.jsonl').is_file() for w in range(hosts)):
        raise ValueError(f'missing generation files: {[w for w in range(hosts) if not (gen / f"w{w}.jsonl").is_file()]}')
      chartqa, dev = merge(shards, types, ids, hosts)
      out.mkdir(parents=True, exist_ok=True)
      (out / 'chartqa.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in chartqa))
      (out / 'dev-completions.jsonl').write_text(''.join(json.dumps(dev_completion(r), ensure_ascii=False) + '\n' for r in dev))
      print(f'chartqa={len(chartqa)} dev={len(dev)}')
    elif cmd == 'score-chartqa':
      rows = read_jsonl(argv[2])
      rows, summary = score_chartqa(rows, argv[3], argv[4], float(argv[5]))
      Path(f'{argv[6]}.scored.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
      Path(f'{argv[6]}.summary.json').write_text(json.dumps(summary, indent=1) + '\n')
      print(' '.join(summary['tokens']))
    elif cmd == 'protocol-check':
      # PROTOCOL MANIFEST MAX_SEQS HBM DEV_WAIT_S CHARTQA_REPO CHARTQA_REV CHARTQA_FILE CHARTQA_SHA SPLIT_ENV_WORD...
      text = Path(argv[2]).read_bytes()   # read once: the bytes checked are the bytes whose sha256 is printed
      serve = dict(max_num_seqs=int(argv[4]), hbm=float(argv[5]), dev_wait_s=int(argv[6]))
      common = dict(chartqa=dict(repo=argv[7], revision=argv[8], path=argv[9], sha256=argv[10]),
                    split_env=dict(w.split('=', 1) for w in argv[11:]))
      bad = protocol_problems(json.loads(text), manifest_shas(Path(argv[3]).read_text()), serve, common)
      if bad:
        print(f'PROTOCOL_STALE problems={len(bad)} first: {bad[0]}')
        return 1
      print(f'PROTOCOL_OK sha256={hashlib.sha256(text).hexdigest()}')
    elif cmd == 'tokens':
      print(' '.join(result_tokens(json.loads(Path(argv[2]).read_text()), json.loads(Path(argv[3]).read_text()))))
    else:
      print(__doc__, file=sys.stderr)
      return 2
  except (ValueError, KeyError, OSError) as e:
    print(f'CEVAL_FAIL {type(e).__name__}: {str(e)[:400]}')
    return 1
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
