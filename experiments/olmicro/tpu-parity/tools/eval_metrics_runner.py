#!/usr/bin/env python3
"""Controller-side runner of label-budget/eval/eval_metrics.py for every finished automatic OLMicro eval (user
2026-12-13: 'for the eval, record these metrics also'). The controller makes no Cloud Storage call.

Every POLL_S seconds:
  1. targets: entries with status 'done' in the automatic eval ledgers: rl_auto_eval.py (olmicro-rl-autoeval/ledger.json:
     prefix, sha, data, region from RUNS) and mh_auto_eval.py (olmicro-evalmh/auto-ledger.json for us-central1,
     olmicro-evalmh/east5/auto-ledger.json for us-east5: out, sha12, data). A target's prefix must lie in its region's
     bucket under olmicro-label-budget/eval/, and its protocol sha must be the current one of its dataset (the staged gold
     answers come from the current benchmark file); otherwise it is skipped and logged.
  2. one at a time, in ledger order: stage per dataset (eval_metrics.py, shared_format.py and the two files it reads at
     import, answers.json; ROOT/stage/<dataset>-<sha12>/ plus MANIFEST of sha256 sums), copied to ~/olmicro-metrics/
     <dataset>-<sha12>/ on worker 0 of a live TPU host in the region (rl_auto_eval.live_hosts: a slice one of our RL
     drivers holds) as the runtime user; the host checks every file against MANIFEST before running anything. Then
     `timeout nice eval_metrics.py all` with the runtime venv and 4 grading workers; it reads PREFIX/records.jsonl.gz
     in-region, writes the sibling .../eval-metrics/... metrics.json create-once, and one METRICS line plus the exit
     status come back.
  3. ledger (olmicro-eval-metrics/ledger.json, keyed by eval prefix): done (the METRICS line; then appended to
     metrics.jsonl), or retry; a try counts only when a host actually ran the job; failed after MAX_TRIES.
  eval_metrics_runner.py [--once] [--dry-run]
"""
import argparse
import hashlib
import json
import pathlib
import shlex
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_driver as pd  # noqa: E402  pylint: disable=wrong-import-position
import rl_auto_eval as ra  # noqa: E402  pylint: disable=wrong-import-position
import rl_driver as rd  # noqa: E402  pylint: disable=wrong-import-position

AN = pd.AN
REPO = HERE.parents[3]
ROOT = AN / 'olmicro-eval-metrics'
METRICS_PY = HERE.parents[1] / 'label-budget' / 'eval' / 'eval_metrics.py'
PROMPTS = REPO / 'data' / 'prompts'
FMT_FILES = ('shared_format.py', 'shared_system_prompt.txt', 'chat_template.jinja')   # read at shared_format import
MATH_PROTO = HERE.parents[1] / 'label-budget' / 'eval' / 'protocol.json'
SCIENCE_DATA = AN / 'olmicro-eval' / 'science-data'
SFT_LEDGERS = {'us-central1': AN / 'olmicro-evalmh' / 'auto-ledger.json',
               'us-east5': AN / 'olmicro-evalmh' / 'east5' / 'auto-ledger.json'}
U, KEY, PROJECT = 'rebecca', '/home/chenyenru/.ssh/google_compute_engine', 'vision-mix'
PY = '/home/rebecca/olmicro-parity/rt/venv/bin/python'
POLL_S, MAX_TRIES, HOST_DEADLINE_S, SSH_TIMEOUT_S, WORKERS = 900, 3, 1500, 1800, 4
GS = ra.GS


def log(msg):
  ROOT.mkdir(parents=True, exist_ok=True)
  line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
  with open(ROOT / 'runner.log', 'a') as f:
    f.write(line + '\n')
  print(line, flush=True)


def proto_file(dataset):
  return MATH_PROTO if dataset == 'math' else SCIENCE_DATA / 'protocol.json'


def proto_sha12(dataset):
  return hashlib.sha256(proto_file(dataset).read_bytes()).hexdigest()[:12]


def targets():
  """[(label, prefix, region, dataset, sha12)] of finished automatic evals."""
  out = []
  try:
    led = json.loads((ra.ROOT / 'ledger.json').read_text())
  except (OSError, ValueError):
    led = {}
  for lab, e in led.items():
    if isinstance(e, dict) and e.get('status') == 'done' and e.get('prefix') and e.get('key') in ra.RUNS:
      out.append((lab, e['prefix'], ra.RUNS[e['key']][2], 'science' if e.get('data') else 'math', e.get('sha')))
  for region, path in SFT_LEDGERS.items():
    try:
      led = json.loads(path.read_text())
    except (OSError, ValueError):
      continue
    for lab, e in led.items():
      if isinstance(e, dict) and e.get('status') == 'done' and e.get('out'):
        out.append((lab, e['out'], region, 'science' if e.get('data') else 'math', e.get('sha12')))
  return out


def check_target(prefix, region, dataset, sha, label):
  """None when the target may run, else why not: PREFIX must be exactly <region bucket>/olmicro-label-budget/eval/
  <sha>[-v6e32]/<label> with sha the current protocol of the dataset."""
  base = f'{GS}{rd.BUCKETS[region]}/olmicro-label-budget/eval/'
  if not sha or prefix.rstrip('/') not in (f'{base}{sha}/{label}', f'{base}{sha}-v6e32/{label}'):
    return f'prefix is not {base}{sha}[-v6e32]/{label}'
  try:
    cur = proto_sha12(dataset)
  except OSError as e:
    return f'{dataset} protocol unreadable: {e}'
  if sha != cur:
    return f'protocol {sha} is not the current {dataset} protocol {cur}'
  return None


def metrics_out(prefix):
  head, sep, tail = prefix.rstrip('/').rpartition('/olmicro-label-budget/eval/')
  if not sep or not head or not tail:
    raise ValueError(f'not an eval prefix: {prefix}')
  return f'{head}/olmicro-label-budget/eval-metrics/{tail}'


def answers(dataset):
  """{problem_id: answer} for the benchmarks of that dataset's protocol, from its benchmark file (sha-checked)."""
  p = json.loads(proto_file(dataset).read_text())
  bench = REPO / p['benchmark_file'] if dataset == 'math' else SCIENCE_DATA / 'benchmarks.jsonl'
  if hashlib.sha256(bench.read_bytes()).hexdigest() != p['benchmark_file_sha256']:
    raise RuntimeError(f'{bench} does not match its protocol benchmark_file_sha256')
  rows = [json.loads(l) for l in bench.read_text().splitlines() if l.strip()]
  return {r['problem_id']: r['answer'] for r in rows if r['source'] in p['benchmarks']}


def build_stage(dataset):
  """(name, dir): ROOT/stage/<dataset>-<sha12>/ holding the job's files and MANIFEST ('<sha256>  <file>' lines)."""
  files = {'eval_metrics.py': METRICS_PY.read_bytes(), 'answers.json': json.dumps(answers(dataset), sort_keys=True).encode()}
  for f in FMT_FILES:
    files[f] = (PROMPTS / f).read_bytes()
  manifest = ''.join(f'{hashlib.sha256(b).hexdigest()}  {n}\n' for n, b in sorted(files.items()))
  name = f'{dataset}-{hashlib.sha256(manifest.encode()).hexdigest()[:12]}'   # = the MANIFEST's own sha256[:12]
  dest = ROOT / 'stage' / name
  if not (dest / 'MANIFEST').exists():
    tmp = ROOT / 'stage' / (name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for n, b in files.items():
      (tmp / n).write_bytes(b)
    (tmp / 'MANIFEST').write_text(manifest)
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
  return name, dest


def ssh(host, cmd, timeout):
  return subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', f'{U}@{host[0]}', f'--project={PROJECT}',
                         f'--zone={host[1]}', '--worker=0', f'--ssh-key-file={KEY}', '--quiet', '--command', cmd],
                        capture_output=True, text=True, timeout=timeout)


def scp(host, stage, remote):
  """Copy the stage into a fresh ~/<remote>.up dir, check MANIFEST there, then move it to ~/<remote>."""
  up = f'{remote}.up'
  mk = ssh(host, f'rm -rf ~/{up} && mkdir -p ~/{up}', 120)
  if mk.returncode != 0:
    return mk
  files = [str(p) for p in sorted(stage.iterdir())]
  cp = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', 'scp', f'--project={PROJECT}', f'--zone={host[1]}',
                       '--worker=0', f'--ssh-key-file={KEY}', '--quiet', *files, f'{U}@{host[0]}:~/{up}/'],
                      capture_output=True, text=True, timeout=600)
  if cp.returncode != 0:
    return cp
  return ssh(host, f'cd ~/{up} && {manifest_ok(remote)} && cd ~ && rm -rf ~/{remote} && mv ~/{up} ~/{remote} '
                   f'&& echo STAGED', 120)


def manifest_ok(remote):
  """Shell test, run in the stage dir: MANIFEST is the expected one (its sha256 starts with the stage name's suffix)
  and every file in it matches (Codex c20261213-085012)."""
  want = remote.rsplit('-', 1)[1]
  return f'[ "$(sha256sum MANIFEST | cut -c1-12)" = {want} ] && sha256sum -c --quiet MANIFEST'


def parse_metrics(stdout, label):
  """The METRICS line and its dict, when the remote run exited 0; else raises with the remote tail."""
  lines = stdout.splitlines()
  rc = next((l[len('RC='):] for l in reversed(lines) if l.startswith('RC=')), None)
  line = next((l for l in reversed(lines) if l.startswith('METRICS')), '')
  if rc != '0' or not line.startswith(f'METRICS label={label} '):
    tail = ' | '.join(l for l in lines if l.startswith('TAIL '))[-400:]
    raise RuntimeError(f'remote rc {rc}: {line[:200] or "no METRICS line"} {tail}')
  m = json.loads(line[len(f'METRICS label={label} '):])
  if not isinstance(m, dict) or not m:
    raise RuntimeError('empty metrics')
  return line, m


def run_one(label, prefix, region, dataset, name, stage, hosts_fn=ra.live_hosts, ssh_fn=ssh, scp_fn=scp):
  """(METRICS line, metrics dict, ran): ran is True when some host actually started the job. Raises with ran in args."""
  hosts = hosts_fn(region)
  remote = f'olmicro-metrics/{name}'
  last, ran = f'no live host in {region}', False
  for host in hosts:
    try:
      r = ssh_fn(host, f'cd ~/{remote} 2>/dev/null && {manifest_ok(remote)} 2>/dev/null && echo HAVE || echo NEED', 120)
      if r.returncode != 0:
        last = f'{host[0]}: ssh rc {r.returncode}'
        continue
      if 'HAVE' not in r.stdout:
        cp = scp_fn(host, stage, remote)
        if cp.returncode != 0 or 'STAGED' not in (cp.stdout or ''):
          last = f'{host[0]}: staging failed rc {cp.returncode} {(cp.stderr or "")[-200:]}'
          continue
      lg = f'~/olmicro-metrics/logs/{hashlib.sha256(prefix.encode()).hexdigest()[:16]}.log'
      cmd = (f'mkdir -p ~/olmicro-metrics/logs && cd ~/{remote} && echo STARTED && JAX_PLATFORMS=cpu timeout -k 30 {HOST_DEADLINE_S} '
             f'nice -n 19 {PY} eval_metrics.py all --prefix {shlex.quote(prefix)} --out {shlex.quote(metrics_out(prefix))} '
             f'--label {shlex.quote(label)} --data . --workers {WORKERS} > {lg} 2>&1; rc=$?; '
             f'grep -E "^METRICS" {lg} | tail -1; tail -3 {lg} | sed "s/^/TAIL /"; echo RC=$rc')
      try:
        r = ssh_fn(host, cmd, SSH_TIMEOUT_S)
      except subprocess.TimeoutExpired:
        ran = True   # the job may have started there (its host deadline is shorter than this timeout)
        raise
      ran = ran or 'STARTED' in (r.stdout or '').splitlines()   # the marker line itself (Codex c20261213-085426)
      return (*parse_metrics(r.stdout, label), True)
    except (subprocess.TimeoutExpired, OSError, RuntimeError, ValueError) as e:
      last = f'{host[0]}: {type(e).__name__}: {e}'[:400]
      continue
  raise RuntimeError(last, ran)


def poll_once(ledger, dry=False, run=run_one, save=lambda l: None, stage_fn=build_stage):
  todo = [t for t in targets() if ledger.get(t[1], {}).get('status') not in ('done', 'failed')]
  stages = {}
  for label, prefix, region, dataset, sha in todo:
    why = check_target(prefix, region, dataset, sha, label)
    if why:
      if ledger.get(prefix, {}).get('skip') != why:
        log(f'skip {label} ({prefix}): {why}')
        ledger.setdefault(prefix, dict(tries=0, status='pending', label=label))['skip'] = why
        save(ledger)
      continue
    if dataset not in stages:
      try:
        stages[dataset] = stage_fn(dataset)
      except Exception as ex:  # pylint: disable=broad-except
        stages[dataset] = None
        log(f'{dataset} stage cannot be built: {type(ex).__name__}: {ex}'[:300])
    if stages[dataset] is None:
      continue
    if dry:
      log(f'would run metrics for {label} ({dataset}, {region}): {prefix}')
      continue
    e = ledger.setdefault(prefix, dict(tries=0, status='pending', label=label))
    e.pop('skip', None)
    try:
      line, m, _ = run(label, prefix, region, dataset, *stages[dataset])
    except Exception as ex:  # pylint: disable=broad-except
      ran = bool(ex.args[1]) if len(ex.args) > 1 else True
      if ran:
        e['tries'] += 1
      e['status'] = 'failed' if e['tries'] >= MAX_TRIES else 'retry'
      e['error'] = str(ex.args[0] if ex.args else ex)[:400]
      log(f'{label}: {e["status"]} after {e["tries"]} tries ({e["error"]})')
      save(ledger)
      continue
    # the row first, then the ledger: a crash between them re-runs the target (its stored metrics.json is reported
    # again) and may append a second identical row, which readers dedupe by prefix; a row is never lost
    with open(ROOT / 'metrics.jsonl', 'a') as f:
      f.write(json.dumps(dict(label=label, prefix=prefix, region=region, dataset=dataset, metrics=m)) + '\n')
    e.update(status='done', line=line[:2000], at=time.time())
    save(ledger)
    log(f'done {label}: {line[:400]}')
  return ledger


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--once', action='store_true')
  ap.add_argument('--dry-run', action='store_true')
  a = ap.parse_args()
  ROOT.mkdir(parents=True, exist_ok=True)
  if not pd.lock_out_dir(ROOT):
    sys.exit('another eval_metrics_runner.py holds the lock')
  lp = ROOT / 'ledger.json'
  ledger = json.loads(lp.read_text()) if lp.exists() else {}

  def save(led):
    if not a.dry_run:
      tmp = lp.with_suffix('.tmp')
      tmp.write_text(json.dumps(led, indent=1, sort_keys=True))
      tmp.rename(lp)
  log(f'start ({len(ledger)} prefixes in the ledger)')
  while True:
    poll_once(ledger, dry=a.dry_run, save=save)
    save(ledger)
    if a.once or a.dry_run:
      return
    time.sleep(POLL_S)


if __name__ == '__main__':
  main()
