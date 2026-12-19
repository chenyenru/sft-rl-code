"""Base-eval launcher for Gemma 4 26B-A4B base (controller side; runs on the Jobman controller).

Sites (--site, SITES): euw4-v6e8 (default: europe-west4-a v6e-8, one host of 8 chips, gs://rebecca_europe_west4),
use5-v5p16 (us-east5-a v5p-16, two hosts of 4 chips, gs://rebecca_east5; layouts tp4xhosts: one TP4 worker per host, and
tp4host0) and use5b-v6e8 (us-east5-b v6e-8, gs://rebecca_east5; leaves free slots to waiting OLMicro eval drivers). A
supervisor serves one site; each placement records its site, and every zone, accelerator, host-count and bucket check, the
board filter and the SSH guard use that site. On a multi-host slice the idle probe, staging, host setup and the verified stop
run on every host, and each chip group's worker runs on its own host. A suite that defines configure(site) gets the site
dict before its outputs are read; its OUT_PREFIX must be in the site's bucket. Priority and the text-slice ceiling are per
site. The europe-only description below is the default site's.

Shared ledger (a suite with LEDGER = True, e.g. visual): one supervisor per site of the suite, at once (run lock and intent
per site), with one job ledger, the union of every site's supervisor-state.json. The suite's ready_jobs(done, busy) reads the
other sites' states itself and offers only jobs that no site has done or outstanding; the launcher picks and saves a job
under the suite's ledger lock, so two sites never take the same job. Such a suite finalizes on the controller
(finalize_local: no slice, no SSH), and a site releases an idle slice as soon as it has no pending work.

User 2026-12-07: "i want europe v6e-8 i have available to be running base eval for math and visual reasoning chart and spatial".
Adapted from the October supervisor ~/jobman-controller/experiments/gemma4-26b-a4b-base-aime26-completion-20261026/code/
(claim through Jobman, stage over SSH, host setup unit, per-host runner units under tracked.py, job queue with leases,
collection, failure handling, out-of-memory fallback), cut down to one region and one accelerator and made suite-generic.

Capacity: only europe-west4-a v6e-8 rebecca slots that the Jobman board shows unreserved and unassigned, with no open claim,
READY and healthy in `gcloud compute tpus tpu-vm list`, and with idle chips; at most MAX_SLICES (3) at once; claimed with the
E4B controller's jobman_ops.py `claim` (under the board request lock: refuses an open claim, a non-ACTIVE experiment or a
slot assigned to another ACTIVE experiment) and released with an ABSENT observation. No chip-hour cap: a lost slice is
retried without limit; infrastructure failures (staging, setup, workers failing without progress) stop new claims after
INFRA_LIMIT in a row without a collected job.

Each v6e-8 runs one worker per chip group (layout tp4x2: chips 0-3 and 4-7, one TP4 engine each; tp8x1: one TP8 engine), as
a systemd unit: tracked.py -> launcher/host/worker.py -> the suite's kind module. The worker contract is in worker.py; a
suite (base-eval/<suite>/suite.py, interface in math/suite.py) supplies the jobs, the host files, the host setup, result checks
and the final step. All bucket work happens on the VMs, in gs://rebecca_europe_west4; this controller makes no Cloud Storage
call and pulls back one short JSON line per SSH call.

Usage (from base-eval/launcher/):
  python3 supervisor.py plan     [--suite math]          offline: shas, jobs, output prefix, board rows that pass the filter
  python3 supervisor.py run      [--suite math] [--experiment ID] [--max-slices 3] [--layout tp4x2]
  python3 supervisor.py status   [--suite math]
  python3 supervisor.py release  [--suite math]          stop host units and release every claim (supervisor stopped first)
  python3 supervisor.py clear-blocker [--suite math]     after fixing what the status file's blocker names
  ~/.venvs/jobman-v4/bin/python supervisor.py register [--experiment ID]   Jobman experiment (ACTIVE); not run by the builder
"""
import argparse
import concurrent.futures
import contextlib
import fcntl
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request
import uuid

HERE = Path(__file__).resolve().parent
BASE_EVAL = HERE.parent
REPO = HERE.parents[4]
E4B_JOBMAN_OPS = REPO / 'experiments/gemma4-e4b/openr1-sftrl/controller/jobman_ops.py'
PROJECT = 'vision-mix'
# Where a supervisor runs (--site). Every zone, region, accelerator, host count and bucket check uses the supervisor's or the
# placement's site; nothing reads a module-wide region. A layout's `groups` are chip lists (unchanged for euw4-v6e8, which
# suites compare) and `hosts` the TPU worker of each group.
SITES = {
    'euw4-v6e8': dict(name='euw4-v6e8', region='europe-west4', zone='europe-west4-a', accelerator='v6e-8', hosts=1, chips_per_host=8,
                      chips=8, hbm_gb_per_chip=31.25, bucket='rebecca_europe_west4', default_layout='tp4x2',
                      layouts={'tp4x2': dict(groups=[[0, 1, 2, 3], [4, 5, 6, 7]], hosts=[0, 0], tp=4),
                               'tp8x1': dict(groups=[[0, 1, 2, 3, 4, 5, 6, 7]], hosts=[0], tp=8)}),
    # user 2026-12-07 "can you run visual reasoning eval on the base on it": the idle us-east5-a v5p-16 they named
    'use5-v5p16': dict(name='use5-v5p16', region='us-east5', zone='us-east5-a', accelerator='v5p-16', hosts=2, chips_per_host=4,
                       chips=8, hbm_gb_per_chip=95, bucket='rebecca_east5', default_layout='tp4xhosts',
                       layouts={'tp4xhosts': dict(groups=[[0, 1, 2, 3], [0, 1, 2, 3]], hosts=[0, 1], tp=4),
                                'tp4host0': dict(groups=[[0, 1, 2, 3]], hosts=[0], tp=4)}),
    # user 2026-12-08 (relayed): "Yes, use v6e-8s": free us-east5-b v6e-8s for the visual eval. The OLMicro eval drivers
    # claim them too: a slot one of them holds is an open Jobman claim (never a candidate), and each of their live drivers
    # that holds no claim is left one free slot (leave_free_for, external_waiting). Default tp8x1 (user 2026-12-13, TP8
  # session: "Approve TP8 change (Recommended)"): every TP4 engine of the 26B on 4 v6e chips ran out of HBM at start-up
    'use5b-v6e8': dict(name='use5b-v6e8', region='us-east5', zone='us-east5-b', accelerator='v6e-8', hosts=1, chips_per_host=8,
                       chips=8, hbm_gb_per_chip=31.25, bucket='rebecca_east5', default_layout='tp8x1', leave_free_for='olmicro-eval',
                       layouts={'tp4x2': dict(groups=[[0, 1, 2, 3], [4, 5, 6, 7]], hosts=[0, 0], tp=4),
                                'tp8x1': dict(groups=[[0, 1, 2, 3, 4, 5, 6, 7]], hosts=[0], tp=8)}),
}
# leave_free_for -> the external drivers a site leaves free slots to: their script, the roots of their out dirs, their CLI
# (experiments/olmicro/tpu-parity/tools/eval_driver.py main(): positionals stage, out; every option takes a value; --region
# defaults to us-east5, --accs to v6e-8,v5p-8). Their claim helper (analysis/claim_slot.py find_and_claim) takes only a
# slot with no reservation and no assignment (driver_free).
E4B_ANALYSIS = REPO / 'experiments/gemma4-e4b/openr1-sftrl/runs/gemma4-e4b-openr1-sftrl-20261112/analysis'
LEAVE_FREE = {'olmicro-eval': dict(script='eval_driver.py', roots=(E4B_ANALYSIS / 'olmicro-eval', E4B_ANALYSIS / 'olmicro-evalmh'),
                                   default_region='us-east5', default_accs='v6e-8,v5p-8')}
DEFAULT_SITE = 'euw4-v6e8'
# The default site's values under their old names, kept only for callers of the europe-only launcher (suite test kits);
# no check in this file reads them.
LAYOUTS = SITES[DEFAULT_SITE]['layouts']
REGION, ZONE, ACCELERATOR, BUCKET = (SITES[DEFAULT_SITE][k] for k in ('region', 'zone', 'accelerator', 'bucket'))
MAX_SLICES = 3
TPU_USER = 'rebecca'
SSH_KEY = '/home/chenyenru/.ssh/google_compute_engine'
JOBMAN_PY = '/home/chenyenru/.venvs/jobman-v4/bin/python'
BOARD = 'http://127.0.0.1:8787/api/snapshot'
DEFAULT_EXPERIMENT = 'gemma4-26b-a4b-base-eval-20261207'
PLACEMENT_NOTE = 'E4B rows: one engine per chip'
# Cross-suite priority (user 2026-12-07: text suites before visual): every supervisor writes INTENTS/<suite>.json each tick;
# a suite whose PRIORITY is 'visual' claims nothing while a live text-suite supervisor says it is waiting for a slice.
INTENTS = BASE_EVAL / 'runs' / 'intents'
INTENT_FRESH = 3600         # an intent this old is ignored even if its process lives (liveness is mainly the pid check)
MAX_TEXT_SLICES = 3         # all text suites together (math, science, code): "hold at most 3 v6e-8"; visual takes the rest
YIELD_AFTER = 900           # a visual suite gives back an idle slice only after a text suite has waited this long, unbroken
LEDGER_LOCK_TIMEOUT = 120   # a shared-ledger dispatch waits this long for the suite's ledger lock, then tries next tick
JOBMAN_FIND = HERE / 'jobman_find.py'
HOST_FILES = ('launcher/host/worker.py', 'launcher/host/tracked.py')
TICK = 60
SETUP_DEADLINE = 3 * 3600
WORKER_SETUP_DEADLINE = 1800
LOAD_DEADLINE = 2 * 3600
JOB_DEADLINE = 6 * 3600
STALE_BEAT = 10 * 60
UNREACHABLE = 20 * 60
GROUP_BACKOFF = 300
GROUP_FAILURES = 3          # failures of one chip group in a row without a collected job -> that group is disabled
                            # (the slice is given up when all its groups are)
INFRA_LIMIT = 4             # placements given up in a row (not lost slices) without a collected job -> no new claims
JOB_ERROR_LIMIT = 3         # failures of one job -> blocker
FINALIZE_LIMIT = 5
FINALIZE_TIMEOUT = 3600     # the whole finalize command (20 chunk copies + aggregate.py)
SLOT_WAIT_LOST, SLOT_WAIT_INFRA = 600, 3600
DESCRIBE_EVERY, OBSERVE_EVERY = 300, 300
# Jobman's own refusals, raised before any claim is written (claim_slot.py REFUSALS): only these move on to the next slot
REFUSALS = ('Active claim on the slot:', 'Resource assigned to [', 'not ACTIVE: not claiming',
            'external claim requires an ACTIVE experiment and PENDING shard', 'unknown external resource',
            'resource identity changed after observation')
CLOSED_STATES = ('LOST', 'SUCCEEDED', 'CLOSED', 'ABSENT')


def log(msg):
  print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + ' ' + msg, flush=True)


def atomic(path, value):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(f'.{path.name}.tmp')
  tmp.write_text(json.dumps(value, indent=1, default=str, ensure_ascii=False))
  tmp.replace(path)


def load_suite(name):
  path = BASE_EVAL / name / 'suite.py'
  spec = importlib.util.spec_from_file_location(f'base_eval_suite_{name}', path)
  mod = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(mod)
  return mod


def jobman(op, **q):
  p = subprocess.run([JOBMAN_PY, str(E4B_JOBMAN_OPS)], input=json.dumps(dict(q, op=op)), capture_output=True, text=True, timeout=180)
  if p.returncode:
    raise RuntimeError(f'jobman {op} failed: {p.stderr[-1200:]}')
  return json.loads(p.stdout.strip().splitlines()[-1])


def site_of(p):
  """The site a placement (or a probe target) belongs to; placements saved before sites existed are euw4-v6e8."""
  return SITES[p.get('site') or DEFAULT_SITE]


def gcloud_json(args, zone, timeout=120):
  p = subprocess.run(['gcloud', 'compute', 'tpus', 'tpu-vm', *args, f'--project={PROJECT}', f'--zone={zone}', '--format=json'],
                     capture_output=True, text=True, timeout=timeout)
  return p.returncode, (json.loads(p.stdout) if p.returncode == 0 and p.stdout.strip() else p.stderr)


def describe(tpu_name, zone, site):
  if zone != site['zone']:
    raise RuntimeError(f'{tpu_name} is in {zone}, not {site["zone"]} (site {site["name"]})')
  rc, out = gcloud_json(['describe', tpu_name], site['zone'])
  if rc == 0:
    return out
  if 'NOT_FOUND' in out:
    return None
  raise RuntimeError(f'describe {tpu_name}: {out[-400:]}')


def ssh(p, command, timeout=300, stdin=None, check=True, worker=0):
  """One command on TPU worker `worker` of the slice, as the TPU user; never outside the placement's site zone or hosts."""
  s = site_of(p)
  if p['zone'] != s['zone']:
    raise RuntimeError(f'refusing SSH to {p["tpu_name"]} in {p["zone"]} (site {s["name"]} is {s["zone"]})')
  if not (isinstance(worker, int) and 0 <= worker < s['hosts']):
    raise RuntimeError(f'refusing SSH to worker {worker!r} of a {s["hosts"]}-host {s["accelerator"]}')
  cmd = ['gcloud', 'compute', 'tpus', 'tpu-vm', 'ssh', f'{TPU_USER}@{p["tpu_name"]}', f'--project={PROJECT}', f'--zone={s["zone"]}',
         f'--worker={worker}', f'--ssh-key-file={SSH_KEY}', '--quiet', f'--command={command}']
  r = subprocess.run(cmd, capture_output=True, text=not isinstance(stdin, bytes), timeout=timeout, input=stdin)
  if check and r.returncode:
    raise RuntimeError(f'ssh {p["tpu_name"]} worker {worker} rc={r.returncode}: {str(r.stderr)[-600:]}')
  return r


def host_ssh(p, command, worker=0, **kw):
  """ssh() on one host; host 0 is called without the worker argument, as the single-host launcher always called it."""
  return ssh(p, command, **kw) if worker == 0 else ssh(p, command, worker=worker, **kw)


def per_host(p, fn, hosts=None):
  """fn(host) on every host of the slice (or `hosts`), in parallel; results in host order."""
  hs = list(range(site_of(p)['hosts'])) if hosts is None else list(hosts)
  if len(hs) == 1:
    return [fn(hs[0])]
  with concurrent.futures.ThreadPoolExecutor(len(hs)) as ex:
    return list(ex.map(fn, hs))


def last_line(r):
  out = r.stdout.decode() if isinstance(r.stdout, bytes) else (r.stdout or '')
  lines = out.strip().splitlines()
  return lines[-1] if lines else ''


def systemd_run(unit, command, env, log_path, workdir):
  setenv = ' '.join('--setenv=' + shlex.quote(f'{k}={v}') for k, v in env.items())
  return (f'sudo -n systemctl reset-failed {unit} 2>/dev/null; '
          f'sudo -n systemd-run --uid={TPU_USER} --collect --unit={unit} --property=WorkingDirectory={workdir} '
          f'--property=LimitMEMLOCK=infinity --property=LimitNOFILE=1048576 '
          f'--property=StandardOutput=append:{log_path} --property=StandardError=append:{log_path} {setenv} '
          + ' '.join(shlex.quote(c) for c in command) + f' && echo {unit}')


# IDLE only on positive evidence: the chip devices were listed, sudo works, and fuser found no process on any of them
# fuser exits 0 and names the devices on stderr when a process uses one; it exits 1 silently when none does. Exit 1 with
# anything on stderr (sudo refused, a device error) or any other code (e.g. 127 without fuser) is no evidence of idleness.
_DEVS = 'd=$(ls /dev/vfio 2>/dev/null | grep -E "^[0-9]+$" | sed "s|^|/dev/vfio/|"); n=$(echo $d | wc -w); '
_FUSER = 'e=$(sudo -n fuser $d 2>&1 >/dev/null); rc=$?; '
IDLE_PROBE = (_DEVS + 'if [ "$n" -lt 1 ]; then echo "NODEV $n"; else ' + _FUSER +
              'if [ $rc -eq 0 ]; then echo BUSY; elif [ $rc -eq 1 ] && [ -z "$e" ]; then echo IDLE; '
              'else echo "NO_EVIDENCE rc=$rc $(echo $e | cut -c1-80)"; fi; fi')
# the libtpu lock file is removed only on the same positive evidence that no process holds a chip device
CLEAR_LIBTPU_LOCK = (_DEVS + 'if [ "$n" -ge 1 ]; then ' + _FUSER +
                     'if [ $rc -eq 1 ] && [ -z "$e" ]; then sudo -n rm -f /tmp/libtpu_lockfile; fi; fi')


def chip_env(chips, slot, site=None):
  """Process environment for one worker on 4 chips of its host: a 2x2 half of a v6e-8's 2x4, or all 4 chips of a multi-host
  slice's worker, which then runs alone instead of joining the slice. `slot` numbers the groups on the same host (ports
  8476, 8477, ...); slot 0 on chips 0-3 is stage0-dev/host/common.sh S0_SPLIT_ENV exactly. A single-host slice's 8 chips
  need none."""
  site = site or SITES[DEFAULT_SITE]
  if len(chips) == site['chips_per_host'] and site['hosts'] == 1:
    return {}
  if len(chips) != 4 or len(chips) > site['chips_per_host']:
    raise ValueError(f'chips {chips} on a {site["accelerator"]} host')
  port = 8476 + slot
  return dict(TPU_PROCESS_BOUNDS='1,1,1', TPU_CHIPS_PER_PROCESS_BOUNDS='2,2,1', TPU_VISIBLE_CHIPS=','.join(map(str, chips)),
              TPU_PROCESS_PORT=str(port), TPU_PROCESS_ADDRESSES=f'127.0.0.1:{port}', CLOUD_TPU_TASK_ID='0')


def layout_groups(layout):
  """[(chips, host, slot)] of a layout: slot numbers the groups that share a host."""
  hosts = layout.get('hosts') or [0] * len(layout['groups'])
  out, seen = [], {}
  for chips, h in zip(layout['groups'], hosts, strict=True):
    out.append((chips, h, seen.get(h, 0)))
    seen[h] = seen.get(h, 0) + 1
  return out


def board_owners(board):
  return sorted({x for r in board for x in ((r.get('reservation') or {}).get('experiment_id'), r.get('assigned_experiment_id')) if x})


def eligible_rows(board, experiment, stale=frozenset(), site=None):
  """Board rows a claim may be tried on: rebecca slots of the site's zone and accelerator owned by nobody but this experiment.
  `stale`: owners whose Jobman lifecycle is COMPLETED, ABANDONED or PAUSED (only ACTIVE experiments own slots, user 2026-11-28).
  A slot reserved for a workload without an experiment (a native Jobman job) is skipped; a confirmed capacity hold is not
  (Jobman marks a held idle slot assignable, and the hold itself is never touched). Jobman's claim checks again under its lock."""
  site = site or SITES[DEFAULT_SITE]
  out = []
  for r in board:
    if r.get('region') != site['region'] or r.get('zone') != site['zone'] or r.get('accelerator') != site['accelerator']:
      continue
    if 'rebecca' not in (r.get('tpu_name') or ''):
      continue
    res = r.get('reservation') or {}
    owners = {res.get('experiment_id'), r.get('assigned_experiment_id')} - {None}
    if owners - {experiment} - set(stale):
      continue
    hold = res.get('kind') == 'CAPACITY_HOLD' and res.get('confirmed') is True
    if not res.get('experiment_id') and res.get('kind') not in (None, 'NONE') and not hold:
      continue
    if r.get('job_id') and not hold:
      continue
    out.append(r)
  return sorted(out, key=lambda r: r['resource_id'])


def node_ok(n, ident, site=None):
  """A listed TPU VM that is this slot's Jobman identity, READY, healthy, of the site's accelerator, zone and host count."""
  site = site or SITES[DEFAULT_SITE]
  return (n is not None and n['name'].split('/')[-1] == ident.get('tpu_name') and 'rebecca' in ident.get('tpu_name', '')
          and ident.get('zone') == site['zone'] and ident.get('accelerator') in (None, site['accelerator']) and n.get('state') == 'READY'
          and n.get('health') in (None, 'HEALTHY') and n.get('acceleratorType') == site['accelerator']
          and len(n.get('networkEndpoints', [])) == site['hosts'])


def pid_alive(pid):
  try:
    os.kill(int(pid), 0)
  except (OSError, ValueError, TypeError):
    return False
  return True


def pid_runs(pid, needle):
  """The process lives and its command line contains `needle` (guards against a reused pid)."""
  try:
    return needle in Path(f'/proc/{int(pid)}/cmdline').read_bytes().decode(errors='replace')
  except (OSError, ValueError, TypeError):
    return False


def write_intent(suite_name, priority, waiting, intents=None, held=0, experiment=None, claim_pending=False, site=DEFAULT_SITE, name=None):
  """INTENTS/<name>.json; `name` is the suite's name, or '<suite>@<site>' for a shared-ledger suite (one supervisor per site)."""
  d = Path(intents or INTENTS)
  atomic(d / f'{name or suite_name}.json', dict(suite=suite_name, priority=priority, waiting=bool(waiting), held=int(held), pid=os.getpid(),
                                                experiment=experiment, claim_pending=bool(claim_pending), site=site, at=time.time()))


def intent_site(x):
  """An intent written before sites existed belongs to the default site."""
  return x.get('site') or DEFAULT_SITE


def read_intents(intents=None):
  """{suite: intent}; an unreadable intent reads as a text suite holding MAX_SLICES and waiting (fail closed)."""
  out = {}
  for f in sorted(Path(intents or INTENTS).glob('*.json')):
    try:
      out[f.stem] = json.loads(f.read_text())
    except (OSError, ValueError):
      out[f.stem] = dict(suite=f.stem, priority='text', waiting=True, held=MAX_SLICES, unreadable=True, at=time.time(), pid=None)
  return out


def text_slices_held(me, my_priority, my_experiment, intents=None, open_rows=None, site=None):
  """Slices of `site` held by all text suites together, counted from Jobman's open claims in the site's zone (shards are
  '<suite>-<session>', so a dead supervisor's claims count too), plus one per text suite on the site with an unresolved claim
  outcome. Text suites are those whose intent says so (any age: Jobman, not the intent, says whether their claims are open)
  and this one if it is text."""
  site = site or SITES[DEFAULT_SITE]
  ints = read_intents(intents)
  text = {s for s, x in ints.items() if x.get('priority', 'text') == 'text'} | ({me} if my_priority == 'text' else set())
  if any(x.get('unreadable') for x in ints.values()):
    return MAX_SLICES
  experiments = sorted({x.get('experiment') for x in ints.values() if x.get('experiment')} | {my_experiment})
  rows = open_rows(experiments) if open_rows else jobman_open(experiments)
  # a row without a zone (an older lookup) counts on every site: over-counting only holds a text suite back
  held = sum(1 for r in rows if str(r.get('shard_id', '')).split('-', 1)[0] in text and r.get('zone') in (None, site['zone']))
  return held + sum(1 for s, x in ints.items() if s != me and s in text and x.get('claim_pending') and intent_site(x) == site['name'])


class claims_lock:
  """One claim decision at a time across every base-eval supervisor on this controller (intents + claim under one lock).
  With `path`: the same exclusive lock on another file (a shared-ledger suite's ledger.lock)."""

  def __init__(self, intents=None, timeout=600, path=None):
    self.path, self.timeout = Path(path) if path else Path(intents or INTENTS) / 'claims.lock', timeout

  def __enter__(self):
    """Waits at most `timeout` s (another supervisor's claim step can take minutes of SSH probes), then raises TimeoutError."""
    self.path.parent.mkdir(parents=True, exist_ok=True)
    self.f = self.path.open('a')
    end = time.time() + self.timeout
    while True:
      try:
        fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return self
      except BlockingIOError:
        if time.time() > end:
          self.f.close()
          raise TimeoutError(f'{self.path} held by another supervisor for {self.timeout} s')
        time.sleep(2)

  def __exit__(self, *exc):
    fcntl.flock(self.f, fcntl.LOCK_UN)
    self.f.close()


def text_suites_waiting(me, intents=None, now=None, site=DEFAULT_SITE):
  """Text suites whose live supervisor wants a slice on `site` (a site name). Fails closed: an unreadable intent counts as
  waiting on every site. Intents older than INTENT_FRESH or from a dead process are ignored."""
  now = now or time.time()
  out = []
  for s, x in read_intents(intents).items():
    if s == me:
      continue
    if x.get('unreadable') or (x.get('priority', 'text') == 'text' and x.get('waiting') and intent_site(x) == site
                               and now - float(x.get('at', 0)) < INTENT_FRESH and pid_alive(x.get('pid'))):
      out.append(x.get('suite', s))
  return out


def driver_args(argv, script):
  """(options {--name: value}, positionals) of a driver's command line after its script (argparse style: every option
  takes a value, as `--name value` or `--name=value`), or None when `script` is not in it."""
  i = next((n for n, a in enumerate(argv) if Path(a).name == script), None)
  if i is None:
    return None
  opts, pos, rest = {}, [], argv[i + 1:]
  k = 0
  while k < len(rest):
    a = rest[k]
    if a.startswith('--') and '=' in a:
      name, _, v = a.partition('=')
      opts[name] = v
    elif a.startswith('--'):
      opts[a] = rest[k + 1] if k + 1 < len(rest) else None
      k += 1
    else:
      pos.append(a)
    k += 1
  return opts, pos


def external_waiting(site, roots=None, proc=Path('/proc')):
  """Out dirs of the live external eval drivers a site leaves free slots to (site['leave_free_for'], LEAVE_FREE; user
  2026-12-08, relayed: "Don't take a slice one of them holds, and leave a free one to them if they're waiting"): driver
  processes whose out dir (the second positional) is under one of the roots, whose region (--region, else the driver's
  default) is the site's and whose accelerators (--accs, else the default) name the site's, and whose state.json holds no
  open claim. Fails closed: an unreadable state.json, or a relative out dir whose process cwd cannot be read, counts as
  waiting."""
  key = site.get('leave_free_for')
  if not key:
    return []
  spec = LEAVE_FREE[key]
  roots = [Path(r).resolve() for r in (roots if roots is not None else spec['roots'])]
  out = set()
  for d in proc.iterdir():
    if not d.name.isdigit():
      continue
    try:
      argv = [a.decode(errors='replace') for a in (d / 'cmdline').read_bytes().split(b'\0') if a]
    except OSError:
      continue   # gone, or not ours to read: no command line, no driver to count
    parsed = driver_args(argv, spec['script'])
    if parsed is None or len(parsed[1]) < 2:
      continue
    opts, pos = parsed
    accs = (opts.get('--accs') or spec['default_accs']).split(',')
    if (opts.get('--region') or spec['default_region']) != site['region'] or site['accelerator'] not in accs:
      continue
    raw = pos[1]
    if not Path(raw).is_absolute():
      try:
        raw = str(Path(os.readlink(d / 'cwd')) / raw)
      except OSError:
        out.add(f'{d.name}:{pos[1]} (cwd unreadable)')
        continue
    p = Path(os.path.normpath(raw))
    if not any(p != r and r in p.parents for r in roots):
      continue
    try:
      waiting = not (json.loads((p / 'state.json').read_text()) or {}).get('open')
    except (OSError, ValueError, AttributeError):
      waiting = True
    if waiting:
      out.add(str(p))
  return sorted(out)


def driver_free(r):
  """A board row an external driver's claim helper would take: no reservation and no assignment (claim_slot.py free())."""
  return not ({(r.get('reservation') or {}).get('experiment_id'), r.get('assigned_experiment_id')} - {None})


def build_bundle(files):
  """A deterministic tar of {path: bytes}: same bytes -> same key."""
  buf = io.BytesIO()
  with tarfile.open(fileobj=buf, mode='w', format=tarfile.USTAR_FORMAT) as tar:
    for name in sorted(files):
      data = files[name]
      ti = tarfile.TarInfo(name)
      ti.size, ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = len(data), 0, 0, 0, '', ''
      ti.mode = 0o755 if name.endswith('.sh') else 0o644
      tar.addfile(ti, io.BytesIO(data))
  body = buf.getvalue()
  return dict(tar=body, sha256=hashlib.sha256(body).hexdigest(), key=hashlib.sha256(body).hexdigest()[:16])


POLL = r'''
import json, pathlib, subprocess, sys
out = {}
for g in json.loads(sys.argv[1]):
  r = pathlib.Path(g["root"]); o = {}
  for k, n in (("tracked", "tracked-status.json"), ("progress", "progress.json")):
    try: o[k] = json.loads((r / n).read_text())
    except Exception: o[k] = None
  o["active"] = subprocess.run(["systemctl", "is-active", "--quiet", g["unit"]]).returncode == 0
  s = {}
  for q in g["seqs"]:
    f = r / "out" / (q + ".json")
    if f.exists():
      try: s[q] = json.loads(f.read_text())
      except ValueError: pass
  o["summaries"] = s
  out[str(g["g"])] = o
print(json.dumps(out))
'''


def default_run_dir(suite):
  return BASE_EVAL / suite.NAME / 'runs' / f'{suite.LABEL}-{suite.MANIFEST_SHA[:12]}'


def suite_lock_dir(suite_name):
  """One supervisor per suite, whatever its manifest: the lock lives above the per-manifest run dirs."""
  return BASE_EVAL / suite_name / 'runs'


def run_lock_name(suite, site):
  """run.lock: one supervisor per suite; a shared-ledger suite runs one supervisor per site (run-<site>.lock)."""
  return f'run-{site}.lock' if getattr(suite, 'LEDGER', False) else 'run.lock'


def intent_name(suite, site):
  """The suite's intent file stem: '<suite>@<site>' for a shared-ledger suite (one supervisor per site), else the suite's name."""
  return f'{suite.NAME}@{site}' if getattr(suite, 'LEDGER', False) else suite.NAME


def ledger_lock_path(suite):
  return suite_lock_dir(suite.NAME) / 'ledger.lock'


def _jobman_find(q):
  p = subprocess.run([JOBMAN_PY, str(JOBMAN_FIND)], input=json.dumps(q), capture_output=True, text=True, timeout=180)
  if p.returncode:
    raise RuntimeError(f'jobman find failed: {p.stderr[-600:]}')
  return json.loads(p.stdout.strip().splitlines()[-1])


def jobman_find(experiment, shard):
  return _jobman_find(dict(experiment=experiment, shard=shard))


def jobman_open(experiments):
  return _jobman_find(dict(experiments=list(experiments), open=True))


def jobman_claim(on_start, **q):
  """jobman_ops.py 'claim' as a child whose pid is handed to on_start (saved before the wait), so a successor can tell
  whether a claim call of a dead supervisor may still commit."""
  p = subprocess.Popen([JOBMAN_PY, str(E4B_JOBMAN_OPS)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
  on_start(p.pid)
  try:
    out, err = p.communicate(json.dumps(dict(q, op='claim')), timeout=180)
  except subprocess.TimeoutExpired:
    p.kill()
    p.communicate()
    raise
  if p.returncode:
    raise RuntimeError(f'jobman claim failed: {err[-1200:]}')
  return json.loads(out.strip().splitlines()[-1])


# ------------------------------------------------------------------------------------------------------------- supervisor
class Supervisor:

  def __init__(self, suite, experiment, max_slices=MAX_SLICES, layout=None, run_dir=None, intents=None, max_text_slices=MAX_TEXT_SLICES,
               site=DEFAULT_SITE, resources=None):
    if not 1 <= max_slices <= MAX_SLICES or not 1 <= max_text_slices <= MAX_TEXT_SLICES:
      raise SystemExit(f'--max-slices and --max-text-slices must be 1..{MAX_SLICES}')
    if '-' in suite.NAME:
      raise SystemExit(f'suite name {suite.NAME!r} must not contain "-" (claim shards are <suite>-<session>)')
    if site not in SITES:
      raise SystemExit(f'unknown site {site!r}; sites: {sorted(SITES)}')
    self.site = SITES[site]
    layout = layout or self.site['default_layout']
    if layout not in self.site['layouts']:
      raise SystemExit(f'layout {layout!r} is not one of site {site}: {sorted(self.site["layouts"])}')
    out = getattr(suite, 'OUT_PREFIX', None)   # a suite's outputs live in its site's bucket, never another region's
    if out is not None and not str(out).startswith(f'gs://{self.site["bucket"]}/'):
      raise SystemExit(f'suite {suite.NAME} writes to {out}, outside site {site}\'s bucket gs://{self.site["bucket"]}/ '
                       f'(a suite with per-site outputs defines configure(site))')
    self.resources = set(resources) if resources else None   # only these Jobman resource ids may be claimed (user-named slots)
    self.suite, self.experiment, self.max_slices = suite, experiment, max_slices
    self.priority = getattr(suite, 'PRIORITY', 'text')
    self.ledger = bool(getattr(suite, 'LEDGER', False))   # one job ledger across this suite's sites (module docstring)
    if self.ledger and (self.priority == 'text' or not hasattr(suite, 'finalize_local')):
      raise SystemExit(f'suite {suite.NAME}: a shared ledger needs a non-text priority and finalize_local')
    self.intent_name = intent_name(suite, site)
    self.max_text_slices = max_text_slices
    self.intents = Path(intents) if intents else INTENTS
    self.layout = dict(self.site['layouts'][layout], name=layout, site=site)
    self.run_dir = Path(run_dir) if run_dir else default_run_dir(suite)
    self.state_path = self.run_dir / 'supervisor-state.json'
    self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
    for k, v in dict(placements={}, done={}, job_errors={}, node_failures={}, slot_wait={}, infra_streak=0, blocker=None, final=None,
                     finalize_attempts=0, seqs_disabled=[], claim_pending=None, created=time.time()).items():
      self.state.setdefault(k, v)
    files = {rel: (BASE_EVAL / rel).read_bytes() for rel in HOST_FILES}
    files.update(suite.host_files())
    self.bundle = build_bundle(files)
    self.lifecycle = None
    self.verdicts = {}
    self.board_cache = (0, None)

  def save(self):
    atomic(self.state_path, self.state)

  # ------------------------------------------------------------------------------------------------------- work model
  def placements(self):
    return [p for p in self.state['placements'].values() if p['phase'] != 'CLOSED']

  def live(self):
    return [p for p in self.placements() if p['phase'] != 'CLOSING']

  def outstanding(self):
    """Jobs dispatched and not collected, and a shared-ledger suite's held jobs (worker not known stopped, hold())."""
    return ({j['job_id'] for p in self.placements() for g in p['groups'].values() for j in g['jobs'].values()}
            | {k for p in self.placements() for k in (p.get('held') or {})})

  def pending(self):
    """A shared-ledger suite also gets this site's outstanding jobs and leaves out what any other site has done or
    outstanding (it reads their states); the launcher leaves out its own."""
    busy, done = self.outstanding(), self.state['done']
    ready = self.suite.ready_jobs(done, busy) if self.ledger else self.suite.ready_jobs(done)
    return [j for j in ready if j['job_id'] not in busy and j['job_id'] not in done
            and self.state['job_errors'].get(j['job_id'], 0) < JOB_ERROR_LIMIT]

  def complete(self):
    """suite.complete; a shared-ledger suite also gets this site's outstanding jobs (a job collected elsewhere and still
    outstanding here is a duplicate, which must not complete the run)."""
    if self.ledger:
      return self.suite.complete(self.state['done'], self.outstanding())
    return self.suite.complete(self.state['done'])

  def seqs_ladder(self):
    return list(self.suite.SEQS_LADDER)

  def seqs_for(self):
    bad = set(self.state['seqs_disabled'])
    return next((x for x in self.seqs_ladder() if x not in bad), None)

  # ------------------------------------------------------------------------------------------------------- capacity
  def board(self):
    if time.time() - self.board_cache[0] > 100:
      self.board_cache = (time.time(), self.fresh_board())
    return self.board_cache[1]

  def fresh_board(self):
    with urllib.request.urlopen(BOARD, timeout=25) as r:
      return json.load(r)['resources']

  def wants_capacity(self):
    live = self.live()
    if (self.state['blocker'] or self.state['final'] or self.state.get('claim_pending') or self.lifecycle != 'ACTIVE'
        or len(self.placements()) >= self.max_slices):
      return False
    if self.complete():
      return not live and not self.ledger   # one slice for the final step (a shared-ledger suite finalizes on the controller)
    pending = self.pending()
    if not live:
      return bool(pending)
    return len(pending) >= 2 * len(self.layout['groups'])   # enough queued work to keep another slice busy

  def capacity(self):
    """At most one claim per tick. Discovery and SSH probes run outside the controller-wide claims lock; inside it, right
    before the claim, the shared text ceiling (from Jobman's open claims), the text-first rule for a visual suite, and the
    candidate's claim, board ownership and central reservation are checked again."""
    wants = self.wants_capacity() and not self.text_ceiling_reached()   # a text suite at the shared ceiling is not waiting
    self.publish_intent(wants)
    if not wants:
      return
    if self.priority != 'text' and self.yield_to_text():
      return
    for rid, ident, node_id in self.candidates():
      try:
        with claims_lock(self.intents):
          if self.text_ceiling_reached() or (self.priority != 'text' and self.yield_to_text()):
            return
          why = self.recheck(rid, ident)
          if why:
            self.verdicts[rid] = why
            continue
          if self.priority != 'text' and self.yield_to_text():
            return
          got = self.claim(rid, ident, node_id)
          self.publish_intent(self.wants_capacity() and not self.text_ceiling_reached())
      except TimeoutError as e:
        self.verdicts['*'] = str(e)
        return
      if got != 'refused':
        return

  def publish_intent(self, waiting):
    write_intent(self.suite.NAME, self.priority, waiting, self.intents, held=len(self.placements()), experiment=self.experiment,
                 claim_pending=bool(self.state.get('claim_pending')), site=self.site['name'], name=self.intent_name)

  def text_waiting(self):
    """Text suites waiting for a slice on this supervisor's site (priority is per site)."""
    return text_suites_waiting(self.intent_name, self.intents, site=self.site['name'])

  def yield_to_text(self):
    ahead = self.text_waiting()
    if ahead:
      self.verdicts['*'] = f'yielding to text suites waiting for a slice: {ahead}'
    return bool(ahead)

  def text_ceiling_reached(self):
    if self.priority != 'text':
      return False
    held = text_slices_held(self.suite.NAME, self.priority, self.experiment, self.intents, site=self.site)
    held = max(held, len(self.placements()) + text_slices_held(self.suite.NAME, self.priority, self.experiment, self.intents,
                                                                open_rows=lambda e: [], site=self.site))
    if held >= self.max_text_slices:
      self.verdicts['*'] = f'text suites hold {held} of {self.max_text_slices} slices'
      return True
    return False

  def candidates(self):
    """Slots that pass every check now, with idle chips by SSH probe: [(resource_id, identity, node_id)], at most one. On a
    site that leaves free slots to external drivers (leave_free_for), one is returned only when the probe found one more
    such slot than there are drivers waiting (external_waiting); the others stay free for them."""
    claims = {r['resource_id']: r['experiment_id'] for r in jobman('active_claims')}
    central = jobman('central_reservations')   # TPU names the central recovery controller is staging for an experiment
    held = {p['resource_id'] for p in self.placements()}
    now = time.time()
    self.state['slot_wait'] = {k: v for k, v in self.state['slot_wait'].items() if v > now}
    board = self.board()
    rows = [r for r in self.eligible(board) if r['resource_id'] not in held]
    if not rows:
      return []
    idents = jobman('identities', resource_ids=[r['resource_id'] for r in rows])
    rc, nodes = gcloud_json(['list'], self.site['zone'])
    if rc:
      self.state['list_error'] = dict(at=now, error=str(nodes)[-300:])
      return []
    nodes = {n['name'].split('/')[-1]: n for n in nodes}
    waiting = external_waiting(self.site)
    found = []   # (row, candidate) of every idle slot probed so far
    self.spare, self.pick_theirs = [], True
    for r in rows:
      rid = r['resource_id']
      ident = idents.get(rid) or {}
      if rid in claims:
        self.verdicts[rid] = f'claimed by {claims[rid]}'
      elif rid in self.state['slot_wait']:
        self.verdicts[rid] = 'waiting after a failed or lost placement'
      elif central.get(ident.get('tpu_name')) not in (None, self.experiment):
        self.verdicts[rid] = f'central reservation for {central.get(ident.get("tpu_name"))}'
      elif not node_ok(nodes.get(ident.get('tpu_name') or ''), ident, self.site):
        self.verdicts[rid] = f'no READY healthy {self.site["accelerator"]} in {self.site["zone"]} for its Jobman identity'
      else:
        idle = self.probe_idle(dict(tpu_name=ident['tpu_name'], zone=ident['zone'], site=self.site['name']))
        if idle != 'IDLE':
          self.verdicts[rid] = f'chips not idle ({idle})'
          continue
        found.append((r, (rid, ident, str(nodes[ident['tpu_name']]['id']))))
        pick = self.leave_free_pick(found, waiting)
        if pick:
          return [pick]
    if found:
      self.verdicts['*'] = (f'leaving {sum(driver_free(r) for r, _ in found)} free {self.site["accelerator"]} that waiting external '
                            f'eval drivers can claim to {len(waiting)} of them: {[Path(w).name for w in waiting]}')
    return []

  def leave_free_pick(self, found, waiting):
    """The idle slot to claim among `found`, or None. A slot the waiting drivers cannot claim (not driver_free) costs them
    nothing and is taken first; one they can claim only while as many of theirs as there are drivers waiting stay free.
    self.spare keeps the free slots left to them and self.pick_theirs whether the pick is one of theirs, both checked
    again right before the claim (recheck)."""
    theirs = [c for r, c in found if driver_free(r)]
    other = [c for r, c in found if not driver_free(r)]
    if other:
      pick, self.pick_theirs = other[0], False
    elif len(theirs) > len(waiting):
      pick, self.pick_theirs = theirs[-1], True
    else:
      return None
    self.spare = [c for c in theirs if c is not pick]   # (resource id, identity, node id) of each
    return pick

  def eligible(self, board):
    """eligible_rows for this site, narrowed to the user-named resources when --resources is given."""
    rows = eligible_rows(board, self.experiment, self.stale_owners(board), self.site)
    return [r for r in rows if self.resources is None or r['resource_id'] in self.resources]

  def probe_idle(self, p):
    """'IDLE' only when every host of the slice answers IDLE; else the first other answer, with its host."""
    def one(h):
      try:
        return last_line(host_ssh(p, IDLE_PROBE, timeout=120, worker=h))
      except Exception as e:  # pylint: disable=broad-except
        return f'probe failed: {str(e)[-120:]}'
    answers = per_host(p, one)
    bad = [(h, a) for h, a in enumerate(answers) if a != 'IDLE']
    return 'IDLE' if not bad else f'host {bad[0][0]}: {bad[0][1]}'

  def stale_owners(self, board):
    owners = [o for o in board_owners(board) if o != self.experiment]
    if not owners:
      return set()
    life = jobman('lifecycles', experiments=owners)
    return {o for o in owners if life.get(o) in ('COMPLETED', 'ABANDONED', 'PAUSED')}

  def recheck(self, rid, ident):
    """Inside the claims lock, just before the claim: fresh claims, central reservations and board row; on a site that
    leaves free slots to external drivers, the drivers waiting now against the free slots left to them (self.spare)."""
    claims = {r['resource_id'] for r in jobman('active_claims')}
    if rid in claims:
      return 'claimed meanwhile'
    owner = jobman('central_reservations').get(ident['tpu_name'])
    if owner not in (None, self.experiment):
      return f'central reservation for {owner} (made meanwhile)'
    board = self.fresh_board()
    if rid not in {r['resource_id'] for r in self.eligible(board)}:
      return 'board ownership changed meanwhile'
    if self.site.get('leave_free_for'):   # from the fresh board: whether the pick and each spare are slots the drivers can claim
      rows = {r['resource_id']: r for r in board}
      waiting = external_waiting(self.site) if driver_free(rows[rid]) else []
      if waiting:
        spare = [c for c in getattr(self, 'spare', []) if c[0] not in claims and c[0] in rows and driver_free(rows[c[0]])]
        if len(spare) >= len(waiting):   # each spare still the READY, healthy VM that was probed idle (not replaced since)
          rc, nodes = gcloud_json(['list'], self.site['zone'])
          now = {n['name'].split('/')[-1]: n for n in nodes} if rc == 0 else {}
          spare = [c for c in spare if node_ok(now.get(c[1]['tpu_name']), c[1], self.site) and str(now[c[1]['tpu_name']].get('id')) == c[2]]
        if len(spare) < len(waiting):
          return f'{len(waiting)} external eval driver(s) waiting, {len(spare)} free slot(s) left to them: leaving this one'
    return None

  def recover_pending_claim(self):
    """A claim call whose answer was never saved (crash, timeout): once its jobman child can no longer commit (dead, checked
    by pid and command line), find the claim in Jobman by its unique shard and release it (nothing was staged on it; Jobman
    closes it on a second ABSENT observation 30 s or more after the first, and at least 10 min after the claim). Claims stay
    blocked until then."""
    cp = self.state.get('claim_pending')
    if not cp or cp['session'] in self.state['placements']:
      if cp:
        self.state['claim_pending'] = None
      return
    if cp.get('child_pid') and pid_runs(cp['child_pid'], str(E4B_JOBMAN_OPS.name)):
      self.state['claim_pending_error'] = f'claim call (pid {cp["child_pid"]}) still running'
      return
    try:
      rows = jobman_find(cp.get('experiment') or self.experiment, cp['shard'])
      open_rows = [row for row in rows if row['state'] not in CLOSED_STATES]
      for row in open_rows:
        r = jobman('observe', token=row['claim_token'], state='ABSENT',
                   detail=dict(phase='RELEASED', reason='claim answer lost before it was saved; nothing was started', shard=cp['shard']))
        if r.get('state') in CLOSED_STATES:
          log(f'released the unsaved claim {cp["shard"]} on {row["resource_id"]}')
          open_rows.remove(row)
    except Exception as e:  # pylint: disable=broad-except
      self.state['claim_pending_error'] = f'{type(e).__name__}: {str(e)[-300:]}'
      self.save()
      return
    if open_rows:
      self.state['claim_pending_error'] = f'releasing {cp["shard"]}: Jobman closes it after a second observation'
      self.save()
      return
    self.state['claim_pending'] = None
    self.state.pop('claim_pending_error', None)
    self.save()
    self.publish_intent(False)

  def claim(self, rid, ident, node_id):
    """Called inside the claims lock. The pending claim is saved in this run's state and announced in the shared intent
    (other text suites count it against the ceiling) before Jobman is called, so a crash at any point leaves a record."""
    session = uuid.uuid4().hex[:12]
    shard = f'{self.suite.NAME}-{session}'
    self.state['claim_pending'] = dict(session=session, shard=shard, resource_id=rid, experiment=self.experiment, at=time.time())
    self.save()
    self.publish_intent(False)

    def started(pid):
      self.state['claim_pending']['child_pid'] = pid
      self.save()
    try:
      c = jobman_claim(started, experiment=self.experiment, shard=shard, resource_id=rid, tpu_name=ident['tpu_name'], pool_experiments=[])
    except Exception as e:  # pylint: disable=broad-except
      if any(k in str(e) for k in REFUSALS):
        self.state['claim_pending'] = None
        self.state['slot_wait'][rid] = time.time() + SLOT_WAIT_LOST   # the next tick tries another slot first
        self.verdicts[rid] = f'claim refused: {str(e)[-200:]}'
        self.save()
        return 'refused'
      # the claim may exist: recover_pending_claim finds it by shard and releases it before any new claim
      self.state['claim_pending'].update(error=f'{type(e).__name__} {str(e)[-300:]}')
      self.save()
      log(f'claim outcome unknown (shard {shard} on {rid}): {str(e)[-300:]}; recovering it through Jobman before any new claim')
      return 'unknown'
    groups = {str(g): dict(g=g, chips=chips, host=host, slot=slot, phase='WAITING', jobs={}, next_seq=0, started_at=None, restarts=0)
              for g, (chips, host, slot) in enumerate(layout_groups(self.layout))}
    p = dict(session=session, shard=shard, resource_id=rid, tpu_name=ident['tpu_name'], zone=ident['zone'], node_id=node_id,
             site=self.site['name'], accelerator=self.site['accelerator'], hosts=self.site['hosts'],
             layout=dict(self.layout), claim=c, claimed_at=time.time(), phase='STAGING',
             run=f'{self.suite.HOST_BASE}/run/{self.suite.NAME}/{session}', group_failures=0, progress_at=None, groups=groups)
    self.state['placements'][session] = p
    self.state['claim_pending'] = None
    self.state['node_failures'].setdefault(node_id, dict(count=0, history=[], tpu_name=ident['tpu_name']))
    self.save()
    self.publish_intent(False)
    self.verdicts[rid] = 'CLAIMED'
    log(f'claimed {ident["tpu_name"]} ({rid}, node {node_id}): session {session} run {c["run_id"][:12]}')
    self.observe(p, 'RUNNING', phase='STAGING')
    return 'claimed'

  def observe(self, p, state_name, **detail):
    d = dict(detail, session=p['session'], suite=self.suite.NAME, manifest_sha256=self.suite.MANIFEST_SHA, tpu=p['tpu_name'],
             node_id=p['node_id'], status=str(self.run_dir / 'supervisor-status.json'))
    return jobman('observe', token=p['claim']['claim_token'], state=state_name, detail=d)

  # ------------------------------------------------------------------------------------------------- placement steps
  def stage(self, p):
    """Idle check, code bundle and host setup unit on every host of the slice."""
    idle = self.probe_idle(p)
    if idle != 'IDLE':
      raise RuntimeError(f'chips busy on a claimed slice (another process uses it): {idle}')
    b, base = self.bundle, self.suite.HOST_BASE
    src = f'{base}/src/{self.suite.NAME}-{b["key"]}'
    cmd = (f'set -e; if test -f {src}/.staged; then cat >/dev/null; echo STAGED; exit 0; fi; mkdir -p {base}/src; '
           f'd=$(mktemp -d {base}/src/.stage-XXXXXX); cat > $d/b.tar; '
           f'test "$(sha256sum $d/b.tar | cut -c1-64)" = {b["sha256"]}; mkdir $d/x; tar -xf $d/b.tar -C $d/x; touch $d/x/.staged; '
           f'rm -rf {src}; mv $d/x {src}; rm -rf $d; echo STAGED')

    def stage_host(h):
      try:   # a bundle already on the host is not sent again; a probe that fails or times out just sends it (never fatal)
        have = last_line(host_ssh(p, f'test -f {src}/.staged && echo STAGED || echo MISSING', timeout=120, check=False, worker=h)) == 'STAGED'
      except Exception:  # pylint: disable=broad-except
        have = False
      return last_line(host_ssh(p, cmd, timeout=600, stdin=b'' if have else b['tar'], worker=h))
    answers = per_host(p, stage_host)
    bad = [(h, a) for h, a in enumerate(answers) if a != 'STAGED']
    if bad:
      raise RuntimeError(f'staging on host {bad[0][0]} answered {bad[0][1][:200]!r}')
    spec = self.suite.setup_spec()
    unit = self.setup_unit_name()
    log_path = f'{base}/runtime/setup-{spec["key"]}.log'
    # saved before the unit can exist; every name ever used on this placement is kept for the stop list
    p.update(src=src, setup_unit=unit, setup_log=log_path, setup_ready=spec['ready'],
             setup_units=sorted(set(p.get('setup_units') or []) | {unit}))
    self.save()
    start = (f'mkdir -p {base}/runtime; test -f {spec["ready"]} && echo READY && exit 0; '
             f'systemctl is-active --quiet {unit} && echo RUNNING && exit 0; '
             + systemd_run(unit, ['bash', f'{src}/{spec["script"]}'], dict(SRC=src, HOST_BASE=base, RUNTIME_KEY=spec['key'],
                                                                          HOME=f'/home/{TPU_USER}'), log_path, src))
    per_host(p, lambda h: host_ssh(p, start, timeout=180, worker=h))
    p.update(setup_started=time.time(), phase='SETUP')
    self.save()

  def setup_unit_name(self):
    return f'g426be-{self.suite.NAME}-setup-{self.suite.setup_spec()["key"][:8]}'

  def setup_status(self, p):
    """READY when every host's setup is ready; STOPPED (with the host) when one stopped; '' when a host does not answer;
    else RUNNING with the slowest host's phase."""
    probe = (f'if test -f {p["setup_ready"]}; then echo READY; elif systemctl is-active --quiet {p["setup_unit"]}; then '
             f'echo "RUNNING $(grep -o "SETUP_PHASE=[a-z_]*" {p["setup_log"]} | tail -1)"; else '
             f'echo "STOPPED $(grep -E "SETUP_FAILED|Error|error" {p["setup_log"]} | tail -2 | tr "\\n" " " | cut -c1-400)"; fi')

    def one(h):
      try:
        return last_line(host_ssh(p, probe, timeout=120, check=False, worker=h))
      except Exception:  # pylint: disable=broad-except  (no answer: the caller's deadlines still apply)
        return ''
    answers = per_host(p, one)
    stopped = [(h, a) for h, a in enumerate(answers) if a.startswith('STOPPED')]
    if stopped:
      return f'STOPPED host {stopped[0][0]}: {stopped[0][1][8:]}' if len(answers) > 1 else stopped[0][1]
    if any(not a for a in answers):
      return ''
    if all(a.startswith('READY') for a in answers):
      return 'READY'
    running = [(h, a) for h, a in enumerate(answers) if not a.startswith('READY')]
    return running[0][1] + (f' (host {running[0][0]})' if len(answers) > 1 else '')

  def unit_name(self, p, g):
    return f'g426be-{self.suite.NAME}-{p["session"]}-g{g}'

  def start_group(self, p, g):
    grp = p['groups'][str(g)]
    seqs = self.seqs_for()
    if seqs is None:
      raise RuntimeError('every max_num_seqs of the ladder ran out of memory')
    # a shared-ledger suite gives every worker start its own root (inbox, outbox, logs): a job file whose enqueue was
    # delayed past a restart lands in the old inbox, which no later worker reads, so a released job cannot run twice
    n = int(grp.get('starts', 0))
    root = f'{p["run"]}/g{g}' + (f'/w{n:03d}' if self.ledger else '')
    unit = self.unit_name(p, g)
    w = self.suite.worker_spec()
    host = self.group_host(p, g)
    task = dict(root=root, src=p['src'], session=p['session'], group=g, host=host, kind_module=w['kind_module'],
                kind_config=self.suite.group_config(self.placement_view(p), g, seqs))
    # eval.log is tracked.py's own file (opened as the TPU user); the unit's stdout/stderr go to unit.log. systemd opens an
    # append: target as root, so a shared file would be created root-owned and tracked.py could not open it (seen 12-07).
    # An eval.log left root-owned by that earlier layout is handed back to the TPU user.
    prep = (f'sudo -n systemctl stop {unit} 2>/dev/null; mkdir -p {root}/jobs {root}/out; rm -f {root}/jobs/STOP {root}/jobs/*.json; '
            f'if test -e {root}/eval.log && ! test -O {root}/eval.log; then '
            f'sudo -n chown "$(id -u):$(id -g)" {root}/eval.log || {{ echo "eval.log ownership repair refused"; exit 3; }}; fi; '
            f'mkdir -p /dev/shm/torch_tpu_cache/default; ' + CLEAR_LIBTPU_LOCK + '; '
            f'echo "LOGOFF=$(stat -c %s {root}/eval.log 2>/dev/null || echo 0)"; '
            f'cat > {root}/.task.json && mv {root}/.task.json {root}/task.json; ')
    cmd = [w['python'], f'{p["src"]}/launcher/host/tracked.py', '--log', f'{root}/eval.log', '--status', f'{root}/tracked-status.json',
           '--progress', f'{root}/progress.json', '--run-id', p['claim']['run_id'], '--experiment', self.experiment, '--worker', str(g),
           '--', w['python'], '-u', f'{p["src"]}/launcher/host/worker.py']
    env = dict(HOME=f'/home/{TPU_USER}', PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1', EVAL_TASK=f'{root}/task.json',
               **chip_env(grp['chips'], grp.get('slot', g), site_of(p)))
    grp.update(root=root, unit=unit, host=host, starts=n + 1)   # saved before the unit can exist
    self.save()
    r = host_ssh(p, prep + systemd_run(unit, cmd, env, f'{root}/unit.log', root), timeout=180, stdin=json.dumps(task), worker=host)
    if last_line(r) != unit:
      raise RuntimeError(f'worker start on host {host} answered {last_line(r)[:200]!r}')
    off = next((x[7:] for x in (r.stdout or '').splitlines() if x.startswith('LOGOFF=')), '0')
    grp.update(phase='STARTING', started_at=time.time(), jobs={}, beat_at=time.time(), max_num_seqs=seqs, productive=False,
               failure=None, root=root, unit=unit, log_offset=int(off) if off.isdigit() else 0, engine_seen=False)
    # the unit name is this group's: systemd-run starts it only once the earlier worker under that name is gone
    self.release_held(p, group=g, why=f'group {g} started again under its unit name, so its earlier worker is gone')
    log(f'{p["session"]} group {g} (host {host}, chips {grp["chips"]}): worker started (tp {p["layout"]["tp"]}, max_num_seqs {seqs})')

  def group_host(self, p, g):
    """The TPU worker a chip group runs on (0 for placements made before hosts were recorded)."""
    return int(p['groups'][str(g)].get('host', 0))

  def placement_view(self, p):
    """What a suite's group_config sees: the placement with `site` as the site dict and each group's host."""
    return dict(p, site=dict(site_of(p)), groups={k: dict(v, host=v.get('host', 0)) for k, v in p['groups'].items()})

  def poll(self, p, groups):
    """One SSH per host that runs any of `groups`: ({group: answer} of the hosts that answered, [silent hosts])."""
    by_host = {}
    for g in groups:
      by_host.setdefault(self.group_host(p, g), []).append(g)

    def one(h):
      arg = json.dumps([dict(g=g, root=p['groups'][str(g)]['root'], unit=p['groups'][str(g)]['unit'],
                             seqs=sorted(p['groups'][str(g)]['jobs'])) for g in by_host[h]])
      try:
        r = host_ssh(p, f'python3 -c {shlex.quote(POLL)} {shlex.quote(arg)}', timeout=120, check=False, worker=h)
        return json.loads(last_line(r))
      except (subprocess.TimeoutExpired, ValueError):
        return None
    hosts = sorted(by_host)
    answers = per_host(p, one, hosts)
    out, silent = {}, []
    for h, a in zip(hosts, answers):
      if a is None:
        silent.append(h)
      else:
        out.update(a)
    return out, silent

  def dispatch(self, p, g):
    """The job (sequence number and lease) is saved before it is sent, and an unacknowledged job is sent again with the
    same sequence and lease (rewriting the same job file is harmless), so a lost acknowledgement never forks a lease."""
    grp = p['groups'][str(g)]
    if grp['phase'] not in ('STARTING', 'RUNNING'):
      return
    if not grp['jobs']:
      if self.state['blocker']:
        return
      if self.priority != 'text' and self.text_waiting():
        return   # a text suite waits for a slice: start no new job here; trim() gives the slice back once it is idle
      # a shared-ledger suite picks and saves the job under its ledger lock: another site's supervisor reads this state
      # (and saves its own pick) only under the same lock, so no job is taken twice. TimeoutError -> dispatch_error, next tick.
      with (claims_lock(path=ledger_lock_path(self.suite), timeout=LEDGER_LOCK_TIMEOUT) if self.ledger else contextlib.nullcontext()):
        todo = self.pending()
        if not todo:
          return
        seq = f'{grp["next_seq"]:04d}'
        grp['jobs'][seq] = dict(todo[0], lease=uuid.uuid4().hex[:12], dispatched_at=time.time(), acked=False)
        grp['next_seq'] += 1
        self.save()
    for seq, rec in sorted(grp['jobs'].items()):
      if rec.get('acked', True):
        continue
      job = {k: v for k, v in rec.items() if k not in ('dispatched_at', 'acked')}
      path = f'{grp["root"]}/jobs/{seq}.json'
      r = host_ssh(p, f'cat > {grp["root"]}/jobs/.{seq}.tmp && mv {grp["root"]}/jobs/.{seq}.tmp {path} && echo QUEUED', timeout=120,
              stdin=json.dumps(job), worker=self.group_host(p, g))
      if last_line(r) != 'QUEUED':
        raise RuntimeError(f'queueing {job["job_id"]} answered {last_line(r)[:200]!r}')
      rec['acked'] = True
      self.save()

  def collect(self, p, g, seq, summary):
    grp = p['groups'][str(g)]
    job = grp['jobs'][seq]
    if summary.get('lease') != job['lease'] or summary.get('job_id') != job['job_id']:
      raise RuntimeError(f'result {seq} is not lease {job["lease"]} of {job["job_id"]}')
    del grp['jobs'][seq]
    jid = job['job_id']
    if summary.get('error'):
      self.job_failed(jid, f'{p["session"]} g{g}: {summary["error"]}')
      self.save()
      return
    if jid in self.state['done']:
      log(f'{jid}: a second result ({p["session"]} g{g}) ignored; the first is kept')
      self.save()
      return
    try:
      rec = self.suite.check(job, summary)
    except ValueError as e:
      self.job_failed(jid, f'result check: {e}')
      self.save()
      return
    self.state['done'][jid] = dict(rec, session=p['session'], group=g, at=time.time(), seconds=summary.get('seconds'), lease=job['lease'])
    if summary.get('inspect'):
      atomic(self.run_dir / 'results' / f'inspect-{jid}.json', summary['inspect'])
    self.state['infra_streak'] = 0
    p['group_failures'] = 0
    p['progress_at'] = time.time()
    grp.update(productive=True, restarts=0)
    self.state['node_failures'][p['node_id']]['count'] = 0
    self.save()
    total = len(self.suite.all_job_ids())
    log(f'{p["session"]} g{g}: collected {jid} in {summary.get("seconds", 0):.0f}s; {len(self.state["done"])}/{total} jobs')

  def job_failed(self, jid, why):
    n = self.state['job_errors'][jid] = self.state['job_errors'].get(jid, 0) + 1
    log(f'{jid} failed ({n}/{JOB_ERROR_LIMIT}): {why[-600:]}')
    if n >= JOB_ERROR_LIMIT:
      self.state['blocker'] = f'{jid} failed {n} times; last: {why[-400:]}'

  def fail_group(self, p, g, reason):
    grp = p['groups'][str(g)]
    root = grp['root']
    tail, oom, stopped = '', False, False
    off = int(grp.get('log_offset') or 0)
    try:
      # out-of-memory markers counted only in what this worker start wrote (the log is append-only across restarts)
      r = host_ssh(p, f'sudo -n systemctl stop {grp["unit"]} 2>/dev/null; rm -f {root}/jobs/*.json; '
                 f'echo "UNIT_STATE=$(systemctl show -p ActiveState --value {grp["unit"]} 2>/dev/null || echo unknown)"; '
                 f'echo "OOM=$(tail -c +{off + 1} {root}/eval.log 2>/dev/null | grep -c -E "RESOURCE_EXHAUSTED|[Oo]ut of memory")"; '
                 f'tail -c 1200 {root}/eval.log 2>/dev/null | tr -cd "[:print:]\\n" | tail -n 12; '
                 f'echo "--- unit.log (tracked.py itself)"; tail -c 600 {root}/unit.log 2>/dev/null | tr -cd "[:print:]\\n" | tail -n 6',
              timeout=120, check=False, worker=self.group_host(p, g))
      out = r.stdout if isinstance(r.stdout, str) else ''
      oom = any(x.startswith('OOM=') and x[4:].strip() not in ('', '0') for x in out.splitlines())
      stopped = any(x.strip() in ('UNIT_STATE=inactive', 'UNIT_STATE=failed') for x in out.splitlines())
      tail = out[-1800:]
    except Exception as e:  # pylint: disable=broad-except
      tail = f'log tail unavailable: {e}'
    if self.ledger and not stopped and grp['jobs']:
      # another site could take these jobs while this worker may still run them: they stay outstanding (held) until the
      # worker is known stopped (a later start of this group, a verified stop of the slice, or the VM gone)
      self.hold(p, g, grp['jobs'])
    dest = self.run_dir / 'failures' / f'{p["session"]}-g{g}-{int(time.time())}.txt'
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(f'{reason}\n\n{tail}')
    returned = sorted(j['job_id'] for j in grp['jobs'].values())
    # an engine-start OOM: this worker never reported its engine built (progress engine_load_seconds, set by the kind module)
    engine_start = not grp.get('engine_seen')
    if oom and engine_start and grp.get('max_num_seqs') != self.seqs_ladder()[-1] and grp['max_num_seqs'] not in self.state['seqs_disabled']:
      self.state['seqs_disabled'].append(grp['max_num_seqs'])
      log(f'max_num_seqs {grp["max_num_seqs"]} ran out of memory; next start uses {self.seqs_for()}')
    grp.update(jobs={}, phase='FAILED', failed_at=time.time(), failure=reason[:400], restarts=grp['restarts'] + 1)
    f = self.state['node_failures'][p['node_id']]
    f['count'] += 1
    f['history'] = (f['history'] + [dict(at=time.time(), session=p['session'], group=g, reason=reason[:300], log=str(dest))])[-20:]
    self.save()
    # a chip group is disabled after GROUP_FAILURES failures of its own without a collected job (run_groups); the slice is
    # given up only when every group is disabled, so one broken group never stops its healthy peer
    log(f'{p["session"]} group {g} failed ({grp["restarts"]} in a row on this group): {reason[:300]}; jobs back: {returned}')

  def lost_now(self, p):
    """A fresh describe: why the slice is no longer this READY instance, or None (also when describe fails)."""
    try:
      d = describe(p['tpu_name'], p['zone'], site_of(p))
    except Exception:  # pylint: disable=broad-except
      return None
    if d is None:
      return 'NOT_FOUND'
    if str(d.get('id')) != p['node_id'] or d.get('state') != 'READY':
      return f'{d.get("state")}, id {d.get("id")}'
    return None

  def fail_placement(self, p, reason, lost):
    if not lost:   # a failure caused by a preemption that the periodic check has not seen yet is a loss, not an infra failure
      why = self.lost_now(p)
      if why:
        lost, reason = True, f'{reason} (slice lost: {why})'
    now = time.time()
    self.state['slot_wait'][p['resource_id']] = now + (SLOT_WAIT_LOST if lost else SLOT_WAIT_INFRA)
    if not lost:
      self.state['infra_streak'] += 1
      if self.state['infra_streak'] >= INFRA_LIMIT:
        self.state['blocker'] = f'{self.state["infra_streak"]} placements failed in a row without a collected job; last: {reason[:300]}'
    log(f'placement {p["session"]} on {p["tpu_name"]} {"lost" if lost else "failed"}: {reason[:400]}')
    # a slice that is lost for our work (e.g. REPAIRING) but not provably gone still gets a verified stop before release
    self.close(p, ('LOST: ' if lost else 'FAILED: ') + reason[:300], gone=lost and self.vm_gone(p))

  def hold(self, p, g, jobs):
    """A shared-ledger suite's jobs whose worker is not known stopped: still outstanding (outstanding(), and the other sites
    read p['held'] from this state) though no longer this group's; released by release_held."""
    held = p.setdefault('held', {})
    for j in jobs.values():
      held[j['job_id']] = dict(group=int(g), lease=j.get('lease'), at=time.time())
    log(f'{p["session"]} group {g}: worker not known stopped; holding {sorted(j["job_id"] for j in jobs.values())} until it is')

  def release_held(self, p, group=None, why=''):
    """Held jobs of this placement (of one group, or all) go back to the ledger: their worker is known stopped."""
    held = p.get('held') or {}
    back = sorted(k for k, v in held.items() if group is None or v.get('group') == group)
    for k in back:
      del held[k]
    if back:
      self.save()   # the other sites read the ledger from the saved state
      log(f'{p["session"]}: released held {back} ({why})')

  def close(self, p, reason, gone=False):
    """Stop everything this placement started, then release the claim. `gone`: the slice is confirmed lost or replaced, so
    nothing of ours can still run on it. A shared-ledger suite holds the jobs of a slice not known gone until its stop is
    verified (close_step)."""
    for k, g in p['groups'].items():
      if self.ledger and not gone and g['jobs']:
        self.hold(p, k, g['jobs'])
      g['jobs'] = {}
    p.update(phase='CLOSING', close_reason=reason, closing_since=time.time(), stopped=bool(gone))
    self.save()
    self.close_step(p)

  def stop_units(self, p):
    """True once every unit of this placement is verified inactive on the VM, or the VM is confirmed gone or replaced."""
    # every unit this placement can have started: by deterministic name (recorded or not), plus the setup unit name saved at
    # staging (it differs from the current one after a setup script change)
    units = [self.unit_name(p, int(k)) for k in p['groups']] + sorted(
        {self.setup_unit_name()} | set(p.get('setup_units') or []) | ({p['setup_unit']} if p.get('setup_unit') else set()))
    stops = ' '.join(f'{g.get("root") or p["run"] + "/g" + k}/jobs/STOP' for k, g in p['groups'].items())
    cmd = (f'touch {stops} 2>/dev/null; ' + ''.join(f'sudo -n systemctl stop {u} 2>/dev/null; ' for u in units) + 'n=0; '
           + ''.join(f's=$(systemctl show -p ActiveState --value {u} 2>/dev/null) || s=unknown; '
                     f'case "$s" in inactive|failed) ;; *) n=$((n+1));; esac; ' for u in units)
           + 'echo "ACTIVE_UNITS=$n"')

    def one(h):   # the whole list on every host: a unit that never ran on a host reads inactive there
      try:
        return last_line(host_ssh(p, cmd, timeout=180, check=False, worker=h)) == 'ACTIVE_UNITS=0'
      except Exception:  # pylint: disable=broad-except
        return False
    if all(per_host(p, one)):
      return True
    return self.vm_gone(p)

  def vm_gone(self, p):
    """Positive evidence that nothing of ours can run on the slice: NOT_FOUND, another instance, or a stopped state."""
    try:
      d = describe(p['tpu_name'], p['zone'], site_of(p))
    except Exception:  # pylint: disable=broad-except
      return False
    # final states only: a STOPPING or DELETING VM can still run our processes for a while (Codex c20261207-034218); an
    # answer without an instance id proves no replacement
    return (d is None or (d.get('id') is not None and str(d['id']) != p['node_id'])
            or d.get('state') in ('PREEMPTED', 'TERMINATED', 'STOPPED'))

  def close_step(self, p):
    if not p.get('stopped'):
      if not self.stop_units(p):
        p['close_error'] = 'units not verified stopped and the slice is not gone; the claim is kept and the stop retried'
        self.save()
        return
      p['stopped'] = True
      self.save()
    if p.get('held'):
      self.release_held(p, why='every unit of the slice verified stopped, or the slice gone')
      self.save()
    try:
      r = self.observe(p, 'ABSENT', phase='RELEASED', reason=p.get('close_reason'))
    except Exception as e:  # pylint: disable=broad-except
      p['close_error'] = str(e)[-300:]
      self.save()
      return
    if r.get('state') in CLOSED_STATES:
      p.update(phase='CLOSED', closed_at=time.time())
      log(f'placement {p["session"]} released ({r.get("state")}): {p.get("close_reason")}')
    else:
      p['close_error'] = f'Jobman answered {r}'
    self.save()

  def slice_gone(self, p):
    """The reason the slice went away, or None. A describe error never proves absence."""
    if time.time() - p.get('described_at', 0) < DESCRIBE_EVERY:
      return None
    try:
      d = describe(p['tpu_name'], p['zone'], site_of(p))
    except Exception:  # pylint: disable=broad-except
      return None
    p['described_at'] = time.time()
    if d is None:
      return 'slice gone (NOT_FOUND)'
    if str(d.get('id')) != p['node_id'] or d.get('state') != 'READY':
      return f'slice gone or replaced ({d.get("state")}, id {d.get("id")})'
    return None

  def drive(self, p):
    if p['phase'] == 'CLOSING':
      self.close_step(p)
      return
    gone = self.slice_gone(p)
    if gone:
      self.fail_placement(p, gone, lost=True)
      return
    if self.lifecycle not in (None, 'ACTIVE'):
      self.close(p, f'Jobman experiment {self.experiment} is {self.lifecycle}')
      return
    if p['phase'] == 'STAGING':
      try:
        self.stage(p)
      except Exception as e:  # pylint: disable=broad-except
        self.fail_placement(p, f'staging failed: {str(e)[-400:]}', lost=False)
      return
    if p['phase'] == 'SETUP':
      st = self.setup_status(p)
      p['setup'] = st[:200]
      if st:
        p.pop('unreachable_since', None)
      if st.startswith('READY'):
        p['phase'] = 'RUNNING'
        log(f'{p["session"]}: host setup ready ({(time.time() - p["setup_started"]) / 60:.0f} min)')
        self.save()
      elif st.startswith('STOPPED'):
        self.fail_placement(p, f'host setup stopped: {st[:500]}', lost=False)
        return
      elif time.time() - p['setup_started'] > SETUP_DEADLINE:
        self.fail_placement(p, f'host setup over {SETUP_DEADLINE // 3600} h: {st[:200]}', lost=False)
        return
      else:
        if not st:
          self.unreachable(p)
        return
    self.run_groups(p)
    if p['phase'] == 'RUNNING' and time.time() - p.get('observed_at', 0) > OBSERVE_EVERY:
      try:
        self.observe(p, 'RUNNING', phase=p['phase'], groups={k: g['phase'] for k, g in p['groups'].items()}, done=len(self.state['done']))
        p['observed_at'] = time.time()
      except Exception as e:  # pylint: disable=broad-except
        p['observe_error'] = str(e)[-300:]

  def unreachable(self, p):
    p.setdefault('unreachable_since', time.time())
    if time.time() - p['unreachable_since'] > UNREACHABLE:
      self.fail_placement(p, f'no SSH answer for {UNREACHABLE // 60} min while the slice reads READY', lost=False)

  def run_groups(self, p):
    work_left = bool(self.pending()) or bool(self.outstanding())
    for k, grp in p['groups'].items():
      if grp['phase'] == 'FAILED' and grp['restarts'] >= GROUP_FAILURES:
        grp['phase'] = 'DISABLED'   # this chip group failed GROUP_FAILURES times in a row; the slice's other group keeps working
        log(f'{p["session"]} group {k} disabled after {grp["restarts"]} failures without a collected job: {grp.get("failure")}')
      if all(g['phase'] == 'DISABLED' for g in p['groups'].values()):
        self.fail_placement(p, f'every chip group failed {GROUP_FAILURES} times; last: {grp.get("failure")}', lost=False)
        return
      if grp['phase'] in ('WAITING', 'FAILED') and work_left and p['phase'] == 'RUNNING':
        if grp['phase'] == 'FAILED' and time.time() - grp.get('failed_at', 0) < GROUP_BACKOFF:
          continue
        try:
          self.start_group(p, int(k))
        except Exception as e:  # pylint: disable=broad-except
          grp.update(phase='FAILED', failed_at=time.time(), failure=f'start failed: {str(e)[-300:]}', restarts=grp['restarts'] + 1)
      self.save()
    started = [int(k) for k, g in p['groups'].items() if g['phase'] in ('STARTING', 'RUNNING')]
    if not started:
      return
    polls, silent = self.poll(p, started)
    if not polls:   # no host answered (a single-host slice: as before)
      self.unreachable(p)
      return
    p.pop('unreachable_since', None)
    now = time.time()
    # a silent host of a multi-host slice: its groups are left as they are, the others go on; after UNREACHABLE its groups
    # are failed (and so disabled in turn) instead of giving up the whole slice
    since = p.setdefault('host_unreachable_since', {})
    for h in [x for x in list(since) if int(x) not in silent]:
      since.pop(h)
    for h in silent:
      since.setdefault(str(h), now)
    for g in [g for g in started if self.group_host(p, g) in silent]:
      if now - since[str(self.group_host(p, g))] > UNREACHABLE:
        self.fail_group(p, g, f'host {self.group_host(p, g)} gave no SSH answer for {UNREACHABLE // 60} min')
    started = [g for g in started if self.group_host(p, g) not in silent]
    for g in started:
      grp, h = p['groups'][str(g)], polls.get(str(g)) or {}
      tr, pr = h.get('tracked') or {}, h.get('progress') or {}
      grp['beat_at'] = tr.get('heartbeat') or grp.get('beat_at')
      grp['host_phase'] = pr.get('phase') or tr.get('phase')
      grp['host_job'] = pr.get('job')
      failed = False
      for seq, summ in sorted((h.get('summaries') or {}).items()):
        if seq in grp['jobs']:
          try:
            self.collect(p, g, seq, summ)
          except Exception as e:  # pylint: disable=broad-except
            self.fail_group(p, g, f'collection failed: {e}')
            failed = True
            break
      if failed or p['phase'] != 'RUNNING':
        if p['phase'] != 'RUNNING':
          return
        continue
      phase = pr.get('phase')
      if phase in ('READY', 'IDLE', 'RUNNING_JOB', 'LOADING_ENGINE') and grp['phase'] == 'STARTING':
        grp['phase'] = 'RUNNING'
      if pr.get('engine_load_seconds') is not None:
        grp['engine_seen'] = True
      oldest = min((j.get('dispatched_at', now) for j in grp['jobs'].values()), default=now)
      reason = None
      if not h.get('active') and tr.get('phase') != 'EXITED':
        reason = f'worker exited (code {tr.get("exit_code")}, phase {grp["host_phase"]}): {str(pr.get("error"))[-500:]}'
      elif not h.get('active') and grp['jobs']:
        reason = 'worker exited cleanly with an outstanding job'
      elif not h.get('active'):
        grp['phase'] = 'WAITING'   # exited cleanly with nothing outstanding: started again while work remains
        continue
      elif now - oldest > LOAD_DEADLINE + JOB_DEADLINE:
        reason = f'a job outstanding for {(now - oldest) / 3600:.1f} h (controller clock)'
      elif grp.get('beat_at') and now - grp['beat_at'] > STALE_BEAT:
        reason = f'heartbeat stale {(now - grp["beat_at"]) / 60:.0f} min'
      elif phase in (None, 'SETUP') and now - grp['started_at'] > WORKER_SETUP_DEADLINE:
        reason = f'worker not ready after {WORKER_SETUP_DEADLINE // 60} min (phase {phase})'
      elif phase == 'LOADING_ENGINE' and now - pr.get('loading_since', now) > LOAD_DEADLINE:
        reason = f'engine not ready after {LOAD_DEADLINE // 60} min'
      elif phase in ('RUNNING_JOB', 'LOADING_ENGINE') and now - pr.get('job_started', now) > JOB_DEADLINE:
        reason = f'job {pr.get("job")} running over {JOB_DEADLINE // 3600} h'
      if reason:
        self.fail_group(p, g, reason)
        if p['phase'] != 'RUNNING':
          return
        continue
      try:
        self.dispatch(p, g)
      except Exception as e:  # pylint: disable=broad-except
        grp['dispatch_error'] = str(e)[-300:]

  def trim(self):
    """No undispatched work: release slices with nothing outstanding, keeping one while work or the final step remains."""
    live = self.live()
    if self.state['final']:   # also after a restart that came between saving `final` and releasing
      for p in live:
        self.close(p, 'eval complete')
      return
    busy = [p for p in live if any(g['jobs'] for g in p['groups'].values())]
    idle = [p for p in live if p not in busy]
    if self.state['blocker']:   # never hold a slot idle behind a blocker
      for p in idle:
        self.close(p, 'blocker: ' + self.state['blocker'][:200])
      return
    if self.priority != 'text':
      ahead = self.text_waiting()
      now = time.time()
      if not ahead:
        self.text_wait_since = None
      else:   # kept in memory only: a restart starts the grace period again (Codex c20261206-211137)
        if getattr(self, 'text_wait_since', None) is None:
          self.text_wait_since = now
        since = self.text_wait_since
        # a visual suite gives an idle slice back to a waiting text suite (dispatch() lets busy ones drain), but only once
        # the text suite has wanted a slice for YIELD_AFTER without a break, and only slices whose setup is done: a brief
        # or unusable text demand must not make visual drop a slice mid-setup and claim it again (Codex c20261206-210802)
        if now - since >= YIELD_AFTER:
          for p in idle:
            if p['phase'] == 'RUNNING':
              self.close(p, f'yielding the slice to text suites waiting for one since {time.strftime("%H:%MZ", time.gmtime(since))}: {ahead}')
        return
    if self.pending():
      return
    # one idle slice is kept for the final step or returned work; a shared-ledger suite needs none for its final step, and
    # its remaining work is taken by the sites that hold it, so it keeps no idle slice
    keep = 0 if busy or self.ledger else 1
    idle.sort(key=lambda p: (p['phase'] != 'RUNNING', -p['claimed_at']))
    for p in idle[keep:]:
      self.close(p, 'no work left for this slice')

  # ----------------------------------------------------------------------------------------------------------- final
  def placement_text(self):
    """The engine placement(s) that generated the results, e.g. 'tp4x2 (E4B rows: one engine per chip)': from each result's
    recorded engine (tensor_parallel_size; 'unknown' for a reused output whose metadata was lost), else from the layouts of
    the placements that collected them (suites whose results carry no engine)."""
    pls = self.state['placements']
    sites = {pls[d['session']].get('site') or DEFAULT_SITE for d in self.state['done'].values() if d.get('session') in pls}
    if sites - {DEFAULT_SITE}:   # another site: '<site>:<layout>' of the placements that collected results (e.g. use5-v5p16:tp4xhosts)
      used = sorted({f'{pls[d["session"]].get("site") or DEFAULT_SITE}:{pls[d["session"]]["layout"]["name"]}'
                     for d in self.state['done'].values() if d.get('session') in pls})
      return f'{"+".join(used)} ({getattr(self.suite, "PLACEMENT_NOTE", PLACEMENT_NOTE)})'
    per = {}
    for d in self.state['done'].values():
      if isinstance(d.get('layout'), dict) and 'chip_group' in d['layout']:
        per.setdefault(d.get('session'), set()).add(d['layout']['chip_group'])
    engines = [d['engine'] for d in self.state['done'].values() if 'engine' in d]
    if per:   # e.g. visual: tp4x2 where both chip groups of a slice collected results, tp4x1 where one did
      used = sorted({'tp4x2' if len(g) > 1 else 'tp4x1' for g in per.values()})
    elif engines:
      used = sorted({f'tp{e["tensor_parallel_size"]}x{8 // e["tensor_parallel_size"]}' if e else 'unknown' for e in engines})
    else:
      used = sorted({self.state['placements'][d['session']]['layout']['name'] for d in self.state['done'].values()
                     if d.get('session') in self.state['placements']})
    return f'{"+".join(used) or self.layout["name"]} ({getattr(self.suite, "PLACEMENT_NOTE", PLACEMENT_NOTE)})'

  def finalize_step(self):
    if self.state['final'] or not self.complete():
      return
    if self.ledger:   # on the controller: the suite merges every site's collected summaries (no slice, no SSH)
      try:
        result = self.suite.finalize_local(self.state['done'], self.outstanding())
      except Exception as e:  # pylint: disable=broad-except
        self.state['finalize_attempts'] += 1
        self.state['finalize_error'] = str(e)[-600:]
        log(f'finalize failed ({self.state["finalize_attempts"]}/{FINALIZE_LIMIT}): {str(e)[-600:]}')
        if self.state['finalize_attempts'] >= FINALIZE_LIMIT:
          self.state['blocker'] = f'finalize failed {FINALIZE_LIMIT} times: {str(e)[-300:]}'
        self.save()
        return
      self.record_final(result)
      return
    cands = sorted([p for p in self.live() if p.get('src') and p['phase'] in ('SETUP', 'RUNNING')], key=lambda p: p['phase'] != 'RUNNING')
    if not cands:
      return
    p = cands[0]
    finput = getattr(self.suite, 'finalize_input', None)
    try:
      # any host of the slice can run it (the bundle is staged on every host): answering hosts first
      silent = {int(h) for h in (p.get('host_unreachable_since') or {})}
      hosts = sorted(range(site_of(p)['hosts']), key=lambda h: (h in silent, h))
      for h in hosts:
        r = host_ssh(p, self.suite.finalize_command(p['src']), timeout=FINALIZE_TIMEOUT, check=False,
                     stdin=finput(self.state['done']) if finput else None, worker=h)
        line = last_line(r)
        if line or r.returncode != 255:
          break
      if not line and r.returncode == 255:   # no host would connect: no attempt was made; after UNREACHABLE the slice is given up
        self.state['finalize_error'] = f'no SSH connection: {str(r.stderr)[-300:]}'
        p.setdefault('finalize_unreachable_since', time.time())   # its own timer: polls of other hosts never reset it
        if time.time() - p['finalize_unreachable_since'] > UNREACHABLE:
          self.fail_placement(p, f'no host answered the final step for {UNREACHABLE // 60} min', lost=False)
        self.save()
        return
      p.pop('unreachable_since', None)
      p.pop('finalize_unreachable_since', None)
      result = self.suite.finalize(line, self.state['done'])
    except Exception as e:  # pylint: disable=broad-except  (a timeout, a FINAL_FAILED line or a failed check: one attempt)
      why = self.lost_now(p)
      if why:   # the VM went away during the attempt: a loss, not a finalize failure
        self.fail_placement(p, f'slice lost during finalize: {why}', lost=True)
        return
      self.state['finalize_attempts'] += 1
      self.state['finalize_error'] = str(e)[-600:]
      log(f'finalize failed ({self.state["finalize_attempts"]}/{FINALIZE_LIMIT}): {str(e)[-600:]}')
      if self.state['finalize_attempts'] >= FINALIZE_LIMIT:
        self.state['blocker'] = f'finalize failed {FINALIZE_LIMIT} times: {str(e)[-300:]}'
      self.save()
      return
    self.record_final(result)

  def record_final(self, result):
    """Saves the final result and releases every slice. A shared-ledger suite's result names the placement of every site
    (its own `placement` and `placements` are kept)."""
    result.update(experiment=self.experiment, completed_at=time.time())
    result.setdefault('placement', self.placement_text())
    result.setdefault('placements', [dict(session=x['session'], tpu=x['tpu_name'], resource_id=x['resource_id'], claimed_at=x['claimed_at'],
                                          closed_at=x.get('closed_at'), layout=x['layout']['name']) for x in self.state['placements'].values()])
    atomic(self.run_dir / 'results' / 'summary.json', result)
    line = f'{self.suite.summary_line(result)}; placement={result["placement"]}'
    (self.run_dir / 'results' / 'results.txt').write_text(line + '\n')
    self.state['final'] = dict(at=time.time(), line=line, summary=str(self.run_dir / 'results' / 'summary.json'))
    self.save()
    log('COMPLETE: ' + line)
    for x in self.live():
      self.close(x, 'eval complete')

  # ------------------------------------------------------------------------------------------------------- main loop
  def tick(self):
    self.verdicts = {}
    stop = getattr(self.suite, 'stop_reason', None)
    if stop is not None and not self.state['blocker']:
      try:
        why = stop()
      except Exception as e:  # pylint: disable=broad-except  (a suite that cannot tell is stopped too)
        why = f'stop_reason failed: {e}'
      if why:
        self.state['blocker'] = f'suite: {str(why)[:400]}'
        log(f'blocker from the suite: {why}')
    try:
      self.lifecycle = jobman('lifecycles', experiments=[self.experiment])[self.experiment]
    except Exception as e:  # pylint: disable=broad-except
      self.state['lifecycle_error'] = str(e)[-300:]
    for p in list(self.placements()):
      try:
        self.drive(p)
      except Exception:  # pylint: disable=broad-except
        log(f'drive {p["session"]} error: {traceback.format_exc()[-1500:]}')
    try:
      self.recover_pending_claim()
      self.finalize_step()
      self.trim()
      self.capacity()
    except Exception:  # pylint: disable=broad-except
      log(f'tick error: {traceback.format_exc()[-1500:]}')
    self.save()
    self.write_status()

  def write_status(self):
    now, done = time.time(), self.state['done']
    ids = self.suite.all_job_ids()
    gens = [d for i, d in done.items() if i.startswith('gen-')]
    samples = sum(d.get('samples', 0) for d in gens)
    phase = ('COMPLETED' if self.state['final'] else 'BLOCKED' if self.state['blocker'] else
             f'JOBMAN_{self.lifecycle}' if self.lifecycle != 'ACTIVE' else
             'RUNNING' if any(p['phase'] == 'RUNNING' for p in self.placements()) else
             'STAGING' if self.placements() else 'PENDING_CAPACITY')
    st = dict(at=now, suite=self.suite.NAME, label=self.suite.LABEL, experiment=self.experiment, lifecycle=self.lifecycle, phase=phase,
              manifest_sha256=self.suite.MANIFEST_SHA, protocol_sha256=getattr(self.suite, 'PROTOCOL_SHA', None),
              out_prefix=getattr(self.suite, 'OUT_PREFIX', None), bundle=self.bundle['key'], blocker=self.state['blocker'],
              infra_streak=self.state['infra_streak'], seqs_disabled=self.state['seqs_disabled'], job_errors=self.state['job_errors'],
              claim_pending=self.state.get('claim_pending'), claim_pending_error=self.state.get('claim_pending_error'),
              finalize_error=self.state.get('finalize_error'),
              unstopped=[p['session'] for p in self.placements() if p['phase'] == 'CLOSING' and not p.get('stopped')],
              progress=dict(jobs_done=len(done), jobs_total=len(ids), gen_done=len(gens), samples_generated=samples,
                            truncated=sum(d.get('truncated', 0) for d in gens), completion_tokens=sum(d.get('completion_tokens', 0) for d in gens)),
              final=self.state['final'], verdicts=self.verdicts,
              placements=[dict(session=p['session'], tpu=p['tpu_name'], resource_id=p['resource_id'], phase=p['phase'], setup=p.get('setup'),
                               held=sorted(p.get('held') or {}),
                               site=p.get('site') or DEFAULT_SITE, chip_hours=round(site_of(p)['chips'] * (now - p['claimed_at']) / 3600, 2),
                               groups={k: dict(phase=g['phase'], host_phase=g.get('host_phase'), jobs=[j['job_id'] for j in g['jobs'].values()],
                                               max_num_seqs=g.get('max_num_seqs'), error=g.get('failure') or g.get('dispatch_error'))
                                       for k, g in p['groups'].items()}) for p in self.placements()],
              chip_hours_total=round(sum(site_of(p)['chips'] * ((p.get('closed_at') or now) - p['claimed_at']) / 3600
                                         for p in self.state['placements'].values()), 2))
    if self.ledger:   # the whole ledger's progress (every site), next to this site's own
      try:
        st.update(site=self.site['name'], ledger=self.suite.ledger_status(done, self.outstanding()))
      except Exception as e:  # pylint: disable=broad-except
        st.update(site=self.site['name'], ledger=dict(error=str(e)[-300:]))
    atomic(self.run_dir / 'supervisor-status.json', st)

  def run(self):
    log(f'supervisor start: suite {self.suite.NAME} manifest {self.suite.MANIFEST_SHA[:12]} bundle {self.bundle["key"]} experiment '
        f'{self.experiment} layout {self.layout["name"]} max {self.max_slices} slices; {len(self.state["done"])}/{len(self.suite.all_job_ids())} jobs done')
    while True:
      t0 = time.time()
      try:
        self.tick()
      except Exception:  # pylint: disable=broad-except
        log(f'tick error: {traceback.format_exc()[-2000:]}')
      if self.state['final'] and not self.placements():
        log('complete and released; exiting')
        write_intent(self.suite.NAME, self.priority, False, self.intents, site=self.site['name'], name=self.intent_name)
        return 0
      time.sleep(max(5, TICK - (time.time() - t0)))


# ---------------------------------------------------------------------------------------------------------------- commands
def run_lock(run_dir, wait=False, name='run.lock'):
  run_dir.mkdir(parents=True, exist_ok=True)
  f = (run_dir / name).open('a')
  try:
    fcntl.flock(f, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
  except BlockingIOError:
    raise SystemExit(f'another supervisor holds {run_dir / name}; stop it first')
  return f


def cmd_plan(suite, experiment, site=DEFAULT_SITE, resources=None):
  s = SITES[site]
  print(json.dumps(dict(suite=suite.NAME, label=suite.LABEL, site=site, manifest_sha256=suite.MANIFEST_SHA,
                        protocol_sha256=getattr(suite, 'PROTOCOL_SHA', None), protocol_files=suite.MANIFEST.get('protocol', {}).get('files'),
                        out_prefix=getattr(suite, 'OUT_PREFIX', None), jobs=len(suite.all_job_ids()), experiment=experiment,
                        bundle=build_bundle({**{rel: (BASE_EVAL / rel).read_bytes() for rel in HOST_FILES}, **suite.host_files()})['key']), indent=1))
  try:
    with urllib.request.urlopen(BOARD, timeout=25) as r:
      rows = [x for x in eligible_rows(json.load(r)['resources'], experiment, site=s) if not resources or x['resource_id'] in resources]
    print(f'board rows passing the {s["zone"]} {s["accelerator"]} unowned filter (READY state is checked at claim time):')
    for r in rows:
      print(' ', r['resource_id'], r.get('tpu_name'), r.get('jobman_state'))
  except OSError as e:
    print(f'board unavailable: {e}')


def prepare_suite(name, site):
  """Loads a suite and, if it defines configure(site), gives it the site dict before anything reads its outputs or manifest."""
  suite = load_suite(name)
  if hasattr(suite, 'configure'):
    suite.configure(dict(SITES[site]))
  return suite


def cmd_release(sup, wait_s=1200, every=35):
  """Stops and releases every claim. Jobman closes a claim on a second ABSENT observation 30 s or more after the first and
  10 min or more after the claim, so this repeats until all are closed or `wait_s` passes (run it again if it says so)."""
  end = time.time() + wait_s
  while True:
    sup.recover_pending_claim()   # a claim whose answer was never saved is found by its shard and released too
    for p in sup.placements():
      if p['phase'] != 'CLOSING':
        sup.close(p, 'released by hand (supervisor.py release)')
      else:
        sup.close_step(p)
    sup.write_status()
    if (not sup.placements() and not sup.state.get('claim_pending')) or time.time() > end:
      break
    time.sleep(every)
  open_ = [p['session'] for p in sup.placements()]
  if open_ or sup.state.get('claim_pending'):
    print(f'still open after {wait_s} s: {open_} pending={sup.state.get("claim_pending")}; run release again', file=sys.stderr)
    return 2
  return 0


def open_elsewhere(suite, run_dir):
  """Other run dirs of this suite (an earlier manifest) whose state still has unreleased placements or an unresolved claim:
  their claims would be left behind, so `run` refuses until they are released (release --run-dir DIR). A shared-ledger
  suite's other sites' current run dirs (suite.peer_run_dirs()) are driven by their own supervisors and are not checked."""
  peers = {Path(d).resolve() for d in (suite.peer_run_dirs().values() if getattr(suite, 'LEDGER', False) else ())}
  out = []
  for d in sorted(suite_lock_dir(suite.NAME).glob('*/')):
    f = d / 'supervisor-state.json'
    if d.resolve() == Path(run_dir).resolve() or d.resolve() in peers or not f.exists():
      continue
    try:
      st = json.loads(f.read_text())
    except ValueError:
      out.append(f'{d} (unreadable state)')
      continue
    if st.get('claim_pending') or any(p.get('phase') != 'CLOSED' for p in (st.get('placements') or {}).values()):
      out.append(str(d))
  return out
  print(json.dumps([dict(session=p['session'], phase=p['phase'], error=p.get('close_error')) for p in sup.state['placements'].values()]))


def cmd_register(experiment):
  import yaml  # pylint: disable=import-outside-toplevel
  from jobman.board import BoardRegistry, default_registry_path  # pylint: disable=import-outside-toplevel
  from jobman.board_assignments import request_lock  # pylint: disable=import-outside-toplevel
  from jobman.database import Database  # pylint: disable=import-outside-toplevel
  db = Database()
  sites = list(SITES.values())
  entry = dict(id=experiment, title='Gemma 4 26B-A4B base evals (math, science, code, visual) on the base-eval launcher sites',
               task_kind='inference', portable_task=str(Path(__file__).resolve()),
               compatible_accelerators=sorted({s['accelerator'] for s in sites}), allowed_regions=sorted({s['region'] for s in sites}),
               artifact_buckets={s['region']: [s['bucket']] for s in sites}, assigned_resource_ids=[],
               checkpoint_id='google/gemma-4-26B-A4B@24548b62aa021d562695c04aaf7758a1ea47990b')
  with request_lock(db.root):
    registry = default_registry_path(db)
    original = registry.read_text()
    data = yaml.safe_load(original)
    if not any(item['id'] == experiment for item in data['experiments']):
      data['experiments'].append(entry)
      BoardRegistry.model_validate(data)
      backup = registry.with_name(registry.name + f'.bak-{time.strftime("%Y%m%d%H%M%S")}-{experiment}')
      backup.write_text(original)
      staging = registry.with_suffix('.yaml.base-eval-staging')
      staging.write_text(yaml.safe_dump(data, sort_keys=False))
      staging.replace(registry)
  before = db.experiment_states().get(experiment)
  db.register_experiment_shards(experiment, ['eval'])
  if before is None:
    db.set_experiment_lifecycle(experiment, 'ACTIVE', note='Gemma 4 26B-A4B base evals on europe-west4-a v6e-8 (base-eval launcher)')
  row = db.experiment_states().get(experiment)
  print(f'Jobman: {experiment} registered; lifecycle {row["lifecycle"] if row is not None else None}')


def main(argv=None):
  ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
  ap.add_argument('command', choices=('plan', 'run', 'status', 'release', 'clear-blocker', 'register'))
  ap.add_argument('--suite', default='math')
  ap.add_argument('--experiment', default=DEFAULT_EXPERIMENT)
  ap.add_argument('--max-slices', type=int, default=MAX_SLICES)
  ap.add_argument('--site', choices=sorted(SITES), default=DEFAULT_SITE)
  ap.add_argument('--layout', default=None, help='a layout of the site (default: the site\'s default_layout)')
  ap.add_argument('--resources', default=None, help='comma-separated Jobman resource ids: claim only these (user-named slots)')
  ap.add_argument('--max-text-slices', type=int, default=MAX_TEXT_SLICES, help='slices all text suites together may hold on the site')
  ap.add_argument('--run-dir', default=None, help='status/release: another run dir of this suite (an earlier manifest)')
  a = ap.parse_args(argv)
  if a.command == 'register':
    cmd_register(a.experiment)
    return 0
  if a.layout and a.layout not in SITES[a.site]['layouts']:
    raise SystemExit(f'--layout {a.layout} is not a layout of site {a.site}: {sorted(SITES[a.site]["layouts"])}')
  resources = None
  if a.resources is not None:   # given but empty must never mean "any slot"
    resources = [x.strip() for x in a.resources.split(',') if x.strip()]
    if not resources:
      raise SystemExit('--resources names no resource id')
  suite = prepare_suite(a.suite, a.site)
  if a.command == 'plan':
    cmd_plan(suite, a.experiment, a.site, resources)
    return 0
  if a.command == 'run' and hasattr(suite, 'check_layout'):   # a layout the suite cannot run is refused before any claim
    name = a.layout or SITES[a.site]['default_layout']
    try:
      suite.check_layout(dict(SITES[a.site]['layouts'][name], name=name, site=a.site))
    except ValueError as e:
      raise SystemExit(f'suite {suite.NAME} does not run layout {name} on site {a.site}: {e}') from e
  if a.run_dir and a.command not in ('status', 'release'):
    raise SystemExit('--run-dir is for status and release')
  run_dir = Path(a.run_dir) if a.run_dir else default_run_dir(suite)
  if run_dir.resolve().parent != suite_lock_dir(suite.NAME).resolve():   # only this suite's run dirs, under this suite's lock
    raise SystemExit(f'--run-dir {run_dir} is not a run dir of suite {suite.NAME} ({suite_lock_dir(suite.NAME)}/<run>)')
  if a.command == 'status':
    path = run_dir / 'supervisor-status.json'
    print(path.read_text() if path.exists() else f'no status yet ({path})')
    return 0
  # the suite's lock is taken before its state is read, so a successor never starts from a stale copy
  lock = run_lock(suite_lock_dir(suite.NAME), name=run_lock_name(suite, a.site))  # noqa: F841  pylint: disable=unused-variable
  sup = Supervisor(suite, a.experiment, a.max_slices, a.layout, run_dir=run_dir, max_text_slices=a.max_text_slices, site=a.site,
                   resources=resources)
  sites = {pl.get('site') or DEFAULT_SITE for pl in sup.state['placements'].values()}   # read under the lock
  if sites - {a.site}:   # a run dir is driven only with the site its placements were made on
    raise SystemExit(f'{run_dir} holds placements of site(s) {sorted(sites)}; pass --site {sorted(sites)[0]}')
  if a.command == 'release':
    return cmd_release(sup)
  if a.command == 'run':
    left = open_elsewhere(suite, run_dir)
    if left:
      raise SystemExit(f'claims of an earlier run of this suite are still open: {left}; release them first '
                       f'(supervisor.py release --suite {suite.NAME} --run-dir DIR)')
  if a.command == 'clear-blocker':
    print(f'cleared: {sup.state["blocker"]}')
    sup.state.update(blocker=None, infra_streak=0, finalize_attempts=0)   # claim_pending stays: only Jobman's answer clears it
    sup.state['job_errors'] = {k: v for k, v in sup.state['job_errors'].items() if v < JOB_ERROR_LIMIT}
    sup.save()
    return 0
  return sup.run()


if __name__ == '__main__':
  sys.exit(main())
