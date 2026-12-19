"""Visual suite of the base-eval launcher (launcher/supervisor.py; interface in base-eval/math/suite.py's docstring):
Gemma 4 26B-A4B base on the Vero chart and spatial benchmarks, eval/visual_protocol.json.

Sites (the launcher's --site; it calls configure(site) before reading anything else here): each has its own manifest
(SITES), all written by make_manifest.py from the one protocol and its one frozen copy, so the run dir (keyed by the
manifest sha256) differs per site and the work (WORK_KEY: protocol, jobs, items, engine, runtime, model) does not:
  euw4-v6e8    manifest.json             europe-west4-a v6e-8, two TP4 engines per VM (chip groups 0 and 1),
                                         outputs in gs://rebecca_europe_west4 (the default; its bytes predate sites)
  use5-v5p16   manifest-use5-v5p16.json  us-east5-a v5p-16 (2 hosts x 4 chips), one TP4 engine per host on its 4 chips
                                         (chip group 0's environment), outputs in gs://rebecca_east5
  use5b-v6e8   manifest-use5b-v6e8.json  us-east5-b v6e-8, one TP8 engine over its 8 chips (layout tp8x1, the protocol's
                                         chip group all), outputs in gs://rebecca_east5
Each VM reads and writes only its own region's bucket (visual_kind.py and finalize.py check the metadata zone). The
outputs prefix is per region (<bucket prefix>/<protocol sha12>/<label>/w<work key sha12>), shared by a region's sites.

One ledger (user 2026-12-08, relayed: "Yes, use v6e-8s"; "One job ledger across all sites: split by job or benchmark, so
no job runs twice, and merge only the summary lines on the controller"): the launcher runs one supervisor per site (LEDGER)
and picks jobs under one lock; ready_jobs reads the other sites' supervisor-state.json (shared_view) and offers no job
another site has done or outstanding. Smoke jobs are each site's own (its engine checks on its own hardware). An area's
gen jobs are all generated in one region (the first region to take one holds the area; a region takes a new area only when
the areas it holds have no gen job left to hand out), so its score job reads that region's bucket only; within a region
any site takes any part. finalize_local merges the score records' VSCORE lines on the controller, with each benchmark's
site, region, score prefix and slice. A job whose worker is not known stopped stays outstanding (the launcher's held jobs),
and a job collected at two sites stops shared work (a blocker). Limits: an area with a part collected in a region finishes
only with that region's capacity; a site whose supervisor is gone keeps its outstanding jobs until it is restarted or its
claims are released (supervisor.py release --suite visual --site S); and a site's run dir is keyed by its manifest sha256,
so rewriting a manifest (even its text) after work was collected leaves that work in the old run dir, unread.

The protocol is the one file the chart SFT auto-eval reads too. manifest.json pins its sha256, and make_manifest.py
froze it with every file it names under staged/<sha12>/: the suite stages that frozen copy (each file sha256-checked),
never the working tree, so a later edit cannot change a run's staged bytes or stop its supervisor from restarting or
releasing. New work is refused (ready_jobs returns nothing: no new claims, no new dispatch, idle slices released;
the reason is printed in the supervisor log and by `plan`) while the current eval/visual_protocol.json does not pass
the suite's checks: its sha256 is not the manifest's, or build_visual_protocol.py would write other bytes now (a file
it names changed). Rebuild the protocol, review it, run make_manifest.py, and restart the supervisor (a new run dir).

Work, all on the VMs (visual/host/visual_kind.py, one job per engine at a time):
  smoke     smoke-chart   the 64 ChartQA questions of stage 0's serve step through chart-sft's ceval_run.py (vchart.py)
            smoke-single  8 items of each single-image non-chart benchmark (vrun.py, shard 0/1)
            smoke-blink, smoke-erqa  8 items each with --multi-image, the most images first
            check() requires: the native gemma4_mm class loaded, multimodal; 280 soft tokens per image (from the engine's
            prompt lengths); image evidence consumed; a multi-image item in each multi-image smoke
  gate      chart and single-image jobs become ready only once smoke-chart and smoke-single are collected (checked);
            BLINK and ERQA only once all four smoke jobs are
  chart     gen-chart-pKKofNN: ceval_tasks.py's split of ChartQA + the chart dev set into N parts, one ceval_run.py engine each;
            score-chart once every part is collected: merge, Vero relaxed accuracy, the dev Vero reward
  single    gen-single-pKKofNN: vrun.py shard K/N of the six single-image benchmarks; score-single: vscore.py
  multi     gen-blink-*, gen-erqa-* (vrun.py --multi-image); score-blink, score-erqa
  finalize  finalize_local on the controller (the launcher's shared-ledger final step): every site's collected score
            records merged, no slice. (visual/host/finalize.py, which copies one site's score summaries to <out>/final/,
            and finalize_input/finalize below are the single-site path; the launcher does not run them for this suite.)
Every job writes its files under its own attempt prefix <out>/<area>/<gen|score|smoke>/<job_id>-<lease>/ in
the site's bucket (from the VM); a result carries their sha256, and a score job reads exactly the collected attempts.
The controller makes no Cloud Storage call.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
BASE_EVAL = HERE.parent
EXP = BASE_EVAL.parent
REPO = EXP.parents[2]
NAME = 'visual'
PRIORITY = 'visual'
LEDGER = True   # the launcher runs one supervisor per site with one job ledger (launcher docstring "Shared ledger")
NATIVE = 'tpu_inference.models.jax.gemma4_mm.Gemma4ForConditionalGeneration'
PLACEMENT_NOTE = 'visual: one TP4 engine per chip group or host; tp8x1 on us-east5-b: one TP8 engine per v6e-8'
HOST_FILES = ('visual/host/visual_kind.py', 'visual/host/setup.sh', 'visual/host/finalize.py')   # + the site's manifest as visual/manifest.json
AREAS = ('chart', 'single', 'blink', 'erqa')
SMOKE_IDS = ('smoke-chart', 'smoke-single', 'smoke-blink', 'smoke-erqa')
GATE = dict(chart=SMOKE_IDS[:2], single=SMOKE_IDS[:2], blink=SMOKE_IDS, erqa=SMOKE_IDS)
# site name -> its manifest (make_manifest.py writes every site's from one protocol); the default is europe-west4-a v6e-8
SITES = {'euw4-v6e8': 'manifest.json', 'use5-v5p16': 'manifest-use5-v5p16.json', 'use5b-v6e8': 'manifest-use5b-v6e8.json'}
DEFAULT_SITE = 'euw4-v6e8'
# the order in which a site starts areas no region holds yet (an area it shares already comes first). An area waits for its
# region once a part is collected there (no part is run twice, nothing is read across regions), so europe, where the text
# suites come first and visual may get no slice for a long time, starts with the small areas (ERQA 2 parts, BLINK 8) and
# takes the 64-part single-image area last; the us-east5 sites start with it
AREA_ORDER = {'euw4-v6e8': ('erqa', 'blink', 'chart', 'single'), 'use5-v5p16': ('single', 'chart', 'blink', 'erqa'),
              'use5b-v6e8': ('single', 'chart', 'blink', 'erqa')}
# what defines the work and its results: every site's manifest must agree on these (WORK_KEY), so a job done at one site
# is the same job at every other; capacity, layouts, placement, model dir and disk floors are the site's own
WORK_FIELDS = ('schema', 'label', 'protocol', 'items', 'jobs', 'engine', 'runtime')
RUNS = HERE / 'runs'   # every site's run dir is RUNS/<label>-<manifest sha12> (launcher default_run_dir)
_LEDGER = {'problem': None, 'said': 0.0}
_CURRENT = {'at': 0.0, 'problems': None, 'said': 0.0}
_FOREIGN = set()   # done job ids seen that are not this run's attempts (mine); stop_reason turns them into a blocker


def work_key(m):
  """sha256 of what defines a manifest's work and results (WORK_FIELDS and the model's repo, revision and bytes)."""
  body = {k: m.get(k) for k in WORK_FIELDS}
  body['model'] = {k: m['model'][k] for k in ('repo', 'revision', 'bytes')}
  return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def manifest_info(manifest_name):
  """One site's manifest as the ledger needs it: its sha256, region, zone, bucket, outputs, work key and layouts. The
  outputs are <bucket_prefix>/<protocol sha12>/<label>/w<work key sha12>: one prefix per region for every site of that
  region (the same bucket and work), so a score job reads parts that another site of its region generated."""
  raw = (HERE / manifest_name).read_bytes()
  m = json.loads(raw)
  wk = work_key(m)
  out = f'{m["outputs"]["bucket_prefix"]}/{m["protocol"]["sha256"][:12]}/{m["label"]}/w{wk[:12]}'
  info = dict(manifest=manifest_name, manifest_sha=hashlib.sha256(raw).hexdigest(), site=m.get('site', DEFAULT_SITE), work_key=wk,
              protocol_sha=m['protocol']['sha256'], region=m['capacity']['region'], zone=m['capacity']['zone'],
              bucket=m['capacity']['bucket'], out_prefix=out, multihost=int(m['capacity'].get('hosts', 1)) > 1)
  if out.split('/')[2] != info['bucket'] or not out.startswith('gs://'):
    raise RuntimeError(f'{manifest_name}: outputs {out} are not in the site\'s bucket {info["bucket"]}')
  return info


def _load(manifest_name):
  """Sets every module constant from one site's manifest (and the frozen protocol it pins): all derived and checked
  in a local dict first, then published in one update, so a failed load leaves the module as it was. Every site's
  manifest (SITES) is read too (PEERS): all must name one work (WORK_KEY) and one protocol, or nothing loads."""
  g = {}
  raw = (HERE / manifest_name).read_bytes()
  m = json.loads(raw)
  g.update(MANIFEST_NAME=manifest_name, MANIFEST_BYTES=raw, MANIFEST=m, MANIFEST_SHA=hashlib.sha256(raw).hexdigest(), LABEL=m['label'],
           HOST_BASE=m['host_base'], SEQS_LADDER=list(m['engine']['max_num_seqs_ladder']), SITE=m.get('site', DEFAULT_SITE),
           PROTOCOL_PATH=REPO / m['protocol']['path'],                 # the current protocol (checked, never staged)
           FROZEN=EXP / m['protocol']['frozen'])                       # what is staged (relative to the experiment folder)
  pb = (g['FROZEN'] / 'protocol' / 'visual_protocol.json').read_bytes()
  g.update(PROTOCOL_BYTES=pb, PROTOCOL=json.loads(pb), PROTOCOL_SHA=hashlib.sha256(pb).hexdigest())
  if g['PROTOCOL_SHA'] != m['protocol']['sha256']:
    raise RuntimeError(f'{g["FROZEN"]}/protocol/visual_protocol.json is not the protocol {manifest_name} pins: run make_manifest.py')
  peers = {site: manifest_info(name) for site, name in SITES.items()}
  me = peers[g['SITE']]
  if me['manifest'] != manifest_name:
    raise RuntimeError(f'{manifest_name} names site {g["SITE"]}, whose manifest is {me["manifest"]}')
  for site, info in peers.items():
    if info['site'] != site or (info['work_key'], info['protocol_sha']) != (me['work_key'], g['PROTOCOL_SHA']):
      raise RuntimeError(f'{info["manifest"]} (site {info["site"]}) is not the same work as {manifest_name}: its protocol, jobs, '
                         'items, engine, runtime or model differ (run make_manifest.py)')
  g.update(PEERS=peers, WORK_KEY=me['work_key'], REGION=me['region'], OUT_PREFIX=me['out_prefix'],
           ZONE=m['capacity']['zone'], BUCKET=m['capacity']['bucket'], PARTS=dict(m['jobs']['parts']), ITEMS=dict(m['items']),
           SMOKE=m['jobs']['smoke'], SINGLE=list(m['jobs']['smoke']['single']), SOFT_TOKENS=g['PROTOCOL']['image']['soft_tokens'])
  g['AREA_BENCHMARKS'] = dict(chart=['chartqa', 'chart_dev'], single=g['SINGLE'], blink=['blink'], erqa=['erqa'])
  if (me['zone'], me['bucket']) != (g['ZONE'], g['BUCKET']):
    raise RuntimeError(f'{manifest_name}: capacity read twice differently')
  # keyed by what the runtime, the data and the model download depend on: the runtime pins and bundle, the model, the
  # protocol (its data pins and the staged scripts that fetch them), the site's disk floors, and the setup script itself
  g['RUNTIME_KEY'] = hashlib.sha256(json.dumps(dict(runtime=m['runtime'], bundle=m['protocol']['runtime_files'], model=m['model'],
                                                    protocol=g['PROTOCOL_SHA'], disk=m['disk_gb'],
                                                    setup=hashlib.sha256((HERE / 'host' / 'setup.sh').read_bytes()).hexdigest()),
                                               sort_keys=True).encode()).hexdigest()[:16]
  globals().update(g)
  _CURRENT.update(at=0.0, problems=None)
  _FOREIGN.clear()


def configure(site):
  """Called by the launcher at startup with its site ({name, region, zone, accelerator, bucket, hosts, chips_per_host})
  before it reads anything else here: loads that site's manifest (SITES) and checks the site is the one the manifest
  describes. Every bucket path this suite then writes or reads is in that site's bucket (outputs.bucket_prefix)."""
  name = _site_name(site)
  if name not in SITES:
    raise ValueError(f'site {name!r}: the visual suite has manifests for {sorted(SITES)}')
  m = json.loads((HERE / SITES[name]).read_bytes())   # checked before anything is loaded: a refused site changes nothing
  if m.get('site', DEFAULT_SITE) != name:
    raise ValueError(f'{SITES[name]} is the manifest of site {m.get("site", DEFAULT_SITE)}, not {name}')
  cap = dict(dict(hosts=1, chips_per_host=8) if 'site' not in m else {}, **m['capacity'])   # europe predates sites
  for k in ('region', 'zone', 'accelerator', 'bucket', 'hosts', 'chips_per_host'):
    if k not in cap:
      raise ValueError(f'{SITES[name]} capacity has no {k}')
    if isinstance(site, dict) and k in site and site[k] != cap[k]:
      raise ValueError(f'site {name}: {k} {site[k]!r}, the manifest {SITES[name]} says {cap[k]!r}')
  _load(SITES[name])
  return MANIFEST_SHA


def sha(b):
  return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------------------------- protocol
def frozen_problems():
  """[problem]: the frozen copy against the protocol (every file at its staged name with its sha256) and the runtime
  bundle files against their sources."""
  out = []
  if {n: f['sha256'] for n, f in PROTOCOL['files'].items()} != MANIFEST['protocol']['files'] or \
     {n: f['sha256'] for n, f in PROTOCOL['runtime_files'].items()} != MANIFEST['protocol']['runtime_files']:
    out.append('the frozen protocol\'s file lists differ from the manifest\'s')
  for n, f in PROTOCOL['files'].items():
    p = FROZEN / n
    if not p.is_file() or sha(p.read_bytes()) != f['sha256']:
      out.append(f'{n}: the frozen copy differs from the protocol')
  for n, f in PROTOCOL['runtime_files'].items():
    p = FROZEN / n
    if not p.is_file() or sha(p.read_bytes()) != f['sha256']:
      out.append(f'{n}: the frozen copy differs from the protocol')
  return out


def current_problems():
  """[problem]: the current eval/visual_protocol.json against the manifest, and against what build_visual_protocol.py
  would write now (every file it names unchanged)."""
  try:
    raw = PROTOCOL_PATH.read_bytes()
  except OSError as e:
    return [f'eval/visual_protocol.json unreadable: {e}']
  if sha(raw) != PROTOCOL_SHA:
    return [f'eval/visual_protocol.json is now {sha(raw)[:12]}, this manifest pins {PROTOCOL_SHA[:12]} (run make_manifest.py '
            'after reviewing it, then restart the supervisor)']
  sys.path.insert(0, str(EXP / 'eval'))
  try:
    import build_visual_protocol as bvp  # pylint: disable=import-outside-toplevel,import-error
    if bvp.render(bvp.build()).encode() != raw:
      return ['build_visual_protocol.py would write another protocol now (a file it names changed): rebuild and review it']
  except (Exception, SystemExit) as e:  # pylint: disable=broad-except  (an unbuildable protocol is no current protocol)
    return [f'the protocol cannot be rebuilt now: {type(e).__name__}: {str(e)[:200]}']
  return []


CURRENT_EVERY = 300


def protocol_current(now=None):
  """(ok, problems), the current-protocol check cached for CURRENT_EVERY seconds (it hashes the bundle)."""
  import time  # pylint: disable=import-outside-toplevel
  now = time.time() if now is None else now
  if _CURRENT['problems'] is None or now - _CURRENT['at'] > CURRENT_EVERY:
    _CURRENT.update(at=now, problems=current_problems())
  probs = _CURRENT['problems']
  if probs and now - _CURRENT['said'] > CURRENT_EVERY:
    _CURRENT['said'] = now
    print(f'visual suite: no new work: {probs[0]}', file=sys.stderr, flush=True)
  return not probs, probs


def stop_reason():
  """'' or why this suite must take no new work now (the current protocol fails its checks). For the launcher's proposed
  stop hook (launcher-change.diff), which turns it into a blocker: idle slices are released and nothing is claimed."""
  ok, probs = protocol_current()
  if not ok:
    return probs[0]
  if _FOREIGN:
    return (f'the ledger holds {len(_FOREIGN)} done record(s) that are not attempts of this run (not under {OUT_PREFIX}): '
            f'{sorted(_FOREIGN)[:5]}; they count for nothing and their jobs would never run: use this manifest\'s own run dir, '
            'or remove them from supervisor-state.json with the unit stopped')
  try:   # an area generated in two regions can never be scored (no cross-region reads): a person decides
    states = peer_states()
    own = run_dir_of(MANIFEST_SHA) / 'supervisor-state.json'   # this site's records as last saved
    if own.exists():
      states[SITE] = json.loads(own.read_text())
  except (OSError, ValueError):
    return ''   # unreadable: ready_jobs offers no shared work and says why; not a blocker by itself
  seen, dup, regions = {}, set(), {a: set() for a in AREAS}   # every record counted, none collapsed by job id
  for s, st in sorted(states.items()):
    for k, v in (st.get('done') or {}).items():
      if k in SMOKE_IDS:
        continue
      if k in seen:
        dup.add(k)
      seen[k] = s
      area = k.split('-')[1] if k.startswith('gen-') else None
      if area in regions:
        regions[area].add(PEERS[s]['region'])
  if dup:
    return (f'shared job(s) collected at two sites: {sorted(dup)[:5]}; no shared work is offered and nothing is finalized '
            'until a person keeps one record of each')
  split = [a for a in AREAS if len(regions[a]) > 1]
  if split:
    return f'area(s) {split} have parts collected in more than one region; their score jobs cannot run'
  return ''


def host_files():
  """{path under the staged src: bytes}: every protocol file at its staged name from the frozen copy (the src dir is the
  protocol's ROOT), the runtime bundle under bundle/, the protocol under protocol/, and this suite's host files. Raises
  only when the frozen copy or the bundle is not what the protocol names; a stale current protocol is reported (and
  stops new work in ready_jobs), so a supervisor of this manifest can always start, restart and release."""
  bad = frozen_problems()
  if bad:
    raise RuntimeError(f'the frozen visual protocol or its bundle is not what the protocol names: {bad[:4]}')
  protocol_current()
  files = {}
  for n, f in PROTOCOL['files'].items():
    files[n] = (FROZEN / n).read_bytes()
  for n, f in PROTOCOL['runtime_files'].items():
    files[n] = (FROZEN / n).read_bytes()
  for n, f in {**PROTOCOL['files'], **PROTOCOL['runtime_files']}.items():
    if sha(files[n]) != f['sha256']:
      raise RuntimeError(f'{n} changed while staging')
  files['protocol/visual_protocol.json'] = PROTOCOL_BYTES
  files.update({rel: (BASE_EVAL / rel).read_bytes() for rel in HOST_FILES})
  files['visual/manifest.json'] = MANIFEST_BYTES   # this site's manifest, under the name the host setup reads
  return files


def setup_spec():
  return dict(script='visual/host/setup.sh', key=RUNTIME_KEY, ready=f'{HOST_BASE}/runtime/setup-{RUNTIME_KEY}.json')


def worker_spec(key=None):
  """The runtime venv tools/pipeline.sh builds under OLMICRO_BASE=<HOST_BASE>/runtime-<key> (its rt/venv), by this
  key (default: the configured site's RUNTIME_KEY, read at call time): a chip group restarted on a placement set up
  under another RUNTIME_KEY (setup.sh edited while it ran) finds no interpreter and fails to start, loudly, rather than
  running another runtime; the launcher then gives that placement up."""
  return dict(python=f'{HOST_BASE}/runtime-{key or RUNTIME_KEY}/rt/venv/bin/python', kind_module='visual/host/visual_kind.py')


def site_layouts():
  """(visual layout names, the chip lists an engine may run on, hosts per slice) of this site. A multi-host site's
  manifest names its launcher layouts (`layouts`: groups, hosts, tp), and so does the us-east5-b v6e-8's (tp8x1, chip
  group all); the europe v6e-8 manifest predates sites."""
  if 'layouts' in MANIFEST:
    lays = MANIFEST['layouts']
    return tuple(sorted(lays)), {','.join(map(str, g)) for v in lays.values() for g in v['groups']}, MANIFEST['capacity']['hosts']
  return ('tp4x2', 'tp4x1'), {'0,1,2,3', '4,5,6,7'}, 1


def _site_name(site):
  return (site.get('name') if isinstance(site, dict) else site) or DEFAULT_SITE


def chip_group_tp(chip_group):
  """The protocol's tensor_parallel_size for a base-eval chip group (layouts.base_eval.chip_group_tp; vcommon.engine_tp)."""
  be = PROTOCOL['layouts']['base_eval']
  if str(chip_group) not in be['chip_groups']:
    raise ValueError(f'chip group {chip_group!r}: the protocol has {sorted(be["chip_groups"])}')
  return int((be.get('chip_group_tp') or {}).get(str(chip_group), PROTOCOL['engine']['tensor_parallel_size']))


def site_chip_groups():
  """The protocol chip groups (as strings) an engine of this site may run as: each manifest layout's chip_group (default
  0), or 0 and 1 for the europe v6e-8 manifest (tp4x2; its legacy tp8x1 is chip group 0)."""
  if 'layouts' in MANIFEST:
    return {str(v.get('chip_group', 0)) for v in MANIFEST['layouts'].values()}
  return {'0', '1'}


def layout_chip_group(lay, group):
  """(protocol chip group, visual layout name, chips) of launcher layout `lay` (groups, hosts, tp, name) group `group` on
  this site; ValueError for a layout or group this site does not run."""
  hosts = list(lay.get('hosts') or [0] * len(lay['groups']))
  if not 0 <= group < len(lay['groups']) or len(hosts) != len(lay['groups']):
    raise ValueError(f'group {group} of launcher layout {lay.get("name")} ({len(lay["groups"])} groups, hosts {hosts})')
  if 'layouts' in MANIFEST:
    want = MANIFEST['layouts'].get(lay.get('name'))
    if want is None or (lay['tp'], lay['groups'], hosts) != (want['tp'], want['groups'], want['hosts']):
      raise ValueError(f'launcher layout {lay.get("name")} (tp {lay["tp"]}, groups {lay["groups"]}, hosts {hosts}): site {SITE} '
                       f'runs {sorted(MANIFEST["layouts"])} as {MANIFEST_NAME} names them')
    chip_group, visual = want.get('chip_group', 0), lay['name']
    if lay['tp'] != chip_group_tp(chip_group):
      raise ValueError(f'launcher layout {lay.get("name")} is tp {lay["tp"]}: the protocol\'s chip group {chip_group} runs TP{chip_group_tp(chip_group)}')
  elif lay['tp'] == 4 and len(lay['groups']) == 2 and hosts == [0, 0]:
    chip_group, visual = group, 'tp4x2'
  elif lay['tp'] == 8 and len(lay['groups']) == 1 and group == 0 and hosts == [0]:
    chip_group, visual = 0, 'tp4x1'
  else:
    raise ValueError(f'launcher layout {lay.get("name")} (tp {lay["tp"]}, {len(lay["groups"])} groups): the visual suite runs under tp4x2 or tp8x1')
  chips = PROTOCOL['layouts']['base_eval']['chip_groups'][str(chip_group)]['TPU_VISIBLE_CHIPS']
  if visual != 'tp4x1' and ','.join(map(str, lay['groups'][group])) != chips:
    raise ValueError(f'group {group} has chips {lay["groups"][group]}, the protocol\'s chip group {chip_group} is {chips}')
  return chip_group, visual, chips


# the europe v6e-8 manifest names no launcher layouts: the launcher's (launcher/supervisor.py SITES euw4-v6e8) as it runs them
EUROPE_LAYOUTS = {'tp4x2': dict(groups=[[0, 1, 2, 3], [4, 5, 6, 7]], hosts=[0, 0], tp=4),
                  'tp8x1': dict(groups=[[0, 1, 2, 3, 4, 5, 6, 7]], hosts=[0], tp=8)}


def expected_layout(launcher, launcher_group):
  """(chip group as a string, visual name, chips, host) that group_config gives launcher layout `launcher` group
  `launcher_group` on this site, or None when this site does not run it."""
  lays = MANIFEST['layouts'] if 'layouts' in MANIFEST else EUROPE_LAYOUTS
  if type(launcher_group) is not int:   # pylint: disable=unidiomatic-typecheck  (no bool, no 0.5, no '0')
    return None
  try:
    lay, g = dict(lays[launcher], name=launcher), launcher_group
    cg, visual, chips = layout_chip_group(lay, g)
    return str(cg), visual, chips, int((lay.get('hosts') or [0] * len(lay['groups']))[g])
  except (KeyError, TypeError, ValueError):
    return None


def check_layout(lay):
  """Raises ValueError unless this site runs every group of launcher layout `lay` (the launcher calls it before it claims)."""
  for g in range(len(lay['groups'])):
    layout_chip_group(lay, g)


def group_config(placement, group, max_num_seqs):
  """The worker's kind_config. The engine is the protocol's chip group's (chip_group_tp: TP4 for chip groups 0 and 1,
  the checkpoint eval's engine; TP8 for chip group all), with the protocol's chip-group environment.
  use5b-v6e8: its manifest's only layout is tp8x1 (chip group all: one TP8 engine over the VM's 8 chips).
  euw4-v6e8: launcher layout tp4x2 gives two engines, chip groups 0 and 1 with the protocol's split environment; tp8x1
  (the fallback when two engines cannot share a v6e-8) gives one TP4 engine on chips 0-3, chips 4-7 idle. Under tp4x2 a
  chip group whose engine cannot start is disabled by the launcher after its failures (the kind module reports a failed
  engine start as a worker failure), which also leaves one engine on the slice.
  use5-v5p16: tp4xhosts gives one engine per host on all 4 chips of that host, each with chip group 0's environment
  (stage0-dev common.sh S0_SPLIT_ENV, the host working alone instead of joining the slice); tp4host0 runs host 0 only.
  The placement must be of this supervisor's site (configure): its layout must be one the manifest names."""
  lay = placement['layout']
  site = _site_name(placement.get('site'))
  if site != SITE:
    raise ValueError(f'a placement of site {site}: this visual suite is configured for site {SITE} ({MANIFEST_NAME})')
  hosts = list(lay.get('hosts') or [0] * len(lay['groups']))
  if not 0 <= group < len(lay['groups']) or len(hosts) != len(lay['groups']):
    raise ValueError(f'group {group} of launcher layout {lay.get("name")} ({len(lay["groups"])} groups, hosts {hosts})')
  grp = (placement.get('groups') or {}).get(str(group)) or {}
  host = int(grp.get('host', hosts[group]))
  if host != hosts[group]:
    raise ValueError(f'group {group} runs on host {host}, its layout puts it on host {hosts[group]}')
  if list(grp.get('chips', lay['groups'][group])) != list(lay['groups'][group]):
    raise ValueError(f'group {group} has chips {grp.get("chips")}, its layout gives it {lay["groups"][group]}')
  if max_num_seqs not in SEQS_LADDER:
    raise ValueError(f'max_num_seqs {max_num_seqs}: the visual protocol runs {SEQS_LADDER}')
  chip_group, visual, chips = layout_chip_group(lay, group)
  return dict(protocol_sha256=PROTOCOL_SHA, manifest_sha256=MANIFEST_SHA, out_prefix=OUT_PREFIX, label=LABEL, site=SITE, zone=ZONE,
              bucket=BUCKET, model_dir=MANIFEST['model']['dir'], host_base=HOST_BASE, data_dir=f'{HOST_BASE}/data', dev_dir=f'{HOST_BASE}/dev',
              engines_dir=f'{HOST_BASE}/engines/g{chip_group}', xla_dir=f'{HOST_BASE}/xla/g{chip_group}',
              tensor_parallel_size=chip_group_tp(chip_group), max_num_seqs=max_num_seqs, chip_group=chip_group, host=host,
              layout=dict(launcher=lay.get('name'), visual=visual, launcher_group=group, chips=chips, host=host, site=SITE),
              job_free_gb=MANIFEST['disk_gb']['job_free'], job_timeout_s=int(5.5 * 3600))


# ------------------------------------------------------------------------------------------------------------------ jobs
def gen_id(area, k):
  return f'gen-{area}-p{k:02d}of{PARTS[area]:02d}'


def score_id(area):
  return f'score-{area}'


def shard_count(n, k, parts):
  """Items of a benchmark of n items that shard k of `parts` asks (index mod parts == k), as vrun.py and ceval_tasks.py split."""
  return len(range(k, n, parts))


def smoke_jobs():
  m = SMOKE
  return [dict(kind='visual', op='smoke_chart', job_id='smoke-chart', n=m['chart']),
          dict(kind='visual', op='smoke_vrun', job_id='smoke-single', area='single', benchmarks=SINGLE, limit=m['single_limit'],
               pick='first', multi_image=False),
          dict(kind='visual', op='smoke_vrun', job_id='smoke-blink', area='blink', benchmarks=['blink'], limit=m['multi_limit'],
               pick=m['multi_pick'], multi_image=True),
          dict(kind='visual', op='smoke_vrun', job_id='smoke-erqa', area='erqa', benchmarks=['erqa'], limit=m['multi_limit'],
               pick=m['multi_pick'], multi_image=True)]


def gen_job(area, k):
  n = PARTS[area]
  if area == 'chart':
    return dict(kind='visual', op='chart_gen', job_id=gen_id(area, k), area=area, part=k, parts=n,
                chartqa=shard_count(ITEMS['chartqa'], k, n), dev=shard_count(ITEMS['chart_dev'], k, n))
  return dict(kind='visual', op='vrun_gen', job_id=gen_id(area, k), area=area, part=k, parts=n, benchmarks=AREA_BENCHMARKS[area],
              multi_image=area in ('blink', 'erqa'), expected={b: shard_count(ITEMS[b], k, n) for b in AREA_BENCHMARKS[area]})


def score_job(area, done):
  inputs = [dict(part=k, job_id=gen_id(area, k), prefix=done[gen_id(area, k)]['prefix'], files=done[gen_id(area, k)]['files'])
            for k in range(PARTS[area])]
  return dict(kind='visual', op='chart_score' if area == 'chart' else 'vrun_score', job_id=score_id(area), area=area,
              parts=PARTS[area], benchmarks=AREA_BENCHMARKS[area], inputs=inputs)


def all_job_ids():
  return list(SMOKE_IDS) + [i for a in AREAS for i in [gen_id(a, k) for k in range(PARTS[a])] + [score_id(a)]]


def mine(done):
  """The done records of this run: those whose collected attempt is under this manifest's OUT_PREFIX (a record from
  another site's or manifest's ledger opens no gate, feeds no score job and completes nothing). The others are
  remembered (_FOREIGN): the launcher skips their job ids as done, so they would stall the run; stop_reason reports them."""
  ok = {k: v for k, v in done.items() if isinstance(v, dict) and str(v.get('prefix', '')).startswith(f'{OUT_PREFIX}/')}
  _FOREIGN.update(k for k in done if k not in ok)
  return ok


def shared_ids():
  """The jobs of the shared ledger: every gen and score job (smoke jobs are each site's own)."""
  return [i for i in all_job_ids() if i not in SMOKE_IDS]


def run_dir_of(manifest_sha):
  return RUNS / f'{LABEL}-{manifest_sha[:12]}'


def peer_run_dirs():
  """{site: run dir} of the other sites' current manifests (the launcher leaves them to their own supervisors)."""
  return {s: run_dir_of(i['manifest_sha']) for s, i in PEERS.items() if s != SITE}


def _ledger_problem(msg):
  _LEDGER['problem'] = msg
  import time  # pylint: disable=import-outside-toplevel
  if msg and time.time() - _LEDGER['said'] > CURRENT_EVERY:
    _LEDGER['said'] = time.time()
    print(f'visual suite: no shared work offered: {msg}', file=sys.stderr, flush=True)


def peer_states():
  """{site: its supervisor-state.json} of the other sites (read only; a site that never ran has none and is left out).
  Raises ValueError when one cannot be read or holds a gen or score record outside that site's outputs."""
  out = {}
  for site, d in peer_run_dirs().items():
    f = d / 'supervisor-state.json'
    try:
      if not f.exists():
        continue
      st = json.loads(f.read_text())
      done = st.get('done') or {}
      bad = [k for k, v in done.items() if k not in SMOKE_IDS
             and not (isinstance(v, dict) and str(v.get('prefix', '')).startswith(f'{PEERS[site]["out_prefix"]}/'))]
    except (OSError, ValueError, AttributeError) as e:
      raise ValueError(f'site {site}: {f} unreadable: {type(e).__name__}: {str(e)[:200]}') from e
    if bad:
      raise ValueError(f'site {site}: done records outside its outputs {PEERS[site]["out_prefix"]}: {sorted(bad)[:5]}')
    out[site] = st
  return out


def _outstanding(st):
  """Job ids a site's state has dispatched and not collected (open placements' chip groups), and the jobs it holds because
  their worker is not known stopped (the launcher's p['held'])."""
  open_ = [p for p in (st.get('placements') or {}).values() if p.get('phase') != 'CLOSED']
  return ({j.get('job_id') for p in open_ for g in (p.get('groups') or {}).values() for j in (g.get('jobs') or {}).values()}
          | {k for p in open_ for k in (p.get('held') or {})})


def shared_view(done, busy=()):
  """(sdone {job_id: (site, record)}, sbusy {job_id: site}) of the shared jobs over every site: this site's from `done`
  (its records only, mine) and `busy`, the others' from their states. None when another site's state is unreadable, or a
  shared job is collected (or outstanding) at two sites: no shared work is offered then and the reason is printed (a
  duplicate is also a blocker, stop_reason)."""
  try:
    per = dict(peer_states())
    per[SITE] = dict(done=mine(done), busy=set(busy))
    sdone, sbusy, dup = {}, {}, set()
    for site, st in sorted(per.items()):
      for k, v in (st.get('done') or {}).items():
        if k in SMOKE_IDS:
          continue
        if k in sdone:
          dup.add(k)
        sdone[k] = (site, v)
      for k in (st['busy'] if site == SITE else _outstanding(st)):
        if k in SMOKE_IDS:
          continue
        if k in sbusy:
          dup.add(k)
        sbusy[k] = site
    dup |= {k for k in sdone.keys() & sbusy.keys() if sdone[k][0] != sbusy[k]}   # collected at one site, running at another
  except (ValueError, AttributeError, TypeError) as e:
    _ledger_problem(str(e))
    return None
  if dup:
    _ledger_problem(f'shared job(s) collected or outstanding at two sites: {sorted(dup)[:5]}')
    return None
  _ledger_problem(None)
  return sdone, sbusy


def area_regions(area, sdone, sbusy):
  """Regions that hold any gen job of `area` (done or outstanding): an area's parts are all generated in one region, so
  its score job reads them from that region's bucket only."""
  ids = [gen_id(area, k) for k in range(PARTS[area])]
  return {PEERS[s]['region'] for i in ids for s in ((sdone[i][0],) if i in sdone else ()) + ((sbusy[i],) if i in sbusy else ())}


def ready_jobs(done, busy=()):
  """Nothing while the current protocol fails the suite's checks (protocol_current). Otherwise this site's smoke jobs
  first; an area's jobs only once this site's own gate (GATE) is collected; then, over the shared ledger (shared_view:
  every site's done and outstanding gen and score jobs), a score job once every part of its area is collected in this
  region's outputs; the gen jobs of areas this region already holds; then those of areas no region holds yet, strictly in
  this site's AREA_ORDER (an unheld area whose gate is still closed here holds back the unheld areas after it, so europe
  never starts single-image while its ERQA and BLINK smoke jobs run). An area another region holds is never offered here.
  Nothing shared while another site's state is unreadable. The launcher leaves out this site's outstanding and done jobs."""
  if not protocol_current()[0]:
    return []
  done = mine(done)
  out = [j for j in smoke_jobs() if j['job_id'] not in done]
  view = shared_view(done, busy)
  if view is None:
    return out
  sdone, sbusy = view
  scores, held, fresh = [], [], []
  ordered = True   # fresh areas strictly in AREA_ORDER: an unheld area still gated here holds back the fresh ones after it
  for area in AREA_ORDER.get(SITE, AREAS):
    regions = area_regions(area, sdone, sbusy)
    if regions - {REGION}:
      continue
    if not all(s in done for s in GATE[area]):
      ordered = ordered and bool(regions)
      continue
    if not regions and not ordered:
      continue
    ids = [gen_id(area, k) for k in range(PARTS[area])]
    sid = score_id(area)
    if (sid not in sdone and sid not in sbusy and all(i in sdone for i in ids)
        and all(str(sdone[i][1].get('prefix', '')).startswith(f'{OUT_PREFIX}/') for i in ids)):
      scores.append(score_job(area, {i: sdone[i][1] for i in ids}))
    (held if regions else fresh).extend(gen_job(area, k) for k in range(PARTS[area]) if ids[k] not in sdone and ids[k] not in sbusy)
  return out + scores + held + fresh


def complete(done, busy=()):
  """Every gen and score job collected at some site (this site's smoke is not needed: another site may have done it all).
  `busy`: this site's outstanding jobs (the launcher passes them), so a job collected elsewhere and outstanding here is a
  duplicate (shared_view None) and nothing completes."""
  view = shared_view(done, busy)
  return view is not None and all(i in view[0] for i in shared_ids())


def ledger_status(done, busy=()):
  """The shared ledger's progress for the status file: done and outstanding per site, and the region holding each area
  (`busy`: this site's outstanding jobs, so a duplicate with one of them shows as the problem it is)."""
  view = shared_view(done, busy)
  if view is None:
    return dict(problem=_LEDGER['problem'])
  sdone, sbusy = view
  by, out = {}, {}
  for _, (s, _) in sdone.items():
    by[s] = by.get(s, 0) + 1
  for _, s in sbusy.items():
    out[s] = out.get(s, 0) + 1
  return dict(done=len(sdone), total=len(shared_ids()), done_by_site=by, outstanding_by_site=out,
              areas={a: sorted(area_regions(a, sdone, sbusy)) for a in AREAS},
              scored={a: sdone[score_id(a)][0] for a in AREAS if score_id(a) in sdone})


# ---------------------------------------------------------------------------------------------------------------- checks
def _need(cond, job, what):
  if not cond:
    raise ValueError(f'{job["job_id"]}: {what}')


def _engine_checks(job, s):
  _need(s.get('protocol_sha256') == PROTOCOL_SHA, job, f'ran under protocol {str(s.get("protocol_sha256"))[:12]}, not {PROTOCOL_SHA[:12]}')
  _need(s.get('loaded_class') == NATIVE and s.get('multimodal') is True, job, f'engine loaded {s.get("loaded_class")} (multimodal {s.get("multimodal")})')
  _need(s.get('soft_tokens') == [SOFT_TOKENS], job, f'soft tokens per image {s.get("soft_tokens")}, want [{SOFT_TOKENS}]')
  ev = s.get('image_evidence') or []
  _need(ev and all(e.get('consumed') is True for e in ev), job, f'image evidence not consumed: {ev}')
  _need(s.get('model_pin_sha256') == PROTOCOL['files']['snapshot.json']['sha256'], job, 'not the pinned base snapshot')
  eng = s.get('engine') or {}
  lay = s.get('layout') or {}
  want = expected_layout(lay.get('launcher'), lay.get('launcher_group'))   # every placement field as group_config gives it
  _need(want is not None and (str(lay.get('chip_group')), lay.get('visual'), lay.get('chips'), lay.get('host', 0)) == want
        and s.get('session_group', lay.get('launcher_group')) == lay.get('launcher_group'), job,
        f'layout {lay} (worker group {s.get("session_group")}): launcher layout {lay.get("launcher")} group '
        f'{lay.get("launcher_group")} on site {SITE} runs {want}')
  cg = str(lay.get('chip_group'))   # the engine's chip group, its chips and its TP must be one of this site's, together
  groups = PROTOCOL['layouts']['base_eval']['chip_groups']
  want_tp = chip_group_tp(cg) if cg in groups else None
  _need(cg in site_chip_groups() and lay.get('chips') == groups[cg]['TPU_VISIBLE_CHIPS'], job,
        f'layout chip group {lay.get("chip_group")} on chips {lay.get("chips")}: site {SITE} runs chip groups {sorted(site_chip_groups())}')
  _need(eng.get('tensor_parallel_size') == want_tp and eng.get('max_num_seqs') in SEQS_LADDER, job,
        f'engine {eng} (chip group {lay.get("chip_group")} runs TP{want_tp})')
  names, chips, hosts = site_layouts()
  _need(lay.get('site', DEFAULT_SITE) == SITE and lay.get('visual') in names and lay.get('chips') in chips
        and lay.get('host', 0) in range(hosts), job, f'layout {lay} (site {SITE} runs {names} on chips {sorted(chips)} of {hosts} host(s))')


def _files_check(job, s, names):
  files = s.get('files') or {}
  _need(sorted(files) == sorted(names) and all(len(str(v)) == 64 for v in files.values()), job, f'files {sorted(files)}')
  area = 'smoke' if job['op'].startswith('smoke') else job['area']
  kind = 'smoke' if area == 'smoke' else 'score' if job['op'].endswith('score') else 'gen'
  _need(s.get('prefix') == f'{OUT_PREFIX}/{area}/{kind}/{job["job_id"]}-{job["lease"]}', job, f'prefix {s.get("prefix")}')


VSCORE_KEYS = ('bench', 'metric', 'correct', 'n', 'acc', 'se', 'trunc', 'tokens_mean', 'no_box', 'valid', 'guessed', 'capped')


def _vscore(job, s, want):
  """{bench: parsed VSCORE} with each benchmark of `want` ({bench: n}) present exactly once with that n and every field
  of vscore.summarize's line, its numbers parseable."""
  lines = s.get('vscore') or []
  benches = [v.get('bench') for v in lines]
  _need(sorted(benches) == sorted(want) and len(set(benches)) == len(benches), job, f'VSCORE lines for {benches}, want {sorted(want)}')
  for v in lines:
    _need(all(k in v for k in VSCORE_KEYS), job, f'{v.get("bench")}: VSCORE line without {[k for k in VSCORE_KEYS if k not in v]}')
    try:
      nums = [float(v['acc']), float(v['se'])]
      ok = (all(math.isfinite(x) and x >= 0 for x in nums) and all(re.fullmatch(r'\d+', str(v[k])) for k in ('tokens_mean', 'guessed', 'capped'))
            and all(re.fullmatch(r'\d+(\.\d+)?/\d+', str(v[k])) and int(str(v[k]).split('/')[1]) == v['n']
                    for k in ('correct', 'trunc', 'no_box', 'valid')))
    except (TypeError, ValueError):
      ok = False
    _need(ok, job, f'{v.get("bench")}: VSCORE numbers unreadable: {v}')
    _need(v['n'] == want[v['bench']], job, f'{v["bench"]}: {v["n"]} items scored, want {want[v["bench"]]}')
  return {v['bench']: v for v in lines}


GEN_FILES = dict(chart=['generations.jsonl', 'meta.json', 'vchart.json', 'image-evidence.json'],
                 vrun=['run.json', 'meta.json', 'generations.jsonl', 'image-evidence.json'])
KEEP = ('protocol_sha256', 'visual_protocol_sha256', 'prefix', 'files', 'summary_files', 'loaded_class', 'multimodal', 'soft_tokens', 'image_evidence', 'last_image',
        'engine', 'items', 'samples', 'per_benchmark', 'completion_tokens', 'truncated', 'capped', 'max_n_images', 'vscore', 'chart_line',
        'engine_ready_at', 'engine_finished_at', 'load_seconds', 'generate_seconds', 'model_pin_sha256', 'versions', 'session_group', 'layout')


def check(job, s):
  """Validates a collected result against its job; returns the record kept in done[job_id]; ValueError when wrong."""
  _need(s.get('op') == job['op'], job, f'result for op {s.get("op")}')
  op = job['op']
  if op == 'smoke_chart':
    _engine_checks(job, s)
    _files_check(job, s, GEN_FILES['chart'] + ['chartqa.summary.json', 'chartqa.scored.jsonl', 'summary.txt'])
    _need(s.get('items') == job['n'], job, f'{s.get("items")} ChartQA questions, want {job["n"]}')
    _vscore(job, s, {'chartqa': job['n']})
  elif op == 'smoke_vrun':
    _engine_checks(job, s)
    _files_check(job, s, GEN_FILES['vrun'] + ['summary.json', 'scores.jsonl'])
    want = {b: min(job['limit'], ITEMS[b]) for b in job['benchmarks']}
    _need(s.get('per_benchmark') == want, job, f'items {s.get("per_benchmark")}, want {want}')
    if job['multi_image']:
      _need(int(s.get('max_n_images') or 0) >= 2, job, f'no multi-image item was asked (max {s.get("max_n_images")} images)')
    _vscore(job, s, want)
  elif op == 'chart_gen':
    _engine_checks(job, s)
    _files_check(job, s, GEN_FILES['chart'])
    _need(s.get('per_benchmark') == {'chartqa': job['chartqa'], 'chart_dev': job['dev']}, job,
          f'items {s.get("per_benchmark")}, want chartqa {job["chartqa"]}, dev {job["dev"]}')
  elif op == 'vrun_gen':
    _engine_checks(job, s)
    _files_check(job, s, GEN_FILES['vrun'])
    _need(s.get('per_benchmark') == job['expected'], job, f'items {s.get("per_benchmark")}, want {job["expected"]}')
  elif op in ('chart_score', 'vrun_score'):
    _need(s.get('protocol_sha256') == PROTOCOL_SHA, job, 'scored under another protocol')
    _need(s.get('inputs') == [dict(job_id=i['job_id'], files=i['files']) for i in job['inputs']], job, 'scored other inputs than the collected parts')
    want = {b: ITEMS[b] for b in job['benchmarks']}
    _vscore(job, s, want)
    names = (['chartqa.summary.json', 'dev.summary.json', 'chartqa.scored.jsonl', 'dev.scored.jsonl', 'summary.txt', 'chart-eval.json']
             if op == 'chart_score' else ['summary.json', 'scores.jsonl'])
    _files_check(job, s, names)
    _need(sorted(s.get('summary_files') or []) == sorted(n for n in names if not n.endswith('.jsonl')), job, 'summary files')
    if op == 'chart_score':   # the line the checkpoint auto-eval records (ceval_tasks.py tokens), over every question
      line = str(s.get('chart_line', ''))
      _need(line.startswith('CHART ') and re.search(rf' dev=\d+/{ITEMS["chart_dev"]} ', line + ' ')
            and re.search(rf' chartqa=\d+/{ITEMS["chartqa"]} ', line + ' ') and f' visual_protocol={PROTOCOL_SHA[:12]}' in line + ' ',
            job, f'CHART line {line[:200]!r}')
      _need(s.get('visual_protocol_sha256') == PROTOCOL_SHA, job, 'chart-eval.json names another visual protocol')
    # the attempts this score read (each part's prefix names its lease), kept with the record: the merged final names
    # the sites that generated them from these, not from whatever record the ledger holds later
    return dict({k: s.get(k) for k in KEEP if k in s}, inputs=[dict(job_id=i['job_id'], prefix=i['prefix'], files=i['files'])
                                                              for i in job['inputs']])
  else:
    raise ValueError(f'{job["job_id"]}: unknown op {op}')
  return {k: s.get(k) for k in KEEP if k in s}


# -------------------------------------------------------------------------------------------------------------- finalize
def finalize_input(done):
  """stdin of finalize.py: the collected attempt of each score job (its prefix and the sha256 of its summary files)."""
  done = mine(done)
  return json.dumps(dict(zone=ZONE, bucket=BUCKET, out_prefix=OUT_PREFIX, scores={score_id(a): dict(prefix=done[score_id(a)]['prefix'],
                                                                         files={n: done[score_id(a)]['files'][n] for n in done[score_id(a)]['summary_files']})
                                                        for a in AREAS}), sort_keys=True)


def finalize_command(src):
  return f'python3 {src}/visual/host/finalize.py'


def finalize(line, done):
  """FINAL line -> the result: the final copies must be the collected score attempts' summary files; every number comes
  from the collected score results (this run's records only)."""
  done = mine(done)
  word, _, rest = line.partition(' ')
  if word != 'FINAL':
    raise ValueError(f'finalize printed {line[:300]!r}')
  f = json.loads(rest)
  want = json.loads(finalize_input(done))
  if f.get('final_prefix') != f'{OUT_PREFIX}/final' or f.get('scores') != {k: v['files'] for k, v in want['scores'].items()}:
    raise ValueError(f'final copies {f.get("final_prefix")} {sorted(f.get("scores") or {})} are not the collected score attempts')
  bench = {}
  for a in AREAS:
    for v in done[score_id(a)]['vscore']:
      if not all(k in v for k in VSCORE_KEYS) or v['bench'] in bench:
        raise ValueError(f'{score_id(a)}: a VSCORE record without every field, or twice: {v}')
      bench[v['bench']] = v
  smoke = {i: dict(vscore=done[i].get('vscore'), max_n_images=done[i].get('max_n_images'), last_image=done[i].get('last_image'),
                   engine_ready_at=done[i].get('engine_ready_at'), engine_finished_at=done[i].get('engine_finished_at'), layout=done[i].get('layout'),
                   session=done[i].get('session'), group=done[i].get('group'))
           for i in SMOKE_IDS}
  split = two_engine_evidence(done)
  gens = [d for i, d in done.items() if i.startswith('gen-')]
  return dict(label=LABEL, model=f'{MANIFEST["model"]["repo"]}@{MANIFEST["model"]["revision"]}', manifest_sha256=MANIFEST_SHA,
              site=SITE, capacity=MANIFEST['capacity'], placement_named=MANIFEST.get('placement'),
              protocol=dict(name=PROTOCOL['name'], sha256=PROTOCOL_SHA, cserve_inputs_sha256=PROTOCOL['checkpoint_eval']['cserve_inputs_sha256']),
              benchmarks=bench, chart_line=done[score_id('chart')].get('chart_line'), smoke=smoke, results_prefix=f'{OUT_PREFIX}/final',
              generated_tokens=sum(int(d.get('completion_tokens') or 0) for d in gens),
              truncated=sum(int(d.get('truncated') or 0) for d in gens), capped=sum(int(d.get('capped') or 0) for d in gens),
              engines=sorted({json.dumps(d.get('engine'), sort_keys=True) for d in gens}),
              layouts=observed_layouts(done), two_engine_split=split)


def finalize_local(done, busy=()):
  """The final result on the controller (the launcher's shared-ledger finalize: no slice, no SSH, no bucket call): every
  number from the collected score records of the sites that scored each area (their VSCORE lines, checked by check()
  when collected), merged here; each benchmark names the site, region and bucket prefix of its score attempt and the
  sites that generated its parts. Smoke results, observed layouts and slices are listed per site. `busy`: this site's
  outstanding jobs, as for complete()."""
  view = shared_view(done, busy)
  if view is None:
    raise ValueError(f'the shared ledger cannot be read: {_LEDGER["problem"]}')
  sdone, _ = view
  missing = [i for i in shared_ids() if i not in sdone]
  if missing:
    raise ValueError(f'not complete: {missing[:5]}')
  states = peer_states()
  own = run_dir_of(MANIFEST_SHA) / 'supervisor-state.json'   # this site's slices as last saved (records come from `done`)
  states[SITE] = dict(json.loads(own.read_text()) if own.exists() else {}, done=mine(done))
  bench, chart_line = {}, None
  for a in AREAS:
    site, rec = sdone[score_id(a)]
    ids = [gen_id(a, k) for k in range(PARTS[a])]
    inputs = rec.get('inputs') or []
    if [i.get('job_id') for i in inputs] != ids:
      raise ValueError(f'{score_id(a)}: its record does not name the parts it read')
    gen_sites = {}
    for i in inputs:   # the part each score read is the ledger's record of that part (same attempt prefix and files)
      s, g = sdone[i['job_id']]
      if (g.get('prefix'), g.get('files')) != (i['prefix'], i['files']):
        raise ValueError(f'{score_id(a)} read {i["prefix"]}, the ledger holds {g.get("prefix")} for {i["job_id"]}')
      if PEERS[s]['region'] != PEERS[site]['region']:
        raise ValueError(f'{a}: part {i["job_id"]} in {PEERS[s]["region"]}, scored in {PEERS[site]["region"]}')
      gen_sites[s] = gen_sites.get(s, 0) + 1
    st_score = states.get(site) or {}
    pl = (st_score.get('placements') or {}).get(rec.get('session')) or {}
    where = dict(session=rec.get('session'), group=rec.get('group'), tpu=pl.get('tpu_name'), resource_id=pl.get('resource_id'),
                 layout=(pl.get('layout') or {}).get('name'))
    for v in rec.get('vscore') or []:
      if not all(k in v for k in VSCORE_KEYS) or v['bench'] in bench:
        raise ValueError(f'{score_id(a)}: a VSCORE record without every field, or twice: {v}')
      bench[v['bench']] = dict(v, area=a, site=site, region=PEERS[site]['region'], score_prefix=rec['prefix'], score_placement=where,
                               gen_sites=gen_sites)
    if a == 'chart':
      chart_line = rec.get('chart_line')
  want = {b for a in AREAS for b in AREA_BENCHMARKS[a]}
  if set(bench) != want:
    raise ValueError(f'benchmarks {sorted(bench)}, want {sorted(want)}')
  sites = {}
  used = set()   # (site, session) of every collected record
  for s, st in sorted(states.items()):
    sd = {k: v for k, v in (st.get('done') or {}).items() if isinstance(v, dict)}
    mine_shared = {k: v for k, v in sd.items() if k in sdone and sdone[k][0] == s}
    smoke = {i: dict(vscore=sd[i].get('vscore'), max_n_images=sd[i].get('max_n_images'), last_image=sd[i].get('last_image'),
                     engine_ready_at=sd[i].get('engine_ready_at'), engine_finished_at=sd[i].get('engine_finished_at'),
                     layout=sd[i].get('layout'), session=sd[i].get('session'), group=sd[i].get('group')) for i in SMOKE_IDS if i in sd}
    recs = {**{i: sd[i] for i in SMOKE_IDS if i in sd}, **mine_shared}
    if not recs:
      continue
    used |= {(s, d.get('session')) for d in recs.values()}
    pls = st.get('placements') or {}
    sites[s] = dict(manifest_sha256=PEERS[s]['manifest_sha'], region=PEERS[s]['region'], zone=PEERS[s]['zone'], smoke=smoke,
                    collected=len(mine_shared), layouts=observed_layouts(recs, PEERS[s]['multihost']),
                    two_engine_split=two_engine_evidence(recs),
                    placements=[dict(session=k, tpu=p.get('tpu_name'), resource_id=p.get('resource_id'), claimed_at=p.get('claimed_at'),
                                     closed_at=p.get('closed_at'), layout=(p.get('layout') or {}).get('name'))
                                for k, p in sorted(pls.items()) if (s, k) in used])
  gens = [v for k, (_, v) in sdone.items() if k.startswith('gen-')]
  placement = '+'.join(sorted({f'{s}:{lay}' for s, d in sites.items() for lay in d['layouts'].values()}))
  return dict(label=LABEL, model=f'{MANIFEST["model"]["repo"]}@{MANIFEST["model"]["revision"]}', work_key=WORK_KEY,
              manifests={s: i['manifest_sha'] for s, i in PEERS.items()},
              protocol=dict(name=PROTOCOL['name'], sha256=PROTOCOL_SHA, cserve_inputs_sha256=PROTOCOL['checkpoint_eval']['cserve_inputs_sha256']),
              benchmarks=bench, chart_line=chart_line, sites=sites,
              results_prefixes=sorted({PEERS[d['site']]['out_prefix'] for d in bench.values()}),
              generated_tokens=sum(int(d.get('completion_tokens') or 0) for d in gens),
              truncated=sum(int(d.get('truncated') or 0) for d in gens), capped=sum(int(d.get('capped') or 0) for d in gens),
              engines=sorted({json.dumps(d.get('engine'), sort_keys=True) for d in gens}),
              placement=f'{placement} ({PLACEMENT_NOTE})',
              placements=[dict(p, site=s) for s, d in sites.items() for p in d['placements']])


def engine_records(done):
  return [d for d in done.values() if isinstance(d.get('layout'), dict) and d.get('engine_ready_at')]


def _engine_key(d):
  """(host, chip group) of a collected engine result: where on the slice its engine ran (host 0 for results without one)."""
  return int(d['layout'].get('host', 0)), d['layout'].get('chip_group')


def observed_layouts(done, multihost=None):
  """{session: the layout that ran}, from where its results came, not what was configured (a chip group or host the
  launcher disabled leaves one engine). A v6e-8 site: 'tp8x1' for chip group all (one TP8 engine), else 'tp4x2' when both
  chip groups of that slice collected results, else 'tp4x1'. A multi-host site: 'tp4xhosts' when more than one host did, else 'tp4host<h>'. `multihost`: whose records
  these are (default: this site's)."""
  multihost = int(MANIFEST['capacity'].get('hosts', 1)) > 1 if multihost is None else multihost
  per = {}
  for d in engine_records(done):
    per.setdefault(d.get('session'), set()).add(_engine_key(d))
  out = {}
  for s, eng in sorted(per.items(), key=lambda kv: str(kv[0])):
    hosts = sorted({h for h, _ in eng})
    if multihost:
      out[s] = 'tp4xhosts' if len(hosts) > 1 else f'tp4host{hosts[0]}'
    else:
      out[s] = 'tp8x1' if any(str(g) == 'all' for _, g in eng) else 'tp4x2' if len(eng) > 1 else 'tp4x1'
  return out


def two_engine_evidence(done):
  """Pairs of jobs whose engines ran at the same time on one slice on different engines (another chip group, or another
  host), and the count: the two engines of a slice working side by side."""
  recs = sorted(((i, d) for i, d in done.items() if d in engine_records(done) and d.get('engine_finished_at')), key=lambda x: x[0])
  pairs = [(i, j) for n, (i, a) in enumerate(recs) for j, b in recs[n + 1:]
           if a.get('session') == b.get('session') and _engine_key(a) != _engine_key(b)
           and max(a['engine_ready_at'], b['engine_ready_at']) < min(a['engine_finished_at'], b['engine_finished_at'])]
  return dict(overlapping_pairs=len(pairs), example=pairs[:1])


def summary_line(r):
  def one(b, v):
    g = lambda k: v.get(k, '?')  # noqa: E731  (check() validated every field; never raise here: the launcher calls this unguarded)
    where = f' [{v["site"]}]' if v.get('site') else ''   # the site that scored it (finalize_local)
    return (f'{b}{where} {g("correct")} = {g("acc")} +- {g("se")}% (trunc {g("trunc")}, valid {g("valid")}, no-box {g("no_box")}, '
            f'{g("tokens_mean")} tok)')
  return f'{r["label"]} visual protocol {r["protocol"]["sha256"][:12]}: ' + '; '.join(one(b, v) for b, v in r['benchmarks'].items())


_load(SITES[DEFAULT_SITE])   # importable without a launcher (tests, plan); configure(site) loads the site's manifest
