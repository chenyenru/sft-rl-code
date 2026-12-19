"""Write each site's manifest of the visual base eval: its fixed inputs (the launcher keys its run dir by the manifest's
sha256), and print each sha256. Offline: no network, no bucket.

    site          file                       where
    euw4-v6e8     manifest.json              europe-west4-a v6e-8, outputs in gs://rebecca_europe_west4 (written before sites;
                                             its bytes are unchanged)
    use5-v5p16    manifest-use5-v5p16.json   us-east5-a v5p-16, 2 hosts x 4 chips, outputs in gs://rebecca_east5
    use5b-v6e8    manifest-use5b-v6e8.json   us-east5-b v6e-8, outputs in gs://rebecca_east5

The protocol is eval/visual_protocol.json as it is now, and only when it is current: build_visual_protocol.py must
rebuild exactly these bytes (every file it names unchanged), or this refuses. Every manifest records the same protocol
sha256, and the protocol with every file it names is frozen once under staged/<sha12>/ (freeze()); the suite stages that
copy. A rebuilt protocol needs new manifests (new run dirs) before the suite takes new work again.

    python3 make_manifest.py           write every site's manifest, print each sha256
    python3 make_manifest.py --check   rebuild in memory and compare with the files
"""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
PROTOCOL_PATH = EXP / 'eval' / 'visual_protocol.json'
REPO = EXP.parents[2]
MATH_MODEL_DIR = '/home/rebecca/g426b-base-eval/models/gemma-4-26B-A4B-24548b62aa02'   # base-eval/math's host path


def sha(b):
  return hashlib.sha256(b).hexdigest()


def current_protocol():
  """(protocol dict, sha256, bytes) of eval/visual_protocol.json, or SystemExit when build_visual_protocol.py would write
  other bytes (a file it names changed since)."""
  sys.path.insert(0, str(EXP / 'eval'))
  import build_visual_protocol as bvp  # pylint: disable=import-outside-toplevel,import-error
  raw = PROTOCOL_PATH.read_bytes()
  if bvp.render(bvp.build()).encode() != raw:
    raise SystemExit('eval/visual_protocol.json is not current (build_visual_protocol.py --check shows how): rebuild and '
                     'review it first')
  return json.loads(raw), sha(raw), raw


def build(current=None):
  protocol, psha, _ = current or current_protocol()
  b = protocol['benchmarks']
  return dict(
      schema='g426b-base-eval-visual-v1', created='2026-12-07', label='gemma-4-26B-A4B-base',
      decided=dict(
          task='user 2026-12-07: "i want europe v6e-8 i have available to be running base eval for math and visual reasoning chart and spatial"',
          consistency='user 2026-12-07 (relayed): "make sure the system prompt and evaluatoin setting are consistent to how we evaluate the '
                      'checkpoints": eval/visual_protocol.json, the chart path through chart-sft\'s own scripts, unmodified',
          priority='user 2026-12-07 (relayed): "can math science code start running first? since visual seems to need more time": '
                   'PRIORITY visual, smoke first and gated'),
      protocol=dict(path=PROTOCOL_PATH.relative_to(REPO).as_posix(), sha256=psha, name=protocol['name'],
                    frozen=f'base-eval/visual/staged/{psha[:12]}',
                    files={n: f['sha256'] for n, f in protocol['files'].items()},
                    runtime_files={n: f['sha256'] for n, f in protocol['runtime_files'].items()}),
      model=dict(repo=protocol['model']['base']['repo'], revision=protocol['model']['base']['revision'],
                 dir=MATH_MODEL_DIR, bytes=json.loads((EXP / 'stage0-dev' / 'snapshot-24548b62.json').read_text())['bytes'],
                 download=('only where the dir lacks a pinned file: huggingface_hub.snapshot_download(token=False, implicit tokens '
                           'off) into the same dir base-eval/math uses, so either suite reuses the other\'s copy; then every pinned file '
                           'hashed (vtasks.py verify-model)')),
      layout=dict(accelerator='v6e-8', name='tp4x2', groups=[[0, 1, 2, 3], [4, 5, 6, 7]], tensor_parallel_size=4),
      engine=dict(max_num_seqs_ladder=[protocol['engine']['max_num_seqs']],
                  note='the protocol\'s max_num_seqs only: vrun.py has no override and the auto-eval runs 16; an engine-start out '
                       'of memory stops the group (a person decides)'),
      jobs=dict(
          smoke=dict(chart=2 * protocol['smoke']['n_each'], single_limit=8, multi_limit=8, multi_pick='multi',
                     single=['chartqa_pro', 'infovqa_val', 'evochart', 'cv_bench', 'embspatial', 'game_qa_lite']),
          parts=dict(chart=16, single=64, blink=8, erqa=2),
          note=('parts chosen for at most about 230 items per job: 230 x 16,384 tokens at 300 tok/s per engine is about 3.5 h, '
                'under the launcher\'s 6 h job limit with the engine load; throughput is not measured yet')),
      items=dict(chartqa=b['chartqa']['items'], chart_dev=b['chart_dev']['items'],
                 **{n: b[n]['items'] for n in ('chartqa_pro', 'infovqa_val', 'evochart', 'cv_bench', 'embspatial', 'game_qa_lite', 'blink', 'erqa')}),
      runtime=dict(python='3.12.14 (uv)', build='the bundle (protocol runtime_files) unpacked as stage0-dev/host/setup.sh lays it out, then '
                   'tools/pipeline.sh setup-base setup-vllm', extra_packages=['math-verify[antlr4_9_3]==0.9.0', 'pyyaml', 'pyarrow', 'pillow', 'jinja2']),
      disk_gb=dict(runtime=25, data=3, dev_images=1, work=4, job_free=8,
                   note=('needed free beside what is already there (base-eval/math leaves about 61 GB on a VM it used: its venvs and the '
                         'model this suite reuses); the model\'s 49 GiB are added where it is absent; nothing is deleted. runtime: the '
                         'venv and uv\'s cache for MaxText [tpu-post-train], vLLM and tpu-inference, not measured')),
      capacity=dict(region='europe-west4', zone='europe-west4-a', accelerator='v6e-8', bucket='rebecca_europe_west4'),
      outputs=dict(bucket_prefix='gs://rebecca_europe_west4/gemma4-26b-a4b-vero-chart-spatial/base-eval/visual', hf='never'),
      host_base='/home/rebecca/g426b-base-eval-visual',
  )


USE5_TPU = 'rebecca-us-east5-a-v5p16-machine-1-r091-r130b3f995fb39baf37c8'
USE5_SLOT = 'olmo31-aime24-v5p16-x4-20260905-r1:3'


def build_use5_v5p16(current=None):
  """The us-east5-a v5p-16 site: the europe manifest's protocol, data, jobs and engine, with this site's capacity,
  bucket, layouts, placement and model dir. Nothing of base-eval/math is on these VMs: each host downloads the model
  itself (huggingface_hub, token=False) into this suite's own host base."""
  m = build(current)
  m.update(
      site='use5-v5p16',
      decided=dict(m['decided'],
                   task='user 2026-12-07 (relayed): "can you run visual reasoning eval on the base on it": the idle us-east5-a v5p-16 '
                        f'they named ({USE5_TPU}, slot {USE5_SLOT})',
                   sites=SITES_DECIDED),
      placement=dict(tpu_name=USE5_TPU, slot=USE5_SLOT, note='the slice the user named; claimed through Jobman by the launcher'),
      model=dict(m['model'], dir='/home/rebecca/g426b-base-eval-visual/models/gemma-4-26B-A4B-24548b62aa02',
                 download=('on each host, only where the dir lacks a pinned file: huggingface_hub.snapshot_download(token=False, '
                           'implicit tokens off) into this suite\'s host base (no base-eval/math copy on these VMs); then every pinned '
                           'file hashed (vtasks.py verify-model)')),
      layout=dict(accelerator='v5p-16', name='tp4xhosts', hosts=[0, 1], groups=[[0, 1, 2, 3], [0, 1, 2, 3]], tensor_parallel_size=4),
      # the launcher's layouts of this site (launcher/supervisor.py SITES), checked by suite.group_config: one TP4 engine per
      # host on that host's 4 chips with chip group 0's environment (stage0-dev common.sh S0_SPLIT_ENV); tp4host0 the fallback
      layouts={'tp4xhosts': dict(groups=[[0, 1, 2, 3], [0, 1, 2, 3]], hosts=[0, 1], tp=4),
               'tp4host0': dict(groups=[[0, 1, 2, 3]], hosts=[0], tp=4)},
      disk_gb=dict(m['disk_gb'], work=m['disk_gb']['job_free'] + 1,
                   note=('needed free on each host beside what is already there: the runtime, data, dev images and work here, plus '
                         'the model\'s 49 GiB where a pinned file is absent (always on a first setup: nothing of base-eval/math is on '
                         'these VMs), 87 GiB in all on a fresh host; nothing is deleted, too little fails the setup. work: the free '
                         'space every job requires (job_free) plus 1 GiB for df\'s rounding up, so a host that passes setup takes '
                         'jobs. runtime: the venv and uv\'s cache for MaxText [tpu-post-train], vLLM and tpu-inference, not measured')),
      capacity=dict(region='us-east5', zone='us-east5-a', accelerator='v5p-16', bucket='rebecca_east5', hosts=2, chips_per_host=4),
      outputs=dict(bucket_prefix='gs://rebecca_east5/gemma4-26b-a4b-vero-chart-spatial/base-eval/visual', hf='never'),
  )
  return m


def build_use5b_v6e8(current=None):
  """The us-east5-b v6e-8 site: the us-east5-a manifest's protocol, data, jobs, engine, model download and outputs prefix
  (one region, one bucket), on a v6e-8 as one TP8 engine over all 8 chips (launcher layout tp8x1, the protocol's chip
  group all; every TP4 engine of this model on 4 v6e chips ran out of HBM at start-up). Any free v6e-8 of the zone; the
  launcher leaves free slots to waiting OLMicro eval drivers."""
  m = build_use5_v5p16(current)
  del m['placement']
  m.update(
      site='use5b-v6e8',
      decided=dict(m['decided'], task='user 2026-12-08 (relayed): "Yes, use v6e-8s": free us-east5-b v6e-8s, leaving one to each '
                                      'waiting OLMicro eval driver',
                   layout='user 2026-12-13 in the TP8 base-eval session: "Approve TP8 change (Recommended)": one TP8 engine '
                          'over all 8 chips of the v6e-8 (protocol chip group all)'),
      layout=dict(accelerator='v6e-8', name='tp8x1', groups=[[0, 1, 2, 3, 4, 5, 6, 7]], tensor_parallel_size=8, chip_group='all'),
      # the launcher's tp8x1 of this site (launcher/supervisor.py SITES), checked by suite.group_config: chip group all, TP8
      layouts={'tp8x1': dict(groups=[[0, 1, 2, 3, 4, 5, 6, 7]], hosts=[0], tp=8, chip_group='all')},
      disk_gb=dict(m['disk_gb'], note=m['disk_gb']['note'].replace('on each host', 'on the VM')),
      capacity=dict(region='us-east5', zone='us-east5-b', accelerator='v6e-8', bucket='rebecca_east5', hosts=1, chips_per_host=8),
  )
  return m


# the relayed user decision behind one ledger over every site; no region is named, so each manifest names only its own
SITES_DECIDED = ('user 2026-12-08 (relayed): "Yes, use v6e-8s": the visual eval also runs on free v6e-8s; one job ledger '
                 'across this suite\'s sites (suite.py), split by job, no job run twice, outputs in each site\'s own bucket, '
                 'summary lines merged on the controller')
# site -> (manifest file, builder); suite.py SITES names the same files
SITES = {'euw4-v6e8': ('manifest.json', build), 'use5-v5p16': ('manifest-use5-v5p16.json', build_use5_v5p16),
         'use5b-v6e8': ('manifest-use5b-v6e8.json', build_use5b_v6e8)}


def render(m):
  return (json.dumps(m, indent=1, sort_keys=True) + '\n').encode()


def freeze(protocol, raw):
  """staged/<protocol sha12>/: the protocol and every file and runtime bundle file it names, at their staged names,
  copied now and checked by sha256. The suite stages from this copy, never from the working tree, so later edits (a chart-sft fix, a protocol
  rebuild) cannot change what a run with this manifest stages, and its supervisor can always be restarted or released.
  An existing copy is kept when every file matches; a differing one is an error."""
  out = HERE / 'staged' / sha(raw)[:12]
  want = {n: (REPO / f['source'], f['sha256']) for n, f in {**protocol['files'], **protocol['runtime_files']}.items()}
  want['protocol/visual_protocol.json'] = (None, sha(raw))
  for name, (src, digest) in sorted(want.items()):
    dst = out / name
    if dst.exists():
      if sha(dst.read_bytes()) != digest:
        raise SystemExit(f'{dst} exists with other bytes than the protocol names')
      continue
    b = raw if src is None else src.read_bytes()   # the protocol: the bytes read once (current_protocol)
    if sha(b) != digest:
      raise SystemExit(f'{src} changed while freezing')
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f'.{dst.name}.tmp')
    tmp.write_bytes(b)
    tmp.replace(dst)
  return out


def main():
  current = current_protocol()          # one reading of the protocol for every manifest and the frozen copy
  bodies = {HERE / name: render(fn(current)) for name, fn in SITES.values()}
  if '--check' in sys.argv:
    bad = 0
    for path, body in bodies.items():
      same = path.exists() and path.read_bytes() == body
      bad += not same
      print(f'{path.name} {"matches" if same else "DIFFERS"}')
    return 1 if bad else 0
  frozen = freeze(current[0], current[2])
  for path, body in bodies.items():
    tmp = path.with_name(f'.{path.name}.tmp')
    tmp.write_bytes(body)
    tmp.replace(path)
    print(f'{path.name} {sha(body)} frozen={frozen.relative_to(HERE)}')
  return 0


if __name__ == '__main__':
  sys.exit(main())
