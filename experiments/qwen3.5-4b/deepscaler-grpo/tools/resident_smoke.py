"""Resident-mode smoke test on one idle single-host slice (e.g. a v6e-8), split into two 4-chip JAX processes.

It exercises what changes between process-separated and resident mode: the in-process vLLM engine pinned
to each process's local chips inside the multi-process JAX runtime, the KV cap, the device-to-device
weight sync after every update (checked by the sampler/learner logprob guards on the next update), the
per-rollout sampler RNG reset, and the multi-step loop. Full-scale memory is not tested: the staged copy
uses shorter sequences so two processes fit on 8 chips.

Nothing is registered in Jobman and nothing goes to a bucket: the model and data come from the public
pinned Hugging Face revisions, the converted checkpoint stays on the host, and bucket saves are disabled.

  tools/resident_smoke.py --tpu NAME --zone ZONE --bucket REGIONAL_BUCKET [--steps 3] [--stage-only]
"""
import argparse
import json
from pathlib import Path
import secrets
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import launch  # pylint: disable=wrong-import-position

TEST_LEN = dict(max_model_len=3072, max_new_tokens=1024)
CKPT_ROOT = launch.BASE + '/smoke-checkpoint'
SPLIT = [dict(TPU_PROCESS_BOUNDS='1,2,1', TPU_CHIPS_PER_PROCESS_BOUNDS='2,2,1', TPU_VISIBLE_CHIPS=chips,
              TPU_PROCESS_ADDRESSES='localhost:8476,localhost:8477', TPU_PROCESS_PORT=str(8476 + i),
              CLOUD_TPU_TASK_ID=str(i)) for i, chips in enumerate(['0,1,2,3', '4,5,6,7'])]


def patch_staged(src):
  """Test-only edits to the staged copy on the host (never committed)."""
  worker = f'{src}/{launch.WORKER_REL}'
  code = f'''
import json, pathlib
w = pathlib.Path({worker!r})
t = w / 'topology.py'; s = t.read_text()
s = s.replace("    raise ValueError(", "    if accelerator=='v6e-8':return dict(accelerator=accelerator,workers=2,devices=8,local_devices=4,data=1,fsdp=2,tensor=4,per_device_batch_size=1,rollout_groups=2,resident=True)\\n    raise ValueError(", 1)
t.write_text(s)
p = json.loads((w / 'protocol.json').read_text()); L, N = {TEST_LEN['max_model_len']}, {TEST_LEN['max_new_tokens']}
p.update(max_model_len=L, max_new_tokens=N); p['sampling']['max_tokens'] = N
p['engine']['max_model_len'] = L; p['trainer']['max_target_length'] = L
p['smoke_test'] = 'resident_smoke.py: shortened lengths, 2 processes x 4 chips'
(w / 'protocol.json').write_text(json.dumps(p, indent=1, sort_keys=True))
print('PATCHED')
'''
  print(launch.ssh('python3 -c ' + launch.shlex.quote(code), worker=0).stdout.strip())


def convert(state):
  probe = launch.ssh(f'test -f {CKPT_ROOT}/0/items/_METADATA && echo EXISTS || echo MISSING', worker=0).stdout
  if 'EXISTS' in probe:
    return
  py = f'{launch.RUNTIME}/venv/bin/python'
  command = [py, '-m', 'maxtext.checkpoint_conversion.to_maxtext', 'src/maxtext/configs/base.yml',
             'model_name=qwen3.5-4b', 'scan_layers=false', f'base_output_directory={CKPT_ROOT}',
             'hardware=cpu', 'skip_jax_distributed_system=true', f'--hf_model_path={launch.BASE}/model',
             '--lazy_load_tensors=true', '--save_dtype=bfloat16']
  out, result = launch.tool_unit(state, 'smoke-convert', command, extra_env=dict(JAX_PLATFORMS='cpu'))
  print(result[-2000:])


def rundir(w):
  return launch.RUN if w == 0 else f'{launch.RUN}/w{w}'


def start(state, args, tpu_ip):
  src = state['src']; worker_dir = f'{src}/{launch.WORKER_REL}'; py = f'{launch.RUNTIME}/venv/bin/python'
  protocol = json.loads(launch.ssh(f'cat {worker_dir}/protocol.json', worker=0).stdout)
  run_id = 'smoke' + secrets.token_hex(8)
  claim = dict(run_id=run_id, claim_token=secrets.token_hex(16), coordinator='127.0.0.1', experiment_id='resident-smoke',
               resource_id=None, identity=dict(accelerator='v6e-8', tpu_name=args.tpu, zone=args.zone, node_id=None))
  imported = dict(step=0, weights=f'{CKPT_ROOT}/0/items', training=None, next_cursor=0, bucket=args.bucket,
                  prefix=f'qwen35-deepscaler-grpo/resident-smoke/{run_id}', protocol_hash=protocol['protocol_hash'],
                  dataset_revision=protocol['dataset_revision'], seed=protocol['seed'], run_id=run_id,
                  imported_at=time.time())
  payload = json.dumps(dict(claim=claim, imported=imported))
  script = (f'set -e; mkdir -p {launch.BASE}/archive; if test -d {launch.RUN}; then mv {launch.RUN} {launch.BASE}/archive/run-$(date +%s); fi; '
            f'mkdir -p {launch.RUN}; cd {launch.RUN}; python3 -c "import json,sys;q=json.load(sys.stdin);'
            f'json.dump(q[\'claim\'],open(\'claim.json\',\'w\'));json.dump(q[\'imported\'],open(\'imported.json\',\'w\'))"; '
            f'mkdir -p w1; cp claim.json imported.json w1/; '  # the second process's own run dir (agent lock, status)
            f'{py} {worker_dir}/ensure_handoff_storage.py | tail -1')
  print(launch.ssh(script, worker=0, stdin=payload).stdout.strip())
  env = dict(GRPO_BASE=launch.BASE, GRPO_RUN_DIR=launch.RUN, HOME='/home/rebecca', PYTHONUNBUFFERED='1',
             PYTHONPATH=worker_dir, WANDB_MODE='offline', WANDB_SILENT='true', GRPO_BUCKET_INTERVAL='100000')
  tag = run_id[-8:]
  print(launch.ssh(launch.systemd_run(f'qwen35-smoke-coordinator-{tag}', [py, '-u', f'{worker_dir}/broker.py'], env,
                                      f'{launch.RUN}/coordinator.log', launch.RUN), worker=0).stdout.strip())
  for w, split in enumerate(SPLIT):
    print(launch.ssh(launch.systemd_run(f'qwen35-smoke-agent-{tag}-w{w}', [py, '-u', f'{worker_dir}/agent.py', str(w)],
                                        dict(env, GRPO_TPU_SPLIT=json.dumps(split), GRPO_RUN_DIR=rundir(w)),
                                        f'{rundir(w)}/agent.log', rundir(w)), worker=0).stdout.strip())
  return run_id


def watch(args):
  """Report phases; ask the coordinator to stop after --steps commits."""
  stop_requested = False
  while True:
    probe = (f'cd {launch.RUN}; cat coordinator-status.json 2>/dev/null; echo; cat progress.json 2>/dev/null; echo; '
             f'systemctl list-units --plain --no-legend "qwen35-smoke-*" | wc -l')
    out = launch.ssh(probe, worker=0, check=False).stdout.strip().splitlines()
    try:
      coordinator = json.loads(out[0])
    except (IndexError, json.JSONDecodeError):
      coordinator = {}
    print(time.strftime('%H:%M:%S'), coordinator.get('phase'), coordinator.get('step'), (out[1] if len(out) > 1 else '')[:200],
          'units', out[-1] if out else '?', flush=True)
    step = coordinator.get('step')
    if not stop_requested and isinstance(step, int) and step >= args.steps - 1:
      launch.ssh(f'touch {launch.RUN}/stop-after-step', worker=0)
      stop_requested = True
    if coordinator.get('phase') in ('STOPPED_AT_CHECKPOINT_BOUNDARY', 'FAILED', 'COMPLETED') or (out and out[-1] == '0'):
      return coordinator
    time.sleep(30)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('--tpu', required=True)
  parser.add_argument('--zone', required=True)
  parser.add_argument('--bucket', required=True, help='a regional bucket in the TPU region (location check only)')
  parser.add_argument('--steps', type=int, default=3)
  parser.add_argument('--stage-only', action='store_true')
  parser.add_argument('--run-dir', default='/tmp/claude-1006/qwen35-resident-smoke')
  parser.add_argument('--tmp', default='/tmp')
  args = parser.parse_args()
  Path(args.run_dir).mkdir(parents=True, exist_ok=True)
  identity = dict(tpu_name=args.tpu, zone=args.zone, accelerator='v6e-8', resource_id=None)
  launch.node = lambda resource_id=None: identity  # the test slice, not a Jobman resource
  launch.HOSTS = 1
  state = launch.load_state(args)
  if state.get('bundle_key') != launch.bundle_key()[0] or state.get('staged_node') != args.tpu:
    launch.cmd_stage(args)  # replaces the staged source tree, so only when it changed
  launch.cmd_setup(args)
  state = launch.load_state(args)
  while True:
    status = launch.setup_status(state, identity)
    print(time.strftime('%H:%M:%S'), status, flush=True)
    if all(s.startswith('READY') for s in status):
      break
    if any(s.startswith('STOPPED') for s in status):
      raise SystemExit('setup failed')
    time.sleep(60)
  patch_staged(state['src'])
  convert(state)
  if args.stage_only:
    return
  if launch.devices_idle(identity) != ['IDLE']:
    raise SystemExit('test slice is busy')
  start(state, args, None)
  print(json.dumps(watch(args), indent=1)[:3000])


if __name__ == '__main__':
  main()
