from common import *
import sys,subprocess,signal,fcntl,socket
from checkpoint_policy import local_usable,LOCAL_ROOT
worker=int(sys.argv[1]);claim=json.loads((R/'claim.json').read_text())
lock=(R/'agent.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip();last=None
log_start_offset=(R/'worker.log').stat().st_size if (R/'worker.log').exists() else 0

# Single-host multi-process placements (tools/resident_smoke.py): this agent's TPU process env and chips.
SPLIT=json.loads(os.environ.get('GRPO_TPU_SPLIT','{}'))
def idle():
 chips=[int(c) for c in SPLIT['TPU_VISIBLE_CHIPS'].split(',')] if SPLIT else range(4)
 devices=[f'/dev/vfio/{i}' for i in chips];assert all(Path(x).is_char_device() for x in devices)
 result=subprocess.run(['sudo','-n','fuser',*devices],capture_output=True,text=True)
 if result.returncode!=1 or result.stdout.strip() or result.stderr.strip():raise RuntimeError('Devices are busy or could not be inspected')
def status(**kw):save(R/'worker-status.json',dict(run_id=claim['run_id'],worker=worker,boot_id=boot,wrapper_pid=os.getpid(),log_start_offset=log_start_offset,heartbeat_at=time.time(),**kw))
local_record=json.loads((R/'worker-local-checkpoint.json').read_text()) if (R/'worker-local-checkpoint.json').exists() else {}
for i in range(300):
 try:api('/ready',{'worker':worker,'boot_id':boot,'host':socket.gethostname(),'local_checkpoint':local_record if local_usable(LOCAL_ROOT,claim['run_id'],local_record) else None});break
 except Exception:status(phase='WAITING_FOR_COORDINATOR',exit_code=None);time.sleep(2)
else:raise RuntimeError('Coordinator unavailable')
def base_env():
 env=os.environ.copy()
 env.update(GRPO_WORKER=str(worker),PYTHONUNBUFFERED='1',JAX_PLATFORMS='tpu',MAXTEXT_ROOT=str(CODE.parents[3]/'third_party/maxtext'),NEW_MODEL_DESIGN='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(CODE))
 for key in ['TPU_PROCESS_BOUNDS','TPU_CHIPS_PER_PROCESS_BOUNDS','TPU_VISIBLE_CHIPS','TPU_PROCESS_ADDRESSES','CLOUD_TPU_TASK_ID','JAX_COORDINATOR_ADDRESS','JAX_PROCESS_COUNT','JAX_PROCESS_INDEX']:env.pop(key,None)
 env.update(SPLIT)
 return env
def trainer_cache():
 # Trainer programs are identical every step. JAX writes persistent-cache entries only from process 0,
 # so the cache is shared in the run's regional bucket for all hosts to read (create-once objects, no
 # listing). vLLM keeps its own per-host cache (~/.cache/vllm/xla_cache), already a single process.
 return 'gs://'+json.loads((R/'imported.json').read_text())['bucket']+'/qwen35-deepscaler-grpo/jax-cache/trainer'
if placement().get('resident'):
 # One child for the whole placement (resident.py polls the coordinator itself); this wrapper only
 # heartbeats and reports. A child exit before 'complete' fails the placement for the supervisor.
 idle();env=base_env()
 # The engine runs in this process (not an EngineCore subprocess) so the trainer can refresh its weights.
 env.update(JAX_COMPILATION_CACHE_DIR=trainer_cache(),VLLM_XLA_CACHE_PATH=trainer_cache(),VLLM_ENABLE_V1_MULTIPROCESSING='0')
 with (R/'worker.log').open('ab',buffering=0) as log:
  child=subprocess.Popen([str(T/'venv/bin/python'),'-u',str(CODE/'resident.py')],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  while child.poll() is None:
   progress=json.loads((R/'progress.json').read_text()) if (R/'progress.json').exists() else {}
   status(phase=progress.get('phase','RESIDENT'),progress=progress,child_pid=child.pid,exit_code=None);time.sleep(5)
 rc=child.returncode
 try:os.killpg(child.pid,signal.SIGTERM)
 except ProcessLookupError:pass
 status(phase='COMPLETE' if rc==0 else 'FAILED',exit_code=rc)
 sys.exit(rc)
while True:
 try:command=api('/command/'+str(worker))
 except Exception:status(phase='COORDINATOR_UNAVAILABLE',exit_code=None);time.sleep(5);continue
 if command['kind']=='complete':status(phase='COMPLETE',exit_code=0);break
 if command['kind']=='wait' or command['id']==last:time.sleep(2);continue
 idle();step=command['step'];kind=command['kind'];env=base_env()
 if kind=='rollout':env.update(TPU_PROCESS_BOUNDS='1,1,1',TPU_CHIPS_PER_PROCESS_BOUNDS='2,2,1',TPU_VISIBLE_CHIPS='0,1,2,3',ENABLE_DISTRIBUTED_INIT='0')
 if kind=='update':env.update(JAX_COMPILATION_CACHE_DIR=trainer_cache())
 script='generate.py' if kind=='rollout' else 'update.py'
 with (R/'worker.log').open('ab',buffering=0) as log:
  child=subprocess.Popen([str(T/'venv/bin/python'),'-u',str(CODE/script),str(step)],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  while child.poll() is None:
   progress=json.loads((R/'progress.json').read_text()) if (R/'progress.json').exists() else {}
   status(phase=progress.get('phase',kind.upper()),progress=progress,child_pid=child.pid,exit_code=None,command=command['id']);time.sleep(5)
  rc=child.returncode
  try:os.killpg(child.pid,signal.SIGTERM)
  except ProcessLookupError:pass
 for retry in range(30):
  try:idle();break
  except RuntimeError:time.sleep(1)
 else:raise RuntimeError('Own phase left devices busy')
 response=dict(worker=worker,step=step,kind=kind,exit_code=rc,command=command['id'])
 if rc==0 and kind=='update':response['update']=json.loads((R/f'step-{step:05d}'/'update.json').read_text())
 api('/result',response);status(phase='PHASE_COMPLETE' if rc==0 else 'FAILED',exit_code=rc,command=command['id']);last=command['id']
 if rc:break
