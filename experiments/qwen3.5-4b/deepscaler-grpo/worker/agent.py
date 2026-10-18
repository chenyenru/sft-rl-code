from common import *
import sys,subprocess,signal,fcntl,socket
from checkpoint_policy import local_usable,LOCAL_ROOT
import jax_cache_sync
worker=int(sys.argv[1]);claim=json.loads((R/'claim.json').read_text())
lock=(R/'agent.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip();last=None
JAX_CACHE=T/'jax-cache/trainer';_bucket=[]
def cache_bucket():
 # No API call: client.bucket() is a handle; the coordinator already checked the bucket is in this region.
 if not _bucket:
  from google.cloud import storage
  _bucket.append(storage.Client(project='vision-mix').bucket(json.loads((R/'imported.json').read_text())['bucket']))
 return _bucket[0]
log_start_offset=(R/'worker.log').stat().st_size if (R/'worker.log').exists() else 0

def idle():
 devices=[f'/dev/vfio/{i}' for i in range(4)];assert all(Path(x).is_char_device() for x in devices)
 result=subprocess.run(['sudo','-n','fuser',*devices],capture_output=True,text=True)
 if result.returncode!=1 or result.stdout.strip() or result.stderr.strip():raise RuntimeError('Devices are busy or could not be inspected')
def status(**kw):save(R/'worker-status.json',dict(run_id=claim['run_id'],worker=worker,boot_id=boot,wrapper_pid=os.getpid(),log_start_offset=log_start_offset,heartbeat_at=time.time(),**kw))
local_record=json.loads((R/'worker-local-checkpoint.json').read_text()) if (R/'worker-local-checkpoint.json').exists() else {}
for i in range(300):
 try:api('/ready',{'worker':worker,'boot_id':boot,'host':socket.gethostname(),'local_checkpoint':local_record if local_usable(LOCAL_ROOT,claim['run_id'],local_record) else None});break
 except Exception:status(phase='WAITING_FOR_COORDINATOR',exit_code=None);time.sleep(2)
else:raise RuntimeError('Coordinator unavailable')
while True:
 try:command=api('/command/'+str(worker))
 except Exception:status(phase='COORDINATOR_UNAVAILABLE',exit_code=None);time.sleep(5);continue
 if command['kind']=='complete':status(phase='COMPLETE',exit_code=0);break
 if command['kind']=='wait' or command['id']==last:time.sleep(2);continue
 idle();step=command['step'];kind=command['kind'];env=os.environ.copy()
 env.update(GRPO_WORKER=str(worker),PYTHONUNBUFFERED='1',JAX_PLATFORMS='tpu',MAXTEXT_ROOT=str(CODE.parents[3]/'third_party/maxtext'),NEW_MODEL_DESIGN='1',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONPATH=str(CODE))
 for key in ['TPU_PROCESS_BOUNDS','TPU_CHIPS_PER_PROCESS_BOUNDS','TPU_VISIBLE_CHIPS','TPU_PROCESS_ADDRESSES','CLOUD_TPU_TASK_ID','JAX_COORDINATOR_ADDRESS','JAX_PROCESS_COUNT','JAX_PROCESS_INDEX']:env.pop(key,None)
 if kind=='rollout':env.update(TPU_PROCESS_BOUNDS='1,1,1',TPU_CHIPS_PER_PROCESS_BOUNDS='2,2,1',TPU_VISIBLE_CHIPS='0,1,2,3',ENABLE_DISTRIBUTED_INIT='0')
 # Trainer programs are identical every step, but JAX writes persistent-cache entries only from process 0.
 # A gs:// cache dir cost a HEAD + list per lookup miss (~900 of each per update), so update.py uses a
 # host-local dir seeded from the regional bucket by manifest (jax_cache_sync.py: no listing, no steady-
 # state writes). vLLM keeps its own per-host cache (~/.cache/vllm/xla_cache), already a single process.
 cache_sync=None
 if kind=='update':
  env.update(JAX_COMPILATION_CACHE_DIR=str(JAX_CACHE))
  try:cache_sync=jax_cache_sync.sync_down(cache_bucket(),JAX_CACHE)
  except Exception as e:cache_sync=dict(error='sync_down: '+str(e)[:300])  # missing entries are compiled instead
  save(R/'jax-cache-sync.json',dict(step=step,at=time.time(),**{k:v for k,v in cache_sync.items() if k!='manifest'}))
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
 # Only process 0 writes cache entries, so only worker 0 publishes them; a failure is retried next step.
 if rc==0 and kind=='update' and worker==0 and 'manifest' in cache_sync:
  try:up=jax_cache_sync.sync_up(cache_bucket(),JAX_CACHE,cache_sync['manifest_generation'],cache_sync['manifest'])
  except Exception as e:up=dict(error='sync_up: '+str(e)[:300])
  save(R/'jax-cache-sync.json',dict(json.loads((R/'jax-cache-sync.json').read_text()),up=up,up_at=time.time()))
 response=dict(worker=worker,step=step,kind=kind,exit_code=rc,command=command['id'])
 if rc==0 and kind=='update':response['update']=json.loads((R/f'step-{step:05d}'/'update.json').read_text())
 api('/result',response);status(phase='PHASE_COMPLETE' if rc==0 else 'FAILED',exit_code=rc,command=command['id']);last=command['id']
 if rc:break
