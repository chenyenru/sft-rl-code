"""Resident phase runner: one long-lived process per host keeps the trainer (FP32 masters and Adam moments on
the whole slice) and a vLLM engine on this host's chips for the whole placement, instead of a new process,
JAX runtime, compilation and full-state handoff for every phase. The coordinator protocol is unchanged.

Per step: rollout on the local engine (no cross-host programs); update on the slice; then every host
refreshes its engine from the new masters device to device. Durable state is the bucket checkpoint every
BUCKET_INTERVAL steps; a failure ends this process and the supervisor resumes from the latest commit."""
import traceback
from common import *
import jax
from rollout import Engine
from trainer import Trainer
from update import commit

worker=int(os.environ['GRPO_WORKER']);claim=json.loads((R/'claim.json').read_text())
jax.distributed.initialize(coordinator_address=claim['coordinator']+':25000',num_processes=placement()['workers'],process_id=worker,initialization_timeout=300)
p=config();state=api('/state');step=state['step'];work=R/f'step-{step:05d}'
trainer=Trainer(p,state,claim,step,work)
# The engine starts from the same BF16 checkpoint the trainer loaded (bitwise the cast of its masters);
# later steps take weights only from the trainer.
engine=Engine(p,state['weights'],step,worker,resident=True)
last=None
while True:
 try:command=api('/command/'+str(worker))
 except Exception:time.sleep(5);continue
 if command['kind']=='complete':phase('COMPLETE');break
 if command['kind']=='wait' or command['id']==last:time.sleep(2);continue
 step=command['step'];kind=command['kind'];work=R/f'step-{step:05d}'
 try:
  if kind=='rollout':engine.run(step)
  else:
   batch=api('/batch/'+str(worker));state=api('/state');save(work/'batch.json',batch)
   engine.release()
   record=trainer.update(step,state,batch,work,worker)
   # No worker-local snapshot: the next step continues from the resident state.
   commit(trainer,p,step,state,batch,record,work,claim,local=False)
   phase('ENGINE_SYNC',optimizer_step=step+1)
   synced=engine.sync(trainer.params)
   phase('ENGINE_SYNCED',optimizer_step=step+1,weights=synced)
   phase('UPDATE_SAVED',optimizer_step=step+1)
  rc=0
 except Exception:
  traceback.print_exc();rc=1
 response=dict(worker=worker,step=step,kind=kind,exit_code=rc,command=command['id'])
 if rc==0 and kind=='update':response['update']=json.loads((work/'update.json').read_text())
 api('/result',response);last=command['id']
 if rc:os._exit(1)  # peers may be blocked in a collective; the supervisor restarts the placement
jax.distributed.shutdown()
os._exit(0)
