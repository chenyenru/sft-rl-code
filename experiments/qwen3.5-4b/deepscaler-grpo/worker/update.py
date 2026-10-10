"""Process-separated update phase: build the Trainer, take one optimizer step, hand the full state to
the next process through a worker-local snapshot, and commit (bucket every BUCKET_INTERVAL steps)."""
import sys
from common import *
import jax
from jax.experimental import multihost_utils
from checkpoint_policy import bucket_due
from trainer import Trainer

def commit(trainer,p,step,state,batch,record,work,claim,local):
 """Write the step's checkpoint(s) and records; every host returns only after all hosts committed."""
 save(work/'update-pending.json',record)
 phase('CHECKPOINT_SAVING',optimizer_step=step,computed_optimizer_step=step+1)
 if local:trainer.save_local(state['next_checkpoint'],claim['run_id'])
 record['bucket_checkpoint']=bucket_due(step+1)
 if record['bucket_checkpoint']:
  phase('BUCKET_CHECKPOINT_SAVING',optimizer_step=step,computed_optimizer_step=step+1)
  trainer.save_bucket(state['next_bucket_checkpoint'])
 if local:
  local_record=dict(step=step+1,weights=state['next_checkpoint']+'/weights',training=state['next_checkpoint']+'/training',next_cursor=batch['next_cursor'],protocol_hash=p['protocol_hash'],dataset_revision=p['dataset_revision'],seed=p['seed'],update=record,at=time.time(),run_id=claim['run_id'])
  save(Path(state['next_checkpoint'])/'COMMITTED.json',local_record)
  save(R/'worker-local-checkpoint.json',local_record)
 multihost_utils.sync_global_devices('checkpoint-complete-'+str(step+1))
 record['at']=time.time();save(work/'update.json',record)
 save(R/'worker-latest-update.json',dict(optimizer_step=step+1,at=record['at'],protocol_hash=p['protocol_hash']))
 phase('UPDATE_SAVED',optimizer_step=step+1)

if __name__=='__main__':
 step=int(sys.argv[1]);p=config();work=R/f'step-{step:05d}'
 worker=int(os.environ['GRPO_WORKER']); batch=api('/batch/'+str(worker)); state=api('/state');save(work/'batch.json',batch)
 claim=json.loads((R/'claim.json').read_text());jax.distributed.initialize(coordinator_address=claim['coordinator']+':25000',num_processes=placement()["workers"],process_id=worker,initialization_timeout=300)
 trainer=Trainer(p,state,claim,step,work)
 record=trainer.update(step,state,batch,work,worker)
 commit(trainer,p,step,state,batch,record,work,claim,local=True)
 jax.distributed.shutdown()
