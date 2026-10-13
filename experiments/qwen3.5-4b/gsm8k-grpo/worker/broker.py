from common import *
import threading,hmac,traceback,fcntl,subprocess
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlsplit
from google.cloud import storage
import urllib.request
from checkpoint_policy import bucket_due,local_path,LOCAL_ROOT,TOTAL_STEPS
from topology import GROUPS,COMPLETIONS,SEQUENCES
import budget_metrics

class BatchQueue:
 """The step's 32 prompts in data order (no group filtering, as in the Gemma run)."""
 def __init__(self,cursor):
  self.start=self.assign=cursor;self.stop=cursor+GROUPS;self.received={}
 def task(self):
  if len(self.received)==GROUPS:return {'done':True}
  if self.assign>=self.stop:return {'wait':True}
  cursor=self.assign;self.assign+=1;return {'cursor':cursor}
 def result(self,cursor,group):
  if cursor<self.start or cursor>=self.assign:raise ValueError('Unassigned cursor')
  if len(group['completions'])!=COMPLETIONS:raise ValueError('Logical group must contain %d completions'%COMPLETIONS)
  self.received.setdefault(cursor,group)
 @property
 def accepted(self):return [self.received[c] for c in range(self.start,self.stop) if c in self.received]
 @property
 def next_cursor(self):return self.stop

def rollout_metrics(groups):
 cs=[c for g in groups for c in g['completions']];n=len(cs);lens=[len(c['tokens']) for c in cs]
 out={'rewards/mean':sum(c['reward'] for c in cs)/n,'rewards/accuracy':sum(c['correct'] for c in cs)/n,
      'completions/mean_length':sum(lens)/n,'completions/max_length':max(lens),'completions/min_length':min(lens),
      'completions/truncated_fraction':sum(c['finish_reason']=='length' for c in cs)/n,
      'prompts/mean_length':sum(len(g['prompt']) for g in groups)/len(groups)}
 for name in ('match_format_exactly','match_format_approximately','check_numbers'):out['rewards/'+name]=sum(c[name] for c in cs)/n
 return out

claim=json.loads((R/'claim.json').read_text());p=config();lock=threading.RLock()
tracker=None;last_tracking_heartbeat=0.
state={'phase':'WAITING_FOR_WORKERS','step':0};ready={};results={};command={'id':'none','kind':'wait'};queue=None;batch=None;timings={}
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*a):pass
 def handle_request(self):
  if not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+claim['claim_token']):self.send_error(403);return
  try:
   path=urlsplit(self.path).path;payload={}
   if self.command=='POST':
    size=int(self.headers.get('Content-Length','0'))
    if not 0<=size<=64*1024**2:raise ValueError('Oversized request')
    payload=json.loads(self.rfile.read(size))
   with lock:
    if path=='/state':answer=dict(state)
    elif path=='/ready':ready[int(payload['worker'])]=payload;answer={'ok':True}
    elif path.startswith('/command/'):answer=dict(command)
    elif path=='/result':results[int(payload['worker'])]=payload;answer={'ok':True}
    elif path=='/task':
     if payload['step']!=state['step'] or queue is None:raise ValueError('Stale rollout')
     answer=queue.task()
    elif path=='/group':
     if payload['step']!=state['step'] or queue is None:raise ValueError('Stale rollout')
     queue.result(payload['cursor'],payload['group']);save(R/f"step-{state['step']:05d}"/f"group-{payload['cursor']:08d}.json",payload['group']);answer={'ok':True}
    elif path=='/batch':answer=batch
    elif path=='/timing':timings.setdefault((payload['step'],payload['kind']),{})[int(payload['worker'])]=payload['timing'];answer={'ok':True}
    else:raise ValueError('Unknown endpoint')
   raw=json.dumps(answer).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
  except Exception as e:
   self.send_error(409,type(e).__name__+': '+str(e)[:160])
 do_GET=handle_request;do_POST=handle_request

def record(phase_name,**kw):
 global last_tracking_heartbeat
 with lock:state.update(phase=phase_name,**kw)
 if tracker is not None and time.time()-last_tracking_heartbeat>=30:
  try:
   tracker.summary.update({'jobman/heartbeat_at':time.time(),'jobman/phase':phase_name,'jobman/last_completed_optimizer_step':state['step']})
   last_tracking_heartbeat=time.time()
  except Exception as exc:
   save(R/'wandb-tracking-error.json',dict(at=time.time(),error=str(exc)))
   last_tracking_heartbeat=time.time()
 save(R/'coordinator-status.json',dict(state,at=time.time(),run_id=claim['run_id'],workers_ready=len(ready)))
 print(phase_name,kw,flush=True)
def dispatch(kind,step):
 global command,results
 with lock:
  results={};command=dict(id=claim['run_id']+'-'+str(step)+'-'+kind,kind=kind,step=step)
 record(kind.upper(),optimizer_step=step)
 while True:
  with lock:current=dict(results)
  failures=[v for v in current.values() if v.get('exit_code')!=0]
  if failures:raise RuntimeError('Worker phase failed: '+json.dumps(failures))
  if len(current)==placement()["workers"]:return current
  time.sleep(5);record(kind.upper(),optimizer_step=step,workers_finished=len(current))

def main():
 global state,queue,batch,command,tracker
 broker_started=time.time()
 marker=(R/'broker.lock').open('a');fcntl.flock(marker,fcntl.LOCK_EX|fcntl.LOCK_NB)
 imported=json.loads((R/'imported.json').read_text());state.update(imported)
 prior=R/'latest-committed.json'
 if prior.exists():
  latest=json.loads(prior.read_text())
  if latest['step']<imported['step']:raise ValueError('Checkpoint rollback')
  state.update(latest)
 server=ThreadingHTTPServer(('0.0.0.0',18777),Handler);threading.Thread(target=server.serve_forever,daemon=True).start()
 deadline=time.time()+600
 while len(ready)!=placement()["workers"]:
  if time.time()>deadline:raise RuntimeError('Not all placement agents registered')
  time.sleep(2)
 # A local retry is safe only when all eight hosts have the same full state.
 local_records=[v.get('local_checkpoint') for v in ready.values()]
 if all(local_records) and all(v==local_records[0] or (v['step'],v['next_cursor'],v['training'],v['protocol_hash'])==(local_records[0]['step'],local_records[0]['next_cursor'],local_records[0]['training'],local_records[0]['protocol_hash']) for v in local_records):
  if local_records[0]['step']>=state['step']:state.update(local_records[0])
 import wandb
 # Offline on the TPU host; the controller supervisor syncs R/wandb, so no W&B credential is staged here.
 w=wandb.init(entity=p['tracking']['wandb_entity'],project=p['tracking']['wandb_project'],id=p['tracking']['wandb_run_prefix']+'-'+claim['run_id'][:8],name=p['tracking']['wandb_run_prefix']+'-'+claim['run_id'][:8],config=p,resume='allow',dir=str(R),mode='offline')
 tracker=w
 # Compute budget per optimizer step (gsm8k-budget-metrics-20261012): BUDGET_METRICS lines in coordinator.log,
 # R/budget-metrics.jsonl, the 'budget' block of coordinator-status.json, and W&B budget/* (own step axis).
 budget=budget_metrics.StepBudget(run_id=claim['run_id'],arm='rl',accelerator=placement()['accelerator'],chips=placement()['devices'],
                                  n_active=p['budget']['n_active'],output_dir=R,total_steps=TOTAL_STEPS,
                                  state_path=R/'budget-cumulative.json',wandb_module=wandb)
 budget.start_attempt(started_at=broker_started)
 # Recover the last completed metric if the previous tracker exited with it buffered.
 if state.get('update') and state['step']>=w.step:
  w.log({k:v for k,v in state['update'].items() if isinstance(v,(int,float))},step=state['step'],commit=True)
 save(R/'wandb.json',{'entity':p['tracking']['wandb_entity'],'project':p['tracking']['wandb_project'],'id':w.id,'dir':str(R/'wandb')});state['wandb_run_id']=w.id
 zone=urllib.request.urlopen(urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'}),timeout=10).read().decode().rsplit('/',1)[-1]
 b=storage.Client(project='vision-mix').get_bucket(imported['bucket']);assert b.location.lower()==zone.rsplit('-',1)[0] and b.location_type.lower()=='region'
 while state['step']<TOTAL_STEPS:
  step=state['step'];prefix=imported['prefix']+f'/step-{step+1:05d}';state['next_bucket_checkpoint']='gs://'+b.name+'/'+prefix;state['next_checkpoint']=str(local_path(LOCAL_ROOT,claim['run_id'],step+1))
  queue=BatchQueue(state['next_cursor']);batch_path=R/f'step-{step:05d}'/'accepted-batch.json'
  cached=json.loads(batch_path.read_text()) if batch_path.exists() else None
  # A kept batch is reused only for the same step, data cursor and protocol; otherwise it is set aside.
  if cached and not (cached['step']==step and cached['start_cursor']==state['next_cursor'] and len(cached['batch']['groups'])==GROUPS
                     and cached['batch']['protocol_hash'] in {p['protocol_hash'],*p['lineage']['predecessor_protocol_hashes']}):
   batch_path.replace(batch_path.with_name('accepted-batch.stale-'+str(int(time.time()))+'.json'));cached=None
  detail={}
  if cached:
   batch=cached['batch'];queue.received={queue.start+i:g for i,g in enumerate(batch['groups'])}
   record('REUSING_ACCEPTED_BATCH',optimizer_step=step);detail['reused_rollout']=True
  else:
   began=time.time();dispatch('rollout',step);rollout_wall=time.time()-began
   if len(queue.accepted)!=GROUPS:raise RuntimeError('Incomplete rollout batch')
   batch=dict(groups=queue.accepted,start_cursor=queue.start,next_cursor=queue.next_cursor,protocol_hash=p['protocol_hash'],
              metrics=rollout_metrics(queue.accepted))
   save(batch_path,dict(step=step,start_cursor=queue.start,batch=batch))
   # Hosts run in parallel; the slowest host's engine start (fresh vLLM process loading this step's
   # weights) is the step's weight-sync time, the rest of the dispatch wall is generation + rewards.
   rt=timings.get((step,'rollout'),{})
   sync=max((t['process_start_s']+t['engine_init_s'] for t in rt.values()),default=0.)
   budget.add_phase('weight_sync',min(sync,rollout_wall));budget.add_phase('rollout',max(0.,rollout_wall-sync))
   detail.update(rollout_wall_s=rollout_wall,rollout_hosts=rt)
  groups=batch['groups']
  prompt=sum(len(g['prompt'])*COMPLETIONS for g in groups);unique=sum(len(g['prompt']) for g in groups)
  completion=sum(len(c['tokens']) for g in groups for c in g['completions'])
  padded=SEQUENCES*p['max_model_len'];n=p['budget']['n_active']
  if not cached:
   budget.add_tokens(rollout_prompt=prompt,rollout_prompt_unique=unique,rollout_completion=completion)
   budget.add_flops(rollout_useful=budget_metrics.forward_flops(n,prompt+completion),rollout_padded=budget_metrics.forward_flops(n,prompt+completion))
  began=time.time();done=dispatch('update',step);update_wall=time.time()-began
  update=dict(done[0]['update'],**batch['metrics'])
  u=update.get('timing',{})
  budget.add_phase('weight_sync',u.get('restore_s',0.)+u.get('reference_load_s',0.))
  budget.add_phase('scoring',u.get('reference_scoring_s',0.));budget.add_phase('train',u.get('train_s',0.)+u.get('optimizer_s',0.))
  budget.add_phase('checkpoint',u.get('checkpoint_local_s',0.)+u.get('checkpoint_bucket_s',0.))
  budget.add_tokens(train_real=prompt+completion,train_padded=padded,scoring_real=prompt+completion,scoring_padded=padded)
  budget.add_flops(train_useful=budget_metrics.train_flops(n,prompt+completion),train_padded=budget_metrics.train_flops(n,padded),
                   scoring_useful=budget_metrics.forward_flops(n,prompt+completion),scoring_padded=budget_metrics.forward_flops(n,padded))
  budget.count(rollout_sequences=SEQUENCES,scoring_passes_ref=1,train_microbatches=update.get('microbatches',0))
  detail.update(update_wall_s=update_wall,update_timing=u)
  update.pop('timing',None)
  if any(v['update']['optimizer_step']!=step+1 for v in done.values()):raise ValueError('Worker optimizer steps differ')
  due=bucket_due(step+1)
  if any(v['update']['bucket_checkpoint']!=due for v in done.values()):raise ValueError('Worker checkpoint policies differ')
  committed=dict(step=step+1,weights=state['next_checkpoint']+'/weights',training=state['next_checkpoint']+'/training',next_cursor=batch['next_cursor'],protocol_hash=p['protocol_hash'],dataset_revision=p['dataset_revision'],seed=p['seed'],update=update,at=time.time(),run_id=claim['run_id'])
  save(R/'latest-local.json',committed)
  if due:
   for part in ['weights','training']:
    if not b.blob(prefix+'/'+part+'/_METADATA').exists(timeout=30):raise RuntimeError('Incomplete native bucket checkpoint '+part)
   durable=dict(committed,weights=state['next_bucket_checkpoint']+'/weights',training=state['next_bucket_checkpoint']+'/training')
   b.blob(prefix+'/COMMITTED.json').upload_from_string(json.dumps(durable,sort_keys=True),content_type='application/json',if_generation_match=0,timeout=60)
   save(R/'latest-committed.json',durable)
   try:
    from checkpoint_policy import prune_bucket
    removed=prune_bucket(b,imported['prefix'],log=lambda m:record('BUCKET_RETENTION',optimizer_step=step+1,note=m))
    if removed:save(R/'bucket-retention.json',dict(step=step+1,removed=removed,at=time.time()))
   except Exception as e:
    # Retention must never fail training; a missed prune is picked up at the next commit.
    record('BUCKET_RETENTION_FAILED',optimizer_step=step+1,error=str(e)[:300])
  record_budget=budget.end_step(step+1,extra=dict(detail=detail));folded={}
  budget_metrics.fold_into_status(folded,'BUDGET_METRICS '+json.dumps(record_budget))
  state.update(committed,budget=folded.get('budget'));record('PROGRESSING',optimizer_step=step+1)
  w.log({k:v for k,v in update.items() if isinstance(v,(int,float))},step=step+1,commit=True)
  if (R/'stop-after-step').exists():
   with lock:command={'id':'policy-transition','kind':'complete'}
   record('STOPPED_AT_CHECKPOINT_BOUNDARY',optimizer_step=step+1);w.finish();server.shutdown();return

 with lock:command={'id':'complete','kind':'complete'}
 record('COMPLETED',optimizer_step=TOTAL_STEPS);w.finish();server.shutdown()
if __name__=='__main__':
 try:main()
 except BaseException as e:
  record('FAILED',error=str(e));traceback.print_exc();raise
