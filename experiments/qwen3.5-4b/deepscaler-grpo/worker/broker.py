from common import *
import threading,hmac,traceback,fcntl,subprocess
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlsplit
from google.cloud import storage
import urllib.request
from checkpoint_policy import bucket_due,local_path,LOCAL_ROOT,TOTAL_STEPS

class BatchQueue:
 def __init__(self,cursor):
  self.start=self.assign=self.scan=cursor;self.received={};self.accepted=[];self.next_cursor=cursor
  # Outcome of every scanned group, including the all-correct/all-wrong ones the filter drops.
  self.stats=dict(all_correct=0,all_wrong=0,mixed=0,correct=0,completions=0)
 def task(self):
  if len(self.accepted)==8:return {'done':True}
  # Bound work ahead of a straggler without changing ordered dataset selection.
  if self.assign-self.scan>=16:return {'wait':True}
  cursor=self.assign;self.assign+=1;return {'cursor':cursor}
 def result(self,cursor,group):
  if cursor<self.start or cursor>=self.assign:raise ValueError('Unassigned cursor')
  if cursor in self.received:return
  if len(group['completions'])!=16:raise ValueError('Logical group must contain 16 completions')
  self.received[cursor]=group
  while self.scan in self.received and len(self.accepted)<8:
   group=self.received[self.scan];hits=sum(c['correct'] for c in group['completions'])
   if 0<hits<16:self.accepted.append(group)
   self.stats['all_correct' if hits==16 else 'all_wrong' if hits==0 else 'mixed']+=1;self.stats['correct']+=hits;self.stats['completions']+=16
   self.scan+=1;self.next_cursor=self.scan
 def sampling_metrics(self):
  s=self.stats;n=s['all_correct']+s['all_wrong']+s['mixed']
  if not n:return {}
  return {'sampling/scanned_groups':n,'sampling/all_correct_groups':s['all_correct'],'sampling/all_wrong_groups':s['all_wrong'],'sampling/mixed_groups':s['mixed'],
   'sampling/all_correct_fraction':s['all_correct']/n,'sampling/all_wrong_fraction':s['all_wrong']/n,'sampling/mixed_fraction':s['mixed']/n,
   'sampling/solve_rate':s['correct']/s['completions']}

claim=json.loads((R/'claim.json').read_text());p=config();lock=threading.RLock()
tracker=None;last_tracking_heartbeat=0.
state={'phase':'WAITING_FOR_WORKERS','step':0};ready={};results={};command={'id':'none','kind':'wait'};queue=None;batches={}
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
    elif path.startswith('/batch/'):answer=batches[int(path.rsplit('/',1)[1])]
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
 global state,queue,batches,command,tracker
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
  if cached and not (cached['step']==step and cached['start_cursor']==state['next_cursor'] and len(cached['batches'])==8
                     and all(b['protocol_hash']==p['protocol_hash'] for b in cached['batches'])):
   batch_path.replace(batch_path.with_name('accepted-batch.stale-'+str(int(time.time()))+'.json'));cached=None
  if cached:
   batches={i:b for i,b in enumerate(cached['batches'])}
   queue.accepted=[b['group'] for b in batches.values()];queue.next_cursor=batches[0]['next_cursor']
   sampling=cached.get('sampling',{})
   record('REUSING_ACCEPTED_BATCH',optimizer_step=step)
  else:
   dispatch('rollout',step)
   if len(queue.accepted)!=8:raise RuntimeError('Incomplete accepted batch')
   denominator=sum(len(c['tokens']) for g in queue.accepted for c in g['completions'])
   reward=sum(c['correct'] for g in queue.accepted for c in g['completions'])/128
   batches={i:dict(group=g,denominator=denominator,accepted_reward_mean=reward,next_cursor=queue.next_cursor,attempted_groups=queue.next_cursor-queue.start,protocol_hash=p['protocol_hash']) for i,g in enumerate(queue.accepted)}
   sampling=queue.sampling_metrics()
   save(batch_path,dict(step=step,start_cursor=queue.start,batches=list(batches.values()),sampling=sampling))
  done=dispatch('update',step);update=dict(done[0]['update'],**sampling)
  if any(v['update']['optimizer_step']!=step+1 for v in done.values()):raise ValueError('Worker optimizer steps differ')
  due=bucket_due(step+1)
  if any(v['update']['bucket_checkpoint']!=due for v in done.values()):raise ValueError('Worker checkpoint policies differ')
  committed=dict(step=step+1,weights=state['next_checkpoint']+'/weights',training=state['next_checkpoint']+'/training',next_cursor=queue.next_cursor,protocol_hash=p['protocol_hash'],dataset_revision=p['dataset_revision'],seed=p['seed'],update=update,at=time.time(),run_id=claim['run_id'])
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
  state.update(committed);record('PROGRESSING',optimizer_step=step+1)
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
