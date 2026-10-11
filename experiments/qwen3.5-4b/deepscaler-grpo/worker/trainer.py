"""GRPO learner: FP32 master weights and AdamW moments on the full slice, built once and stepped
per optimizer step. update.py runs one step per process (process-separated mode); resident.py keeps
one Trainer alive across steps. The update math is the same in both."""
import sys
from common import *
import numpy as np
import jax,jax.numpy as jnp,optax,orbax.checkpoint as ocp
from flax import nnx,linen as nn
from jax.sharding import NamedSharding,PartitionSpec as P
from maxtext.configs import pyconfig, types
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from maxtext.utils import model_creation_utils
from objective import loss
from checkpoint_policy import bucket_due,remove_local,LOCAL_ROOT
from jax.experimental import multihost_utils

class Trainer:
 def __init__(self,p,state,claim,step,work):
  """Load weights from state['weights'] and, after step 0, the full training state from state['training']."""
  self.p=p;self.claim=claim;self.layout=placement()
  args=['',str(Path(MAXTEXT_CONFIGS_DIR)/'base.yml')]+[f'{k}={str(v).lower() if isinstance(v,bool) else v}' for k,v in p['trainer'].items()]+['load_parameters_path='+state['weights']]
  # MaxText sets JAX's persistent cache from jax_cache_dir (default ~/jax_cache, written only by process 0,
  # so hosts 1-7 recompiled every step); point it at the shared regional cache the agent provides.
  if os.environ.get('JAX_COMPILATION_CACHE_DIR'):args.append('jax_cache_dir='+os.environ['JAX_COMPILATION_CACHE_DIR'])
  phase('ACTOR_LOADING',optimizer_step=step)
  cfg=self.cfg=pyconfig.initialize(args,config_class=types.RLConfig)
  save(work/'resolved-trainer.json',cfg.model_dump() if hasattr(cfg,'model_dump') else vars(cfg))
  model,mesh=model_creation_utils.from_pretrained(cfg,wrap_with_tunix_adapter=False)
  self.mesh=mesh
  assert len(jax.devices())==self.layout["devices"] and jax.process_count()==self.layout["workers"] and jax.local_device_count()==4
  model.eval()
  graph,params,rest=nnx.split(model,nnx.Param,...)
  self.graph,self.rest=graph,rest
  # FP32 accumulation and Adam moments, model weights remain BF16.
  params=jax.tree.map(lambda a:a.astype(jnp.float32),params)
  tx=self.tx=optax.adamw(1e-6,b1=.9,b2=.999,eps=1e-8,weight_decay=0.,mu_dtype=jnp.float32)
  with self.context():
   pshard=self.pshard=jax.tree.map(lambda a:a.sharding,params)
   abstract_opt=jax.eval_shape(tx.init,params)
   def opt_layout(s):
    if isinstance(s,optax.ScaleByAdamState):return optax.ScaleByAdamState(count=NamedSharding(mesh,P()),mu=pshard,nu=pshard)
    return jax.tree.map(lambda a:NamedSharding(mesh,P()),s)
   oshard=self.oshard=tuple(opt_layout(x) for x in abstract_opt)
   phase('OPTIMIZER_INIT',optimizer_step=step,parameter_bytes=sum(a.size*a.dtype.itemsize for a in jax.tree.leaves(params)),first_shardings=[str(a.sharding) for a in jax.tree.leaves(params)[:3]],device_memory=[d.memory_stats() for d in jax.local_devices()])
   opt=jax.jit(tx.init,out_shardings=oshard)(params)
   if step:
    full=ocp.StandardCheckpointer().restore(state['training'],target={'params':params,'optimizer':opt})
    params,opt=full['params'],full['optimizer']
    jax.block_until_ready(full)
   assert int(opt[0].count)==step
   self.params,self.opt=params,opt
   # Every host must finish reading the previous snapshot before reclaiming it.
   multihost_utils.sync_global_devices('restore-complete-'+str(step))
   # Reclaim stale snapshots from interrupted attempts as well as the prior step.
   # All hosts now hold the full restored state; bucket snapshots are never removed.
   for old_local in (LOCAL_ROOT/'local-checkpoints'/claim['run_id']).glob('step-*'):
    remove_local(LOCAL_ROOT,claim['run_id'],old_local)
   multihost_utils.sync_global_devices('local-cleanup-complete-'+str(step))
   phase('OPTIMIZER_RESTORED',optimizer_step=step,source=state['training'])

   def logits(ps,state,ids,positions,segments):
    m=nnx.merge(graph,jax.tree.map(lambda x:x.astype(jnp.bfloat16),ps),jax.tree.map(lambda x:x,state))
    return m(decoder_input_tokens=ids,decoder_positions=positions,decoder_segment_ids=segments)
   def tokenlogps(ps,state,ids,positions,segments,targets):
    z=logits(ps,state,ids,positions,segments).astype(jnp.float32)
    return jnp.take_along_axis(jax.nn.log_softmax(z),targets[...,None],axis=-1)[...,0]
   self.input_sharding=NamedSharding(mesh,P(('data','fsdp'),None))
   self.score=jax.jit(tokenlogps,out_shardings=self.input_sharding)
   def objective(ps,state,ids,pos,seg,targets,old,beh,adv,mask,den):
    return loss(tokenlogps(ps,state,ids,pos,seg,targets),old,beh,adv,mask,den)
   self.grad=jax.jit(jax.value_and_grad(objective))
   @jax.jit
   def discrepancy(old,beh,mask,first):
    difference=jnp.where(mask,jnp.abs(old-beh),0.)
    return jnp.stack([jnp.max(difference),jnp.max(jnp.where(first,difference,0.)),jnp.sum(difference),jnp.all(jnp.where(mask,jnp.isfinite(old),True)).astype(jnp.float32)])
   self.discrepancy=discrepancy
   # Fuse Adam and weight application and donate consumed state, avoiding full
   # simultaneously materialized gradients, updates, old and new parameter trees.
   def optimizer_step(grads,old_opt,old_params):
    updates,new_opt=tx.update(grads,old_opt,old_params)
    new_params=optax.apply_updates(old_params,updates)
    delta=optax.global_norm(jax.tree.map(lambda a,b:a-b,new_params,old_params))
    return new_params,new_opt,delta
   self.optimizer_step=jax.jit(optimizer_step,donate_argnums=(0,1,2),out_shardings=(pshard,oshard,NamedSharding(mesh,P())))
  self.step=step

 def context(self):
  import contextlib
  stack=contextlib.ExitStack();stack.enter_context(jax.set_mesh(self.mesh));stack.enter_context(nn.logical_axis_rules(self.cfg.logical_axis_rules))
  return stack

 def update(self,step,state,batch,work,worker):
  """One optimizer step on the accepted batch; leaves the new params/optimizer in self."""
  p=self.p;assert step==self.step,(step,self.step)
  with self.context():
   denominator=batch['denominator']
   # A v6e host can span multiple data slices. Construct global rows explicitly;
   # callback slicing follows the actual model mesh rather than assuming host=data.
   batches=[api('/batch/'+str(i)) for i in range(8)]
   assert all(b['denominator']==denominator and b['protocol_hash']==p['protocol_hash'] for b in batches)
   groups=[b['group'] for b in batches];assert all(len(g['completions'])==16 for g in groups)
   accumulated=None;total_loss=0.;max_difference=0.;first_max=0.;absolute_difference_sum=0.
   def distributed(x):return jax.make_array_from_callback(x.shape,self.input_sharding,lambda index:x[index])
   rows=int(self.layout['devices']*self.layout['per_device_batch_size']);per_group=rows//8;L=p['max_model_len']
   params,rest=self.params,self.rest
   # Microbatch mi holds completions mi*per_group..+per_group-1 of every group; the loss is a sum over
   # tokens divided by the batch-wide denominator, so the split only changes summation order.
   for mi in range(16//per_group):
     ids=np.zeros((rows,L),np.int32);targets=ids.copy();segments=ids.copy();mask=np.zeros_like(ids,dtype=bool);first=mask.copy();beh=np.zeros_like(ids,dtype=np.float32);adv=np.zeros((rows,1),np.float32)
     for gi,g in enumerate(groups):
      mean=sum(item['correct'] for item in g['completions'])/16
      for k in range(per_group):
       row=gi*per_group+k;c=g['completions'][mi*per_group+k]
       tokens=g['prompt']+c['tokens'];n=len(tokens)-1;start=len(g['prompt'])-1
       assert 0<=start<n<=L and len(c['behavior_logps'])==n-start
       ids[row,:n]=tokens[:-1];targets[row,:n]=tokens[1:];segments[row,:n]=1;mask[row,start:n]=True;first[row,start]=True;beh[row,start:n]=c['behavior_logps'];adv[row,0]=float(c['correct'])-mean
     pos=np.broadcast_to(np.arange(L,dtype=np.int32),(rows,L))
     inputs=tuple(distributed(x) for x in [ids,pos,segments,targets])
     dbeh,dmask=distributed(beh),distributed(mask)
     phase('ACTOR_SCORING',optimizer_step=step,microbatch=mi,rows=rows,worker=worker)
     old=self.score(params,rest,*inputs);jax.block_until_ready(old)
     stats=np.asarray(self.discrepancy(old,dbeh,dmask,distributed(first)));assert stats[3]==1
     max_difference=max(max_difference,float(stats[0]));first_max=max(first_max,float(stats[1]));absolute_difference_sum+=float(stats[2])
     save(work/f'actor-logps-{mi:03d}.json',dict(global_microbatch=mi,rows=rows,max_difference=float(stats[0]),first_token_max_difference=float(stats[1]),absolute_difference_sum=float(stats[2]),response_tokens=int(mask.sum())))
     phase('BACKWARD',optimizer_step=step,microbatch=mi,rows=rows,worker=worker)
     value,grads=self.grad(params,rest,*inputs,old,dbeh,distributed(adv),dmask,denominator)
     jax.block_until_ready(grads);total_loss+=float(value)
     if accumulated is None:accumulated=jax.tree.map(lambda x:x.astype(jnp.float32),grads)
     else:accumulated=jax.tree.map(lambda a,b:a+b.astype(jnp.float32),accumulated,grads)
     del grads,old
   norm=float(optax.global_norm(accumulated));assert np.isfinite(norm) and norm>0
   assert first_max<p['validation_guards']['max_first_token_logprob_difference'] and absolute_difference_sum/denominator<p['validation_guards']['max_mean_absolute_logprob_difference'],'Sampler/learner probability consistency regression'
   assert np.isfinite(total_loss)
   phase('OPTIMIZER_UPDATE',optimizer_step=step,gradient_norm=norm)
   new,opt,delta_array=self.optimizer_step(accumulated,self.opt,params)
   jax.block_until_ready(new);delta=float(delta_array)
   del accumulated,params
   self.params,self.opt=new,opt;self.step=step+1
   assert np.isfinite(delta) and delta>0,'BF16 parameters did not change'
   return dict(optimizer_step=step+1,gradient_norm=norm,parameter_delta_norm=delta,loss=total_loss,max_behavior_actor_logprob_difference=max_difference,first_token_max_difference=first_max,mean_absolute_logprob_difference=absolute_difference_sum/denominator,response_tokens=denominator,accepted_reward_mean=batch['accepted_reward_mean'],attempted_groups=batch['attempted_groups'],protocol_hash=p['protocol_hash'])

 def save_bucket(self,prefix):
  """Durable native checkpoint: BF16 weights and the full FP32 training state."""
  with self.context():
   pure=jax.tree.map(lambda v:{'value':v[...].astype(jnp.bfloat16)},self.params,is_leaf=lambda x:isinstance(x,nnx.Variable))
   with ocp.StandardCheckpointer() as checkpointer:
    checkpointer.save(prefix+'/weights',pure);checkpointer.wait_until_finished()
    checkpointer.save(prefix+'/training',{'params':self.params,'optimizer':self.opt});checkpointer.wait_until_finished()

 def save_local(self,path,run_id):
  """Worker-local full-state snapshot (host tmpfs) for the next update process."""
  # Gather one leaf at a time through JAX's existing collective transport.
  # Complete CPU snapshots on each host need neither shared disks nor NFS.
  def host_copy(a):
   value=np.array(multihost_utils.process_allgather(a,tiled=True),copy=True)
   assert value.shape==a.shape,(value.shape,a.shape)
   return value
  cpu_full=jax.tree.map(host_copy,{'params':self.params,'optimizer':self.opt})
  # Serialize CPU state to private worker-local shared memory, then use an
  # isolated CPU writer. Orbax sees a single process, independent of TPU rank
  # remapping and distributed NumPy-handler primary-host behavior.
  import pickle,subprocess
  LOCAL_ROOT.mkdir(mode=0o700,exist_ok=True)
  assert LOCAL_ROOT.resolve()==LOCAL_ROOT and LOCAL_ROOT.stat().st_uid==os.getuid()
  os.chmod(LOCAL_ROOT,0o700)
  snapshot_input=LOCAL_ROOT/('snapshot-'+run_id+'.pkl')
  with snapshot_input.open('wb') as f:pickle.dump(cpu_full,f,protocol=5)
  del cpu_full
  writer_env=os.environ.copy();writer_env['JAX_PLATFORMS']='cpu'
  try:
   subprocess.run([sys.executable,str(CODE/'local_checkpoint_writer.py'),str(snapshot_input),path],env=writer_env,check=True,timeout=600)
  finally:snapshot_input.unlink(missing_ok=True)
