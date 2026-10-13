import sys,time
from common import *
began=time.time()
import numpy as np
import jax,jax.numpy as jnp,optax,orbax.checkpoint as ocp
from flax import nnx,linen as nn
from maxtext.configs import pyconfig, types
from maxtext.utils.globals import MAXTEXT_CONFIGS_DIR
from maxtext.utils import model_creation_utils
from objective import advantages,token_logps,loss_terms
from checkpoint_policy import bucket_due,remove_local,LOCAL_ROOT
from topology import SEQUENCES,COMPLETIONS
from jax.experimental import multihost_utils

step=int(sys.argv[1]);p=config();work=R/f'step-{step:05d}';tr=p['training']
worker=int(os.environ['GRPO_WORKER']);batch=api('/batch',timeout=300);state=api('/state');save(work/'batch-meta.json',dict(start_cursor=batch['start_cursor'],next_cursor=batch['next_cursor']))
claim=json.loads((R/'claim.json').read_text());jax.distributed.initialize(coordinator_address=claim['coordinator']+':25000',num_processes=placement()["workers"],process_id=worker,initialization_timeout=300)
timing=dict(process_start_s=time.time()-began)
def args_for(checkpoint):
 a=['',str(Path(MAXTEXT_CONFIGS_DIR)/'base.yml')]+[f'{k}={str(v).lower() if isinstance(v,bool) else v}' for k,v in p['trainer'].items()]+['load_parameters_path='+checkpoint]
 # MaxText sets JAX's persistent cache from jax_cache_dir; point it at the shared regional cache the agent provides.
 if os.environ.get('JAX_COMPILATION_CACHE_DIR'):a.append('jax_cache_dir='+os.environ['JAX_COMPILATION_CACHE_DIR'])
 return a
phase('ACTOR_LOADING',optimizer_step=step)
t=time.time()
cfg=pyconfig.initialize(args_for(state['weights']),config_class=types.RLConfig)
save(work/'resolved-trainer.json',cfg.model_dump() if hasattr(cfg,'model_dump') else vars(cfg))
model,mesh=model_creation_utils.from_pretrained(cfg,wrap_with_tunix_adapter=False)
assert len(jax.devices())==placement()["devices"] and jax.process_count()==placement()["workers"] and jax.local_device_count()==4
model.eval()
graph,params,rest=nnx.split(model,nnx.Param,...)
# FP32 master weights, moments and gradients; BF16 compute copy (as the Gemma run).
params=jax.tree.map(lambda a:a.astype(jnp.float32),params)

# Frozen reference policy: the base model (BF16), as tunix's reference role in the Gemma run. Loaded like the
# policy, outside the set_mesh/logical_axis_rules block below: inside it MaxText's abstract Qwen3.5 model maps a
# weight onto fsdp_transpose twice (DuplicateSpecError at the first update, 2026-10-13).
t=time.time();phase('REFERENCE_LOADING',optimizer_step=step)
ref_cfg=pyconfig.initialize(args_for(state['reference_weights']),config_class=types.RLConfig)
ref_model=model_creation_utils.from_pretrained(ref_cfg,mesh=mesh,wrap_with_tunix_adapter=False)  # given a mesh, MaxText returns the model only
ref_model.eval()
ref_graph,ref_params,ref_rest=nnx.split(ref_model,nnx.Param,...)
ref_params=jax.tree.map(lambda a:a.astype(jnp.bfloat16),ref_params)
jax.block_until_ready(ref_params);timing['reference_load_s']=time.time()-t

# MaxText cc79eb8 utils_rl.get_optimizer for RL: warmup_cosine_decay 0 -> lr over int(0.03 * 233) steps,
# cosine to 0 at 233 (learning_rate_final_fraction is not used by the RL optimizer), wrapped with
# inject_hyperparams; clip_by_global_norm(1.0) then adamw(b1, b2, weight_decay; eps default 1e-8).
schedule=optax.schedules.warmup_cosine_decay_schedule(init_value=0.0,peak_value=tr['lr'],warmup_steps=int(tr['warmup_steps_fraction']*tr['lr_schedule_steps']),
                                                      decay_steps=tr['lr_schedule_steps'],end_value=0.0)
def make_optimizer(learning_rate):
 return optax.chain(optax.clip_by_global_norm(max_norm=tr['gradient_clipping_threshold']),
                    optax.adamw(learning_rate=learning_rate,b1=tr['betas'][0],b2=tr['betas'][1],weight_decay=tr['weight_decay']))
tx=optax.inject_hyperparams(make_optimizer)(learning_rate=schedule)

with jax.set_mesh(mesh),nn.logical_axis_rules(cfg.logical_axis_rules):
 from jax.sharding import NamedSharding,PartitionSpec as P
 replicated=NamedSharding(mesh,P())
 pshard=jax.tree.map(lambda a:a.sharding,params)
 def opt_layout(node):
  # Adam moments follow the parameter shardings; counts, hyperparameters and empty states replicate.
  if isinstance(node,optax.ScaleByAdamState):return optax.ScaleByAdamState(count=replicated,mu=pshard,nu=pshard)
  if isinstance(node,tuple) and hasattr(node,'_fields'):return type(node)(*(opt_layout(x) for x in node))
  if isinstance(node,(tuple,list)):return type(node)(opt_layout(x) for x in node)
  if isinstance(node,dict):return {k:opt_layout(v) for k,v in node.items()}
  return jax.tree.map(lambda a:replicated,node)
 oshard=opt_layout(jax.eval_shape(tx.init,params))
 opt=jax.jit(tx.init,out_shardings=oshard)(params)
 if step:
  full=ocp.StandardCheckpointer().restore(state['training'],target={'params':params,'optimizer':opt})
  params,opt=full['params'],full['optimizer']
  jax.block_until_ready(full)
 assert int(opt.count)==step,(int(opt.count),step)
 multihost_utils.sync_global_devices('restore-complete-'+str(step))
 for old_local in (LOCAL_ROOT/'local-checkpoints'/claim['run_id']).glob('step-*'):
  remove_local(LOCAL_ROOT,claim['run_id'],old_local)
 multihost_utils.sync_global_devices('local-cleanup-complete-'+str(step))
 timing['restore_s']=time.time()-t
 phase('OPTIMIZER_RESTORED',optimizer_step=step,source=state['training'])


 temperature=p['sampling']['temperature']
 def logits(g,ps,state,ids,positions,segments):
  # Fresh leaves for the non-parameter state (as the DeepScaleR update): merging the outer Variables lets the model's
  # RNG counter be mutated across trace levels (flax TraceContextError at the first reference scoring).
  m=nnx.merge(g,jax.tree.map(lambda x:x.astype(jnp.bfloat16),ps),jax.tree.map(lambda x:x,state))
  return m(decoder_input_tokens=ids,decoder_positions=positions,decoder_segment_ids=segments)
 input_sharding=NamedSharding(mesh,P(('data','fsdp'),None))
 row_sharding=NamedSharding(mesh,P(('data','fsdp')))
 reference=jax.jit(lambda ps,state,ids,pos,seg,targets:token_logps(logits(ref_graph,ps,state,ids,pos,seg),targets,temperature),out_shardings=input_sharding)
 def objective(ps,state,ids,pos,seg,targets,ref,adv,mask):
  policy,kl=loss_terms(token_logps(logits(graph,ps,state,ids,pos,seg),targets,temperature),ref,adv,mask,tr['epsilon'],tr['kl_beta'])
  return jnp.sum(policy+tr['kl_beta']*kl)/SEQUENCES,(jnp.sum(policy),jnp.sum(kl*mask.sum(axis=-1)),jnp.sum(mask))
 grad=jax.jit(jax.value_and_grad(objective,has_aux=True))

 groups=batch['groups'];assert len(groups)==tr['prompts_per_step'] and all(len(g['completions'])==COMPLETIONS for g in groups)
 assert batch['protocol_hash'] in {p['protocol_hash'],*p['lineage']['predecessor_protocol_hashes']}  # rollout-identical lineage
 flat=[]
 for g in groups:
  adv=advantages([c['reward'] for c in g['completions']],COMPLETIONS)
  for c,a in zip(g['completions'],adv):flat.append((g['prompt'],c['tokens'],float(a)))
 layout=placement();rows=int(layout['devices']*layout['per_device_batch_size']);L=p['max_model_len']
 def distributed(x,sharding=input_sharding):return jax.make_array_from_callback(x.shape,sharding,lambda index:x[index])
 accumulated=None;total_loss=0.;kl_sum=0.;tokens=0.;scoring_s=0.;train_s=0.;microbatches=SEQUENCES//rows
 for mi in range(microbatches):
  ids=np.zeros((rows,L),np.int32);targets=ids.copy();segments=ids.copy();mask=np.zeros((rows,L),np.float32);adv=np.zeros((rows,),np.float32)
  for k,(prompt,completion,a) in enumerate(flat[mi*rows:(mi+1)*rows]):
   seq=prompt+completion;n=len(seq)-1;start=len(prompt)-1
   assert 0<=start<n<=L and len(prompt)<=p['max_prompt_tokens'] and len(completion)<=p['max_new_tokens']
   ids[k,:n]=seq[:-1];targets[k,:n]=seq[1:];segments[k,:n]=1;mask[k,start:n]=1.;adv[k]=a
  pos=np.broadcast_to(np.arange(L,dtype=np.int32),(rows,L))
  inputs=tuple(distributed(x) for x in [ids,pos,segments,targets])
  dmask,dadv=distributed(mask),distributed(adv,row_sharding)
  phase('REFERENCE_SCORING',optimizer_step=step,microbatch=mi,rows=rows,worker=worker)
  t=time.time();ref=reference(ref_params,ref_rest,*inputs);jax.block_until_ready(ref);scoring_s+=time.time()-t
  phase('BACKWARD',optimizer_step=step,microbatch=mi,rows=rows,worker=worker)
  t=time.time()
  (value,(policy_sum,kl_tok_sum,tok)),grads=grad(params,rest,*inputs,ref,dadv,dmask)
  jax.block_until_ready(grads);train_s+=time.time()-t
  total_loss+=float(value);kl_sum+=float(kl_tok_sum);tokens+=float(tok)
  accumulated=grads if accumulated is None else jax.tree.map(lambda a,b:a+b,accumulated,grads)
  del grads,ref
 timing.update(reference_scoring_s=scoring_s,train_s=train_s)
 norm=float(optax.global_norm(accumulated));assert np.isfinite(norm) and np.isfinite(total_loss)
 learning_rate=float(schedule(step))
 phase('OPTIMIZER_UPDATE',optimizer_step=step,gradient_norm=norm,learning_rate=learning_rate)
 t=time.time()
 def optimizer_step(grads,old_opt,old_params):
  updates,new_opt=tx.update(grads,old_opt,old_params)
  new_params=optax.apply_updates(old_params,updates)
  delta=optax.global_norm(jax.tree.map(lambda a,b:a-b,new_params,old_params))
  return new_params,new_opt,delta
 new,opt,delta_array=jax.jit(optimizer_step,donate_argnums=(0,1,2),out_shardings=(pshard,oshard,replicated))(accumulated,opt,params)
 jax.block_until_ready(new);delta=float(delta_array);timing['optimizer_s']=time.time()-t
 del accumulated,params
 # The schedule starts at 0 (warmup from init_value 0), so the first update leaves the weights unchanged.
 assert np.isfinite(delta) and (delta>0 or learning_rate==0.),'Parameters did not change'
 pure=jax.tree.map(lambda v:{'value':v[...].astype(jnp.bfloat16)},new,is_leaf=lambda x:isinstance(x,nnx.Variable))
 record=dict(optimizer_step=step+1,loss=total_loss,kl=kl_sum/max(tokens,1.),gradient_norm=norm,learning_rate=learning_rate,
             parameter_delta_norm=delta,response_tokens=tokens,microbatches=microbatches,protocol_hash=p['protocol_hash'])
 save(work/'update-pending.json',record)
 phase('CHECKPOINT_SAVING',optimizer_step=step,computed_optimizer_step=step+1)
 t=time.time()
 def host_copy(a):
  value=np.array(multihost_utils.process_allgather(a,tiled=True),copy=True)
  assert value.shape==a.shape,(value.shape,a.shape)
  return value
 cpu_full=jax.tree.map(host_copy,{'params':new,'optimizer':opt})
 import pickle,subprocess
 LOCAL_ROOT.mkdir(mode=0o700,exist_ok=True)
 assert LOCAL_ROOT.resolve()==LOCAL_ROOT and LOCAL_ROOT.stat().st_uid==os.getuid()
 os.chmod(LOCAL_ROOT,0o700)
 snapshot_input=LOCAL_ROOT/('snapshot-'+claim['run_id']+'.pkl')
 with snapshot_input.open('wb') as f:pickle.dump(cpu_full,f,protocol=5)
 del cpu_full
 writer_env=os.environ.copy();writer_env['JAX_PLATFORMS']='cpu'
 try:
  subprocess.run([sys.executable,str(CODE/'local_checkpoint_writer.py'),str(snapshot_input),state['next_checkpoint']],env=writer_env,check=True,timeout=600)
 finally:snapshot_input.unlink(missing_ok=True)
 timing['checkpoint_local_s']=time.time()-t
 record['bucket_checkpoint']=bucket_due(step+1)
 t=time.time()
 if record['bucket_checkpoint']:
  phase('BUCKET_CHECKPOINT_SAVING',optimizer_step=step,computed_optimizer_step=step+1)
  with ocp.StandardCheckpointer() as checkpointer:
   checkpointer.save(state['next_bucket_checkpoint']+'/weights',pure);checkpointer.wait_until_finished()
   checkpointer.save(state['next_bucket_checkpoint']+'/training',{'params':new,'optimizer':opt});checkpointer.wait_until_finished()
 timing['checkpoint_bucket_s']=time.time()-t
 local_record=dict(step=step+1,weights=state['next_checkpoint']+'/weights',training=state['next_checkpoint']+'/training',next_cursor=batch['next_cursor'],protocol_hash=p['protocol_hash'],dataset_revision=p['dataset_revision'],seed=p['seed'],update=record,at=time.time(),run_id=claim['run_id'])
 save(Path(state['next_checkpoint'])/'COMMITTED.json',local_record)
 save(R/'worker-local-checkpoint.json',local_record)
 multihost_utils.sync_global_devices('checkpoint-complete-'+str(step+1))
 timing['total_s']=time.time()-began
 record.update(at=time.time(),timing=timing);save(work/'update.json',record)
 save(R/'worker-latest-update.json',dict(optimizer_step=step+1,at=record['at'],protocol_hash=p['protocol_hash']))
 phase('UPDATE_SAVED',optimizer_step=step+1)

jax.distributed.shutdown()
