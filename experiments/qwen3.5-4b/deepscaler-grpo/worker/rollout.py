"""Per-host rollout: one tensor-parallel vLLM engine on this host's chips generates 16-completion groups for
the coordinator's ordered queue. generate.py builds a fresh engine per step (process-separated mode);
resident.py keeps one engine for the whole run and refreshes its weights from the trainer after each update."""
import random,subprocess
from common import *
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

def kv_cap_blocks(runner):
 """Attention blocks for max_num_seqs full-length requests, 25% margin."""
 return -(-runner.max_num_reqs*runner.model_config.max_model_len*5//4//runner.cache_config.block_size)

def clamp_compact_kv():
 """Size the attention KV pool for the requests we actually run instead of gpu_memory_utilization of all
 free HBM, so the engine can stay resident next to the trainer (compact-mamba sizing pins the block count
 itself, so a user-pinned num_gpu_blocks_override would skip it and give every GDN layer that many slots)."""
 from tpu_inference.runner import kv_cache_manager as m
 from tpu_inference import utils as common_utils
 from tpu_inference.layers.common.sharding import ShardingAxisName
 original=m.KVCacheManager._maybe_set_compact_mamba_num_blocks_override
 def clamped(self,*a,**k):
  original(self,*a,**k)
  config=self.runner.cache_config
  if config.num_gpu_blocks_override is None:return
  divisor=max(common_utils.get_mesh_shape_product(self.runner.mesh,ShardingAxisName.ATTN_DATA),1)
  cap=-(-kv_cap_blocks(self.runner)//divisor)*divisor
  if config.num_gpu_blocks_override>cap:
   phase('KV_CAP',from_blocks=config.num_gpu_blocks_override,to_blocks=cap)
   config.num_gpu_blocks_override=cap
 m.KVCacheManager._maybe_set_compact_mamba_num_blocks_override=clamped

class Engine:
 def __init__(self,p,weights,step,worker,resident=False):
  self.p=p;self.worker=worker;self.resident=resident
  self.rows=pq.read_table(BASE/'data/data/train-00000-of-00001.parquet').to_pylist()
  self.order=list(range(len(self.rows)));random.Random(p['seed']).shuffle(self.order)
  self.tok=AutoTokenizer.from_pretrained(BASE/'model',local_files_only=True);self.tok.chat_template=(CODE/'chat-template.jinja').read_text()
  import maxtext.integration.vllm.maxtext_vllm_adapter as adapter
  from vllm import LLM,SamplingParams
  adapter.register();args=p['engine'].copy();args['additional_config']={'maxtext_config':dict(args['additional_config']['maxtext_config'],load_parameters_path=weights)}
  if resident:
   import jax
   # Inside the slice-wide JAX runtime: pin the engine to this host's chips (without device_indexes the
   # worker takes jax.devices()[:4], i.e. host 0's chips, on every host) and cap its KV pool.
   args['additional_config']['sharding']={'sharding_strategy':{'device_indexes':[d.id for d in jax.local_devices()]}}
   clamp_compact_kv()
  phase('GENERATION_ENGINE_INIT',optimizer_step=step,worker=worker)
  self.llm=LLM(**args);self.sampling=SamplingParams(**p['sampling'])
  # Several groups share one engine batch (rollout_groups x 16 <= max_num_seqs); the coordinator still
  # accepts groups strictly in cursor order, so this changes throughput, not which groups are selected.
  self.per_host=placement()['rollout_groups'];assert self.per_host*16<=p['engine']['max_num_seqs']
  if resident:
   import jax
   # A fresh per-step engine starts every rollout from the same sampler RNG (seeded, then advanced by
   # warm-up); keep that by restoring the post-init RNG at the start of each rollout.
   self.rng=jax.random.clone(self.runner.rng_params_for_sampling)

 @property
 def runner(self):
  executor=self.llm.llm_engine.model_executor
  worker=executor.driver_worker
  return getattr(worker,'model_runner',None) or worker.worker.model_runner

 def render(self,cursor):
  row=self.rows[self.order[cursor%len(self.order)]]
  rendered=self.tok.apply_chat_template([{'role':'user','content':row['messages'][0]['content'].strip()}],tokenize=False,add_generation_prompt=True)
  prompt=self.tok(rendered,add_special_tokens=False)['input_ids'];assert len(prompt)<=self.p['max_prompt_tokens']
  return row,prompt

 def run(self,step):
  p,worker,tok=self.p,self.worker,self.tok
  if self.resident:
   import jax
   self.runner.rng_params_for_sampling=jax.random.clone(self.rng)
  while True:
   cursors=[];answer={}
   while len(cursors)<self.per_host:
    answer=api('/task',{'worker':worker,'step':step})
    if answer.get('done') or answer.get('wait'):break
    cursors.append(answer['cursor'])
   if not cursors:
    if answer.get('done'):break
    time.sleep(1);continue
   work=[(cursor,*self.render(cursor)) for cursor in cursors]
   phase('GENERATING',optimizer_step=step,cursor=cursors[0],cursors=cursors,worker=worker)
   results=self.llm.generate([{'prompt_token_ids':prompt} for _,_,prompt in work for _ in range(16)],self.sampling,use_tqdm=False)
   assert len(results)==16*len(work)
   for i,(cursor,row,prompt) in enumerate(work):
    part=results[16*i:16*i+16]
    assert all(list(r.prompt_token_ids)==prompt and len(r.outputs)==1 for r in part)
    cs=[]
    for r in part:
     q=r.outputs[0];ids=list(q.token_ids);assert 0<len(ids)<=p['max_new_tokens'] and q.logprobs is not None and len(q.logprobs)==len(ids)
     cs.append(dict(tokens=ids,behavior_logps=[float(lp[t].logprob) for t,lp in zip(ids,q.logprobs)],text=tok.decode(ids,skip_special_tokens=True),finish_reason=q.finish_reason))
    scored=subprocess.run([str(T/'scorer-venv/bin/python'),str(CODE/'score_batch.py')],input=json.dumps([dict(text=c['text'],label=row['ground_truth']) for c in cs]),text=True,capture_output=True,check=True,timeout=600)
    for c,reward in zip(cs,json.loads(scored.stdout)):c.update(reward)
    group=dict(row_index=self.order[cursor%len(self.order)],prompt=prompt,label=row['ground_truth'],completions=cs,protocol_hash=p['protocol_hash'],cursor=cursor)
    save(R/f'step-{step:05d}'/f'group-{cursor:08d}.json',group)
    api('/group',{'step':step,'worker':worker,'cursor':cursor,'group':group})
  phase('ROLLOUT_COMPLETE',optimizer_step=step,worker=worker)

 def release(self):
  """Free the KV pool for the update phase; its contents are stale once the weights change."""
  self.llm.reset_prefix_cache()
  self.llm.collective_rpc('delete_kv_cache')

 def sync(self,params):
  """Replace the engine weights with BF16 casts of the trainer's FP32 masters, device to device.

  Every host must call this at the same point: the reshard is one slice-wide program."""
  import jax
  from jax.sharding import Mesh,NamedSharding
  from jax.experimental import multihost_utils
  from flax import nnx,traverse_util
  from tunix.generate import utils
  runner=self.runner
  if not hasattr(self,'sync_mesh'):
   # (host, *engine mesh): row h is host h's engine mesh, so an engine PartitionSpec on this mesh is
   # replicated across hosts and laid out within each host exactly as that host's engine expects.
   local=runner.mesh
   table=np.asarray(multihost_utils.process_allgather(np.asarray([d.id for d in local.devices.flat],np.int32)))
   by_id={d.id:d for d in jax.devices()}
   devices=np.array([[by_id[int(i)] for i in row] for row in table],dtype=object).reshape((table.shape[0],)+local.devices.shape)
   self.sync_mesh=Mesh(devices,('host',)+tuple(local.axis_names))
  sync_mesh=self.sync_mesh
  def reshard(source,target):
   src=traverse_util.flatten_dict(source);dst=traverse_util.flatten_dict(target)
   keys=sorted(dst,key=lambda k:tuple(map(str,k)))  # the same program order on every host
   moved=jax.device_put([src[k] for k in keys],[NamedSharding(sync_mesh,dst[k].spec) for k in keys])
   # Each host keeps only its own engine's shards: zero-copy wrap of the addressable pieces.
   return traverse_util.unflatten_dict({k:jax.make_array_from_single_device_arrays(a.shape,dst[k],[s.data for s in a.addressable_shards]) for k,a in zip(keys,moved)})
  def weights():
   return {k:v for k,v in jax.tree_util.tree_flatten_with_path(runner.state)[0]
           if isinstance(v,jax.Array) and v.ndim>=1 and jax.numpy.issubdtype(v.dtype,jax.numpy.floating)}
  before={k:id(v) for k,v in weights().items()}
  utils.transfer_state_directly(src_state=params,dst_state=runner.state,reshard_fn=reshard,delete_dst_buffers=True)
  # Every engine weight must have been replaced; a key mismatch would otherwise leave stale weights.
  stale=[jax.tree_util.keystr(k) for k,v in weights().items() if before.get(k)==id(v)]
  if stale:raise RuntimeError(f'{len(stale)} of {len(before)} engine weights not synced, e.g. {stale[:3]}')
  if isinstance(runner.state,nnx.State):runner.state_leaves=tuple(jax.tree_util.tree_leaves(runner.state))
  else:runner.state_leaves=runner.state
  self.llm.collective_rpc('reinitialize_kv_cache')
  return len(before)
