"""Strict, bounded direct MaxText Gemma transfer; no generic shape repair."""
import collections
import json
import os
from pathlib import Path
import jax
import jax.numpy as jnp
from flax import nnx
from flax.traverse_util import flatten_dict,unflatten_dict
from memory_kind_transfer import move_memory_kind,wrap_reshard


def pure(state):
    if hasattr(state,'filter') and hasattr(state,'to_pure_dict'):state=state.filter(nnx.Param).to_pure_dict()
    elif hasattr(state,'to_pure_dict'):state=state.to_pure_dict()
    return state


def unwrap(state,key):
    while isinstance(state,dict) and key in state:state=state[key]
    return state


def mapped_gemma_global_kv(key, source_shape, target_shape, logical):
    """Recognize only the pinned Gemma full-attention K/V mesh mapping."""
    if (len(key) != 5 or key[0] != 'decoder'
            or key[2:] not in (('self_attention', 'key', 'kernel'),
                               ('self_attention', 'value', 'kernel'))):
        return False
    if key[1] not in {f'layers_{i}' for i in (5, 11, 17, 23, 29)}:
        return False
    return (tuple(source_shape) == (2816, 2, 512)
            and tuple(target_shape) == (2816, 8, 512)
            and logical == (('fsdp', 'fsdp_transpose', 'context', 'expert'),
                            ('tensor', 'tensor_sequence', 'autoregressive'), None))


def plan_transfer(src,dst,axes):
    """Validate every destination before deleting or copying any buffer."""
    plan=[]
    for key in sorted(dst,key=lambda k:tuple(map(str,k))):
        target=dst[key];shape=tuple(target.shape);path='.'.join(map(str,key));rule='exact';axis=None
        if key in src:keys=(key,)
        elif key[-1]=='wi' and key[:-1]+('wi_0',) in src and key[:-1]+('wi_1',) in src:
            keys=(key[:-1]+('wi_0',),key[:-1]+('wi_1',));rule='moe_fuse';axis=len(shape)-1
        else:raise ValueError('Missing rollout parameter: '+path)
        values=[src[k] for k in keys]
        cast=False
        if any(v.dtype!=target.dtype for v in values):
            # fp32 master weights feed a bf16 rollout engine (2026-10-01); any other mismatch is still an error.
            if all(str(v.dtype)=='float32' for v in values) and str(target.dtype)=='bfloat16':cast=True
            else:raise ValueError('Parameter dtype mismatch: '+path)
        if rule=='moe_fuse':
            a,b=values
            if ('moe_block' not in key or len(shape)!=3 or a.shape!=b.shape
                    or tuple(a.shape[:-1])!=shape[:-1] or a.shape[-1]!=704 or shape[-1]!=2048):
                raise ValueError('Unapproved Gemma MoE fusion: '+path+' '+str((a.shape,b.shape,shape)))
        elif tuple(values[0].shape)!=shape:
            a=values[0]
            if len(a.shape)!=len(shape):raise ValueError('Parameter rank mismatch: '+path)
            mismatches=[i for i,(s,t) in enumerate(zip(a.shape,shape)) if s!=t]
            logical=tuple(axes.get(key,()))
            if (len(mismatches)==1 and mismatches[0]<len(logical)
                    and logical[mismatches[0]]=='kv_heads'):
                axis=mismatches[0]
                if shape[axis]<=a.shape[axis] or shape[axis]%a.shape[axis]:raise ValueError('Invalid KV repetition: '+path)
                rule='kv_repeat'
            elif mapped_gemma_global_kv(key, a.shape, shape, logical):
                rule='kv_repeat';axis=1
            elif ('moe_block' in key and key[-1]=='wo' and len(shape)==3
                  and mismatches==[1] and a.shape[1]==704 and shape[1]==1024):
                rule='moe_pad';axis=1
            else:raise ValueError('Unapproved parameter shape change: '+path+' '+str((a.shape,shape,logical)))
        plan.append(dict(key=key,source_keys=keys,rule=rule,axis=axis,cast=cast))
    if not plan:raise ValueError('Empty destination parameter tree')
    return plan


def axis_shards(sharding,axis):
    spec=sharding.spec;names=spec[axis] if axis<len(spec) else None
    if names is None:return 1
    if isinstance(names,str):names=(names,)
    n=1
    for name in names:n*=sharding.mesh.shape[name]
    return n


def moe_execution_shards(sharding,axis):
    """Pack for the consuming GMM, not the stored parameter partition.

    Pinned expert_parallel_gmm uses P(EXPERT) for both matrices: its local
    kernel sees the entire MLP dimension even when weights are stored with TP.
    The deployed runtime selects EP using the tpu-inference EXPERT product,
    including model and hybrid axes. Generic non-inference TP tests retain
    their per-shard gate/up packing.
    """
    mesh=sharding.mesh
    if 'attn_dp_expert' in mesh.shape:
        ep=1
        for name in ('attn_dp','attn_dp_expert','expert','model','dcp','pcp'):
            ep*=mesh.shape.get(name,1)
        if ep>1:return 1
    return axis_shards(sharding,axis)


def pad_chunks(x,axis,target_size,n):
    source_size=x.shape[axis]
    if source_size%n or target_size%n or target_size<source_size:raise ValueError('Invalid per-shard padding')
    shape=list(x.shape);shape[axis:axis+1]=[n,source_size//n]
    y=x.reshape(shape);pad=[(0,0)]*y.ndim;pad[axis+1]=(0,(target_size-source_size)//n)
    return jnp.pad(y,pad)


def transform(values,target,rule,axis):
    if rule=='exact':return values[0]
    # Only this leaf (or its gate/up pair) is materialized for transformation.
    values=[move_memory_kind(v,v.sharding.with_memory_kind('device')) for v in values]
    a=values[0]
    if rule=='kv_repeat':return jnp.repeat(a,target.shape[axis]//a.shape[axis],axis=axis)
    n=moe_execution_shards(target.sharding,axis)
    if rule=='moe_pad':return pad_chunks(a,axis,target.shape[axis],n).reshape(target.shape)
    if rule=='moe_fuse':
        halves=[pad_chunks(v,axis,target.shape[axis]//2,n) for v in values]
        return jnp.concatenate(halves,axis=axis+1).reshape(target.shape)
    raise ValueError('Unknown transform '+rule)


def transfer(src_state,dst_state,reshard_fn,scan_axis=1,delete_dst_buffers=False,reshard_chunk_size=None):
    del scan_axis,reshard_chunk_size  # One destination leaf per bounded transfer.
    original_dst=dst_state
    src=flatten_dict(unwrap(pure(src_state),'base'))
    dst=flatten_dict(unwrap(pure(dst_state),'model'))
    axis_tree=nnx.get_partition_spec(dst_state)
    axes=flatten_dict(unwrap(axis_tree.to_pure_dict() if hasattr(axis_tree,'to_pure_dict') else axis_tree,'model'))
    plan=plan_transfer(src,dst,axes)
    # Protect aliases anywhere in the actor tree, including tied embeddings.
    pointers=set()
    if delete_dst_buffers:
        for value in src.values():
            for shard in value.addressable_shards:pointers.add(shard.data.unsafe_buffer_pointer())
    safe_reshard=wrap_reshard(reshard_fn);result={};counts=collections.Counter()
    for item in plan:
        key=item['key'];target=dst[key];target_sharding=target.sharding
        value=transform([src[k] for k in item['source_keys']],target,item['rule'],item['axis'])
        if item.get('cast'):value=value.astype(target.dtype)   # fp32 master -> bf16 rollout copy
        # Snapshot shape/sharding before deletion; never inspect a deleted array.
        shape=target.shape;dtype=target.dtype
        if delete_dst_buffers and not target.is_deleted():
            if not any(s.data.unsafe_buffer_pointer() in pointers for s in target.addressable_shards):target.delete()
        moved=safe_reshard(value,target_sharding)
        if moved.shape!=shape or moved.dtype!=dtype or moved.sharding!=target_sharding:raise RuntimeError('Post-transfer contract failed: '+'.'.join(key))
        result[key]=moved;counts[item['rule']]+=1
        del value,moved
    # Preserve wrapper keys and NNX objects in the destination.
    dst_container=original_dst
    while isinstance(dst_container,collections.abc.Mapping) and 'model' in dst_container:dst_container=dst_container['model']
    nnx.update(dst_container,unflatten_dict(result))
    record={'parameters':len(plan),'transforms':dict(counts),'numerical_logits_parity':'pending','max_destination_leaves_per_transfer':1}
    print('GEMMA_STRICT_TRANSFER '+json.dumps(record),flush=True)
    root=Path(__file__).parent;job=os.environ.get('JOB_ID');worker=os.environ.get('GRPO_WORKER')
    if job and worker is not None:
        audit=root/(job+'.worker-'+worker+'.audit');audit.mkdir(exist_ok=True)
        with (audit/'weight-sync.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')


def install():
    if not __import__('layouts').current():raise RuntimeError('Strict transfer is scoped to a validated Gemma layout (layouts.py)')
    from tunix.generate import utils
    utils.transfer_state_directly=transfer
