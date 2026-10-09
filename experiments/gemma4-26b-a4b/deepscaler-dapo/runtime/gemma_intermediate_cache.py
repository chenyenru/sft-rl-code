"""Atomic host-disk rollout replay and prepared-batch snapshots.

Cross-process-restart replay is restricted to the unchanged base policy at step
zero. Later outputs are saved with attempt identity: step number alone does not
prove identical policy weights. All hosts must have the same verified cache hit.
"""
import base64
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import tempfile
import types
import numpy as np


def encode(value):
    if isinstance(value, np.ndarray):
        a=np.ascontiguousarray(value)
        return {'__array__':base64.b64encode(a.tobytes()).decode(), 'dtype':str(a.dtype), 'shape':list(a.shape)}
    if isinstance(value, np.generic): return value.item()
    if dataclasses.is_dataclass(value):
        return {f.name:encode(getattr(value,f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict): return {str(k):encode(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [encode(v) for v in value]
    if value is None or isinstance(value,(str,int,float,bool)): return value
    if hasattr(value,'name'): return value.name
    raise TypeError('Unsupported cache value: '+type(value).__name__)


def decode(value):
    if isinstance(value,dict):
        if '__array__' in value:
            return np.frombuffer(base64.b64decode(value['__array__'],validate=True),dtype=value['dtype']).reshape(value['shape']).copy()
        return {k:decode(v) for k,v in value.items()}
    if isinstance(value,list): return [decode(v) for v in value]
    return value


def wire(value): return json.dumps(encode(value),sort_keys=True,allow_nan=False).encode()
def digest(value): return hashlib.sha256(wire(value)).hexdigest()


def commit(path, identity, payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    record={'identity':identity,'payload':payload,'sha256':digest(payload)}
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.',delete=False) as f:
        tmp=Path(f.name)
        try: f.write(wire(record));f.flush();os.fsync(f.fileno())
        except BaseException: tmp.unlink(missing_ok=True);raise
    os.replace(tmp,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)


def read(path, identity):
    try:
        record=json.loads(Path(path).read_text())
        if record['identity']!=encode(identity) or digest(record['payload'])!=record['sha256']:return None
        return decode(record['payload'])
    except (OSError,ValueError,KeyError,TypeError):return None


def agree(identity, payload):
    import jax
    from jax.experimental import multihost_utils
    # Both protocol key AND payload must agree, preventing partial-host replay.
    value=np.frombuffer(bytes.fromhex(digest(identity)+digest(payload)),dtype=np.uint8)
    value=np.concatenate([value,np.asarray([payload is not None],dtype=np.uint8)])
    with jax.transfer_guard('allow'):
        votes=np.asarray(multihost_utils.process_allgather(value,tiled=False)).reshape(-1,len(value))
    return bool(np.all(votes[:,-1]) and np.all(votes==votes[0]))


def identity(engine,prompts,args,kwargs,audit):
    import jax
    with jax.transfer_guard('allow'):step=int(np.asarray(engine.actor_trainer.optimizer.step[...]))
    config=json.loads((Path(audit)/'resolved-trainer.json').read_text())
    sampler=json.loads((Path(audit)/'resolved-sampler.json').read_text())
    for cfg in (config,sampler):
        for key in ('run_name','wandb_run_name','base_output_directory','checkpoint_dir','tensorboard_dir','metrics_dir'):cfg.pop(key,None)
    provenance=json.loads((Path(audit)/'runtime-provenance.json').read_text())
    prefixes=('maxtext.layers','maxtext.integration.vllm','tpu_inference','tunix.generate',
              'gemma_production_kernel_contract','gemma_production_safe_transfer','gemma_direct_sync_guard','memory_kind_transfer')
    sources={k:v['sha256'] for k,v in provenance['sources'].items() if k.startswith(prefixes)}
    ordinal=getattr(engine,'_disk_rollout_ordinal',0)
    result=dict(schema=1,optimizer_step=step,ordinal=ordinal,config=config,sampler=sampler,
        sources=sources,prompts=prompts,args=args,kwargs=kwargs,
        policy='base-step-zero' if step==0 else 'attempt:'+os.environ['GRPO_RUN_ID'])
    engine._disk_rollout_ordinal=ordinal+1
    return encode(result)


def run(engine,generate,prompts,args,kwargs,audit,root):
    from tunix.rl.rollout.base_rollout import RolloutOutput
    key=identity(engine,prompts,args,kwargs,audit)
    directory=Path(root)/'intermediate-cache'/('worker-'+os.environ['GRPO_WORKER'])/'rollouts'
    path=directory/(digest(key)+'.json')
    payload=read(path,key)
    if agree(key,payload):
        output=RolloutOutput(**payload)
        engine.rollout.output=types.SimpleNamespace(text=output.text,tokens=output.tokens,
            padded_prompt_tokens=output.left_padded_prompt_tokens,logprobs=output.logprobs)
        print('GEMMA_GENERATIONS_REUSED path='+str(path),flush=True)
        return output
    output=generate(engine,prompts,*args,**kwargs)
    if output.logits is not None:raise ValueError('Unexpected full rollout logits')
    payload=dict(text=output.text,logits=None,tokens=[np.asarray(a) for a in output.tokens],
        left_padded_prompt_tokens=np.asarray(output.left_padded_prompt_tokens),
        logprobs=None if output.logprobs is None else [np.asarray(a) for a in output.logprobs])
    commit(path,key,payload)
    print('GEMMA_GENERATIONS_SAVED path='+str(path)+' completions='+str(len(output.text)),flush=True)
    return output


def snapshot_batches(engine,batches,root):
    """Save all local shards, including advantages and old/reference logprobs.

    These snapshots are inspectable archives, not implicitly replayable global
    arrays. Raw rollout replay handles restart recovery without losing shard
    layout or bypassing native data/advantage preparation.
    """
    import jax
    def host(value):
        if isinstance(value,jax.Array):
            return {'global_shape':list(value.shape),'dtype':str(value.dtype),
                    'sharding':str(value.sharding),'shards':[
                        {'index':repr(s.index),'data':np.asarray(s.data)} for s in value.addressable_shards]}
        if dataclasses.is_dataclass(value):return {f.name:host(getattr(value,f.name)) for f in dataclasses.fields(value)}
        if isinstance(value,dict):return {k:host(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [host(v) for v in value]
        return value
    with jax.transfer_guard('allow'):
        step=int(np.asarray(engine.actor_trainer.optimizer.step[...]))
        payload=host(batches)
    ordinal=getattr(engine,'_disk_batch_ordinal',0);engine._disk_batch_ordinal=ordinal+1
    key=dict(schema=1,run_id=os.environ['GRPO_RUN_ID'],worker=os.environ['GRPO_WORKER'],optimizer_step=step,ordinal=ordinal)
    path=Path(root)/'intermediate-cache'/('worker-'+os.environ['GRPO_WORKER'])/'prepared'/key['run_id']/(str(ordinal)+'.json')
    commit(path,key,payload)
    print('GEMMA_PREPARED_BATCH_SAVED path='+str(path),flush=True)
