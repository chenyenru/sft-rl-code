"""Serialize colocated roles, retaining weights when CPU offload is disabled."""
import functools,json,os,threading
from pathlib import Path
import jax
from flax import nnx
from memory_kind_transfer import move_memory_kind


def disjoint_devices(actor,rollout):
    return set(actor.devices.flat).isdisjoint(set(rollout.devices.flat))


def pointers(tree):
    return {s.data.unsafe_buffer_pointer() for a in jax.tree.leaves(tree)
            if isinstance(a,jax.Array) and not a.is_deleted() for s in a.addressable_shards}


def refresh(runner,state):
    nnx.update(runner.state,state)
    nnx.update(runner.model,state)
    runner.state_leaves=tuple(jax.tree.leaves(runner.state))


class Residency:
    def __init__(self,sampler,actor):
        self.sampler=sampler;self.actor=actor;self.shardings=None
    def suspend(self):
        runner=self.sampler._model_runner
        if not isinstance(runner.state,nnx.State) or not isinstance(runner.model,nnx.Module):
            raise ValueError('Unsupported native vLLM state ownership')
        if jax.tree.structure(nnx.state(runner.model))!=jax.tree.structure(runner.state):
            raise ValueError('Runner/model state trees differ')
        if getattr(runner,'drafter',None) is not None:raise ValueError('Draft model offload unsupported')
        if self.sampler.llm is None:raise ValueError('Only local synchronous vLLM is supported')
        state=runner.state
        leaves=jax.tree.leaves(state)
        # Budget only resident local shards; never gather the global model.
        required=sum(s.data.size*s.data.dtype.itemsize for a in leaves for s in a.addressable_shards)
        available=next(int(x.split()[1])*1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
        if required>available*.8:raise ValueError('Insufficient host RAM for inference offload')
        jax.block_until_ready((state,nnx.state(self.actor)));jax.effects_barrier()
        protected=pointers(nnx.state(self.actor))
        self.shardings=jax.tree.map(lambda a:a.sharding,state)
        # Copy all leaves before deleting any aliases; no model-sized TPU temporary.
        host=jax.tree.map(lambda a:move_memory_kind(a,a.sharding.with_memory_kind('pinned_host')),state)
        jax.block_until_ready(host)
        self.sampler.llm.reset_prefix_cache()
        self.sampler.llm.collective_rpc('delete_kv_cache')
        refresh(runner,host)
        released=0
        for a in leaves:
            if not a.is_deleted() and not any(s.data.unsafe_buffer_pointer() in protected for s in a.addressable_shards):
                released+=sum(s.data.size*s.data.dtype.itemsize for s in a.addressable_shards);a.delete()
        if any(a.sharding.memory_kind!='pinned_host' for a in runner.state_leaves):raise ValueError('Inference weights not offloaded')
        jax.effects_barrier()
        return released
    def restore(self):
        if self.shardings is None:raise ValueError('No suspended state')
        runner=self.sampler._model_runner
        state=jax.tree.map(move_memory_kind,runner.state,self.shardings)
        jax.block_until_ready(state);refresh(runner,state)
        self.shardings=None
        # Actual sampler.update_params resets prefix/KV and allocates fresh KV.


def install(cluster,learner,audit):
    audit=Path(audit)
    def record(phase,**kw):
        stats=[dict(device=d.id,stats=d.memory_stats()) for d in jax.local_devices()]
        row=dict(phase=phase,**kw,memory=stats)
        with (audit/'residency.jsonl').open('a') as f:f.write(json.dumps(row,default=str)+'\n')
        print('GEMMA_SERIAL_RESIDENCY '+json.dumps(row,default=str),flush=True)
    init=learner.RLLearner.__init__
    @functools.wraps(init)
    def initialized(self,*a,**kw):
        init(self,*a,**kw)
        engine=self.rl_engine;meshes=engine.cluster_config.role_to_mesh
        self.can_enable_async_rollout=disjoint_devices(meshes[cluster.Role.ACTOR],meshes[cluster.Role.ROLLOUT])
        if self.can_enable_async_rollout:raise ValueError('This smoke requires colocated actor/rollout')
        engine._serial_prepared=threading.Event();engine._serial_prepared.set()
        engine._serial_suspended=False
        engine._serial_actor_resident=False
        with jax.transfer_guard('allow'):
            step=int(engine.actor_trainer.optimizer.step[...])
        minimum=int(os.environ.get('GEMMA_RESUME_MIN_STEP','0'))
        if step<minimum:raise ValueError(f'Optimizer restore lost progress: {step} < {minimum}')
        record('optimizer_restored',optimizer_step=step,
               restored_microbatches=engine.actor_trainer.iter_steps)
        record('physical_device_overlap_serialized')
    learner.RLLearner.__init__=initialized
    prepare=learner.RLLearner._prepare_data
    @functools.wraps(prepare)
    def prepared(self,*a,**kw):
        engine=self.rl_engine
        if getattr(engine,'_serial_suspended',False):
            # A later mini-batch of the same global step (several optimizer updates per rollout
            # batch): the actor has trained, but the sampler must keep the pre-update weights until
            # sync_weights. Swap the actor out and the suspended sampler back in for generation;
            # the next update_actor suspends it again. Same operations as sync_weights below,
            # without the weight transfer.
            record('mini_batch_inference_resume_started')
            offload_actor(engine,engine.actor_trainer.model,cluster.Role.ACTOR)
            engine._serial_actor_resident=False
            engine._serial_residency.restore()
            engine.rollout._sampler.llm.collective_rpc('reinitialize_kv_cache')
            engine._serial_suspended=False
            record('mini_batch_inference_resumed')
        event=engine._serial_prepared;event.clear()
        try:return prepare(self,*a,**kw)
        finally:event.set()
    learner.RLLearner._prepare_data=prepared
    sharing=cluster.RLEngine._update_models_sharing_weights
    @functools.wraps(sharing)
    def share(self,params,role):
        if not getattr(self,'_serial_suspended',False):return sharing(self,params,role)
        old=self._backbone_sharing_map[role]
        self._backbone_sharing_map[role]=[r for r in old if r!=cluster.Role.ROLLOUT]
        try:return sharing(self,params,role)
        finally:self._backbone_sharing_map[role]=old
    cluster.RLEngine._update_models_sharing_weights=share
    load_actor=cluster.RLEngine._maybe_load_model_from_cpu
    offload_actor=cluster.RLEngine._maybe_offload_model_to_cpu
    @functools.wraps(load_actor)
    def load(self,model,role):
        if getattr(self,'_serial_suspended',False) and role==cluster.Role.ACTOR:
            if self._serial_actor_resident:return
            result=load_actor(self,model,role)
            self._serial_actor_resident=True
            record('actor_resident_for_update')
            return result
        return load_actor(self,model,role)
    @functools.wraps(offload_actor)
    def offload(self,model,role):
        if (getattr(self,'_serial_suspended',False) and role==cluster.Role.ACTOR
                and self._serial_actor_resident):return
        return offload_actor(self,model,role)
    cluster.RLEngine._maybe_load_model_from_cpu=load
    cluster.RLEngine._maybe_offload_model_to_cpu=offload
    update=cluster.RLEngine.update_actor
    @functools.wraps(update)
    def train(self,*a,**kw):
        self._serial_prepared.wait()
        if not self.cluster_config.offload_to_cpu:
            record('all_models_resident_for_update')
            return update(self,*a,**kw)
        if not self._serial_suspended:
            record('inference_offload_started')
            self._serial_residency=Residency(self.rollout._sampler,self.actor_trainer.model)
            freed=self._serial_residency.suspend();self._serial_suspended=True
            record('inference_offload_complete',logical_weight_bytes_released=freed)
        return update(self,*a,**kw)
    cluster.RLEngine.update_actor=train
    sync=cluster.RLEngine.sync_weights
    @functools.wraps(sync)
    def synchronized(self,*a,**kw):
        if getattr(self,'_serial_suspended',False):
            # Release the actor once per update, before restoring inference.
            offload_actor(self,self.actor_trainer.model,cluster.Role.ACTOR)
            self._serial_actor_resident=False
            record('actor_offloaded_after_update')
            record('inference_restore_started');self._serial_residency.restore();self._serial_suspended=False
        result=sync(self,*a,**kw)
        record('updated_weights_synced')
        return result
    cluster.RLEngine.sync_weights=synchronized
    generate=cluster.RLEngine.generate
    @functools.wraps(generate)
    def guarded_generate(self,*a,**kw):
        if getattr(self,'_serial_suspended',False):raise RuntimeError('Inference requested during actor-training phase')
        return generate(self,*a,**kw)
    cluster.RLEngine.generate=guarded_generate
