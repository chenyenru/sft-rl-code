"""Separate native distributed accumulation and optimizer JIT lifetimes."""
import functools,os
import jax
import jax.numpy as jnp
import optax
import numpy as np
from flax import nnx

def train_and_eval(trainer,skip_jit=False,cache_nnx_graph=False):
    from tunix.sft import peft_trainer,utils
    if skip_jit or trainer._lora_enabled or trainer.config.max_seq_token_per_tpu is not None:
        raise ValueError('Split step supports the pinned full-model, unpacked JIT recipe only')
    import layouts
    expected=layouts.grad_accumulation(layouts.current())
    if trainer.config.get_with_default('gradient_accumulation_steps',1)!=expected:
        raise ValueError(f'Expected {expected} microbatches per optimizer update')
    if trainer.create_train_step_fn().__func__ is not peft_trainer.PeftTrainer._train_step:
        raise ValueError('Unexpected custom training step')
    if trainer._jitted_train_step_fn is not None:
        return trainer._jitted_train_step_fn,trainer._jitted_eval_step_fn
    trainer._shard_optimizer(peft_trainer.pxla.thread_resources.env.physical_mesh)
    assert_precision(trainer)
    model_shardings=jax.tree.map(lambda a:a.sharding,nnx.state(trainer.model))
    optimizer_shardings=jax.tree.map(lambda a:a.sharding,nnx.state(trainer.optimizer))
    accumulator_shardings=jax.tree.map(lambda a:a.sharding,nnx.state(trainer.grad_accumulator))
    def preserve_shardings(obj,shardings):
        nnx.update(obj,jax.tree.map(jax.lax.with_sharding_constraint,nnx.state(obj),shardings))

    @functools.partial(nnx.jit,donate_argnames=('grad_accumulator',))
    def accumulate(model,grad_accumulator,inputs):
        inputs=trainer.gen_model_input_fn(inputs)
        @functools.wraps(trainer.loss_fn)
        def diff_fn(model,*args,**kwargs):
            out=trainer.loss_fn(model,*args,**kwargs)
            if isinstance(out,utils.LossOutput):return out.primary_loss.unreduced_sum,out
            if trainer._has_aux:return out[0],out[1]
            return out,None
        (loss,aux),grads=nnx.value_and_grad(diff_fn,argnums=0,has_aux=True)(model,**inputs)
        if isinstance(aux,utils.LossOutput):
            loss=aux.primary_loss.compute()
            grad_accumulator.add(grads,denom=aux.primary_loss.denominator)
            aux=aux.aux_metrics
        else:
            grad_accumulator.add(grads,denom=jnp.asarray(1.0,dtype=jnp.float32))
        return loss,aux

    @functools.partial(nnx.jit,donate_argnames=('optimizer','grad_accumulator'))
    def apply_updates(model,optimizer,grad_accumulator):
        grads=grad_accumulator.get()
        norm=optax.global_norm(jax.tree_util.tree_map(lambda x:x.astype(jnp.float32),grads))
        optimizer.update(model,grads)
        grad_accumulator.reset()
        # Zero resets must remain partitioned rather than becoming replicated.
        preserve_shardings(model,model_shardings)
        preserve_shardings(optimizer,optimizer_shardings)
        preserve_shardings(grad_accumulator,accumulator_shardings)
        return norm

    def step(inputs,is_update_step):
        with jax.transfer_guard('allow'):update=bool(is_update_step)
        loss,aux=accumulate(trainer.model,trainer.grad_accumulator,inputs)
        # Explicit barrier bounds backward temporary lifetime before Optax runs.
        jax.block_until_ready((loss,nnx.state(trainer.grad_accumulator)))
        if update:
            norm=apply_updates(trainer.model,trainer.optimizer,trainer.grad_accumulator)
            jax.block_until_ready((norm,nnx.state(trainer.model),nnx.state(trainer.optimizer)))
            print('GRPO_SPLIT_OPTIMIZER_UPDATE_COMPLETE',flush=True)
        else:norm=jax.make_array_from_callback((),loss.sharding,lambda index:np.asarray(0.0,dtype=np.float32))
        return loss,aux,norm
    step.jitted_fn=accumulate.jitted_fn
    trainer._jitted_train_step_fn=functools.partial(step)
    trainer._jitted_eval_step_fn=functools.partial(nnx.jit(trainer.create_eval_step_fn()),trainer.model)
    return trainer._jitted_train_step_fn,trainer._jitted_eval_step_fn

def assert_precision(trainer):
    """Config strings do not prove the restored state's dtype (2026-10-01 fp32 restart): census the
    actual floating leaves of the params, Adam moments and accumulator once, before the first step,
    record it beside the other audit files and refuse to train on bf16 master weights."""
    import collections,json,pathlib
    def census(tree):
        c=collections.Counter()
        for leaf in jax.tree.leaves(tree):
            d=getattr(leaf,'dtype',None)
            if d is not None and jnp.issubdtype(d,jnp.floating):c[str(d)]+=1
        return dict(c)
    # Floating optimizer leaves are exactly Adam's mu/nu (count is int32; no weight decay state).
    report=dict(params=census(nnx.state(trainer.model,nnx.Param)),optimizer_moments=census(nnx.state(trainer.optimizer)),
                grad_accumulator=census(nnx.state(trainer.grad_accumulator)))
    print('GRPO_PRECISION_CENSUS '+json.dumps(report),flush=True)
    audit=os.environ.get('GRPO_AUDIT_DIR')
    if audit:pathlib.Path(audit).mkdir(parents=True,exist_ok=True);(pathlib.Path(audit)/'resolved-precision.json').write_text(json.dumps(report,indent=2)+'\n')
    for part in ('params','optimizer_moments','grad_accumulator'):
        if set(report[part])!={'float32'}:
            raise ValueError(f'fp32 master-weight run but {part} dtypes are {report[part]}')

def install():
    if not (__import__('layouts').current() and os.environ.get('GEMMA_GRPO_HOST_OPTIMIZER')=='0'):
        raise RuntimeError('Split step is scoped to a validated Gemma layout (layouts.py)')
    from tunix.sft import peft_trainer
    peft_trainer.PeftTrainer.jit_train_and_eval_step=train_and_eval
