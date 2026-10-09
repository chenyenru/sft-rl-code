"""Paper-aligned GRPO math, independent of the model and rollout backend."""
import jax
import jax.numpy as jnp

def centered(rewards):
 r=jnp.asarray(rewards,dtype=jnp.float32)
 return r-r.mean(axis=-1,keepdims=True)

def loss(new,old,behavior,advantage,mask,denominator):
 old=jax.lax.stop_gradient(old)
 ratio=jnp.exp(new-old)
 tis=jax.lax.stop_gradient(jnp.minimum(jnp.exp(jnp.clip(old-behavior,-10,10)),2.0))
 surrogate=jnp.maximum(-advantage*ratio,-advantage*jnp.clip(ratio,.8,1.272))
 return jnp.sum(jnp.where(mask,surrogate*tis,0.0))/denominator
