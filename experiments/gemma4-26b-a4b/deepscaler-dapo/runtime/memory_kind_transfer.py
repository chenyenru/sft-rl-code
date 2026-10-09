"""Workload-local workaround for JAX 0.11 cross-memory mesh reordering.

Call on each existing Tunix reshard chunk, never on the whole model up front.
Does not modify JAX internals, gather global tensors, or donate actor buffers.
"""
import functools
import jax


def move_memory_kind(value, target):
    """Transfer memory first, retaining the source's device order and partition."""
    if not isinstance(value, jax.Array):
        return value
    kind = target.memory_kind
    if value.sharding.memory_kind == kind:
        return value
    intermediate = value.sharding.with_memory_kind(kind)
    with jax.transfer_guard('allow'):
        if value.is_fully_addressable:
            moved = jax.device_put(value, intermediate)
        else:
            # All processes call this in the same leaf order. Copy only each
            # process's own shards, preserving global shape and device order.
            local = {s.device: s.data for s in value.addressable_shards}
            arrays = [
                jax.device_put(local[d], jax.sharding.SingleDeviceSharding(d, memory_kind=kind))
                for d in intermediate.addressable_devices_indices_map(value.shape)
            ]
            moved = jax.make_array_from_single_device_arrays(
                value.shape, intermediate, arrays, dtype=value.dtype)
        moved.block_until_ready()
    if moved.sharding.memory_kind != kind:
        raise RuntimeError('Memory transfer did not establish requested memory kind')
    return moved


def wrap_reshard(reshard_fn):
    """Retain Tunix's public call contract and its chunked transfer boundary."""
    @functools.wraps(reshard_fn)
    def transfer(source, target, *args, **kwargs):
        def sharding(x):
            return x if isinstance(x, jax.sharding.Sharding) else x.sharding
        targets = jax.tree.map(sharding, target)
        staged = jax.tree.map(move_memory_kind, source, targets)
        result = reshard_fn(staged, target, *args, **kwargs)
        # Keep intermediates alive through dispatch and release them before
        # returning to the next chunk. The caller still owns actor/source state.
        jax.block_until_ready(result)
        return result
    return transfer
