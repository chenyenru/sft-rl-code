"""Bound peak initialization temporaries without changing initial values or sharding."""


def create_bounded(abstract_model, init_fn, mesh=None, named_sharding=None, *, max_group_bytes=1024**3):
    import jax
    from flax import nnx
    from maxtext.utils import maxtext_utils_nnx
    graphdef, abstract_state = nnx.split(abstract_model)
    if named_sharding is None:
        named_sharding = maxtext_utils_nnx.nnx_extract_named_sharding(abstract_state)
    if mesh is None:
        mesh = abstract_model.mesh
    leaves, tree = jax.tree.flatten(abstract_state)
    shardings, shard_tree = jax.tree.flatten(named_sharding)
    assert tree == shard_tree
    groups, group, size = [], [], 0
    for i, leaf in enumerate(leaves):
        n = leaf.size * leaf.dtype.itemsize
        if group and size + n > max_group_bytes:
            groups.append(tuple(group)); group, size = [], 0
        group.append(i); size += n
    if group:
        groups.append(tuple(group))
    result = [None] * len(leaves)
    with jax.set_mesh(mesh):
        for number, indices in enumerate(groups):
            # Re-trace the SAME full initializer and RNG sequence. Returning only
            # this group lets XLA eliminate other allocations; no RNG is reseeded.
            def selected():
                state = nnx.state(init_fn())
                flat, actual_tree = jax.tree.flatten(state)
                assert actual_tree == tree
                return tuple(flat[i] for i in indices)
            compiled = jax.jit(selected, out_shardings=tuple(shardings[i] for i in indices))
            values = compiled()
            jax.block_until_ready(values)
            for i, value in zip(indices, values, strict=True):
                result[i] = value
            compiled.clear_cache()
            print(f'GRPO_BOUNDED_INIT group={number+1}/{len(groups)} leaves={len(indices)}', flush=True)
    return nnx.merge(graphdef, jax.tree.unflatten(tree, result))


def install():
    from maxtext.utils import maxtext_utils_nnx
    maxtext_utils_nnx.create_nnx_sharded_model = create_bounded
