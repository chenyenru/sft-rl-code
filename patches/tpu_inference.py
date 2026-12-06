#!/usr/bin/env python3
"""Patch an installed tpu-inference (0.0.0.post2) for multi-host colocated RL.

MaxText and tunix changes live in the third_party forks; tpu-inference is
installed from a pinned sdist, so its two fixes are applied here:

* KV-cache allocation barriers. With MAXTEXT_VLLM_GLOBAL_MESH=1 every JAX host
  dispatches the global-mesh cache allocations; without a barrier hosts can
  interleave them with other collectives and trip TPU launch-id checks.
* Ragged gather fallback. Large expert-parallel meshes can expose more
  SparseCore row partitions than SIMD lanes; fall back to the existing
  TensorCore implementation instead of aborting warmup.

Moved verbatim from grpo-gsm8k-20260912/runtime_patch.py, which the Gemma 4
GRPO production runs applied at startup. Every replacement must match the
pinned source exactly once, or the patch refuses to run.

Opt-in (--gdn-beta-scale, for OLMicro, experiments/olmicro/tpu-parity): a
static `beta_scale` in the fused conv1d + Gated DeltaNet kernel, so beta =
beta_scale * sigmoid(b). OLMicro uses beta = 2 * sigmoid(b); the conv and SiLU
run inside the kernel, so the scale cannot be folded into k or v outside it.
The default 1.0 takes the unmodified code path (a Python-level branch on a
static config field), so Qwen3-Next/Qwen3.5 kernels compile as before.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import py_compile


OLD_KV_IMPORT = '''import jax
import jax.numpy as jnp
'''

NEW_KV_IMPORT = '''import jax
import jax.numpy as jnp
from jax._src import distributed as jax_distributed
'''

OLD_KV_LOGGER = '''logger = init_logger(__name__)

# default layout (order) used by kv cache manager
'''

NEW_KV_LOGGER = '''logger = init_logger(__name__)


def _global_cache_allocation_barrier(stage: str) -> None:
    """Serialize global-mesh cache dispatches across ordinary JAX hosts."""
    if os.environ.get("MAXTEXT_VLLM_GLOBAL_MESH", "").lower() not in (
            "1", "true", "yes", "on") or jax.process_count() == 1:
        return
    jax.effects_barrier()
    client = jax_distributed.global_state.client
    if client is None:
        raise RuntimeError(
            "Global-mesh cache allocation has no JAX coordination client.")
    run_id = os.environ.get("JOB_ID") or os.environ.get("RUN_NAME")
    if not run_id:
        raise RuntimeError(
            "JOB_ID or RUN_NAME is required for cache-allocation barriers.")
    timeout_ms = int(
        os.environ.get("MAXTEXT_VLLM_DISPATCH_BARRIER_TIMEOUT_MS", "1800000"))
    client.wait_at_barrier(f"{run_id}_vllm_cache_{stage}", timeout_ms)


# default layout (order) used by kv cache manager
'''

OLD_KV_INIT = '''    def __init__(self, runner: "TPUModelRunner"):
        self.runner = runner
        # Layer pairings for cross-layer KV sharing.
'''

NEW_KV_INIT = '''    def __init__(self, runner: "TPUModelRunner"):
        self.runner = runner
        # Every initialize/reinitialize pass needs distinct coordination keys.
        self._allocation_generation = 0
        # Layer pairings for cross-layer KV sharing.
'''

OLD_KV_INITIALIZE = '''    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        self.maybe_reinitialize_input_batch(kv_cache_config)
'''

NEW_KV_INITIALIZE = '''    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        allocation_generation = self._allocation_generation
        self._allocation_generation += 1
        _global_cache_allocation_barrier(
            f"{allocation_generation}_initialize_start")
        self.maybe_reinitialize_input_batch(kv_cache_config)
'''

OLD_MAMBA_ALLOCATE = '''                        mamba_allocate = jax.jit(_allocate_mamba,
                                                 out_shardings=sharding)
                        mamba_states.append(mamba_allocate())
'''

NEW_MAMBA_ALLOCATE = '''                        mamba_allocate = jax.jit(_allocate_mamba,
                                                 out_shardings=sharding)
                        allocation_stage = (
                            f"{allocation_generation}_mamba_{i}_{j}_{state_index}")
                        _global_cache_allocation_barrier(allocation_stage)
                        mamba_state = mamba_allocate()
                        jax.block_until_ready(mamba_state)
                        _global_cache_allocation_barrier(
                            allocation_stage + "_complete")
                        mamba_states.append(mamba_state)
'''

OLD_ATTN_ALLOCATE = '''                        kv_cache = create_kv_caches(
                            num_blocks=num_blocks,
                            block_size=block_size,
                            num_kv_heads=layer_spec.num_kv_heads,
                            head_size=layer_spec.head_size,
                            mesh=self.runner.mesh,
                            layer_names=[f'kv_cache_tensor.{i}'],
                            cache_dtype=t2j_dtype(layer_spec.dtype),
                            use_mla=self.use_mla,
                        )[0]
                        kv_caches.append(kv_cache)
'''

NEW_ATTN_ALLOCATE = '''                        allocation_stage = (
                            f"{allocation_generation}_attention_{i}_{j}")
                        _global_cache_allocation_barrier(allocation_stage)
                        kv_cache = create_kv_caches(
                            num_blocks=num_blocks,
                            block_size=block_size,
                            num_kv_heads=layer_spec.num_kv_heads,
                            head_size=layer_spec.head_size,
                            mesh=self.runner.mesh,
                            layer_names=[f'kv_cache_tensor.{i}'],
                            cache_dtype=t2j_dtype(layer_spec.dtype),
                            use_mla=self.use_mla,
                        )[0]
                        jax.block_until_ready(kv_cache)
                        _global_cache_allocation_barrier(
                            allocation_stage + "_complete")
                        kv_caches.append(kv_cache)
'''

OLD_KV_COMPLETE = '''        logger.info(" | ".join(log_parts))

    def delete_kv_cache(self) -> None:
'''

NEW_KV_COMPLETE = '''        _global_cache_allocation_barrier(
            f"{allocation_generation}_initialize_complete")
        logger.info(" | ".join(log_parts))

    def delete_kv_cache(self) -> None:
'''

OLD_RAGGED_PARTITION_GUARD = '''    num_row_partitions = num_cores // num_column_partitions
    assert (num_row_partitions <= num_simd_lanes
            ), f"{num_row_partitions=} must be <= {num_simd_lanes=}"
    num_row_subchunks, row_chunk_size = _calculate_row_tiling(
        input_size, num_simd_lanes, num_row_partitions)
'''

NEW_RAGGED_PARTITION_GUARD = '''    num_row_partitions = num_cores // num_column_partitions
    # Large expert-parallel meshes can expose more SparseCore row partitions
    # than hardware SIMD lanes. The optimized kernel cannot represent that
    # grid; preserve correctness with the existing TensorCore fallback instead
    # of aborting model warmup.
    if num_row_partitions > num_simd_lanes:
        return _fallback_implementation(x, indices, topk_weights,
                                        valid_rows_mask, reduce_group_size)
    num_row_subchunks, row_chunk_size = _calculate_row_tiling(
        input_size, num_simd_lanes, num_row_partitions)
'''


GDN_CFG_OLD = """    window_size: int = 1

    @property
    def chunk_size(self) -> int:
"""

GDN_CFG_NEW = """    window_size: int = 1
    # beta = beta_scale * sigmoid(b). OLMicro: 2.0 (allow_neg_eigval).
    beta_scale: float = 1.0

    @property
    def chunk_size(self) -> int:
"""

GDN_CHUNKED_OLD = """    beta = jax.nn.sigmoid(b_large)
    gating_log = -jnp.exp(a_log) * jax.nn.softplus(a_large + dt_bias)
"""

GDN_CHUNKED_NEW = """    beta = jax.nn.sigmoid(b_large)
    if cfg.beta_scale != 1.0:
        beta = beta * cfg.beta_scale
    gating_log = -jnp.exp(a_log) * jax.nn.softplus(a_large + dt_bias)
"""

GDN_RECURRENT_OLD = """    beta = jax.nn.sigmoid(b_compact)
    gating_log = -jnp.exp(a_log) * jax.nn.softplus(a_compact + dt_bias)
"""

GDN_RECURRENT_NEW = """    beta = jax.nn.sigmoid(b_compact)
    if cfg.beta_scale != 1.0:
        beta = beta * cfg.beta_scale
    gating_log = -jnp.exp(a_log) * jax.nn.softplus(a_compact + dt_bias)
"""

GDN_WRAPPER_STATIC_OLD = """        "zero_initialize_out",
        "compute_precision",
    ),
)"""

GDN_WRAPPER_STATIC_NEW = """        "zero_initialize_out",
        "compute_precision",
        "beta_scale",
    ),
)"""

GDN_WRAPPER_SIG_OLD = """    decode_tile_size: int = 4,
    mixed_tile_size: int = 64,
) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:"""

GDN_WRAPPER_SIG_NEW = """    decode_tile_size: int = 4,
    mixed_tile_size: int = 64,
    beta_scale: float = 1.0,
) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:"""

GDN_WRAPPER_CFG_OLD = """            kq_head_dim=d_k,
            v_head_dim=d_v,
            dtypes=config.Dtypes("""

GDN_WRAPPER_CFG_NEW = """            kq_head_dim=d_k,
            v_head_dim=d_v,
            beta_scale=float(beta_scale),
            dtypes=config.Dtypes("""

GDN_ATTN_SIG_OLD = """    kernel_size: int,
    mesh: jax.sharding.Mesh,
) -> Tuple[Tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:"""

GDN_ATTN_SIG_NEW = """    kernel_size: int,
    mesh: jax.sharding.Mesh,
    beta_scale: float = 1.0,
) -> Tuple[Tuple[jnp.ndarray, jnp.ndarray], jnp.ndarray]:"""

GDN_ATTN_PARTIAL_OLD = """        d_v=d_v,
        kernel_size=kernel_size,
    )

    mapped_fn = jax.shard_map("""

GDN_ATTN_PARTIAL_NEW = """        d_v=d_v,
        kernel_size=kernel_size,
        beta_scale=float(beta_scale),
    )

    mapped_fn = jax.shard_map("""


def replace_once(path: Path, old: str, new: str, marker: str) -> None:
    source = path.read_text()
    if marker in source:
        return
    if source.count(old) != 1:
        raise RuntimeError(f"Pinned source contract changed in {path}")
    path.write_text(source.replace(old, new))
    py_compile.compile(str(path), doraise=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-packages", required=True, type=Path)
    parser.add_argument("--gdn-beta-scale", action="store_true",
                        help="also add the static beta_scale to the fused GDN kernel (OLMicro)")
    args = parser.parse_args()
    kv_manager = args.site_packages / "tpu_inference/runner/kv_cache_manager.py"
    replace_once(kv_manager, OLD_KV_IMPORT, NEW_KV_IMPORT,
                 "from jax._src import distributed as jax_distributed")
    replace_once(kv_manager, OLD_KV_LOGGER, NEW_KV_LOGGER,
                 "def _global_cache_allocation_barrier(stage: str)")
    replace_once(kv_manager, OLD_KV_INIT, NEW_KV_INIT,
                 "self._allocation_generation = 0")
    replace_once(kv_manager, OLD_KV_INITIALIZE, NEW_KV_INITIALIZE,
                 "allocation_generation = self._allocation_generation")
    replace_once(kv_manager, OLD_MAMBA_ALLOCATE, NEW_MAMBA_ALLOCATE,
                 'allocation_stage + "_complete"')
    replace_once(kv_manager, OLD_ATTN_ALLOCATE, NEW_ATTN_ALLOCATE,
                 'f"{allocation_generation}_attention_{i}_{j}"')
    replace_once(kv_manager, OLD_KV_COMPLETE, NEW_KV_COMPLETE,
                 'f"{allocation_generation}_initialize_complete"')
    replace_once(
        args.site_packages
        / "tpu_inference/kernels/sparse_core/ragged_gather_reduce_v2.py",
        OLD_RAGGED_PARTITION_GUARD, NEW_RAGGED_PARTITION_GUARD,
        "Large expert-parallel meshes can expose more SparseCore row partitions")
    if args.gdn_beta_scale:
        gdn = args.site_packages / "tpu_inference/kernels/gdn/v3"
        replace_once(gdn / "config.py", GDN_CFG_OLD, GDN_CFG_NEW, "beta_scale: float = 1.0")
        replace_once(gdn / "compute_gdn.py", GDN_CHUNKED_OLD, GDN_CHUNKED_NEW,
                     "beta = jax.nn.sigmoid(b_large)\n    if cfg.beta_scale")
        replace_once(gdn / "compute_gdn.py", GDN_RECURRENT_OLD, GDN_RECURRENT_NEW,
                     "beta = jax.nn.sigmoid(b_compact)\n    if cfg.beta_scale")
        replace_once(gdn / "wrapper.py", GDN_WRAPPER_STATIC_OLD, GDN_WRAPPER_STATIC_NEW,
                     '"compute_precision",\n        "beta_scale",')
        replace_once(gdn / "wrapper.py", GDN_WRAPPER_SIG_OLD, GDN_WRAPPER_SIG_NEW,
                     "    beta_scale: float = 1.0,\n) -> tuple[")
        replace_once(gdn / "wrapper.py", GDN_WRAPPER_CFG_OLD, GDN_WRAPPER_CFG_NEW,
                     "beta_scale=float(beta_scale),\n            dtypes=")
        attn = args.site_packages / "tpu_inference/layers/common/gdn_attention.py"
        replace_once(attn, GDN_ATTN_SIG_OLD, GDN_ATTN_SIG_NEW, "    beta_scale: float = 1.0,\n) -> Tuple[")
        replace_once(attn, GDN_ATTN_PARTIAL_OLD, GDN_ATTN_PARTIAL_NEW,
                     "        beta_scale=float(beta_scale),\n    )")


if __name__ == "__main__":
    main()
