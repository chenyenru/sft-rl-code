"""Scoped Gemma smoke kernel checks and actor-equivalent inference routing."""
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import textwrap

FUSED_SHA='98d5cb0f385f5a3a633ec2617642469e888f8d9858f4740e4c1868a876a18ecf'
MOE_SHA='6f8c38e0d4b43c2c0730481a1a5ed71f441c55c15c9746ec87a527802a5de28a'
# These alter semantics or select an unvalidated implementation at import time.
DISABLED_ENV=('FORCE_MOE_RANDOM_ROUTING','MOE_APPROX_TOPK','USE_BATCHED_RPA_KERNEL',
              'USE_BATCHED_RPA_SEQ_ON_LANE','USE_2D_TP')
SEMANTIC_FIELDS=('model_name','dtype','matmul_precision','base_num_decoder_layers','emb_dim',
    'num_query_heads','head_dim','global_head_dim','sliding_window_size',
    'local_rope_max_timescale','global_rope_max_timescale','local_rope_proportion',
    'global_rope_proportion','share_kv_projections','qk_norm_with_scale','v_norm_with_scale',
    'normalization_layer_epsilon','use_post_attn_norm','use_post_ffw_norm','fused_qkv','num_experts','num_experts_per_tok','norm_topk_prob',
    'float32_gate_logits','routed_score_func','fuse_expert_scales','mlp_activations',
    'mlp_activations_limit','logits_via_embedding','normalize_embedding_logits',
    'logits_dot_in_fp32','cast_logits_to_fp32','final_logits_soft_cap','attn_logits_soft_cap',
    'quantization','quantize_kvcache','dropout_rate','use_random_routing')


def validate_environment(environ=None):
    env=os.environ if environ is None else environ
    for name in DISABLED_ENV:
        if env.get(name,'0').lower() not in ('','0','false','no','off'):
            raise ValueError('Unvalidated kernel override: '+name)
    return {name:env.get(name,'<default false>') for name in DISABLED_ENV}


def validate_effective(actor,rollout,hf,mesh):
    """Compare actual runtime configs, including architecture and allowed padding."""
    for key in SEMANTIC_FIELDS:
        if key not in actor or key not in rollout or actor[key]!=rollout[key]:
            raise ValueError(f'Actor/rollout semantic mismatch: {key}: {actor.get(key)!r} / {rollout.get(key)!r}')
    # weight_dtype: the trainer may hold fp32 master weights (2026-10-01 restart) while the rollout
    # engine always runs bf16 copies; the transfer casts. Compute dtype is still compared above.
    if actor.get('weight_dtype') not in ('float32','bfloat16') or rollout.get('weight_dtype')!='bfloat16':
        raise ValueError(f"Unvalidated weight dtypes: actor {actor.get('weight_dtype')!r} / rollout {rollout.get('weight_dtype')!r}")
    if actor.get('dtype')!='bfloat16':raise ValueError('Unvalidated compute dtype: '+repr(actor.get('dtype')))
    ep=actor.get('rollout_expert_parallelism')
    if ep not in (4,8,16) or actor.get('rollout_tensor_parallelism')!=2 or actor.get('rollout_data_parallelism')!=1:
        raise ValueError('Unvalidated requested inference mesh')
    expected={'data':1,'attn_dp':1,'attn_dp_expert':ep//4,'expert':4,'model':2,'dcp':1,'pcp':1}
    if dict(mesh)!=expected:raise ValueError('Unvalidated physical inference mesh: '+str(mesh))
    for key,val in {'attention':'vllm_rpa','enable_dp_attention':True,'prefuse_moe_weights':True,
                    'fuse_expert_scales':False,'padded_base_moe_mlp_dim':1024}.items():
        if rollout.get(key)!=val:raise ValueError('Unvalidated inference setting: '+key)
    if actor['attention']!='flash':raise ValueError('Unvalidated actor attention')
    for key,val in {'attn_logits_soft_cap':None,'quantization':'','quantize_kvcache':False,'dropout_rate':0.,'use_random_routing':False}.items():
        if rollout.get(key)!=val:raise ValueError('Unvalidated precision or attention behavior: '+key)
    # KV heads are repeated only along the real attention-head mesh, not EP32.
    if actor['num_kv_heads']!=8 or actor['global_num_kv_heads']!=2 or rollout['num_kv_heads']!=8 or rollout['global_num_kv_heads']!=8:
        raise ValueError('Unvalidated local/global KV expansion')
    pattern=['sliding_attention']*5+['full_attention']
    if hf.get('layer_types')!=pattern*5:raise ValueError('HF attention pattern mismatch')
    expected_hf={'head_dim':256,'global_head_dim':512,'num_key_value_heads':8,
                 'num_global_key_value_heads':2,'num_kv_shared_layers':0,
                 'sliding_window':1024,'hidden_size':2816,'num_attention_heads':16,
                 'num_experts':128,'top_k_experts':8,'moe_intermediate_size':704,
                 'hidden_activation':'gelu_pytorch_tanh','final_logit_softcapping':30.0}
    for key,val in expected_hf.items():
        if hf.get(key)!=val:raise ValueError('HF kernel geometry mismatch: '+key)
    return {'semantic_fields_checked':list(SEMANTIC_FIELDS),'mesh':dict(mesh),
            'attention_head_shards':8,'attention_batch_shards':ep//4,'kernel_expert_shards':ep*2,
            'local_head_dim':256,'global_head_dim':512,'local_window':1024,
            'routing':'actor top-k on logits; FP32 softmax; BF16 selected weights then normalization'}


def validate_backend(num_cache_groups,cache_dtype,logprobs_mode,engine_dtype='bfloat16'):
    if num_cache_groups!=1:
        raise ValueError('Adapter collapses per-layer metadata; multiple KV groups require a separate fix')
    # TPUModelRunner stores torch.dtype here; the kernels convert it to JAX.
    dtype=str(cache_dtype).removeprefix('torch.')
    if dtype!='bfloat16':raise ValueError('Unvalidated KV cache precision: '+str(cache_dtype))
    # The engine dtype is set independently of the MaxText weight_dtype (fp32 master weights).
    engine=str(engine_dtype).removeprefix('torch.')
    if engine!='bfloat16':raise ValueError('Unvalidated vLLM engine precision: '+str(engine_dtype))
    if logprobs_mode!='raw_logprobs':raise ValueError('Diagnostic requires raw log probabilities')
    return {'kv_cache_groups':num_cache_groups,'kv_cache_dtype':dtype,'engine_dtype':engine,'logprobs_mode':logprobs_mode}


def actor_routing(gating_output,topk,dtype):
    import jax
    import jax.numpy as jnp
    probs=jax.nn.softmax(gating_output.astype(jnp.float32),axis=-1)
    _,indices=jax.lax.top_k(gating_output,topk)
    weights=jnp.take_along_axis(probs,indices,axis=-1).astype(dtype)
    # Native fused kernel performs the subsequent renormalization unchanged.
    return weights,indices


def corrected_fused_source(source):
    start='    topk_weights = apply_scoring_fn(scoring_fn, gating_output)\n'
    end='    if renormalize:\n'
    if source.count(start)!=1 or source.count(end)!=1:raise ValueError('Unknown fused routing source')
    begin=source.index(start);finish=source.index(end,begin)
    replacement='''    if scoring_fn != "softmax" or hash_based_topk_indices is not None or expert_score_correction_bias is not None:
        raise ValueError("Unsupported Gemma routing override")
    if envs.MOE_APPROX_TOPK or envs.FORCE_MOE_RANDOM_ROUTING:
        raise ValueError("Gemma actor parity requires exact deterministic routing")
    topk_weights, topk_indices = _gemma_actor_routing(gating_output, topk, dtype)
'''
    return source[:begin]+replacement+source[finish:]


def install(audit):
    if not __import__('layouts').current():raise RuntimeError('Kernel contract is scoped to a validated Gemma layout (layouts.py)')
    validate_environment()
    from maxtext.layers import moe
    from tpu_inference.layers.common import fused_moe_gmm as fused
    for module,digest in ((moe,MOE_SHA),(fused,FUSED_SHA)):
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Kernel source changed; re-audit '+module.__name__)
    raw=inspect.unwrap(fused.fused_moe_func)
    source=corrected_fused_source(textwrap.dedent(inspect.getsource(raw)))
    namespace=dict(raw.__globals__,_gemma_actor_routing=actor_routing)
    exec(compile(source,'<gemma actor-equivalent fused routing>','exec'),namespace)
    private_kernel=namespace['fused_moe_func']
    original=moe.RoutedMoE.fused_moe_matmul
    method_source=textwrap.dedent(inspect.getsource(original))
    needle='from tpu_inference.layers.common.fused_moe_gmm import fused_moe_func'
    if method_source.count(needle)!=1:raise RuntimeError('Unknown MaxText fused kernel binding')
    method_source=method_source.replace(needle,'fused_moe_func = _gemma_fused_kernel')
    scope=dict(original.__globals__,_gemma_fused_kernel=private_kernel)
    exec(compile(method_source,'<gemma private kernel binding>','exec'),scope)
    corrected=scope['fused_moe_matmul']
    @functools.wraps(original)
    def selected(self,*args,**kwargs):
        if self.config.model_name=='gemma4-26b':return corrected(self,*args,**kwargs)
        return original(self,*args,**kwargs)
    moe.RoutedMoE.fused_moe_matmul=selected
    record={'scope':'Gemma4-26b smoke only; native module unchanged',
            'environment':validate_environment(),'original_moe_sha256':MOE_SHA,'original_fused_sha256':FUSED_SHA,
            'corrected_kernel_sha256':hashlib.sha256(source.encode()).hexdigest(),
            'corrected_binding_sha256':hashlib.sha256(method_source.encode()).hexdigest()}
    (audit/'kernel-contract.json').write_text(json.dumps(record,indent=2)+'\n')
    (audit/'effective-fused-kernel.py').write_text(source)
    (audit/'effective-moe-binding.py').write_text(method_source)
