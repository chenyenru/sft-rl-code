"""Model facts the layout rules need: stored parameters, attention heads, and what the sampler cannot shard.

Sources are noted per model. Head counts gate vLLM tensor parallelism (TP must divide the query heads) and decide how
tpu-inference splits TP into attention data parallelism (TP beyond the KV head count becomes attention DP).
"""
from __future__ import annotations   # TPU workers import this under their system python3

from dataclasses import dataclass
import json


@dataclass(frozen=True)
class ModelFacts:
  name: str
  params: float                 # stored parameters
  q_heads: int | None
  kv_heads: int | None
  replicated_params: float = 0.0  # parameters the vLLM sampler keeps whole on every chip
  moe: bool = False             # rollout expert parallelism shards experts (else tpu-inference uses it as attention DP)
  source: str = ''


MODELS = {
    'gemma4-e4b': ModelFacts(
        'gemma4-e4b', params=7.5e9, q_heads=8, kv_heads=2, replicated_params=2.8e9,
        source='heads: rl/zero/hf-config-11b8250e.json; params and the 262,144 x 42 x 256 per-layer embedding table '
               '(replicated by the sampler): E4B rl/zero/layouts.py'),
    'olmicro-2.7b': ModelFacts(
        'olmicro-2.7b', params=2.7e9, q_heads=16, kv_heads=8,
        source='olmicro/label-budget/rl/layouts.py (16 query heads, 8 KV heads, 16 GDN heads)'),
    'gemma4-26b-a4b': ModelFacts(
        'gemma4-26b-a4b', params=26e9, q_heads=None, kv_heads=None, moe=True,
        source='params from the model name (approximate); KV heads differ by layer (8 local, 2 global: deepscaler-dapo '
               'runtime/gemma_production_kernel_contract.py), so the single-count rules are skipped'),
}


def heads_from_hf_config(path):
  """(query heads, KV heads) from a Hugging Face config.json (multimodal configs keep them under text_config)."""
  cfg = json.load(open(path))
  text = cfg.get('text_config', cfg)
  return text['num_attention_heads'], text.get('num_key_value_heads', text['num_attention_heads'])
