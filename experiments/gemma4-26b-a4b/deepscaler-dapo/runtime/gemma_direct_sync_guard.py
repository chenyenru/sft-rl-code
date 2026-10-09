"""Opt-in direct-MaxText Gemma sync repair for the pinned sampler.

No native-HF conversion: the target in this experiment is MaxTextForCausalLM.
Must pass live numerical parity and the one-update smoke before production.
"""
import functools


def wrap_update(original, parent_update, unroll, validate):
    @functools.wraps(original)
    def update(self, updated_weights, filter_types=None):
        additional = self.config.additional_config or {}
        model = additional.get('maxtext_config', {}).get('model_name', '')
        if not self._direct_maxtext_sync or model != 'gemma4-26b':
            return original(self, updated_weights, filter_types)
        if self.to_hf_key_mappings:
            raise ValueError('Gemma direct sync unexpectedly has HF key mappings')
        # A stored native-HF converter must not suppress the structural
        # unrolling needed by the actual direct-MaxText destination.
        source = unroll(updated_weights)
        count = validate(source, self.transformer_state)
        if count <= 0:
            raise ValueError('Gemma direct-sync layer coverage was not established')
        print(f'GEMMA_DIRECT_SYNC_LAYER_COVERAGE parameters={count}; numerical_parity=unverified',
              flush=True)
        return parent_update(self, source, filter_types)
    return update


def install():
    from maxtext.integration.vllm import maxtext_vllm_rollout as rollout
    from tunix.generate.vllm_sampler import VllmSampler
    cls = rollout.MaxTextVllmSampler
    cls.update_params = wrap_update(
        cls.update_params, VllmSampler.update_params,
        rollout.unroll_gemma_scanned_weights,
        rollout.validate_direct_sync_layer_coverage,
    )
