"""Scope NNX offloading to actual NNX models; vLLM owns its device buffers."""
import functools
import hashlib
import inspect
import json
import textwrap


def guard_updates(fn):
    source=textwrap.dedent(inspect.getsource(fn))
    anchor='if self.cluster_config.offload_to_cpu:'
    if source.count(anchor)!=2:raise RuntimeError('Pinned rollout ownership call sites changed: '+fn.__name__)
    patched=source.replace(anchor,'if self.cluster_config.offload_to_cpu and model is not None:')
    scope=dict(fn.__globals__);exec(compile('from __future__ import annotations\n'+patched,inspect.getfile(fn),'exec'),scope)
    return functools.wraps(fn)(scope[fn.__name__]),{'method':fn.__name__,'original_sha256':hashlib.sha256(source.encode()).hexdigest(),'patched_sha256':hashlib.sha256(patched.encode()).hexdigest()}


def skip_external_model(fn):
    @functools.wraps(fn)
    def call(self,model,role):
        if model is None:
            if getattr(role,'name',None)!='ROLLOUT':raise ValueError('Missing model for non-rollout offload')
            return
        return fn(self,model,role)
    return call


def install(engine,audit):
    evidence=[]
    for name in ['generate','get_old_per_token_logps']:
        fn,proof=guard_updates(getattr(engine,name));setattr(engine,name,fn);evidence.append(proof)
    for name in ['_maybe_load_model_from_cpu','_maybe_offload_model_to_cpu']:
        setattr(engine,name,skip_external_model(getattr(engine,name)))
    (audit/'rollout-ownership.json').write_text(json.dumps({'patches':evidence,'vllm_weights':'remain device resident; not NNX-offloaded','actor_reference':'existing offload policy retained'},indent=2)+'\n')
