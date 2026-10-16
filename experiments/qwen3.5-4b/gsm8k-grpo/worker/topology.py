"""Physical placement is independent of the fixed 32-prompt x 8-completion GRPO batch."""
import json,copy
import os
from pathlib import Path

GROUPS = 32
COMPLETIONS = 8
SEQUENCES = GROUPS * COMPLETIONS

def topology(accelerator):
    # 8 hosts x 4 chips: training is fsdp8 x tensor4, rollout one tensor4 vLLM engine per host (as in
    # the DeepScaleR port). Rows are 4096 tokens (256 prompt + 3840 completion) instead of 10,240, so a
    # microbatch holds ~2.5x the rows the DeepScaleR layout fitted: v5p-64 64 rows (4 microbatches, the
    # Gemma run's 8-prompt x 8 microbatch), v6e-32 16 rows (16 microbatches). Microbatches are contiguous
    # slices of the 256 completions; the loss is a global sequence-mean, so the split is summation order only.
    # rollout_groups: 8-completion groups per host engine batch (max_num_seqs 32).
    if accelerator=='v6e-32':return dict(accelerator=accelerator,workers=8,devices=32,local_devices=4,data=1,fsdp=8,tensor=4,per_device_batch_size=0.5,rollout_groups=4)
    if accelerator=='v5p-64':return dict(accelerator=accelerator,workers=8,devices=32,local_devices=4,data=1,fsdp=8,tensor=4,per_device_batch_size=2,rollout_groups=4)
    # 2026-10-16 (v5p-64 replacement stuck): same batch on half / double the hosts. v5p-32 keeps v5p-64's per-device rows
    # (32-row microbatches, 8 of them; FSDP shards double but fit in 95 GB HBM); v6e-64 keeps v6e-32's per-device rows
    # (32-row microbatches, 8 of them) and takes 2 groups per host engine batch so all 16 engines share the 32 prompts.
    if accelerator=='v5p-32':return dict(accelerator=accelerator,workers=4,devices=16,local_devices=4,data=1,fsdp=4,tensor=4,per_device_batch_size=2,rollout_groups=4)
    if accelerator=='v6e-64':return dict(accelerator=accelerator,workers=16,devices=64,local_devices=4,data=1,fsdp=16,tensor=4,per_device_batch_size=0.5,rollout_groups=2)
    raise ValueError('Unsupported GSM8K topology: '+str(accelerator))

def placement():
    run=Path(os.environ.get('GRPO_RUN_DIR','/home/rebecca/qwen35-gsm8k-grpo/run'))
    claim=json.loads((run/'claim.json').read_text())
    return topology(claim['identity']['accelerator'])

def resolved_protocol(protocol,layout):
    p=copy.deepcopy(protocol)
    p['trainer'].update(ici_data_parallelism=layout['data'],ici_tensor_parallelism=layout['tensor'],ici_fsdp_parallelism=layout['fsdp'],per_device_batch_size=layout['per_device_batch_size'])
    p['execution_topology']=layout
    rows=layout['devices']*layout['per_device_batch_size']
    assert rows==int(rows) and SEQUENCES%int(rows)==0,rows
    assert layout['rollout_groups']*COMPLETIONS<=p['engine']['max_num_seqs']
    return p
