"""Physical placement is independent of the fixed eight-group GRPO batch."""
import json,copy
import os
from pathlib import Path

def topology(accelerator):
    # 8 hosts x 4 chips: training is fsdp8 x tensor4 (one row per accepted group per
    # microbatch, rows split over fsdp); rollout runs one tensor4 vLLM engine per host.
    # data8 x tensor4 (the Qwen3-4B layout) shards FP32 masters and Adam only 4 ways, ~11 GiB
    # per chip, and Qwen3.5's 248k-token vocabulary then leaves too little HBM for the backward pass.
    if accelerator=='v6e-32':return dict(accelerator=accelerator,workers=8,devices=32,local_devices=4,data=1,fsdp=8,tensor=4,per_device_batch_size=0.25)
    raise ValueError('Unsupported DeepScaleR topology: '+str(accelerator))

def placement():
    run=Path(os.environ.get('GRPO_RUN_DIR','/home/rebecca/qwen35-grpo/run'))
    claim=json.loads((run/'claim.json').read_text())
    return topology(claim['identity']['accelerator'])

def resolved_protocol(protocol,layout):
    p=copy.deepcopy(protocol)
    p['trainer'].update(ici_data_parallelism=layout['data'],ici_tensor_parallelism=layout['tensor'],ici_fsdp_parallelism=layout['fsdp'],per_device_batch_size=layout['per_device_batch_size'])
    p['execution_topology']=layout
    assert layout['devices']*layout['per_device_batch_size']==8
    return p
