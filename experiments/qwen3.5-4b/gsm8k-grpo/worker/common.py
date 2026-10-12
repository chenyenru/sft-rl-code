"""Paths and small helpers shared by the coordinator, the host agents and their phases.

Code is staged per bundle under src/<key>; run state lives in a fixed run directory
so that a code update does not lose claims, progress or local handoffs.
"""
import os,json,time,hashlib,urllib.request
from pathlib import Path
CODE=Path(__file__).resolve().parent
BASE=Path(os.environ.get('GRPO_BASE','/home/rebecca/qwen35-gsm8k-grpo'))
R=Path(os.environ.get('GRPO_RUN_DIR',str(BASE/'run')))
T=BASE/'runtime'
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,default=str));t.replace(p)
from topology import placement,resolved_protocol
def config():return resolved_protocol(json.loads((CODE/'protocol.json').read_text()),placement())
def phase(name,**kw):
 save(R/'progress.json',dict(phase=name,at=time.time(),**kw));print(name,json.dumps(kw),flush=True)
def api(path,payload=None,timeout=60):
 c=json.loads((R/'claim.json').read_text());body=json.dumps(payload).encode() if payload is not None else None
 req=urllib.request.Request('http://'+c['coordinator']+':18777'+path,data=body,headers={'Authorization':'Bearer '+c['claim_token'],'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout) as response:return json.load(response)
