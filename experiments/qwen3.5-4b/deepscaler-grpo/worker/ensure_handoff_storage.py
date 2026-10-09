"""Prepare private ephemeral RAM storage; no shared filesystem or durable claims."""
from pathlib import Path
import os,subprocess,json
from checkpoint_policy import LOCAL_ROOT
assert LOCAL_ROOT.resolve()==LOCAL_ROOT
LOCAL_ROOT.mkdir(mode=0o700,exist_ok=True)
assert LOCAL_ROOT.stat().st_uid==os.getuid()
if not os.path.ismount(LOCAL_ROOT):
 assert not any(LOCAL_ROOT.iterdir()),'Refusing to mount over existing data'
 memory={l.split(':',1)[0]:int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')}
 assert memory['MemAvailable']>200*1024**3,'Insufficient free host memory'
 subprocess.run(['sudo','-n','mount','-t','tmpfs','-o',f'size=160G,uid={os.getuid()},gid={os.getgid()},mode=0700,nosuid,nodev','tmpfs',str(LOCAL_ROOT)],check=True)
result=subprocess.run(['findmnt','--json','--mountpoint',str(LOCAL_ROOT),'--output','TARGET,FSTYPE,OPTIONS'],capture_output=True,text=True,check=True)
mount=json.loads(result.stdout)['filesystems'][0]
assert mount['fstype']=='tmpfs' and Path(mount['target'])==LOCAL_ROOT
assert LOCAL_ROOT.stat().st_uid==os.getuid()
print('PRIVATE_WORKER_RAM_READY',str(LOCAL_ROOT),flush=True)
