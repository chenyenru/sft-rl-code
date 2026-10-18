"""Host-local JAX persistent cache for the per-step update processes, seeded from the regional bucket.

JAX 0.11 looks every compile up in the persistent cache; on a gs:// dir each miss is a HEAD plus a prefix
list (~895 List + ~924 Meta per update, ~$0.55/day), and only process 0 ever writes. So update.py now
uses a host-local dir, and the bucket holds a copy plus MANIFEST.json naming its entries:

- sync_down (every host, before an update): one GET of the manifest, then a GET by name for each listed
  entry this host lacks. A no-op after the first step on a placement.
- sync_up (worker 0, after a successful update): local *-cache files not in the manifest are uploaded
  create-once (if_generation_match=0), then the manifest is rewritten with if_generation_match=<read
  generation>. In steady state nothing is new: no writes.

No call lists the bucket. A failed sync only means a recompile (same programs, same numerics), so callers
log the error and carry on. Entry names are JAX's '<module>-<hash>-cache'; anything else is ignored.
"""
import json,os,re,time
from pathlib import Path
PREFIX='qwen35-deepscaler-grpo/jax-cache/trainer'
MANIFEST='MANIFEST.json'
ENTRY=re.compile(r'[A-Za-z0-9_.\-]+-cache')

def _precondition_failed(e):return getattr(e,'code',None)==412 or type(e).__name__=='PreconditionFailed'
def _not_found(e):return getattr(e,'code',None)==404 or type(e).__name__=='NotFound'

def read_manifest(bucket,prefix=PREFIX):
 """Returns (entries {name: size}, generation); generation 0 when there is no manifest yet."""
 blob=bucket.blob(prefix+'/'+MANIFEST)
 try:data=blob.download_as_bytes(timeout=60)
 except Exception as e:
  if _not_found(e):return {},0
  raise
 if blob.generation is None:blob.reload(timeout=60)  # older clients do not keep the download's generation header
 return {k:int(v['size']) for k,v in json.loads(data)['entries'].items() if ENTRY.fullmatch(k)},int(blob.generation)

def local_entries(local):
 return {p.name:p.stat().st_size for p in Path(local).glob('*-cache') if p.is_file() and ENTRY.fullmatch(p.name)}

def sync_down(bucket,local,prefix=PREFIX):
 """Fetch manifest entries missing (or of the wrong size) locally. Returns a summary for the status file."""
 local=Path(local);local.mkdir(parents=True,exist_ok=True)
 entries,generation=read_manifest(bucket,prefix);have=local_entries(local);fetched=[];errors={}
 for name,size in sorted(entries.items()):
  if have.get(name)==size:continue
  tmp=local/f'.{name}.{os.getpid()}.tmp'
  try:
   bucket.blob(prefix+'/'+name).download_to_filename(str(tmp),timeout=600)
   if tmp.stat().st_size!=size:raise RuntimeError(f'{name}: {tmp.stat().st_size} bytes, manifest says {size}')
   tmp.replace(local/name);fetched.append(name)  # JAX never sees a partial file
  except Exception as e:errors[name]=str(e)[:200]  # that program is compiled instead
  finally:
   if tmp.exists():tmp.unlink()
 return dict(manifest=entries,manifest_generation=generation,fetched=fetched,errors=errors,local_entries=len(local_entries(local)))

def sync_up(bucket,local,generation,known,prefix=PREFIX,attempts=5):
 """Publish local entries absent from the manifest sync_down read before the update (known, generation)."""
 new={k:v for k,v in local_entries(local).items() if k not in known}
 if not new:return dict(uploaded=[],manifest_generation=generation)
 uploaded=[]
 for name in sorted(new):
  try:bucket.blob(prefix+'/'+name).upload_from_filename(str(Path(local)/name),if_generation_match=0,timeout=600);uploaded.append(name)
  except Exception as e:
   if not _precondition_failed(e):raise  # already there: same key, same program
 entries=dict(known)
 for i in range(attempts):
  entries.update(new);blob=bucket.blob(prefix+'/'+MANIFEST)
  body=json.dumps(dict(entries={k:dict(size=v) for k,v in sorted(entries.items())},updated_at=time.time()),sort_keys=True)
  try:
   blob.upload_from_string(body,content_type='application/json',if_generation_match=generation,timeout=60)
   return dict(uploaded=uploaded,manifest_entries=len(entries),manifest_generation=int(blob.generation))
  except Exception as e:
   if not _precondition_failed(e) or i==attempts-1:raise
   entries,generation=read_manifest(bucket,prefix)  # someone else rewrote it: merge and retry
