"""Final step of the visual base eval, on one VM of the site's slice (the launcher runs it over SSH and reads its last line).

stdin: {"zone": ..., "bucket": ..., "out_prefix": ..., "scores": {score job id: {"prefix": its collected attempt, "files":
{summary file: sha256}}}} (base-eval/visual/suite.py finalize_input). Each summary file is downloaded from its collected
attempt, checked against its sha256, and copied create-once to <out_prefix>/final/<score job id>/<file>; a copy already
there (an earlier final step) is downloaded and must have the same sha256. The VM must be in the site's zone, the site's
bucket must be the bucket of the VM's own region (REGION_BUCKETS, from the metadata zone), and every bucket path must be
under it. Prints one line:
  FINAL {"final_prefix": ..., "scores": {score job id: {file: sha256}}}
or FINAL_FAILED <reason>. Standard library only (the VM's python3 and gcloud).
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

# the one bucket a VM in each region may use (visual_kind.py has the same table); None until main() checked the region
REGION_BUCKETS = {'europe-west4': 'rebecca_europe_west4', 'us-east5': 'rebecca_east5'}
BUCKET = None


def gs(args, timeout=600):
  for a in args:
    if a.startswith('gs://') and (BUCKET is None or not a.startswith(f'gs://{BUCKET}/')):
      raise RuntimeError(f'refusing a bucket path outside gs://{BUCKET}: {a}')
  return subprocess.run(['gcloud', 'storage', *args], capture_output=True, text=True, timeout=timeout)


def sha(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def zone():
  req = urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone', headers={'Metadata-Flavor': 'Google'})
  with urllib.request.urlopen(req, timeout=10) as r:
    return r.read().decode().rsplit('/', 1)[-1]


def main():
  global BUCKET  # pylint: disable=global-statement
  try:
    spec = json.loads(sys.stdin.read())
    out = spec['out_prefix']
    z = zone()
    mine = REGION_BUCKETS.get(z.rsplit('-', 1)[0])
    if z != spec.get('zone') or mine is None or spec.get('bucket') != mine or not out.startswith(f'gs://{mine}/'):
      raise RuntimeError(f'region check failed: VM zone {z} (its bucket {mine}), site {spec.get("zone")} {spec.get("bucket")}, output {out}')
    BUCKET = mine
    final = f'{out}/final'
    result = {}
    with tempfile.TemporaryDirectory() as d:
      for sid, s in sorted(spec['scores'].items()):
        if not s['prefix'].startswith(f'{out}/'):
          raise RuntimeError(f'{sid}: attempt {s["prefix"]} is not under {out}')
        result[sid] = {}
        for name, want in sorted(s['files'].items()):
          local = Path(d) / f'{sid}-{name}'
          r = gs(['cp', f'{s["prefix"]}/{name}', str(local)])
          if r.returncode or sha(local) != want:
            raise RuntimeError(f'{sid}/{name}: not the collected file ({r.stderr[-200:]})')
          dst = f'{final}/{sid}/{name}'
          r = gs(['cp', '--if-generation-match=0', str(local), dst])
          if r.returncode:
            if 'precondition' not in r.stderr.lower() and '412' not in r.stderr:
              raise RuntimeError(f'copy to {dst}: {r.stderr[-200:]}')
            again = Path(d) / f'{sid}-{name}.final'
            r = gs(['cp', dst, str(again)])
            if r.returncode or sha(again) != want:
              raise RuntimeError(f'{dst} exists with other bytes')
          result[sid][name] = want
    print('FINAL ' + json.dumps(dict(final_prefix=final, scores=result), sort_keys=True))
    return 0
  except Exception as e:  # pylint: disable=broad-except
    print(f'FINAL_FAILED {type(e).__name__}: {str(e)[:500]}')
    return 1


if __name__ == '__main__':
  sys.exit(main())
