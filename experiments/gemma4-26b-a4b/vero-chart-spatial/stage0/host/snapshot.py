"""Make the pinned google/gemma-4-26B-A4B snapshot present on this TPU worker (runtime venv; needs huggingface_hub).

    python -I snapshot.py PIN.json LOCAL_DIR small|full

PIN.json (snapshot-24548b62.json): repo, revision, bytes, files {name: sha256}.
  small  the tokenizer and config files (everything in the pin but *.safetensors), a few tens of MB
  full   those and the weights (~52 GB on local disk; /dev/shm is not used, logind clears it when the SSH session ends)
The files come straight from Hugging Face to this host (snapshot_download of repo @ revision, token=False: the
repository is public; read-only). Every file of the mode is checked against its pinned SHA-256; a file that fails is
removed with its download record and fetched once more. LOCAL_DIR/.complete-<mode> is written last and records each
file's size and mtime, so a later call returns without hashing 52 GB again unless a file changed; the small files
(tokenizer, configs) are hashed again on every call all the same.
(The method of experiments/gemma4-e4b/openr1-sftrl/controller/gap_check/it_snapshot.py, with a mode.)
Prints SNAPSHOT_READY mode=<mode> <cached|downloaded>, or SNAPSHOT_FAIL <why> and exits 4 when the download itself
failed (the network or Hugging Face: a rerun may fix it) or 3 for anything else (a short disk, a file whose hash is
still wrong after one refetch).
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys

MARGIN = 4 << 30   # bytes kept free beyond the snapshot


def sha256_file(path):
  digest = hashlib.sha256()
  with open(path, 'rb') as f:
    for block in iter(lambda: f.read(1 << 24), b''):
      digest.update(block)
  return digest.hexdigest()


def mode_files(pin, mode):
  if mode not in ('small', 'full'):
    raise ValueError(f'mode {mode!r}: small or full')
  return {n: h for n, h in pin['files'].items() if mode == 'full' or not n.endswith('.safetensors')}


def complete(local, files, mode):
  """Whether .complete-<mode> records exactly these files, each still has its recorded size and mtime, and every file
  but the weights still has its pinned SHA-256: the tokenizer and config files (a few tens of MB, read by every step)
  are hashed on every call; only the 52 GB of weights are taken by size and mtime after their one full hash."""
  try:
    record = json.loads((local / f'.complete-{mode}').read_text())
    if sorted(record) != sorted(files) or any(record[n]['sha256'] != files[n] for n in files):
      return False
    for name in files:
      stat = (local / name).stat()
      if [stat.st_size, stat.st_mtime_ns] != [record[name]['size'], record[name]['mtime_ns']]:
        return False
      if not name.endswith('.safetensors') and sha256_file(local / name) != files[name]:
        return False
    return True
  except (OSError, ValueError, KeyError, TypeError):
    return False


def fail(why, code=3):
  print(f'SNAPSHOT_FAIL {why}', flush=True)
  return code


def main(argv):
  pin = json.loads(Path(argv[1]).read_text())
  local, mode = Path(argv[2]), argv[3]
  files = mode_files(pin, mode)
  if complete(local, files, mode):
    print(f'SNAPSHOT_READY mode={mode} cached {local}', flush=True)
    return 0
  (local / f'.complete-{mode}').unlink(missing_ok=True)
  local.mkdir(parents=True, exist_ok=True)
  # partial downloads of a killed earlier attempt (the caller holds the snapshot lock, so no download runs now)
  for partial in (local / '.cache' / 'huggingface' / 'download').rglob('*.incomplete'):
    partial.unlink(missing_ok=True)
  if mode == 'full':
    have = sum((local / n).stat().st_size for n in files if (local / n).is_file())
    need, free = max(pin['bytes'] - have, 0) + MARGIN, shutil.disk_usage(local).free
    if free < need:
      return fail(f'disk: {free / 2**30:.1f} GiB free < {need / 2**30:.1f} GiB needed in {local}')
  record = {}
  for attempt in (1, 2):
    try:
      from huggingface_hub import snapshot_download  # pylint: disable=import-outside-toplevel
      snapshot_download(pin['repo'], revision=pin['revision'], local_dir=str(local), allow_patterns=sorted(files),
                        token=False, max_workers=8)
    except Exception as exc:  # pylint: disable=broad-except
      return fail(f'download of {pin["repo"]}@{pin["revision"][:12]}: {type(exc).__name__}: {str(exc)[:300]}', code=4)
    with ThreadPoolExecutor(4) as pool:   # hashlib releases the GIL: the two weight shards hash in parallel
      got = dict(zip(sorted(files), pool.map(lambda n: sha256_file(local / n) if (local / n).is_file() else 'missing',
                                             sorted(files))))
    record, bad = {}, []
    for name, want in sorted(files.items()):
      path = local / name
      if got[name] != want:
        bad.append(f'{name} has sha256 {got[name]}, not {want}')
        # removed with huggingface_hub's record of it, so the next download fetches it again instead of trusting it
        path.unlink(missing_ok=True)
        (local / '.cache' / 'huggingface' / 'download' / f'{name}.metadata').unlink(missing_ok=True)
      else:
        record[name] = dict(sha256=got[name], size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
    if not bad:
      break
    if attempt == 2:
      return fail('; '.join(bad)[:400])
    print(f'SNAPSHOT_REFETCH {bad}', flush=True)
  tmp = local / f'.complete-{mode}.tmp'
  tmp.write_text(json.dumps(record, indent=1, sort_keys=True))
  tmp.replace(local / f'.complete-{mode}')
  print(f'SNAPSHOT_READY mode={mode} downloaded {local}', flush=True)
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
