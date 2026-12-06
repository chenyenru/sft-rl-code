"""Make the google/gemma-4-E4B-it snapshot of an AIME gap-check IT protocol present on this TPU host (eval venv).

argv: protocol.json (its "it" section), local directory. The caller (engine.sh) holds the host's IT snapshot lock and sets
HF_HUB_OFFLINE=0. A directory whose .complete lists every file of it.files with its current size and mtime is used as is (a
file changed since it was checked, even to the same size, gets a new mtime). Otherwise the
snapshot is downloaded straight from Hugging Face to this host (huggingface_hub.snapshot_download of it.repo @ it.revision with
it.allow_patterns and token=False: anonymously, as eval/host_setup.sh fetches the base snapshot), every file of it.files is
checked against its SHA-256 (the 2026-10-25 reference run's manifest), a file that fails is removed with its download record and
fetched once more, and .complete is written last. Prints IT_SNAPSHOT_READY,
or EVAL_FAILED it-snapshot: <why> and exits 3 (a gated or missing repo, a short disk, a changed file).
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys

MARGIN = 2 << 30   # bytes kept free beyond the snapshot


def sha256_file(path):
  digest = hashlib.sha256()
  with open(path, 'rb') as f:
    for block in iter(lambda: f.read(1 << 24), b''):
      digest.update(block)
  return digest.hexdigest()


def complete(local, files):
  """Whether .complete records exactly these files and each still has its recorded size and mtime."""
  try:
    record = json.loads((local / '.complete').read_text())
    return (sorted(record) == sorted(files) and all(record[name]['sha256'] == files[name] for name in files)
            and all([(local / name).stat().st_size, (local / name).stat().st_mtime_ns] == [record[name]['size'],
                                                                                          record[name]['mtime_ns']]
                    for name in files))
  except (OSError, ValueError, KeyError, TypeError):
    return False


def fail(why):
  print(f'EVAL_FAILED it-snapshot: {why}', flush=True)
  return 3


def main(argv):
  it = json.loads(Path(argv[1]).read_text())['it']
  local = Path(argv[2])
  files = it['files']
  if complete(local, files):
    print(f'IT_SNAPSHOT_READY cached {local}', flush=True)
    return 0
  (local / '.complete').unlink(missing_ok=True)
  local.mkdir(parents=True, exist_ok=True)
  # Partial downloads of a killed earlier attempt: abandoned (the caller holds the snapshot lock, so no download runs now), and
  # not every huggingface_hub version resumes them, so they go before the space check.
  for partial in (local / '.cache' / 'huggingface' / 'download').rglob('*.incomplete'):
    partial.unlink(missing_ok=True)
  have = sum((local / name).stat().st_size for name in files if (local / name).is_file())
  need, free = max(it['bytes'] - have, 0) + MARGIN, shutil.disk_usage(local).free
  if free < need:
    return fail(f'disk: {free / 2**30:.1f} GiB free < {need / 2**30:.1f} GiB needed')
  for attempt in (1, 2):
    try:
      from huggingface_hub import snapshot_download  # pylint: disable=import-outside-toplevel
      snapshot_download(it['repo'], revision=it['revision'], local_dir=str(local), allow_patterns=it['allow_patterns'],
                        token=False, max_workers=8)
    except Exception as exc:  # pylint: disable=broad-except
      return fail(f'download of {it["repo"]}@{it["revision"][:12]}: {type(exc).__name__}: {str(exc)[:400]}')
    record, bad = {}, []
    for name, want in sorted(files.items()):
      path = local / name
      got = sha256_file(path) if path.is_file() else 'missing'
      if got != want:
        bad.append(f'{name} has sha256 {got}, not {want}')
        # Removed with huggingface_hub's record of it, so the next download fetches it again instead of trusting the copy.
        path.unlink(missing_ok=True)
        (local / '.cache' / 'huggingface' / 'download' / f'{name}.metadata').unlink(missing_ok=True)
      else:
        record[name] = dict(sha256=got, size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
    if not bad:
      break
    if attempt == 2:
      return fail('; '.join(bad))
    print(f'IT_SNAPSHOT_REFETCH {bad}', flush=True)
  tmp = local / '.complete.tmp'
  tmp.write_text(json.dumps(record, indent=1, sort_keys=True))
  tmp.replace(local / '.complete')
  print(f'IT_SNAPSHOT_READY downloaded {local}', flush=True)
  return 0


if __name__ == '__main__':
  sys.exit(main(sys.argv))
