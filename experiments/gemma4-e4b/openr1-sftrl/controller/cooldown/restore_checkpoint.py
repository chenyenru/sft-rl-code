"""Copy the source run's checkpoint step into the cooldown branch's own checkpoint directory (runs on a TPU VM in the bucket's
region; Python 3 stdlib and gcloud only). Staged and started by controller/cooldown.py on worker 0; prints RESTORE_* lines.

tunix restores a run only from its own checkpoint directory (base_output_directory/run_name/checkpoints), and restores the
optimizer state only if the checkpoint has one. So the branch's first start needs the source's step directory, whole, under
the branch's directory, and must never see a partial copy:
  - create-once: the branch is READY only when DEST_ROOT/cooldown-restore.json exists; it is written (precondition: no object
    yet) after the copy is verified, and training starts only after the controller has seen it. Once it exists this script
    does nothing again (training later deletes the copied step under its keep-latest-2 policy; it is never copied back).
  - the source is only read: one in-bucket rsync from SOURCE to DEST_ROOT/checkpoints/STEP (server-side copy, no egress, no
    deletes) and listings. SOURCE must be a committed Orbax step holding the full train state: _CHECKPOINT_METADATA,
    model_params/, optimizer_state/ and commit_success.txt (on GCS, Orbax's CommitFileTemporaryPath writes it as the last
    step of finalizing, after commit_timestamp_nsecs, and requires it to treat a step as finalized); otherwise RESTORE_FATAL,
    which the controller treats as final.
  - before copying, the branch's checkpoint directory may hold nothing or only a partial copy of STEP (deleted first, so no
    stale object of the same size can survive the sync); anything else is FATAL.
  - --cancel FILE: the controller touches FILE when it stops this copy; the script exits RESTORE_CANCELLED if FILE exists at
    start, before the copy and before the marker (a launch whose SSH timed out can still start the unit later).
  - after copying, every source object must be in the copy with the same size and nothing more, else RESTORE_FAILED (retried).
    Zero-byte folder markers (keys ending in '/') are left out of every listing: rsync does not copy them (folder_marker).
  - an existing marker counts only if it names the same SOURCE, destination, STEP and --tag (the controller passes its
    recipe digest, so a branch started with another recipe can never adopt this directory); otherwise RESTORE_FATAL.
A listing that fails for any reason other than "matched no objects" stops with RESTORE_FAILED; it is never read as empty.

  restore_checkpoint.py [--tag TAG] --check SOURCE DEST_ROOT STEP
                                                        prints RESTORE_READY, RESTORE_MISSING, RESTORE_FAILED or RESTORE_FATAL
  restore_checkpoint.py [--tag TAG] [--cancel FILE] SOURCE DEST_ROOT STEP
                                                        copy, verify, write the marker; last line RESTORE_READY on success
  restore_checkpoint.py --committed STEP_DIR            prints STEP_COMMITTED, STEP_MISSING <why> or STEP_FAILED <why>
                                                        (the controller's check of the branch's final checkpoint)
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time

MARKER = 'cooldown-restore.json'
LINE = re.compile(r'^\s*(\d+)\s+\S+\s+(gs://\S+)\s*$')   # `gcloud storage ls --long`: size, time, URL (TOTAL lines skipped)
REQUIRED_FILES = ('_CHECKPOINT_METADATA',)
REQUIRED_DIRS = ('model_params/', 'optimizer_state/')
COMMIT_FILE = 'commit_success.txt'


class Fatal(Exception):
  pass


class Failed(Exception):
  pass


class Cancelled(Exception):
  pass


def check_cancel(cancel):
  if cancel and os.path.exists(cancel):
    raise Cancelled(f'{cancel} exists: the controller stopped this copy')


def gcloud(*args, timeout=600):
  return subprocess.run(['gcloud', *args], capture_output=True, text=True, timeout=timeout)


def no_match(result):
  return result.returncode != 0 and 'matched no objects' in (result.stderr or '').lower()


def exists(url):
  r = gcloud('storage', 'ls', url, timeout=120)
  if r.returncode == 0:
    return True
  if no_match(r):
    return False
  raise Failed(f'listing {url}: rc={r.returncode} {(r.stderr or "").strip()[-300:]}')


def folder_marker(key, size):
  """A zero-byte object named like a folder ('' is prefix/ itself, else a key ending in '/'): the empty placeholders a GCS
  client leaves when it makes a directory (the const-LR run's step 2424 holds 5, e.g. model_params/). They carry no data,
  `gcloud storage rsync` never copies them, and Orbax finds step and item directories by their objects, so the copy check
  ignores them (2026-11-30: counting them failed all 3 restores of the cooldown branch, 172 vs 177 objects)."""
  return size == 0 and (key == '' or key.endswith('/'))


def objects(prefix):
  """{path relative to prefix: size} of every object under prefix/ ({} when nothing matches), folder markers left out."""
  r = gcloud('storage', 'ls', '--long', f'{prefix}/**', timeout=1800)
  if no_match(r):
    return {}
  if r.returncode:
    raise Failed(f'listing {prefix}: rc={r.returncode} {(r.stderr or "").strip()[-300:]}')
  out = {}
  for line in r.stdout.splitlines():
    m = LINE.match(line)
    if not m:
      continue
    url = m.group(2)
    if not url.startswith(prefix + '/'):
      raise Failed(f'listing {prefix} returned {url}')
    key, size = url[len(prefix) + 1:], int(m.group(1))
    if not folder_marker(key, size):
      out[key] = size
  return out


def check_args(source, dest_root, step):
  if not (source.startswith('gs://') and dest_root.startswith('gs://')):
    raise Fatal('SOURCE and DEST_ROOT must be gs:// URLs')
  if not re.fullmatch(r'\d+', step) or not source.endswith(f'/checkpoints/{step}'):
    raise Fatal(f'SOURCE {source} is not the checkpoints/{step} directory of a run')
  source_root = source[:-len(f'/checkpoints/{step}')]
  bucket = lambda u: u[5:].split('/', 1)[0]
  if bucket(source) != bucket(dest_root):
    raise Fatal('SOURCE and DEST_ROOT are in different buckets (the copy must stay in the region\'s bucket)')
  if source_root.rstrip('/') == dest_root.rstrip('/') or dest_root.startswith(source_root + '/') or source_root.startswith(dest_root + '/'):
    raise Fatal('DEST_ROOT must be a different run directory from the source run, neither inside the other')


def cat(url):
  r = gcloud('storage', 'cat', url, timeout=120)
  if r.returncode:
    raise Failed(f'reading {url}: rc={r.returncode} {(r.stderr or "").strip()[-300:]}')
  return r.stdout


def committed_state(step_dir, listing):
  """'' if the listing of step_dir is a committed Orbax step with params and optimizer state, else why not."""
  if not listing:
    return f'{step_dir} holds no objects'
  missing = [f for f in REQUIRED_FILES if f not in listing] + [
      d for d in REQUIRED_DIRS if not any(k.startswith(d) and k != d for k in listing)]   # an object strictly beneath it
  if missing:
    return f'{step_dir} lacks {missing}: not a full train state (params + optimizer state)'
  if COMMIT_FILE not in listing:   # Orbax on GCS writes it last (after commit_timestamp_nsecs) and requires it to restore
    return f'{step_dir} has no {COMMIT_FILE}: an unfinished Orbax save'
  return ''


def ready(source, dest_root, step, tag=None):
  """True when the marker exists and names this restore; Fatal when it names another."""
  url = f'{dest_root}/{MARKER}'
  if not exists(url):
    return False
  try:
    info = json.loads(cat(url))
  except ValueError:
    raise Fatal(f'{url} is not JSON') from None
  want = dict(source=source, dest=f'{dest_root}/checkpoints/{step}', step=int(step), tag=tag)
  got = {k: info.get(k) for k in want} if isinstance(info, dict) else {}
  if got != want:
    raise Fatal(f'{url} records {got}, not this restore {want}')
  return True


def restore(source, dest_root, step, cancel=None, tag=None):
  check_args(source, dest_root, step)
  check_cancel(cancel)
  if ready(source, dest_root, step, tag):
    return 'RESTORE_READY already restored'
  dest = f'{dest_root}/checkpoints/{step}'
  present = objects(f'{dest_root}/checkpoints')
  others = sorted({k.split('/', 1)[0] for k in present} - {step})
  if others:
    raise Fatal(f'the branch checkpoint directory already holds {others[:5]} without {MARKER}; refusing to copy over it')
  src = objects(source)
  why = committed_state(source, src)
  if why:
    raise Fatal(f'source: {why}')
  if present:   # only a partial copy of this step (checked above): start clean
    print(f'RESTORE_PHASE=clear files={len(present)}', flush=True)
    r = gcloud('storage', 'rm', '--recursive', dest, timeout=3600)
    if r.returncode and objects(dest):
      raise Failed(f'clearing the partial copy {dest}: rc={r.returncode} {(r.stderr or "").strip()[-300:]}')
  check_cancel(cancel)
  print(f'RESTORE_PHASE=copy files={len(src)} bytes={sum(src.values())}', flush=True)
  r = gcloud('storage', 'rsync', '--recursive', source, dest, timeout=2 * 3600)   # below the controller's 3 h placement deadline
  if r.returncode:
    raise Failed(f'rsync rc={r.returncode}: {(r.stderr or "").strip()[-400:]}')
  print('RESTORE_PHASE=verify', flush=True)
  got = objects(dest)
  if got != src:
    diff = sorted(set(src.items()) ^ set(got.items()))[:4]
    raise Failed(f'copy differs from the source ({len(got)} vs {len(src)} objects; e.g. {diff})')
  check_cancel(cancel)
  info = dict(source=source, dest=dest, step=int(step), tag=tag, files=len(src), bytes=sum(src.values()), at=time.time(),
              host=os.uname().nodename)
  with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
    json.dump(info, f)
  try:
    r = gcloud('storage', 'cp', f.name, f'{dest_root}/{MARKER}', '--if-generation-match=0', timeout=300)
  finally:
    os.unlink(f.name)
  if r.returncode and not ready(source, dest_root, step, tag):
    raise Failed(f'writing {MARKER}: rc={r.returncode} {(r.stderr or "").strip()[-300:]}')
  return f'RESTORE_READY copied files={len(src)} bytes={sum(src.values())}'


def committed(step_dir):
  if not step_dir.startswith('gs://') or not re.search(r'/checkpoints/\d+$', step_dir):
    return 'STEP_FAILED not a gs://.../checkpoints/<step> directory'
  try:
    why = committed_state(step_dir, objects(step_dir))
  except (Failed, subprocess.TimeoutExpired, OSError) as e:
    return f'STEP_FAILED {str(e)[-400:]}'
  return f'STEP_MISSING {why}' if why else 'STEP_COMMITTED'


def main(argv):
  if argv[:1] == ['--committed']:
    if len(argv) != 2:
      print('STEP_FAILED usage: restore_checkpoint.py --committed STEP_DIR', flush=True)
      return 2
    print(committed(argv[1].rstrip('/')), flush=True)
    return 0
  cancel = tag = None
  while argv[:1] in (['--cancel'], ['--tag']) and len(argv) >= 2:
    if argv[0] == '--cancel':
      cancel = argv[1]
    else:
      tag = argv[1]
    argv = argv[2:]
  check = argv[:1] == ['--check']
  args = argv[1:] if check else argv
  if len(args) != 3:
    print('RESTORE_FATAL usage: restore_checkpoint.py [--check] SOURCE DEST_ROOT STEP', flush=True)
    return 2
  source, dest_root, step = (a.rstrip('/') for a in args)
  try:
    if check:
      check_args(source, dest_root, step)
      print('RESTORE_READY' if ready(source, dest_root, step, tag) else 'RESTORE_MISSING', flush=True)
      return 0
    print(restore(source, dest_root, step, cancel, tag), flush=True)
    return 0
  except Cancelled as e:
    print(f'RESTORE_CANCELLED {e}', flush=True)
    return 5
  except Fatal as e:
    print(f'RESTORE_FATAL {e}', flush=True)
    return 3
  except (Failed, subprocess.TimeoutExpired, OSError) as e:
    print(f'RESTORE_FAILED {str(e)[-600:]}', flush=True)
    return 4


if __name__ == '__main__':
  sys.exit(main(sys.argv[1:]))
