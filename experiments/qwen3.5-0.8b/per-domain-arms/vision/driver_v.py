#!/usr/bin/env python3
"""Controller-side driver of track V's gate job (TRACK-V.md): track T's train/driver.py (Jobman claims under the study's
training experiment, one us-east5 v6e-8, preemption retries, fenced kills, one result line back) with two changes:
the staged tarball also carries per-domain-arms/vision/, and the job on the VM is vision/v_host.sh instead of
train/t_host.sh (it runs t_host.sh's setup part itself). The job file is a T job of kind "smoke" (the kind whose
t_host.sh preamble may convert), e.g. {"kind": "smoke", "run": "q35v-gate", "mode": "nonthinking", "note": "vision"}.

  driver_v.py OUT_DIR --job JOB_JSON [--max-wait-h H] [--bundle DIR]
"""
import inspect
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'train'))
import driver as td  # noqa: E402

_build_stage = td.build_stage


def build_stage(out_dir, job):
  """T's tarball plus per-domain-arms/vision (code only)."""
  import io  # pylint: disable=import-outside-toplevel
  import tarfile  # pylint: disable=import-outside-toplevel
  tar_path = _build_stage(out_dir, job)
  extra = sorted(f for f in HERE.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix != '.pyc')
  with tarfile.open(tar_path, 'a') as t:
    have = set(t.getnames())
    for f in extra:
      arc = f'per-domain-arms/{f.relative_to(HERE.parent)}'
      if arc in have:
        raise SystemExit(f'{arc} is staged twice')
      data = f.read_bytes()
      ti = tarfile.TarInfo(arc)
      ti.size, ti.mode, ti.mtime = len(data), f.stat().st_mode & 0o777, 0
      t.addfile(ti, io.BytesIO(data))
  return tar_path


def _vision_drive():
  src = inspect.getsource(td.drive)
  old = '$HOME/q35t/src/per-domain-arms/train/t_host.sh'
  if src.count(old) != 1:
    raise SystemExit('train/driver.py drive() no longer launches t_host.sh as expected; update driver_v.py')
  ns = {}
  exec(compile(src.replace(old, '$HOME/q35t/src/per-domain-arms/vision/v_host.sh'), td.__file__, 'exec'),  # pylint: disable=exec-used
       td.__dict__, ns)
  return ns['drive']


def check_bundle():
  """The bundle must be built from a qwen35-08b-vision commit (track T's default bundle has no vision tower)."""
  import subprocess  # pylint: disable=import-outside-toplevel
  args = sys.argv[1:]
  if '--bundle' not in args:
    raise SystemExit('pass --bundle DIR (train/build_bundle.sh DIR qwen35-08b-vision)')
  commit = (pathlib.Path(args[args.index('--bundle') + 1]) / 'COMMIT').read_text().strip()
  ok = subprocess.run(['git', '-C', str(pathlib.Path.home() / 'repo/maxtext-q35-08b'), 'merge-base', '--is-ancestor',
                       commit, 'qwen35-08b-vision'], check=False).returncode == 0
  has = subprocess.run(['git', '-C', str(pathlib.Path.home() / 'repo/maxtext-q35-08b'), 'cat-file', '-e',
                        f'{commit}:src/maxtext/models/qwen3_5_vision.py'], check=False).returncode == 0
  if not (ok and has) or 'Qwen3_5PackedVisionEncoder' not in subprocess.run(
      ['git', '-C', str(pathlib.Path.home() / 'repo/maxtext-q35-08b'), 'show', f'{commit}:src/maxtext/models/qwen3_5_vision.py'],
      capture_output=True, text=True, check=False).stdout:
    raise SystemExit(f'bundle commit {commit} is not a qwen35-08b-vision commit with the packed vision tower')


if __name__ == '__main__':
  check_bundle()
  td.build_stage = build_stage
  vdrive = _vision_drive()
  _main_src = inspect.getsource(td.main)
  if _main_src.count('pd.drive = drive') != 1:
    raise SystemExit('train/driver.py main() no longer installs drive(); update driver_v.py')
  td.drive = vdrive   # main() does pd.drive = drive (a module global lookup)
  sys.exit(td.main())
